import modal

app = modal.App("evalplus-eval")
volume = modal.Volume.from_name("eval-models", create_if_missing=True)

# Modern vLLM stack: the old pin (0.6.3.post1) could not read the
# compressed-tensors 0.17.x artifacts llm-compressor produces (no W8A8-dynamic
# support, no group-size-64 W4A16 kernel). Latest vllm + compressed-tensors
# load all four quant formats. fp16 baselines are re-run on this same image so
# every point in the degradation study sits on one consistent stack.
#
# CUDA *devel* base (not debian_slim): modern vLLM JIT-compiles kernels at
# engine init and needs nvcc + headers at /usr/local/cuda, which the slim
# image lacks. The devel image provides them. (The old tokenizer sed hack is
# dropped -- modern transformers defaults to fast tokenizers.)
image = modal.Image.from_registry(
    # CUDA 13 to match vLLM's cu13 kernels: the W8A8 and group-128 W4A16 paths
    # use precompiled kernels, but group-64 W4A16 JIT-compiles via NVRTC, which
    # needs CUDA headers matching the cu13 nvrtc (a 12.4 base fails that compile).
    "nvidia/cuda:13.0.3-devel-ubuntu22.04", add_python="3.11"
).pip_install(
    "evalplus[vllm]",
    "vllm",
    "compressed-tensors",
    "huggingface_hub",
)


@app.function(image=image, volumes={"/models": volume}, timeout=1800)
def fetch_qwen():
    """One-off download of Qwen2-0.5B-Instruct into the persistent volume.
    Only needs to run once -- after volume.commit(), every future function
    that mounts this volume sees it at /models/qwen2-0.5b-instruct."""
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="Qwen/Qwen2-0.5B-Instruct",
        local_dir="/models/qwen2-0.5b-instruct",
    )
    volume.commit()
    return "done"


@app.function(image=image, volumes={"/models": volume})
def check_volume():
    import subprocess

    result = subprocess.run(["find", "/models"], capture_output=True, text=True)
    print(result.stdout)
    return result.stdout


@app.function(image=image, volumes={"/models": volume})
def check_chat_template(model_path: str):
    """Pass an explicit model_path now -- don't hardcode SmolLM2 here,
    since this gets called for Qwen and any future checkpoint too."""
    from transformers import AutoTokenizer

    t = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    print(f"[{model_path}] chat_template is None:", t.chat_template is None)
    if t.chat_template:
        print(t.chat_template[:300])
    return t.chat_template


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/models": volume},
    timeout=3600,
)
def run_eval_greedy(model_path: str, run_id: str, force_base_prompt: bool = False):
    """Greedy pass@1 eval with sanitization, namespaced by run_id so
    different models/quant levels never collide or overwrite each other.

    - run_id: identifies this run, e.g. "smollm360-fp16", "qwen0.5b-fp16",
      "smollm360-int4-awq". Used as the output directory name.
    - --greedy: temperature 0, single sample per problem. Standard
      HumanEval headline metric.
    - evalplus.sanitize: strips trailing junk (extra defs, prose, repeated
      signatures) that small models emit and that fails tests even when the
      real function is correct. We report both raw and sanitized pass@1.
    - force_base_prompt: skip the tokenizer chat_template and feed the bare
      function signature. Only relevant for base/completion-tuned models --
      confirmed via earlier A/B that both SmolLM2-360M-finetuned-merged and
      Qwen2-0.5B-Instruct are chat-tuned, so this should stay False for both.
    """
    import subprocess
    import glob
    import os
    import json
    from datetime import datetime, timezone

    out_dir = f"/models/evalplus_results/{run_id}"
    os.makedirs(out_dir, exist_ok=True)

    base_flag = ["--force-base-prompt"] if force_base_prompt else []
    mode = "base-prompt" if force_base_prompt else "chat-template"

    def run(cmd, cwd="/models"):
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
        print(f"$ {' '.join(cmd)}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
        return r

    # 1) Generate greedy + evaluate the raw completions, writing into out_dir.
    #    NOTE: confirm your installed evalplus version actually supports
    #    --root for redirecting output. If not, this falls back to the
    #    default /models/evalplus_results/humaneval/ path and we move the
    #    files into out_dir ourselves afterward.
    gen = run(
        [
            "evalplus.evaluate",
            "--model", model_path,
            "--dataset", "humaneval",
            "--backend", "vllm",
            "--greedy",
            "--root", out_dir,
        ] + base_flag
    )

    # 2) Locate the generated samples file. Check out_dir first (if --root
    #    worked), fall back to the legacy default location.
    candidates = glob.glob(f"{out_dir}/**/*.jsonl", recursive=True)
    legacy_dir = "/models/evalplus_results/humaneval"
    if not candidates and os.path.isdir(legacy_dir):
        candidates = glob.glob(f"{legacy_dir}/*.jsonl")
        # Move legacy outputs into the namespaced dir so nothing collides
        # with the next run.
        moved = []
        for f in candidates:
            dest = os.path.join(out_dir, os.path.basename(f))
            os.rename(f, dest)
            moved.append(dest)
        candidates = moved

    samples = [s for s in candidates if not s.endswith("-sanitized.jsonl")]
    if not samples:
        print("WARNING: no samples .jsonl produced; check codegen output above")
        meta = {
            "run_id": run_id,
            "model_path": model_path,
            "mode": mode,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "generation_failed",
            "gen_stdout": gen.stdout,
            "gen_stderr": gen.stderr,
        }
        with open(f"{out_dir}/meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        return meta

    raw = samples[0]
    run(["evalplus.sanitize", "--samples", raw])
    sanitized = raw[: -len(".jsonl")] + "-sanitized.jsonl"

    # 3) Re-evaluate the sanitized completions.
    ev = run(["evalplus.evaluate", "--dataset", "humaneval", "--samples", sanitized])
    print(f"\n===== [{run_id} / {mode}] greedy pass@1 (sanitized) above =====\n")

    # 4) Write a metadata sidecar -- this is what makes the output
    #    directory self-describing six weeks from now, instead of relying
    #    on filenames or memory.
    meta = {
        "run_id": run_id,
        "model_path": model_path,
        "mode": mode,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "raw_samples_path": raw,
        "sanitized_samples_path": sanitized,
        "eval_stdout": ev.stdout,
    }
    with open(f"{out_dir}/meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    return meta


@app.function(image=image, volumes={"/models": volume})
def collect_results():
    """Walk every run_id directory under evalplus_results and return a
    table of run_id -> meta.json contents. Run this any time you want a
    refreshed view of everything you've evaluated so far."""
    import glob
    import json

    rows = []
    for meta_path in glob.glob("/models/evalplus_results/*/meta.json"):
        with open(meta_path) as f:
            rows.append(json.load(f))
    for r in rows:
        print(r["run_id"], "|", r["status"], "|", r["model_path"])
    return rows

@app.local_entrypoint()
def check_qwen_template():
    result = check_chat_template.remote("/models/qwen2-0.5b-instruct")
    print(result)

@app.function(image=image, volumes={"/models": volume})
def disk_usage():
    """du -sh for each model artifact, for the size/accuracy trade-off table."""
    import subprocess
    dirs = [
        "qwen05-finetuned-merged", "qwen05-finetuned-merged-w8a8",
        "qwen05-finetuned-merged-w4a16", "smollm360-finetuned-merged",
        "smollm360-finetuned-merged-w8a8", "smollm360-finetuned-merged-w4a16",
    ]
    out = {}
    for d in dirs:
        r = subprocess.run(["du", "-sb", f"/models/{d}"], capture_output=True, text=True)
        out[d] = int(r.stdout.split()[0]) if r.stdout.strip() else None
    for d, b in out.items():
        print(f"{d:40s} {b/1e6:8.1f} MB" if b else f"{d}: n/a")
    return out


@app.local_entrypoint()
def check_models():
    result = check_volume.remote()
    print(result)


@app.local_entrypoint()
def sizes():
    print(disk_usage.remote())

@app.local_entrypoint()
def main():
    smollm_path = "/models/smollm360-finetuned-merged"

    result = run_eval_greedy.remote(
        smollm_path, run_id="smollm360-fp16", force_base_prompt=False
    )
    print("\n================ RESULT ================")
    print(result)


# Quantized artifacts produced by quantize.py, paired with the run_id used to
# namespace their evalplus_results dir. Each is compared to its model's fp16
# baseline (smollm360-fp16 / qwen05-fp16) to read off the degradation.
QUANT_RUNS = [
    ("/models/qwen05-finetuned-merged-w8a8", "qwen05-w8a8"),
    ("/models/qwen05-finetuned-merged-w4a16", "qwen05-w4a16"),
    ("/models/smollm360-finetuned-merged-w8a8", "smollm360-w8a8"),
    ("/models/smollm360-finetuned-merged-w4a16", "smollm360-w4a16"),
]


# fp16 baselines, re-run on the upgraded image so they're comparable to the
# quantized runs (same vLLM version, kernels, and tokenizer path).
FP16_RUNS = [
    ("/models/qwen05-finetuned-merged", "qwen05-fp16"),
    ("/models/smollm360-finetuned-merged", "smollm360-fp16"),
]


@app.local_entrypoint()
def eval_quant():
    """Greedy HumanEval pass@1 for every quantized artifact. Same vLLM path,
    prompts, and decoding as the fp16 baselines -- only the weights differ."""
    for path, run_id in QUANT_RUNS:
        print(f"\n================ {run_id} ================")
        print(run_eval_greedy.remote(path, run_id=run_id, force_base_prompt=False))


@app.local_entrypoint()
def eval_one(path: str, run_id: str):
    """Re-run a single (model_path, run_id), e.g. to recover the one cell that
    needed the CUDA-13 base for its NVRTC-JIT kernel:
    modal run eval.py::eval_one \
        --path /models/smollm360-finetuned-merged-w4a16 --run-id smollm360-w4a16
    """
    print(run_eval_greedy.remote(path, run_id=run_id, force_base_prompt=False))


@app.local_entrypoint()
def eval_all():
    """Re-run all 6 points of the degradation study (fp16 + W8A8 + W4A16 for
    both models) on the current image, so everything is on one stack."""
    for path, run_id in FP16_RUNS + QUANT_RUNS:
        print(f"\n================ {run_id} ================")
        print(run_eval_greedy.remote(path, run_id=run_id, force_base_prompt=False))