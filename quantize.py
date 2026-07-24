import modal

app = modal.App("llm-quantize")
volume = modal.Volume.from_name("eval-models", create_if_missing=True)

# Separate image from eval.py on purpose: the only contract between
# quantization and eval is the compressed-tensors artifact on the shared
# volume, so their dependency sets don't have to agree.
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "llmcompressor",
    "datasets",
)


@app.function(image=image, gpu="A10G", volumes={"/models": volume}, timeout=3600)
def quantize(
    src: str,
    dst: str,
    scheme: str,
    calib_file: str = "/models/train.jsonl",
    w4a16_group_size: int = 128,
):
    """Quantize an fp16 causal LM with llm-compressor.

    - src/dst: paths inside the shared volume, e.g.
      "/models/qwen05-finetuned-merged" -> "/models/qwen05-finetuned-merged-w8a8".
    - scheme: "W8A8" (int8 weights+activations, SmoothQuant + GPTQ) or
      "W4A16" (int4 weights, GPTQ). Both produce vLLM-loadable
      compressed-tensors so the eval path stays identical to fp16.
    - calib_file: jsonl of {"prompt","completion"} code rows. We format with
      the model's own chat template so the calibration distribution matches
      the eval (HumanEval, chat-template) distribution.
    - w4a16_group_size: group size for W4A16. Must divide every quantized
      Linear's in_features. Default 128 works for Qwen2-0.5B (dims are
      multiples of 128); SmolLM2-360M needs 64 because hidden_size=960 is
      not a multiple of 128. Each model is compared to its own fp16 baseline,
      so this per-model knob does not affect the degradation measurement.
    """
    import json
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from llmcompressor.modifiers.smoothquant import SmoothQuantModifier

    NUM_CALIB = 512
    MAX_SEQ_LEN = 2048

    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(
        src, torch_dtype="auto", device_map="cuda"
    )

    with open(calib_file) as f:
        rows = [json.loads(line) for line in f][:NUM_CALIB]

    def fmt(r):
        msgs = [
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "content": r["completion"]},
        ]
        return {"text": tok.apply_chat_template(msgs, tokenize=False)}

    ds = Dataset.from_list([fmt(r) for r in rows])

    # actorder=None: disable GPTQ activation reordering. Recent llmcompressor
    # (compressed-tensors 0.17.x) otherwise serializes actorder as "static",
    # an enum value the much older compressed-tensors bundled with the pinned
    # eval vLLM (0.6.3.post1) rejects. Disabling it writes actorder=null --
    # the simplest case, no weight permutation/g_idx -- which the unchanged
    # eval image parses cleanly (so the fp16 baselines stay comparable). It is
    # a standard GPTQ config and doesn't materially affect the study.
    if scheme == "W8A8":
        recipe = [
            SmoothQuantModifier(smoothing_strength=0.8),
            GPTQModifier(
                targets="Linear", scheme="W8A8", ignore=["lm_head"], actorder=None
            ),
        ]
    elif scheme == "W4A16":
        # Tied embeddings on Qwen2-0.5B -> must not quantize lm_head.
        # Spell out the W4A16 preset (int4, symmetric, per-group) so we can
        # set group_size per model -- 128 doesn't divide SmolLM2's 960-wide
        # attention projections.
        recipe = GPTQModifier(
            targets="Linear",
            ignore=["lm_head"],
            actorder=None,
            config_groups={
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4,
                        "type": "int",
                        "symmetric": True,
                        "strategy": "group",
                        "group_size": w4a16_group_size,
                    },
                }
            },
        )
    else:
        raise ValueError(f"unknown scheme {scheme!r}; expected W8A8 or W4A16")

    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=MAX_SEQ_LEN,
        num_calibration_samples=len(ds),
    )

    model.save_pretrained(dst, save_compressed=True)
    tok.save_pretrained(dst)
    volume.commit()
    print(f"[{scheme}] saved {src} -> {dst}")
    return dst


# Source fp16 models in the volume (confirmed via `modal volume ls eval-models`).
SRC = {
    "qwen05": "/models/qwen05-finetuned-merged",
    "smollm360": "/models/smollm360-finetuned-merged",
}
SCHEMES = ("W8A8", "W4A16")


# hidden_size=960 (SmolLM2) is not a multiple of 128, so its W4A16 needs g64.
W4A16_GROUP_SIZE = {
    "/models/qwen05-finetuned-merged": 128,
    "/models/smollm360-finetuned-merged": 64,
}


@app.local_entrypoint()
def main():
    for name, src in SRC.items():
        for scheme in SCHEMES:
            dst = f"{src}-{scheme.lower()}"
            gs = W4A16_GROUP_SIZE.get(src, 128)
            print(quantize.remote(src, dst, scheme, w4a16_group_size=gs))


@app.local_entrypoint()
def one(src: str, scheme: str, group_size: int = 128):
    """Re-run a single (model, scheme) cell, e.g. the SmolLM2 W4A16 that needs g64:
    modal run quantize.py::one --src /models/smollm360-finetuned-merged \
        --scheme W4A16 --group-size 64
    """
    dst = f"{src}-{scheme.lower()}"
    print(quantize.remote(src, dst, scheme, w4a16_group_size=group_size))
