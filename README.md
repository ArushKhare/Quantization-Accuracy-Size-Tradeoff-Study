# Quantization Accuracy–Size Tradeoff Study

Quantize two fine-tuned (fp16) code models to INT8 and INT4 with
[llm-compressor](https://github.com/vllm-project/llm-compressor) and measure the
resulting **accuracy drop vs. size savings** on HumanEval (greedy pass@1, via
evalplus + vLLM on Modal A10G).

All six points below were evaluated on **one consistent stack** (latest vLLM +
compressed-tensors, CUDA-13 image) so the deltas are apples-to-apples.

## Code in this repo

| File | Purpose |
|---|---|
| `quantize.py` | Quantize each fp16 model to W8A8 / W4A16 with llm-compressor `oneshot` (Modal A10G) |
| `eval.py` | Greedy HumanEval pass@1 eval of every model/precision with evalplus + vLLM (Modal) |
| `Quantize.ipynb` | Builds the calibration/eval data (`train.jsonl` / `valid.jsonl`) from a public code-instruction dataset |

Weights, adapters, calibration data, and eval outputs are **not** in the
repo — they live in the Modal `eval-models` volume and are reproducible from the
scripts above (see [Reproduce](#reproduce)).

## Results — HumanEval greedy pass@1 (sanitized)

| Model | Precision | base | base+extra | Δ base vs fp16 | Size | Size saved |
|---|---|---|---|---|---|---|
| **Qwen2-0.5B** | fp16 | 0.165 | 0.152 | — | 999 MB | — |
| | INT8 (W8A8) | 0.165 | 0.146 | **+0.000 (0%)** | 642 MB | −36% |
| | INT4 (W4A16, g128) | 0.085 | 0.079 | **−0.080 (−48%)** | 468 MB | −53% |
| **SmolLM2-360M** | fp16 | 0.134 | 0.122 | — | 727 MB | — |
| | INT8 (W8A8) | 0.140 | 0.140 | **+0.006 (+4%)** | 413 MB | −43% |
| | INT4 (W4A16, g64) | 0.091 | 0.091 | **−0.043 (−32%)** | 265 MB | −64% |

## Takeaways

- **INT8 (W8A8) is effectively lossless** for both models (Qwen flat; SmolLM2's
  +0.006 is within HumanEval noise — one problem ≈ 0.006 on 164 problems), at
  ~36–43% size reduction. This is the recommended operating point.
- **INT4 (W4A16) degrades hard on these tiny models** — −48% relative (Qwen) and
  −32% (SmolLM2) on base pass@1. Sub-0.5B models have little redundancy to absorb
  4-bit weight error on a precision-sensitive task like code. The ~55–64% size win
  comes at a real accuracy cost.
- **Headline:** ship INT8 for these models; avoid INT4 unless the size/latency win
  is worth a ~⅓–½ drop in code accuracy.

## Method & caveats

- **Quantization** (`quantize.py`): Modal A10G, llm-compressor `oneshot`.
  - W8A8 = SmoothQuant (strength 0.8) + GPTQ, per-channel int8 weights + per-token
    dynamic int8 activations.
  - W4A16 = GPTQ, group-wise int4 weights. `lm_head` left in fp16 (`ignore=["lm_head"]`,
    required by Qwen's tied embeddings).
  - Calibration: 512 in-domain code samples from `train.jsonl`, formatted with each
    model's chat template so the calibration distribution matches the eval distribution.
  - GPTQ activation reordering disabled (`actorder=None`) — a standard config, chosen
    for cross-version loader compatibility.
- **fp16 baselines were re-measured** on the upgraded stack (Qwen 0.171→0.165,
  SmolLM2 0.140→0.134 vs the earlier `*-fp16.txt` files). The old `.txt` numbers came
  from a different (older) vLLM and must not be mixed with these — all six points here
  share one vLLM version/kernels, which is what makes the deltas trustworthy.
- **SmolLM2 W4A16 uses group_size 64** (its `hidden_size=960` is not divisible by 128)
  vs Qwen's 128. Each model is compared to its own fp16 baseline, so this does not bias
  the per-model degradation.
- **HumanEval is small (164 problems)**; at these low pass@1 values a single problem ≈
  0.006, so the W8A8 differences are within noise. The W4A16 drops are large and real.

## Stack notes (why the eval image changed)

The original eval pinned vLLM 0.6.3.post1, which **could not load** the modern
compressed-tensors 0.17.x artifacts llm-compressor produces:
- W8A8 dynamic-activation format → unsupported (parse / kernel errors).
- W4A16 group-64 → no kernel in the old Marlin path.

`eval.py` was upgraded to latest vLLM + compressed-tensors on a **CUDA-13 devel** base
image. CUDA-13 (not slim, not 12.x) is required because vLLM ships cu13 kernels and
JIT-compiles the group-64 W4A16 kernel via NVRTC at engine init, which needs a matching
CUDA toolkit + headers.

## Reproduce

```bash
# 1) Quantize all 4 (W8A8 + W4A16 for both models) into the eval-models volume
modal run quantize.py::main

# 2) Evaluate all 6 points (fp16 + W8A8 + W4A16 for both models)
modal run eval.py::eval_all

# 3) Pull per-artifact sizes
modal run eval.py::sizes
```

Artifacts live in the Modal `eval-models` volume:
- Models: `{qwen05,smollm360}-finetuned-merged[-w8a8|-w4a16]`
- Results: `evalplus_results/<run_id>/meta.json` (self-describing sidecars)
