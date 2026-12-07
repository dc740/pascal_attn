# real-model-accuracy — W8A16 kernel + accuracy validation on real model weights

This branch is the milestone of the int8 GEMM research line where validation
moved from synthetic distributions to a real model: the W8A16
dequantize-weights kernel is added here, and both matrix-level error on real
safetensors weights and teacher-forced end-to-end quality gates are measured.

The full documentation is in [`gemm/README.md`](gemm/README.md). This file is
the branch-level orientation.

## What is here (beyond the dp4a-gemm baseline)

- `gemm/gemm_bench.cu` — adds the W8A16 kernel: int8 weights with fp32
  row/group scales dequantized in-kernel, fp16/fp32 activations consumed
  directly, fp32 accumulation. No activation quantization pass at all.
- `gemm/extract_weights.py` — exports real safetensors matrices to the
  harness weight format, with self-tests.
- `gemm/model_quality.py` — torch-level quantize+dequantize simulation of the
  exact W8A16 weight contract for teacher-forced quality measurement, with
  self-tests.

## Why it exists

The dp4a-gemm branch showed synthetic accuracy envelopes, but synthetic
distributions cannot answer the only question that matters: does the error
compound through a real network? This branch measures exactly that, on fp16
Qwen3-4B-Instruct-2507.

## Headline measured results (Tesla P40)

Matrix-level, on 21 real projection matrices from layers 0/17/35:

- W8A16 output RMS error is 0.45-0.51 percent at group 16 and 0.57-0.66
  percent at group 64, dominated by irreducible weight representation error,
  not kernel error. fp16 baseline: 0.017-0.030 percent.
- Real weight distributions are not adversarial: input-column RMS max/median
  ratios only 1.03-2.00.

End-to-end teacher-forced quality gate (WikiText-2 raw test, 65,472 scored
positions across two disjoint windows, all 252 transformer body linears
quantized):

- Group-16 body-only costs about +0.08 percent perplexity; group 64 about
  +0.33 percent. Mean KL against the fp16 baseline is 0.00026-0.00048 nats.
- No evidence of catastrophic compounding through 36 layers: about 0.7-1.0
  percent teacher-forced top-1 disagreement.
- Quantizing lm_head adds a measurable distribution shift and is the largest
  incremental perturbation tested; keeping embeddings/lm_head fp16 is the
  prudent default.
- Rare tail positions show larger divergence (forward-KL maxima up to 1.4 at
  group 64) even though p99 stays at or below 0.0033 — the tail statistics
  are documented in `gemm/README.md`.

Kernel performance: W8A16 reaches 272-310 GB/s at batch 1, within a few
percent of the dp4a W8A8 kernels, and wins end-to-end because there is no
activation quantizer pass (which costs 2-34 us per layer for W8A8).

## How it fits

This is a snapshot milestone in the GEMM line: it sits between `dp4a-gemm`
(synthetic validation) and `w8a16-gemm` (which adds the prefill W8A8
feasibility study). The `w8a16-converter` branch forks off exactly this
point. The quality-gate verdict measured here — ship W8A16 for decode at
batch 1-4, group 16 as the low-risk default — is what the vLLM integration
in [dc740/vllm](https://github.com/dc740/vllm) branch
`w8a16-linear-prototype` implements.

## Honest negatives

- The quality gate covers one model, one fp16 torch pipeline, and finite
  teacher-forced windows. Autoregressive compounding over long generations,
  instruction following, and code-task regressions are not measured.
- The torch simulation stores dequantized weights in fp16 while the CUDA
  kernel applies fp32 scales directly — slightly conservative, not
  bit-identical.
- W8A16 at batch 4 loses 5-15 percent against the best residual W8A8 kernels;
  it is a bandwidth play, not a compute play.
