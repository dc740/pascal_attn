# dp4a-gemm — W8A8 dp4a decode GEMM research (first milestone)

This branch is the first milestone of the int8 GEMM research line in this
repository: a standalone CUDA harness proving out signed-int8 weight and
activation matrix multiplication with the `dp4a` instruction on a Tesla P40
(Pascal sm61, compute capability 6.1).

The full documentation — quantization design, kernel design, correctness
coverage, accuracy tables, and benchmark tables — is in
[`gemm/README.md`](gemm/README.md). This file is the branch-level orientation.

## What is here

- `gemm/gemm_bench.cu` — the whole harness: dp4a W8A8 kernels (row/grouped
  scales, residual-int8 activation variants), a custom fp16 baseline kernel,
  cuBLAS fp16/fp32 yardsticks, correctness mode, accuracy modes, bench mode.
- `gemm/Makefile` — CUDA 12.x build for `sm_61`, statically linked.

## Why it exists

Decode-phase dense linear layers on Pascal are bandwidth-bound: the weight
stream dominates everything. int8 weights halve that stream, and `dp4a` is
the only dense-arithmetic acceleration sm61 has (no tensor cores, no IMMA —
the SIMT integer path is all there is). This branch establishes the kernel
mechanics and the quantization accuracy envelope on synthetic stress
distributions before any real-model commitment.

## Headline measured results (Tesla P40)

- Batch-1 int8 kernels are bandwidth bound at 296-310 GB/s on large shapes —
  the read-only ceiling — giving about 2x over the custom fp16 baseline
  because the weight stream is half as large.
- Plain per-token/per-row W8A8 is not accuracy-viable on outlier-heavy data
  (5-22 percent output RMS error). Grouped weight scales plus residual-int8
  activations (`wg16_xtoken_resq`) measure 0.46-1.13 percent — still 15-40x
  worse than fp16's 0.03 percent, so the open question becomes whether a real
  model tolerates it.
- At batch 8 the residual variants collapse below fp16 (0.74-0.82x) because
  doubled dp4a work becomes issue-bound; `g64_both` is the batch-8 trade.
- The per-token activation quantizer costs 9-34 us per token and erodes the
  end-to-end win — fusing quantization is identified as production work.
- cuBLAS fp16 on sm61 is slower than the simple custom fp16 kernel for these
  skinny decode shapes, and much slower at batch 4-8.

## How it fits

This is the branch where the W8A8 machinery was built. The research line
continues chronologically:

- `real-model-accuracy` adds the W8A16 dequantize variant and validation on
  real model weights with end-to-end quality gates.
- `w8a16-gemm` adds the prefill W8A8 feasibility study.
- `prefill-int8-gemm` adds the production-shaped tiled prefill kernel.
- `w8a16-converter` (sibling) adds the offline checkpoint converter.

The vLLM integration of this decode work lives in the
[dc740/vllm](https://github.com/dc740/vllm) branches
`w8a16-linear-prototype` and `w8a16-prequantized-checkpoint`; the integrated
kernel is the W8A16 successor measured here as the simpler production path,
not the residual-int8 W8A8 variants.

## Honest negatives

- All accuracy evidence on this branch is synthetic. The distributions are
  deliberately hostile, but no model-level perplexity is measured here — that
  is exactly what the later branches add.
- Batch is capped at 8; nothing here is a prefill design.
- The activation quantizer is unfused and fp32-input; production would need
  it fused and fp16-input.
