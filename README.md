# w8a16-gemm — decode W8A16/W8A8 GEMM line tip + prefill feasibility study

This branch is the tip of the decode-oriented int8 GEMM research line: the
full W8A8 `dp4a` + W8A16 dequantize harness with real-model validation, plus
the prefill W8A8 feasibility study that motivated the production prefill
kernel. Target hardware throughout: Tesla P40 (Pascal sm61, compute
capability 6.1), where int8 `dp4a` over SIMT is the only dense-arithmetic
acceleration — sm61 has no IMMA/tensor-core path.

The full documentation is in [`gemm/README.md`](gemm/README.md) (about 700
lines of quantization design, kernel design, correctness coverage, accuracy
tables, benchmark tables, and the prefill feasibility analysis). This file is
the branch-level orientation.

## What is here (beyond the real-model-accuracy milestone)

- `gemm/gemm_bench.cu` — the complete decode harness: W8A8 dp4a variants
  (grouped scales, residual-int8 activations) and W8A16 dequantize variants,
  validated on real Qwen3-4B weights with end-to-end quality gates.
- `gemm/model_quality_w8a8.py` — teacher-forced W8A8 quality simulation on a
  real hybrid model, with self-tests.
- `gemm/prefill_int8_bench.cu` — tiled-core feasibility probe instantiating
  the CUTLASS sm61 SIMT dp4a GEMM path on production-shaped matrices.

## Why it exists

Two questions are answered here:

1. Decode: is W8A16 or W8A8 the right production decode path? (Answer:
   W8A16 at batch 1-4 — same weight format, equal-or-better accuracy, no
   activation quantizer to fuse, fp16 activations consumed directly.)
2. Prefill: is a grouped W8A8 int8 prefill GEMM worth building on Pascal at
   all? (Answer: yes, with a hard architectural ceiling — measured below.)

## Headline measured results (Tesla P40)

Decode (details inherited from the earlier milestones):

- W8A16 batch 1: 272-310 GB/s, matching dp4a within a few percent, and faster
  end-to-end because there is no quantizer pass. Quality-gate verdict: ship
  for decode batch 1-4, group 16 as the low-risk default (+0.08 percent
  WikiText-2 perplexity), group 64 as a conditional speed option (+0.33
  percent). Row-scale weights are not viable (3.6-13.7 percent error on
  outlier-heavy matrices).

Prefill feasibility on the real hybrid model Qwen3.5-4B (24 gated-delta-net
linear-attention layers + 8 full-attention layers), measured with CUPTI
activity profiles of vLLM fp16 prefill:

- Weight-projection GEMMs are 68.3 percent of prefill wall time at 4096
  tokens, 66.2 percent at 8192, and still 53.6 percent at 32768 with chunked
  prefill — the GEMM attribution is exact (152 cuBLAS launches matching the
  152 fused body-linear modules). The production fp16 linear aggregate
  sustains only 5.87-5.92 effective TFLOP/s: that is the correct baseline,
  not a marketing fp16 peak.
- Real-model W8A8 quality gate: plain per-token activations fail (+1.12
  percent perplexity), but single-plane grouped `wg64_xg64` passes far below
  the rejection threshold (+0.117 percent WikiText-2 / +0.035 percent code
  perplexity, 98-99 percent top-1 agreement). Residual variants are better
  still but double the integer work — wrong default for prefill.
- The CUTLASS sm61 tiled dp4a core probe reached 22.7-24.7 scalar-int8 TOPS
  at M=4096 on production shapes (exact against an integer reference); a
  naive hand-written tile reached only 8-9.5 TOPS. Against the measured 5.9
  effective fp16 TFLOP/s production baseline, a 20-24 TOPS grouped int8 core
  is 3.4-4.1x before integration overhead.
- Applying Amdahl to the measured GEMM shares projects 1.88-2.00x end-to-end
  prefill at 8192 tokens and 1.61-1.68x at 32768 tokens at the feasibility
  envelope — the GDN recurrence and growing quadratic attention cap the
  gain, and even an infinitely fast GEMM caps at about 3x.

The feasibility verdict was "proceed", and the production-shaped kernel built
next lives on the `prefill-int8-gemm` branch.

## How it fits

Chronology of the GEMM line: `dp4a-gemm` (synthetic W8A8) →
`real-model-accuracy` (W8A16 + real-model gates) → this branch (+ prefill
feasibility) → `prefill-int8-gemm` (the production-shaped tiled kernel). The
`w8a16-converter` branch is a sibling fork adding the offline checkpoint
converter.

vLLM integration in [dc740/vllm](https://github.com/dc740/vllm): the decode
kernel is vendored as `csrc/pascal/w8a16_gemm.cu` on branch
`w8a16-linear-prototype` (batch-1 decode about 48 tok/s versus about 30 tok/s
fp16 end-to-end on the validation model, ~1.6x), with prequantized checkpoint
loading on `w8a16-prequantized-checkpoint`. The prefill half of this
research is integrated on the `prefill-int8-gemm` vLLM branch.

## Honest negatives

- The prefill TOPS numbers here are core-GEMM feasibility only: they exclude
  runtime quantization, group-scale application, and epilogue conversion.
  The epilogue-inclusive measurements are on the `prefill-int8-gemm` branch,
  and they are lower.
- The 1024-token-chunk quality gates do not measure recurrent-state drift
  over long continuous streams or autoregressive compounding.
- W8A16 cannot use pre-quantized int8 activations produced elsewhere; where
  int8 activations exist anyway, W8A8 dp4a keeps an edge.
