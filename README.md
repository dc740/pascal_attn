# prefill-int8-gemm — production-shaped grouped W8A8 prefill GEMM

This branch adds the production-shaped prefill kernel to the int8 GEMM
research line: a tiled grouped W8A8 `dp4a` GEMM with its dynamic activation
quantizer and fp16 epilogue, measured end-to-end at the kernel boundary on a
Tesla P40 (Pascal sm61, compute capability 6.1). sm61 has no IMMA/tensor-core
integer path — this is a hand-scheduled SIMT `dp4a` kernel.

The full documentation is in [`gemm/README.md`](gemm/README.md); the
prefill-specific section is "Grouped W8A8 prefill kernel with epilogue
(measured)". This file is the branch-level orientation.

## What is here (beyond the w8a16-gemm decode line)

- `gemm/prefill_int8_grouped_bench.cu` — the full production data path that
  the core-only CUTLASS probe excluded:
  - dynamic per-token per-64-group activation quantizer (one warp per
    (token, group), warp-reduce amax, scale amax/127, round-to-nearest
    clamped to +/-127, zero-filled padding);
  - paired-tile GEMM: 128x128 output tiles, 256 threads, 8x8 output
    microtile per thread, double-buffered shared memory with padded rows,
    BK=64 so one K tile is exactly one scale group on both operands;
  - integer microtile accumulators flush through the fp32 group-scale
    product at every 64-channel boundary; fp16 output conversion.
- Weights reuse the `w8a16_pascal` prequantized checkpoint format exactly
  (int8 `[N, kpad]`, fp32 scales `[N, kpad/64]`) — one checkpoint format
  serves both decode and prefill.

Correctness is exact against a CPU integer/grouped-fp32 reference on odd,
ragged, adversarial-outlier, and all-zero inputs, for both the quantizer and
the GEMM.

## Headline measured results (Tesla P40, serialized clean GPU)

| shape N,K | M | core TOPS | gemm TOPS (scales+fp16 out) | total TOPS (quantizer+gemm) | vs same-shape cuBLAS fp16 |
|---|---:|---:|---:|---:|---:|
| 4096,4096 | 4096 | 21.1 | 16.2 | 15.8 | 1.55x |
| 8192,2560 | 4096 | 20.6 | 16.1 | 15.9 | 2.03x |
| 18432,2560 | 4096 | 20.7 | 16.2 | 16.1 | 3.73x |
| 2560,9216 | 4096 | 20.2 | 15.7 | 15.0 | 1.49x |

- 19-21 TOPS core, 15-16 TOPS with the epilogue, 14-16 TOPS all-inclusive
  with the quantizer pass, at M >= 1024. The quantizer itself is cheap:
  1-3 percent of total time at 115-200 GB/s.
- Against the measured production fp16 linear aggregate of 5.87-5.92
  effective TFLOP/s, the 14-16 effective int8 TOPS total is a 2.4-2.7x GEMM
  replacement including every integration cost the standalone harness can
  see. Applied to the measured prefill Amdahl decomposition that projects to
  roughly 1.6-1.7x end-to-end at 8192 tokens and 1.45-1.55x at 32768 tokens.
- Small-M honesty: at M=256 the total drops to 10.4-11.0 TOPS, at M=64 the
  int8 path roughly ties fp16 cuBLAS; M=128 is already clearly ahead.

### The epilogue cost is arithmetic, not latency — negative results included

Per output element per 64-channel group, the scale flush costs one
int->float convert, one multiply, and one FMA on the same unified Pascal
pipes that issue dp4a, against 16 dp4a of integer work — a 19 percent
issue-slot floor at Pascal's 2:1 dp4a:fp32 rate ratio; the measured
core-to-gemm delta is 25-30 percent. The obvious optimization attempt was
measured as a regression and is documented so nobody repeats it: preloading
group scales into registers before the inner loop, meant to hide their
latency behind the integer work, made things about 1 TOPS worse everywhere —
the extra live registers tightened the schedule, and the core kernel times
were unchanged across both experiments, so the regression is structural, not
noise.

## How it fits

This is the final milestone of the GEMM research line: `dp4a-gemm` →
`real-model-accuracy` → `w8a16-gemm` (feasibility verdict: proceed with
`wg64_xg64`) → this branch (the validated kernel). The vLLM integration in
[dc740/vllm](https://github.com/dc740/vllm) branch `prefill-int8-gemm` vendors
it as `csrc/pascal/w8a8_prefill_gemm.cu`, keyed by batch size against the
W8A16 decode kernel in one model instance. Measured end-to-end there on
Qwen3.5-4B: prefill 529.7 → 923.7 tok/s at 8192 tokens (1.74x) and 434.8 →
699.0 tok/s at 32768 tokens (1.61x) versus the fp16 unquantized baseline.

## Honest negatives

- The activation quality contract is the `wg64_xg64` variant that passed the
  real-model quality gate; plain per-token activation scales failed that gate
  and are not implemented.
- RMSNorm+quantize remains two passes over the activation stream; fusing the
  norm output straight into the quantizer is unimplemented.
- Remaining unmeasured costs are integration-level: activation-contiguity
  copies where needed, workspace allocation, and dispatch.
- The kernel requires group-64 weights exactly (BK=64 is one scale group);
  other group sizes stay on the fp16 fallback.
