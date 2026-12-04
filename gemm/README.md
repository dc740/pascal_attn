# Pascal sm61 W8A8 dp4a GEMV/GEMM research harness

Standalone CUDA/C++ harness for decode-phase dense weight matrices on NVIDIA
Pascal sm61 (test target: Tesla P40). It implements signed-int8 weight and
activation matrix multiplication with `__dp4a()`, plus correctness, accuracy,
and bandwidth benchmarks against fp16 and cuBLAS baselines. There is no torch
or Python dependency.

This is kernel research, not a drop-in inference library. The accuracy section
is deliberately conservative: synthetic outlier-heavy distributions are much
easier to control than a real model, but they expose the main failure mode of
naive dynamic int8 activation quantization.

## Build and run

CUDA 12.9 or another toolkit that still accepts `sm_61` is required:

```sh
cd gemm
make
./gemm_bench --mode correctness --device 0
./gemm_bench --mode accuracy-core --device 0
./gemm_bench --mode accuracy-large --device 0
./gemm_bench --mode bench --device 0
```

`accuracy` without a suffix runs the core and large cases in one process. The
split modes exist so validation jobs stay short. The Makefile links cudart,
cuBLAS, and cuBLASLt statically, so a binary built in a CUDA devel container
runs on a host that only has the NVIDIA driver.

## Problem shape and data layout

The matrix equation is the usual decode linear layer:

```text
Y[b,n] = sum_k X[b,k] * W[n,k]
```

- `W` is row-major `[N,K]`: one contiguous input-reduction row per output channel.
- `X` is row-major `[B,K]`: one row per token.
- `Y` is row-major `[B,N]`.
- Compiled batch sizes are 1, 2, 4, and 8.
- The int8 representation zero-pads `K` to `kpad`, a multiple of 512. Target LLM
  dimensions such as 2048, 4096, and 14336 already satisfy that alignment. The
  padding removes all tail guards from the inner loop.
- The per-token/per-row variant accumulates the whole row in int32. This is
  overflow-safe even at the worst int8 corner for `K <= 16384`; grouped variants
  reset integer accumulation every scaling group and do not have that practical
  constraint.

## Quantization design

Both operands must be signed int8 for dp4a. The implemented scheme is symmetric:

```text
q = clamp(round(v / scale), -127, 127)
scale = max(abs(v)) / 127
```

### Weight scale orientation

Scales that vary inside an integer dot product cannot be factored out unless
the integer accumulation is split on the same boundaries. Exact per-input-column
weight scales are therefore not compatible with a pure integer dot product:
their scale changes at every `k`, so removing them would require per-element
fp multiplication and defeat the point of dp4a.

The useful static choices are:

1. one scale per output row (`W[n,:]`),
2. one scale per output row and K-group (`W[n,g*G:(g+1)*G]`).

Both factor cleanly out of integer partial sums. The row/group form costs a
small amount of scale traffic but handles structured or heavy-tailed input
columns much better. This implementation supports both and uses the grouped
form for the main accuracy/performance variants.

### Activation scales and the residual-int8 variant

Activations are dynamically quantized at runtime. A single absmax scale per
token is the cheapest variant, but one outlier channel raises the scale for
every other channel in the token. Grouped activation scales confine that damage
to a 32/64/128-channel group.

The harness also implements a two-term activation representation:

```text
x ~= s0 * q0 + (s0 / 256) * q1
```

`q0` is the normal int8 quantization and `q1` is the int8 quantization of the
remaining rounding residual. Both terms are evaluated with dp4a against the
same streamed weight bytes:

```text
sum(wq*x) ~= s0 * (sum(wq*q0) + sum(wq*q1) / 256)
```

This doubles the integer arithmetic and the small activation read, but does not
double the dominant weight stream. It reduces worst-case activation
representation error by roughly two orders of magnitude. When it works as
intended, per-token activation scales become viable again and the remaining
accuracy problem is weight quantization, especially structured/heavy input
columns. This is a deliberately different trade from an fp16 outlier hybrid:
no channel list or calibration is required, but weight quantization error is
unchanged.

The harness intentionally tests the accuracy of these combinations separately:

- `row_token`: row-wise weight scale, token-wise activation scale
- `roww_xg128`: row-wise weight scale, grouped activation scales
- `wg128_xtoken`: grouped weight scales, token-wise activation scale
- `g128_both`, `g64_both`, `g32_both`: both operands grouped
- `*_resq`: residual-int8 activations, including token-wise activation scales
  combined with grouped weight scales

Scale storage is fp32 in this research harness. At group 64 the weight-scale
traffic is 4/64 = 6.25 percent of the int8 payload; at group 32 it is 12.5
percent. fp16 scales would halve that overhead but are not needed to establish
the main result.

The error floor is easy to estimate. Symmetric int8 rounding is roughly uniform
within each quantization bin. For Gaussian data, a per-token absmax is already
several standard deviations, so ordinary channels lose most of their effective
resolution. That is why a single-token scale is not accuracy-neutral even before
extreme LLM outliers are introduced. Grouped scales and the residual-int8 term
attack different halves of the problem: grouping localizes outliers, while the
residual term directly reduces activation rounding error. Neither reduces the
irreducible weight rounding error; only finer weight groups, calibration, or
mixed-precision weight columns can do that.

### Outlier fallback

If a model cannot tolerate grouped W8A8 error, the least bad fallback is not
clipping. Clipping large activations introduces a large deterministic error in
exactly the channels that dominate the output. A better hybrid is to keep a
small calibrated set of outlier input channels in fp16, zero those channels in
the int8 bulk activation, compact the matching weight columns as `[N,O]` fp16,
and add their correction to the output. The memory cost is approximately
`1 + 2*O/K` bytes per original weight element before scales, so a 1 percent
outlier set costs about 2 percent extra traffic. This design is documented as
the fallback; the measurements below first establish whether pure W8A8 already
meets the required accuracy envelope.

## CUDA kernel design

Pascal sm61 has no tensor cores, no `cp.async`, and no fp16 matrix multiply
hardware. Its useful dense int8 weapon is the `IDP.4A` instruction exposed as
`__dp4a()`.

The kernel uses these choices:

- one warp per output row, so each row reduction is independent;
- lane `l` reads consecutive 16-byte chunks, making each warp iteration a
  contiguous 512-byte stream through the weight row;
- `int4` vector loads compile to 128-bit `LDG.E.CI.128` instructions;
- four 32-bit words per vector are fed directly to four signed `__dp4a()` calls;
- for grouped scaling, `GROUP/16` lanes exactly cover one group inside every
  contiguous warp iteration, so integer partials are reduced with a segmented
  shuffle reduction before fp32 scale application;
- fp32 scale multiplication is outside the integer reduction; integer partial
  sums remain exact;
- templated batch loops reuse each loaded weight vector for 1/2/4/8 activation
  rows without re-reading the weight matrix;
- shared memory is deliberately absent. The activation vectors are only a few
  KiB, remain cache-resident, and staging them per block would duplicate them
  across many row blocks. The weight stream dominates DRAM traffic.

The fp16 baseline uses the same warp-per-row streaming layout, vectorized
16-byte loads of eight half values, conversion to fp32, and fp32 accumulation.
cuBLAS fp16 (`cublasGemmEx`, fp32 compute) and cuBLAS fp32 are included as
independent yardsticks.

Reported effective bandwidth uses logical bytes moved by the operation:
weight payload, scale arrays, activation reads, and output writes. It is not a
claim that the hardware physically moves exactly those bytes; cache behavior
and DRAM inefficiency are reflected in the measured time.

## Correctness coverage

`--mode correctness` checks:

- exact integer dot products against a CPU reference for regular and padded K;
- batch sizes 1, 4, and 8;
- per-token, per-row/group, and mixed scale-stride combinations;
- K=14336 reduction lengths;
- device activation/weight quantization against host quantization;
  the first int8 plane must match exactly; the residual plane may differ by
  one step where host and device fp32 rounding land on a different side of a
  rounding boundary (a 1/256-of-a-step difference in the represented value);
- the custom fp16 kernel against a host fp16-dequantized reference;
- cuBLAS row-major argument ordering for fp32 and fp16.

## Accuracy results

Measured on a Tesla P40 (`--mode accuracy-core` and `--mode accuracy-large`).
The values are output RMS relative error in percent against a CPU fp32
reference. Weight distributions: `iid` Gaussian, `colout` (a few input columns
with much larger magnitude), `heavy` (heavy-tailed). Activation distributions:
`normal`, `fixed_outlier` (fixed channels about 40x the RMS), `sparse_spike`,
`lognorm`. The full logs also contain max abs, max rel, and cosine values.

| N | K | B | W | X | fp16 | row_token | g64_both | g16_both | row_token_resq | wg64_xtoken_resq | wg16_xtoken_resq | hybrid* |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 4096 | 1 | iid | normal | 0.03 | 1.21 | 0.84 | 0.67 | 0.87 | 0.60 | 0.47 | - |
| 4096 | 4096 | 1 | iid | fixed_outlier | 0.03 | 8.95 | 1.71 | 0.83 | 0.85 | 0.59 | 0.46 | 0.33 |
| 4096 | 4096 | 1 | iid | sparse_spike | 0.03 | 4.99 | 1.74 | 0.95 | 0.85 | 0.58 | 0.47 | 0.31 |
| 4096 | 4096 | 1 | iid | lognorm | 0.03 | 4.58 | 1.43 | 0.91 | 0.87 | 0.60 | 0.47 | 0.77 |
| 4096 | 4096 | 1 | colout | fixed_outlier | 0.03 | 16.68 | 1.77 | 0.86 | 11.27 | 1.03 | 0.58 | 0.94 |
| 4096 | 4096 | 1 | colout | lognorm | 0.03 | 12.93 | 2.29 | 1.18 | 11.71 | 1.67 | 0.70 | 1.66 |
| 4096 | 4096 | 1 | heavy | fixed_outlier | 0.03 | 18.51 | 3.14 | 1.53 | 5.65 | 1.66 | 1.13 | 0.94 |
| 4096 | 4096 | 1 | heavy | lognorm | 0.03 | 6.31 | 1.96 | 1.19 | 3.63 | 1.28 | 0.81 | 1.17 |
| 4096 | 4096 | 8 | iid | fixed_outlier | 0.03 | 8.33 | 1.70 | 0.92 | 0.87 | 0.59 | 0.47 | 0.40 |
| 4096 | 4096 | 8 | iid | lognorm | 0.03 | 4.72 | 1.51 | 0.91 | 0.86 | 0.59 | 0.46 | 0.94 |
| 4096 | 14336 | 1 | colout | fixed_outlier | 0.03 | 18.33 | 2.54 | 0.93 | 13.74 | 2.06 | 0.60 | 0.95 |
| 4096 | 14336 | 1 | colout | lognorm | 0.03 | 10.40 | 1.93 | 1.09 | 8.68 | 1.37 | 0.77 | 0.94 |
| 14336 | 4096 | 1 | colout | fixed_outlier | 0.04 | 22.22 | 3.04 | 1.06 | 12.13 | 1.84 | 0.62 | 0.89 |
| 4096 | 14336 | 8 | colout | fixed_outlier | 0.03 | 21.07 | 2.06 | 0.97 | 13.72 | 1.33 | 0.62 | 1.03 |

`*` hybrid = g64 W8A8 bulk plus the top 1 percent of input channels in fp16,
with the outlier set chosen from the same batch and the correction applied on
the host. It is an upper bound on how well the mechanism can work, not a
deployable recipe.

What the numbers show:

- Plain per-row/per-token W8A8 (`row_token`) is not usable for outlier-heavy
  data: 5-22 percent error.
- Residual-int8 activations remove almost all activation error. With iid
  weights, error stays at 0.85-0.87 percent with per-token scales, whatever the
  activation distribution. It does nothing for weight error, so `row_token_resq`
  is still 4-14 percent when the weights have outlier columns or heavy tails.
- Grouped weight scales plus residual activations are the best int8 variants
  measured: `wg16_xtoken_resq` gives 0.46-1.13 percent in every case, and
  `wg64_xtoken_resq` gives 0.58-2.06 percent.
- Every int8 variant is still 15-40x less accurate than fp16 weights (0.03
  percent). These are synthetic distributions. Whether 0.5-2 percent per-layer
  output error is acceptable must be decided by perplexity/task evaluation on
  a real model, which is not done here.

## Performance results

Measured on a Tesla P40 (30 SMs, GDDR5 384-bit). Times are mean kernel times
from CUDA events. `speedup` is against the custom fp16-weight, fp32-accumulate
kernel (the realistic Pascal baseline). The plain read-only streaming kernel
reaches 269-313 GB/s on these sizes, which is the practical bandwidth ceiling.
GEMM times below do not include activation quantization (see the next table).

| N x K | B | fp16 custom ms | cuBLAS fp16 ms | row_token ms (x) | g64_both ms (x) | row_token_resq ms (x) | wg64_xtoken_resq ms (x) | wg16_xtoken_resq ms (x) |
|---|---:|---:|---:|---|---|---|---|---|
| 2048x2048 | 1 | 0.0304 | 0.0413 | 0.0168 (1.81) | 0.0196 (1.55) | 0.0173 (1.75) | 0.0207 (1.47) | 0.0198 (1.53) |
| 2048x2048 | 4 | 0.0323 | 0.0743 | 0.0200 (1.62) | 0.0187 (1.73) | 0.0223 (1.45) | 0.0266 (1.22) | 0.0285 (1.14) |
| 2048x2048 | 8 | 0.0449 | 0.0765 | 0.0231 (1.94) | 0.0268 (1.67) | 0.0382 (1.17) | 0.0453 (0.99) | 0.0501 (0.90) |
| 4096x4096 | 1 | 0.1119 | 0.1348 | 0.0567 (1.97) | 0.0643 (1.74) | 0.0578 (1.93) | 0.0658 (1.70) | 0.0710 (1.58) |
| 4096x4096 | 4 | 0.1131 | 0.3299 | 0.0615 (1.84) | 0.0660 (1.71) | 0.0724 (1.56) | 0.0830 (1.36) | 0.0930 (1.22) |
| 4096x4096 | 8 | 0.1543 | 0.3340 | 0.0743 (2.08) | 0.0888 (1.74) | 0.1168 (1.32) | 0.1425 (1.08) | 0.1886 (0.82) |
| 8192x8192 | 1 | 0.4325 | 0.6276 | 0.2164 (2.00) | 0.2357 (1.84) | 0.2173 (1.99) | 0.2386 (1.81) | 0.2714 (1.59) |
| 8192x8192 | 4 | 0.4424 | 1.3357 | 0.2243 (1.97) | 0.2437 (1.82) | 0.2699 (1.64) | 0.2884 (1.53) | 0.3303 (1.34) |
| 8192x8192 | 8 | 0.5298 | 1.3475 | 0.2448 (2.16) | 0.2996 (1.77) | 0.4276 (1.24) | 0.4967 (1.07) | 0.7125 (0.74) |
| 14336x4096 | 1 | 0.3761 | 0.4201 | 0.1900 (1.98) | 0.2043 (1.84) | 0.1909 (1.97) | 0.2050 (1.83) | 0.2370 (1.59) |
| 14336x4096 | 4 | 0.3829 | 0.8970 | 0.1963 (1.95) | 0.2112 (1.81) | 0.2346 (1.63) | 0.2505 (1.53) | 0.2852 (1.34) |
| 14336x4096 | 8 | 0.4609 | 0.9029 | 0.2215 (2.08) | 0.2619 (1.76) | 0.3605 (1.28) | 0.4239 (1.09) | 0.6207 (0.74) |
| 4096x14336 | 1 | 0.3862 | 0.4692 | 0.1899 (2.03) | 0.2197 (1.76) | 0.1949 (1.98) | 0.2269 (1.70) | 0.2440 (1.58) |
| 4096x14336 | 4 | 0.3834 | 1.8488 | 0.2071 (1.85) | 0.2237 (1.71) | 0.2360 (1.63) | 0.2753 (1.39) | 0.3150 (1.22) |
| 4096x14336 | 8 | 0.5097 | 1.8571 | 0.2377 (2.14) | 0.2951 (1.73) | 0.3873 (1.32) | 0.4738 (1.08) | 0.6642 (0.77) |

Activation quantization cost (separate kernel, ms):

| K | B | grouped g64 | grouped g64 + residual | per-token + residual |
|---:|---:|---:|---:|---:|
| 4096 | 1 | 0.0021 | 0.0024 | 0.0091 |
| 4096 | 8 | 0.0026 | 0.0027 | 0.0096 |
| 8192 | 1 | 0.0023 | 0.0025 | 0.0168 |
| 14336 | 1 | 0.0024 | 0.0026 | 0.0329 |
| 14336 | 8 | 0.0042 | 0.0046 | 0.0342 |

What the numbers show:

- At batch 1 the int8 kernels are bandwidth bound and reach 296-310 GB/s on
  the large shapes, which matches the read-only ceiling. That gives the
  expected about 2x over fp16, because the weight stream is half as large.
- Residual activations are almost free at batch 1 (about 1 percent slower than
  `row_token`), because extra dp4a work hides under the memory stream.
- At batch 8 the kernel becomes issue bound. The residual variants cost twice
  the dp4a work per weight byte, so `wg64_xtoken_resq` drops to about 1.08x
  and `wg16_xtoken_resq` is slower than fp16 (0.74-0.82x). For batch 8,
  `g64_both` (1.73-1.77x) is the better trade if its 1.7-3 percent error is
  acceptable.
- The per-token quantizer is slow: one 256-thread block per token is latency
  bound, and costs 9-34 us. At 4096x14336 batch 1 that makes
  `row_token_resq` 0.195 + 0.033 ms instead of 0.195 ms, so the end-to-end
  speedup falls from 1.98x to 1.69x. The grouped quantizer costs 2-4 us. A
  production path should fuse quantization into the previous op or use a
  wider multi-block token reduction.
- cuBLAS fp16 on sm61 is slower than the simple custom fp16 kernel for these
  skinny shapes, and much slower at batch 4-8.

## Integration feasibility

- Format: int8 weights `[N,kpad]` with fp32 row or row-group scales are a
  simple static conversion; the scale tensor is `N * kpad / G` floats.
- The kernel has no shared memory, no block sync, and fixed 256-thread
  blocks, so a torch custom op or a vLLM linear method only needs to pass
  pointers, `N`, `kpad`, `B`, and the scale strides. Batches larger than 8
  would need either a loop over batch tiles or a real tiled GEMM; this
  harness does not cover prefill.
- The best decode trade measured here is `wg64_xtoken_resq` or
  `wg16_xtoken_resq` at batch 1-4 (1.2-1.8x, 0.5-2 percent synthetic error)
  and `g64_both` at batch 8. A real model accuracy check is required before
  any of these replaces fp16 weights.

## Limitations

- Only dense row-major weight matrices are covered; MoE expert routing and
  fused epilogues are outside this harness.
- The activation quantizer accepts fp32 input. A production fp16 model would
  normally quantize directly from fp16; the additional input rounding is small
  compared with int8 error but should be included in an end-to-end model test.
- Synthetic distributions are evidence about quantization failure modes, not a
  substitute for perplexity or task evaluation of a specific LLM.
- CUDA graph capture, multi-GPU splitting, and torch/vllm binding glue are not
  part of this phase.

## Future variant: W8A16 (dequantize-weights, fp16 activations)

A simpler sibling design worth evaluating before committing to W8A8 in production: keep activations in fp16/fp32, store only weights int8, dequantize per block inside the kernel and multiply in fp32.

- Captures most of the batch-1 bandwidth win (~2x ceiling, same halved weight traffic) with zero activation-quantization error. The sweep showed activation quantization is the dominant accuracy risk; W8A16 removes it entirely.
- Does not use dp4a (needs int8xint8), so it gives up the 4x compute path — acceptable where decode is bandwidth-bound (batch 1-4), wrong trade where compute matters (batch 8+, prefill).
- Straightforward integration: no activation quantizer to fuse, no residual plane; conversion is a static weight repack only.
- Verdict is empirical: measure W8A16 vs the `*_resq` variants on real model weights before choosing a production path.
