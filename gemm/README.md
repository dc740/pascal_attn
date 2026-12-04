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
split modes exist so validation jobs stay short.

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
- the custom fp16 kernel against a host fp16-dequantized reference;
- cuBLAS row-major argument ordering for fp32 and fp16.

## Accuracy results

Pending final hardware validation.

## Performance results

Pending final hardware validation.

## Integration feasibility

Pending final hardware validation.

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
