# Pascal sm61 W8A8 dp4a / W8A16 dequantize GEMV/GEMM research harness

Standalone CUDA/C++ harness for decode-phase dense weight matrices on NVIDIA
Pascal sm61 (test target: Tesla P40). It implements signed-int8 weight and
activation matrix multiplication with `__dp4a()`, plus a W8A16 sibling kernel
that keeps activations in fp16/fp32 and dequantizes int8 weights inside the
kernel. Correctness, accuracy, and bandwidth benchmarks run against fp16 and
cuBLAS baselines. The CUDA harness itself has no torch or Python dependency;
the validation utilities use Python, and the model-quality simulation also uses
torch/transformers.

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

The CPU-only parts of the Python validation utilities have small self-tests:

```sh
python3 -m unittest test_extract_weights.py test_model_quality.py test_model_quality_w8a8.py
```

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
- `w8a16_wrow`, `w8a16_wg64`, `w8a16_wg16`: W8A16 dequantize kernel, fp16
  activations, row/group-64/group-16 weight scales
- `w8a16f_*`: same with fp32 activations, to isolate weight quantization
  error from fp16 input rounding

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

### W8A16 dequantize variant

The W8A16 kernel keeps the same warp-per-row streaming layout and the same
int8 weight plus fp32 row/group scale packing as the dp4a kernel, but drops
activation quantization entirely:

- each lane loads a 16-byte weight chunk, expands the 16 int8 values to fp32
  in registers (`char4` members of a union over `int4`, one `I2F` per value),
  and multiplies them by the activation chunk converted to fp32;
- a 16-byte chunk never crosses a group boundary, so the per-lane fp32
  partial for the chunk is multiplied once by the group scale. For the row
  scale variant (`GROUP=0`) the scale is applied after the warp reduction;
- activations are read as fp16 (two 16-byte loads per weight chunk) or fp32
  (four loads), selected at compile time. fp16 is the production-interesting
  input; fp32 exists to isolate weight quantization error in the accuracy
  sweep;
- accumulation is fp32 per lane plus a final warp shuffle reduction. There is
  no integer accumulation and no residual plane, so the only correctness
  constraint is the fp32 rounding of the reduction itself;
- there is no activation quantization kernel at all. The end-to-end cost is
  just the GEMM, which removes the 2-34 us dynamic-quantizer overhead the
  W8A8 variants carry, plus its fp32 input staging.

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
- the W8A16 kernel against a host dequantized-weight reference, for fp16 and
  fp32 activations, row and group scales, padded K, and batch 1/4/8;
- cuBLAS row-major argument ordering for fp32 and fp16.

## Accuracy results

Measured on a Tesla P40 (`--mode accuracy-core` and `--mode accuracy-large`).
The values are output RMS relative error in percent against a CPU fp32
reference. Weight distributions: `iid` Gaussian, `colout` (a few input columns
with much larger magnitude), `heavy` (heavy-tailed). Activation distributions:
`normal`, `fixed_outlier` (fixed channels about 40x the RMS), `sparse_spike`,
`lognorm`. The full logs also contain max abs, max rel, and cosine values.

| N | K | B | W | X | fp16 | row_token | g64_both | g16_both | row_token_resq | wg64_xtoken_resq | wg16_xtoken_resq | hybrid* | w8a16_wrow | w8a16_wg64 | w8a16_wg16 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 4096 | 1 | iid | normal | 0.03 | 1.21 | 0.84 | 0.67 | 0.87 | 0.60 | 0.47 | - | 0.87 | 0.60 | 0.47 |
| 4096 | 4096 | 1 | iid | fixed_outlier | 0.03 | 8.95 | 1.71 | 0.83 | 0.85 | 0.59 | 0.46 | 0.33 | 0.85 | 0.59 | 0.46 |
| 4096 | 4096 | 1 | iid | sparse_spike | 0.03 | 4.99 | 1.74 | 0.95 | 0.85 | 0.58 | 0.47 | 0.31 | 0.85 | 0.58 | 0.47 |
| 4096 | 4096 | 1 | iid | lognorm | 0.03 | 4.58 | 1.43 | 0.91 | 0.87 | 0.60 | 0.47 | 0.77 | 0.88 | 0.60 | 0.47 |
| 4096 | 4096 | 1 | colout | fixed_outlier | 0.03 | 16.68 | 1.77 | 0.86 | 11.27 | 1.03 | 0.58 | 0.94 | 11.27 | 1.03 | 0.58 |
| 4096 | 4096 | 1 | colout | lognorm | 0.03 | 12.93 | 2.29 | 1.18 | 11.71 | 1.67 | 0.70 | 1.66 | 11.71 | 1.67 | 0.70 |
| 4096 | 4096 | 1 | heavy | fixed_outlier | 0.03 | 18.51 | 3.14 | 1.53 | 5.65 | 1.66 | 1.13 | 0.94 | 5.65 | 1.66 | 1.13 |
| 4096 | 4096 | 1 | heavy | lognorm | 0.03 | 6.31 | 1.96 | 1.19 | 3.63 | 1.28 | 0.81 | 1.17 | 3.63 | 1.28 | 0.81 |
| 4096 | 4096 | 8 | iid | fixed_outlier | 0.03 | 8.33 | 1.70 | 0.92 | 0.87 | 0.59 | 0.47 | 0.40 | 0.87 | 0.59 | 0.47 |
| 4096 | 4096 | 8 | iid | lognorm | 0.03 | 4.72 | 1.51 | 0.91 | 0.86 | 0.59 | 0.46 | 0.94 | 0.86 | 0.59 | 0.46 |
| 4096 | 14336 | 1 | colout | fixed_outlier | 0.03 | 18.33 | 2.54 | 0.93 | 13.74 | 2.06 | 0.60 | 0.95 | 13.74 | 2.06 | 0.60 |
| 4096 | 14336 | 1 | colout | lognorm | 0.03 | 10.40 | 1.93 | 1.09 | 8.68 | 1.37 | 0.77 | 0.94 | 8.68 | 1.37 | 0.77 |
| 14336 | 4096 | 1 | colout | fixed_outlier | 0.04 | 22.22 | 3.04 | 1.06 | 12.13 | 1.84 | 0.62 | 0.89 | 12.13 | 1.84 | 0.61 |
| 4096 | 14336 | 8 | colout | fixed_outlier | 0.03 | 21.07 | 2.06 | 0.97 | 13.72 | 1.33 | 0.62 | 1.03 | 13.72 | 1.33 | 0.61 |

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
- W8A16 lands within measurement noise of the matching `*_resq` W8A8 variant
  on every case: 0.46-1.13 percent at group 16, 0.59-2.06 at group 64, and the
  same 3.6-13.7 percent at row scale. This directly confirms that the
  residual-int8 term had already pushed activation error below the weight
  quantization floor: removing activation quantization entirely changes
  nothing on these distributions. The `w8a16f_*` fp32-activation rows (in the
  logs, not the table) differ from the fp16-activation rows by less than
  0.001 percent, so fp16 input rounding is also negligible.
- The practical W8A16 accuracy win is against the non-residual W8A8 variants
  (`g16_both` 0.67-1.53 versus `w8a16_wg16` 0.46-1.13) and in robustness: the
  error is flat across activation distributions because there is no
  activation quantizer that can fail on unseen outlier patterns.
- Every int8 variant is still 15-40x less accurate than fp16 weights (0.03
  percent). These are synthetic distributions. Whether 0.5-2 percent per-layer
  output error is acceptable is a model-quality question, answered for one
  concrete model in the next section.

## Real-model validation

### Weight-matrix error on Qwen3-4B

`extract_weights.py` exports real safetensors matrices to the harness weight
file format. The measured set was every q/k/v/o and gate/up/down projection
from layers 0, 17, and 35 of Qwen3-4B-Instruct-2507: 21 full matrices, no
clipping or calibration. Each matrix ran at batch 8 against a CPU fp32
reference with the same four synthetic activation probes used above. These
probes are not real model activations; this step validates the weight fit and
kernel numerics, not end-to-end quality.

Across all probes, W8A16 output RMS error was 0.4482-0.5053 percent at group
16 and 0.5719-0.6571 percent at group 64. On the normal probe the ranges were
0.4631-0.4856 and 0.5905-0.6345 percent. The fp16 baseline was 0.017-0.030
percent. Residual-int8 W8A8 at group 16 again matched W8A16 within measurement
noise, while plain grouped W8A8 at group 64 degraded to 1.8464 percent in the
worst fixed-outlier case. Static weight-fit error alone was 0.4723-0.4883
percent at group 16 and 0.6003-0.6376 percent at group 64, so most of the
W8A16 error is the irreducible weight representation error rather than kernel
or activation error.

The measured weight distributions are not adversarial compared with the
synthetic column-outlier cases: input-column RMS max/median ratios were only
1.03-2.00, although individual weights do reach 7.46-35.14x the matrix RMS.
This explains why the group-64 row results are close to the synthetic `iid`
cases rather than the worst synthetic `colout` cases.

### End-to-end quality gate

Matrix error does not answer whether errors compound through the network. The
quality gate therefore used `model_quality.py`, a torch-level
quantize+dequantize simulation of exactly the W8A16 weight contract: symmetric
signed int8, round-to-nearest, clamp +/-127, and `absmax/127` scales per output
row and input group. It does not use the custom kernel and does not quantize
activations. Dequantized weights are stored back into the fp16 model, which is
slightly conservative because the production kernel applies fp32 scales
without first rounding the dequantized matrix to fp16.

The model was fp16 Qwen3-4B-Instruct-2507. Body quantization covered all 252
transformer linear layers (q/k/v/o plus gate/up/down in all 36 layers). The
production-like variants keep the input embedding and tied lm_head fp16. Two
head-inclusive controls were also measured: one unties and quantizes only
lm_head while the embedding stays fp16, and one quantizes the shared
embedding/head tensor so both uses see quantization error.

Evaluation was teacher-forced next-token prediction on WikiText-2 raw test.
Each window contained 32 contiguous non-overlapping chunks of 1024 tokens
(32,736 scored positions), with no added BOS/EOS. Full softmax distributions
were compared in fp32. KL below is `KL(fp16 || quantized)` in nats per scored
token. The first window (chunks 0-31) and the disjoint second window (chunks
32-63) both ran every variant. Per-token NLL differences are paired against the
fp16 run on identical positions. A reproduction pass looks like:

```sh
python3 model_quality.py --model /path/to/Qwen3-4B-Instruct-2507 \
  --text /path/to/wiki.test.raw --output qgate.json --device cuda:0 \
  --seq-len 1024 --num-chunks 32 --skip-chunks 0
```

Use `--skip-chunks 32` for the second window. The exact-KL baseline cache needs
about 20 GiB of host memory at these settings.

The aggregate body-weight RMS error in this simulation was 0.4767 percent at
group 16 and 0.6091 percent at group 64, matching the extracted-matrix fit
above. First-window results:

| quantized weights | group | perplexity | delta | top-1 agreement | KL mean | KL p95 | KL p99 | KL max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none (fp16 baseline) | - | 10.9553 | - | - | - | - | - | - |
| body only | 16 | 10.9609 | +0.051% | 99.25% | 0.000275 | 0.000758 | 0.002122 | 0.224 |
| body + lm_head, embedding fp16 | 16 | 10.9558 | +0.005% | 98.91% | 0.000396 | 0.001071 | 0.002431 | 0.225 |
| body + shared embedding/head | 16 | 10.9563 | +0.010% | 98.92% | 0.000397 | 0.001084 | 0.002469 | 0.219 |
| body only | 64 | 10.9878 | +0.297% | 99.04% | 0.000461 | 0.001276 | 0.003287 | 0.616 |
| body + lm_head, embedding fp16 | 64 | 10.9917 | +0.333% | 98.78% | 0.000608 | 0.001648 | 0.003790 | 0.623 |
| body + shared embedding/head | 64 | 10.9903 | +0.320% | 98.78% | 0.000606 | 0.001663 | 0.003847 | 0.558 |

The reverse-direction mean KL was only slightly higher in the first window
(0.000286 versus 0.000275 for group-16 body-only and 0.000487 versus 0.000461
for group-64 body-only), so the distribution shift is small in both directions.
Rare tail positions are larger: reverse-KL maxima were 0.495 at group 16 and
1.473 at group 64 for the body-only variants. The 95 percent chunk-paired
confidence interval for the group-16 body-only perplexity delta in the first
window was +0.001 to +0.102 percent; for group 64 it was +0.228 to +0.367
percent.

Second-window results:

| quantized weights | group | perplexity | delta | top-1 agreement | KL mean |
|---|---:|---:|---:|---:|---:|
| none (fp16 baseline) | - | 11.6330 | - | - | - |
| body only | 16 | 11.6452 | +0.105% | 99.22% | 0.000263 |
| body + lm_head, embedding fp16 | 16 | 11.6418 | +0.076% | 98.98% | 0.000383 |
| body + shared embedding/head | 16 | 11.6411 | +0.069% | 98.99% | 0.000384 |
| body only | 64 | 11.6751 | +0.362% | 99.06% | 0.000484 |
| body + lm_head, embedding fp16 | 64 | 11.6798 | +0.403% | 98.79% | 0.000634 |
| body + shared embedding/head | 64 | 11.6785 | +0.391% | 98.78% | 0.000634 |

The second window had the same tail pattern, with isolated maxima that were
larger than the first-window values: for the body-only variants, forward-KL
maxima were 0.359 at group 16 and 1.416 at group 64, and reverse-KL maxima
were 0.783 and 2.561. These are rare tail positions, not the bulk shift: in
either window the forward-KL p99 stayed at or below 0.0022 at group 16 and
0.0033 at group 64.

Across both windows (65,472 scored positions), the mean paired NLL difference
corresponds to a perplexity cost of about +0.078 percent for group-16 body-only
and +0.329 percent for group-64 body-only. Head-inclusive totals are about
+0.040 percent at group 16 and +0.368 percent at group 64; shared
embedding/head totals are +0.040 and +0.355 percent. The apparently lower
group-16 head-inclusive perplexity is not evidence that quantization improves
the model: it is a small cross-entropy interaction on this eval, while the
direct distribution measurements (KL and top-1 agreement) unambiguously show
added divergence. At group 64, where the degradation is larger, quantizing
lm_head adds a small but repeatable cost: the body-only-to-head-inclusive
delta rises by 0.036 and 0.041 percentage points in the two windows.

What the quality gate shows:

- There is no evidence of catastrophic compounding. Quantizing every body
  linear in all 36 layers produces only 0.00026-0.00048 mean KL and about
  0.7-1.0 percent teacher-forced top-1 disagreement, despite 0.48-0.61 percent
  weight RMS error per matrix.
- The cost is real and repeatable, not noise-free: group 16 loses about 0.08
  percent perplexity and group 64 about 0.33 percent on this eval. The coarser
  group-64 format saves scale traffic but costs roughly 4x the group-16
  perplexity delta.
- Quantizing lm_head adds a measurable distribution shift (first-window mean
  KL rises from 0.000275 to 0.000396 at group 16 and from 0.000461 to 0.000608
  at group 64) and lowers top-1 agreement by 0.26-0.35 percentage points. At
  group 64 it also adds a small repeatable perplexity increment. Quantizing the
  input embedding as part of the tied tensor adds almost no further effect in
  this model.
- Thus the fp16 embedding/head exclusion is a conservative safety choice, not
  a measured hard requirement on this eval. It is still the prudent default:
  head quantization is the largest incremental distribution perturbation tested
  here, and this gate does not measure long-form instruction following or
  code-task regressions.

## Performance results

Measured on a Tesla P40 (30 SMs, GDDR5 384-bit). Times are mean kernel times
from CUDA events. `speedup` is against the custom fp16-weight, fp32-accumulate
kernel (the realistic Pascal baseline). The plain read-only streaming kernel
reaches 269-313 GB/s on these sizes, which is the practical bandwidth ceiling.
GEMM times below do not include activation quantization (see the next table).

| N x K | B | fp16 custom ms | cuBLAS fp16 ms | row_token ms (x) | g64_both ms (x) | row_token_resq ms (x) | wg64_xtoken_resq ms (x) | wg16_xtoken_resq ms (x) | w8a16_wrow ms (x) | w8a16_wg64 ms (x) | w8a16_wg16 ms (x) |
|---|---:|---:|---:|---|---|---|---|---|---|---|---|
| 2048x2048 | 1 | 0.0304 | 0.0413 | 0.0168 (1.81) | 0.0196 (1.55) | 0.0173 (1.75) | 0.0207 (1.47) | 0.0198 (1.53) | 0.0192 (1.59) | 0.0203 (1.50) | 0.0215 (1.41) |
| 2048x2048 | 4 | 0.0323 | 0.0743 | 0.0200 (1.62) | 0.0187 (1.73) | 0.0223 (1.45) | 0.0266 (1.22) | 0.0285 (1.14) | 0.0258 (1.25) | 0.0272 (1.19) | 0.0283 (1.14) |
| 2048x2048 | 8 | 0.0449 | 0.0765 | 0.0231 (1.94) | 0.0268 (1.67) | 0.0382 (1.17) | 0.0453 (0.99) | 0.0501 (0.90) | 0.0416 (1.08) | 0.0449 (1.00) | 0.0416 (1.08) |
| 4096x4096 | 1 | 0.1119 | 0.1348 | 0.0567 (1.97) | 0.0643 (1.74) | 0.0578 (1.93) | 0.0658 (1.70) | 0.0710 (1.58) | 0.0619 (1.81) | 0.0657 (1.70) | 0.0740 (1.51) |
| 4096x4096 | 4 | 0.1131 | 0.3299 | 0.0615 (1.84) | 0.0660 (1.71) | 0.0724 (1.56) | 0.0830 (1.36) | 0.0930 (1.22) | 0.0818 (1.38) | 0.0837 (1.35) | 0.0903 (1.25) |
| 4096x4096 | 8 | 0.1543 | 0.3340 | 0.0743 (2.08) | 0.0888 (1.74) | 0.1168 (1.32) | 0.1425 (1.08) | 0.1886 (0.82) | 0.1320 (1.17) | 0.1445 (1.07) | 0.1392 (1.11) |
| 8192x8192 | 1 | 0.4325 | 0.6276 | 0.2164 (2.00) | 0.2357 (1.84) | 0.2173 (1.99) | 0.2386 (1.81) | 0.2714 (1.59) | 0.2226 (1.94) | 0.2379 (1.82) | 0.2738 (1.58) |
| 8192x8192 | 4 | 0.4424 | 1.3357 | 0.2243 (1.97) | 0.2437 (1.82) | 0.2699 (1.64) | 0.2884 (1.53) | 0.3303 (1.34) | 0.2833 (1.56) | 0.2902 (1.53) | 0.3198 (1.39) |
| 8192x8192 | 8 | 0.5298 | 1.3475 | 0.2448 (2.16) | 0.2996 (1.77) | 0.4276 (1.24) | 0.4967 (1.07) | 0.7125 (0.74) | 0.4670 (1.14) | 0.5019 (1.06) | 0.4901 (1.08) |
| 14336x4096 | 1 | 0.3761 | 0.4201 | 0.1900 (1.98) | 0.2043 (1.84) | 0.1909 (1.97) | 0.2050 (1.83) | 0.2370 (1.59) | 0.1913 (1.97) | 0.2037 (1.85) | 0.2367 (1.59) |
| 14336x4096 | 4 | 0.3829 | 0.8970 | 0.1963 (1.95) | 0.2112 (1.81) | 0.2346 (1.63) | 0.2505 (1.53) | 0.2852 (1.34) | 0.2485 (1.54) | 0.2517 (1.52) | 0.2765 (1.38) |
| 14336x4096 | 8 | 0.4609 | 0.9029 | 0.2215 (2.08) | 0.2619 (1.76) | 0.3605 (1.28) | 0.4239 (1.09) | 0.6207 (0.74) | 0.3979 (1.16) | 0.4326 (1.07) | 0.4158 (1.11) |
| 4096x14336 | 1 | 0.3862 | 0.4692 | 0.1899 (2.03) | 0.2197 (1.76) | 0.1949 (1.98) | 0.2269 (1.70) | 0.2440 (1.58) | 0.2151 (1.80) | 0.2300 (1.68) | 0.2607 (1.48) |
| 4096x14336 | 4 | 0.3834 | 1.8488 | 0.2071 (1.85) | 0.2237 (1.71) | 0.2360 (1.63) | 0.2753 (1.39) | 0.3150 (1.22) | 0.2711 (1.41) | 0.2755 (1.39) | 0.3017 (1.27) |
| 4096x14336 | 8 | 0.5097 | 1.8571 | 0.2377 (2.14) | 0.2951 (1.73) | 0.3873 (1.32) | 0.4738 (1.08) | 0.6642 (0.77) | 0.4462 (1.14) | 0.4801 (1.06) | 0.4698 (1.08) |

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
- W8A16 at batch 1 reaches 272-310 GB/s on the large shapes, within a few
  percent of the matching dp4a kernel times (the kernel is bandwidth bound,
  so losing the 4x integer path costs almost nothing). `w8a16_wg64` runs
  within 0-5 percent of `wg64_xtoken_resq` while needing no activation
  quantization pass: at 4096x14336 batch 1, W8A16 end-to-end is 0.230 ms
  versus 0.227 + 0.003-0.033 ms for the resq variants, so it is equal or
  faster end-to-end with strictly better accuracy than non-resq W8A8.
- At batch 4 W8A16 loses 5-15 percent against the grouped resq kernels
  (1.35-1.56x versus 1.22-1.64x, overlapping ranges) because the per-element
  fp32 multiply pipeline starts to compete with the memory stream.
- At batch 8 W8A16 still holds 1.06-1.17x and, unlike the resq variants, does
  not collapse below fp16 (their 0.74-0.82x), because it pays no doubled
  integer pass. `g64_both` (1.73-1.77x, 1.7-3 percent error) remains the
  fast-but-less-accurate option at batch 8.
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
- The best decode trade measured here is `w8a16_wg64`/`w8a16_wg16` or
  `wg64_xtoken_resq`/`wg16_xtoken_resq` at batch 1-4 (1.2-1.85x, 0.5-2
  percent synthetic error) and `g64_both` at batch 8. W8A16 is the simpler
  production path at batch 1-4: same weight format, equal-or-better accuracy
  than every W8A8 variant without a residual plane, no runtime quantizer to
  fuse, and fp16 activations consumed directly. W8A8 dp4a retains an edge
  only where int8 activations were going to be produced anyway or where its
  small batch-1 margin matters more than the extra moving parts. The
  real-model quality gate above supports W8A16 as a production candidate;
  the remaining integration work is binding glue and end-to-end benchmarking,
  not another matrix-level correctness question.

## Prefill W8A8 feasibility on a real hybrid model (measured)

The decode harness above deliberately stops at batch 8. A separate prefill
feasibility phase was run against Qwen3.5-4B on the same Tesla P40 target. That
model is hybrid: 24 gated-delta-net linear-attention layers and 8 full-attention
layers. The result is positive, but with a hard architectural ceiling: only the
weight-projection GEMMs are dp4a-addressable; the gated-delta recurrence is not.

### Prefill Amdahl decomposition

CUPTI activity profiles of vLLM fp16 prefill (`enforce_eager`, CUDA paged
attention, one prefill chunk equal to the prompt length) gave:

| prompt tokens | wall | prefill rate | weight-projection GEMM | GDN recurrence/convolution | full attention | remaining ops |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 7.230 s | 566.5 tok/s | 4.938 s / 68.3% | 1.987 s / 27.5% | 0.236 s / 3.3% | about 1.0% |
| 8192 | 15.039 s | 544.7 tok/s | 9.956 s / 66.2% | 4.029 s / 26.8% | 0.932 s / 6.2% | about 1.0% |
| 32768, four 8192-token chunks | 74.413 s (profiled) | 440.4 tok/s | 39.873 s / 53.6% | 16.135 s / 21.7% | 17.184 s / 23.1% | about 1.3% |

The GEMM attribution is strong rather than speculative: exactly 152 cuBLAS GEMM
launches appear per prefill, matching the 152 fused body-linear modules in the
vLLM model instance (24 x 3 GDN projections, 8 x 2 attention projections, and
32 x 2 MLP projections). The single lm-head GEMV is excluded. Triton kernels
inside the chunked gated-delta implementation are assigned to the recurrence
row, not to weight-projection GEMM. Full attention grows quadratically with
sequence length, but ordinary weight-projection GEMM still dominates these
prompt sizes. The 32768-token row is a production-shaped chunked-prefill profile
(maximum 8192 new tokens per step); its wall time includes CUPTI collection and
is therefore a conservative throughput estimate, but the activity attribution is
the useful part. Full attention rises from 6.2% at 8192 tokens to 23.1% at
32768 tokens, while the dp4a-addressable GEMM share falls to 53.6%.

The measured fp16 linear-projection work is about 7.138 GFLOP per token. Dividing
by the GEMM times above gives only 5.87-5.92 effective TFLOP/s for the production
fp16 path on Pascal. That is the correct baseline for the int8 comparison, not a
marketing fp16 peak.

### Real-model W8A8 quality gate

The quality simulation used teacher-forced contiguous 1024-token chunks, 16
chunks per corpus, exact fp16 baseline caches, symmetric int8 weights, dynamic
int8 activations, and all 248 unfused transformer-body Linear modules in the HF
model. Embeddings, lm_head, vision, and MTP weights were excluded. `wgN` means
weight scales per output row per N input channels; `xg64` means dynamic
activation scales per token per 64 input channels; `xtoken` means one dynamic
activation scale per token; `resq` adds the second int8 residual plane at
scale/256. WikiText-2 raw test was the prose corpus and a concatenated CUDA/C++
source corpus was the coding corpus.

| variant | WikiText-2 ppl delta | code ppl delta | top-1 agreement, wiki/code | verdict |
|---|---:|---:|---:|---|
| `wg64_xtoken` | +1.120% | +1.123% | 93.34% / 95.76% | fails |
| `wg64_xg64` | +0.117% | +0.035% | 98.21% / 99.00% | passes |
| `wg64_xtoken_resq` | +0.144% | +0.053% | 99.11% / 99.53% | passes |
| `wg16_xtoken_resq` | +0.016% | +0.017% | 99.20% / 99.58% | passes |

The decisive result is not that every W8A8 variant is safe: plain per-token
activations are not. The useful result is that a single-plane grouped variant,
`wg64_xg64`, stays far below the roughly 0.5-1% perplexity rejection threshold
on both prose and code. Mean KL divergence against the fp16 baseline for this
variant was 0.00164 on WikiText-2 and 0.00214 on the code corpus. The residual
variants are still better quality-wise, but they double the integer dot-product
work and are therefore the wrong default for prefill unless grouped activations
fail a target-workload test.

### Tiled int8 GEMM validation

The original decode kernel is warp-per-row and is not a prefill design. A tiled
validation probe instead instantiated the CUTLASS sm61 SIMT dp4a GEMM path
(`128x256x32` threadblock, `64x64x32` warp, `1x1x4` instruction) with the exact
memory layouts needed here: activations row-major `[M,K]`, weights row-major
`[N,K]` viewed as the transposed conventional B matrix, and int32 output. This
is a core-GEMM feasibility measurement only; it excludes runtime quantization,
group-scale application, and fp16 output conversion.

At M=4096 the CUTLASS sm61 kernel reached 22.7-24.7 scalar-int8 TOPS
(multiply-add counted as two scalar operations) across representative Qwen3.5
shapes (square 4096, qkv-like 8192x2560, output-like
2560x4096, MLP gate/up 18432x2560, and MLP down 2560x9216). At M=1024 it reached
21.5-24.4 TOPS; even at M=256 it reached 13.6-22.2 TOPS. Correctness was exact
against a CPU integer reference. A simple hand-written 64x64 dp4a tile reached
only about 8-9.5 TOPS, so the CUTLASS number should be read as evidence for a
competent tiled implementation, not as the performance of any arbitrary dp4a
loop.

Against same-shape cuBLAS fp16 (fp32 compute, matching Pascal production use),
the measured core-GEMM ratios were generally 2.0-3.1x. One large MLP gate/up
case was 5.57x because cuBLAS chose an especially bad fp16 kernel there; that
outlier should not be used as the forecast. A more robust comparison uses the
measured production fp16 linear aggregate, 5.87-5.92 effective TFLOP/s: a
20-24 TOPS grouped int8 core is 3.4-4.1x that baseline before integration
overhead.

Applying Amdahl to the measured GEMM shares gives:

| effective grouped-int8 core throughput | 8192-token speedup / rate | 32768-token speedup / rate |
|---:|---:|---:|
| 12 TOPS | 1.51x / about 823 tok/s | 1.38x / about 606 tok/s |
| 15 TOPS | 1.67x / about 912 tok/s | 1.48x / about 653 tok/s |
| 18 TOPS | 1.80x / about 983 tok/s | 1.56x / about 689 tok/s |
| 20-24 TOPS | 1.88-2.00x / about 1023-1089 tok/s | 1.61-1.68x / about 708-740 tok/s |

The 12 TOPS row is a conservative sensitivity case, roughly half the measured
tiled-core throughput. It already predicts a useful end-to-end prefill gain even
at 32768 tokens. Group-scale application, activation quantization, epilogue
conversion, and small-projection inefficiency are real costs, so the 20-24 TOPS
rows are an upper feasibility envelope rather than a promised end-to-end number.
The GDN recurrence and attention keep a realistic 3-4x GEMM replacement below
2x end-to-end, and long-context full attention attenuates it further; even an
infinitely fast GEMM would cap at about 3x for the 4096/8192-token decomposition.

### Prefill verdict

Proceed with a grouped single-plane W8A8 prefill implementation. The default
quality/performance candidate is `wg64_xg64`: weight group 64 plus activation
token/channel-group 64, no residual plane. Keep embeddings, lm_head, norms,
convolution, recurrence, attention, vision, and MTP paths fp16 in the first
version. The residual variants are quality fallbacks, not the default, because
they double dp4a work. This is a feasibility verdict, not a claim that the vLLM
integration already exists: the remaining work is a group-aware tiled epilogue,
fast activation quantization, fused-projection handling for the hybrid model,
and an end-to-end quality/latency validation.

## Limitations

- Only dense row-major weight matrices are covered; MoE expert routing and
  fused epilogues are outside this harness.
- The activation quantizer accepts fp32 input. A production fp16 model would
  normally quantize directly from fp16; the additional input rounding is small
  compared with int8 error but should be included in an end-to-end model test.
- Synthetic distributions are evidence about quantization failure modes. The
  real-model gates are stronger evidence, but they still cover a small set of
  models, one fp16 torch pipeline, and finite teacher-forced windows. The
  prefill W8A8 gate evaluates independent 1024-token chunks, so recurrent-state
  drift over longer continuous streams, autoregressive compounding, instruction
  following, interactive code editing, and other models still need a
  target-workload check before a broad rollout.
- The torch quality simulation stores dequantized weights in fp16, while the
  CUDA kernel applies fp32 scales directly. That makes the simulation slightly
  conservative but not bit-identical to kernel numerics.
- CUDA graph capture, multi-GPU splitting, and torch/vllm binding glue are not
  part of this phase.

## W8A16 verdict (measured)

The previously speculative W8A16 design is implemented and measured above.
Summary of what the hardware said:

- Batch 1 is pure bandwidth: W8A16 hits 272-310 GB/s, matching dp4a within a
  few percent, and wins end-to-end because there is no quantizer pass
  (saves 2-34 us per layer).
- Batch 4 is roughly a wash: 5-15 percent behind the best resq variants.
- Batch 8: 1.06-1.17x, still above fp16, while the resq W8A8 variants drop to
  0.74-0.82x; `g64_both` is faster but less accurate.
- Accuracy is identical to the `*_resq` W8A8 variants (0.46-1.13 percent at
  group 16) on every case, because residual activations had already removed
  the activation-quantization term. fp32 versus fp16 activation input differs
  by less than 0.001 percent.
- Where W8A16 wins: accuracy robustness (no activation quantizer to fail),
  pipeline simplicity (one kernel, fp16 in, fp32 out), end-to-end batch-1
  latency. Where it loses: nothing at batch 1, a few percent of raw kernel
  time at batch 4-8 versus the resq kernels, and it cannot use a pre-quantized
  int8 activation produced elsewhere.
- Quality-gate verdict: **ship** W8A16 for decode at batch 1-4. Group 16 is
  the low-risk default: its measured model cost is about +0.08 percent
  WikiText-2 perplexity, while batch-1 kernel speedups remain about 1.4-1.6x.
  Group 64 is a conditional speed option, not a default: it is roughly 12-16
  percent faster than group 16 on the large batch-1 kernel shapes but costs
  about +0.33 percent perplexity. Keep embeddings and lm_head fp16 in the first
  production version. The row-scale variant is not viable on outlier-heavy
  weights (3.6-13.7 percent matrix error).

## Grouped W8A8 prefill kernel with epilogue (measured)

`prefill_int8_grouped_bench.cu` implements the full production data path that
the core-only CUTLASS probe excluded: dynamic per-token per-64-group
activation quantization, a tiled dp4a GEMM whose integer microtile
accumulators flush through the fp32 group-scale product at every 64-channel
boundary, and fp16 output conversion. Weights reuse the w8a16_pascal
prequantized checkpoint format exactly (int8 `[N, kpad]`, fp32 scales
`[N, kpad/64]`).

The GEMM is a hand-written paired-tile kernel: 128x128 output tiles, 256
threads, 8x8 output microtile per thread, double-buffered shared memory with
padded rows, BK=64 so one K tile is exactly one scale group on both operands.
The quantizer maps one warp per (token, group): lanes cover the 64 channels
with two fp16 values each, warp-reduce amax, scale amax/127, round-to-nearest
with clamp to +/-127, zero-fill padding channels. Correctness is exact against
a CPU integer/grouped-fp32 reference on odd, ragged, adversarial-outlier, and
all-zero inputs, for both the quantizer and the GEMM.

Measured on a Tesla P40 (sm61), clean GPU, serialized, 30 iterations per shape:

| shape N,K | M | core TOPS (no epilogue) | gemm TOPS (scales+fp16 out) | total TOPS (quantizer+gemm) | quantizer GB/s | total speedup vs same-shape cuBLAS fp16 |
|---|---:|---:|---:|---:|---:|---:|
| 4096,4096 | 1024 | 19.3 | 15.1 | 15.2 | 183 | 1.67x |
| 4096,4096 | 4096 | 21.1 | 16.2 | 15.8 | 199 | 1.55x |
| 8192,2560 | 4096 | 20.6 | 16.1 | 15.9 | 198 | 2.03x |
| 2560,4096 | 4096 | 21.0 | 16.0 | 15.2 | 199 | 1.49x |
| 18432,2560 | 4096 | 20.7 | 16.2 | 16.1 | 198 | 3.73x |
| 2560,9216 | 1024 | 19.4 | 14.9 | 14.2 | 198 | 2.03x |
| 2560,9216 | 4096 | 20.2 | 15.7 | 15.0 | 200 | 1.49x |

At M=256 the total drops to 10.4-11.0 TOPS (tiles underfilled), at M=128 to
7.4-13.7, and at M=64 the int8 path roughly ties same-shape fp16 cuBLAS; M=128
is already clearly ahead. Small-M serving batches below the compiled decode
sizes are not the target of this path.

Honest epilogue cost: the scale flush is arithmetic, not latency. Per output
element per 64-channel group it costs one int->float convert, one multiply,
and one FMA on the same unified Pascal pipes that issue dp4a, against 16 dp4a
of integer work per element per group. That is a 19 percent issue-slot floor
at Pascal's 2:1 dp4a:fp32 rate ratio; the measured core-to-gemm delta is
25-30 percent. An attempt to preload group scales into registers before the
inner loop, hiding their latency behind the integer work, measurably made
things *worse* (about 1 TOPS everywhere) because the extra live registers
tightened the schedule; the core kernel times were unchanged across both
experiments, so the regression is structural, not noise. The quantizer pass
itself is cheap: 1-3 percent of total time at 115-200 GB/s depending on shape.

Against the measured production fp16 linear aggregate of 5.87-5.92 effective
TFLOP/s, the 14-16 effective int8 TOPS total is a 2.4-2.7x GEMM replacement
including every integration cost the standalone harness can see. Applied to
the measured prefill Amdahl decomposition (GEMM share 66.2 percent at 8192
tokens, 53.6 percent at 32768) that projects to roughly 1.6-1.7x end-to-end
at 8192 tokens and 1.45-1.55x at 32768 tokens, before any vLLM-side Python or
workspace overhead. The remaining unmeasured costs are integration-level:
activation-contiguity copies where needed, workspace allocation, and dispatch.
