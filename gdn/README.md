# Pascal Gated DeltaNet decode recurrence

Standalone CUDA experiment for the Qwen4-style Gated DeltaNet (GDN) recurrence
on NVIDIA Pascal `sm_61`, with the Tesla P40 (GP102) as the target card. The
repository is self-contained: no PyTorch or Python runtime is required.

Status: research code. The decode recurrence and a first chunked WY-scan
prefill implementation are implemented and validated on hardware. This is still
a kernel harness rather than a model implementation; see the scope section.

## Scope

This harness implements the core recurrent state update for one decode token.
It does not implement:

- the input projection, output projection, or MoE blocks;
- the causal depthwise conv1d or SiLU that produce q/k/v;
- the gated RMSNorm and z gate applied after the recurrence;
- CUDA graph capture or integration into a serving engine;
- the conv1d/output-norm fusion and batching needed by a serving engine.

Inputs are therefore the post-conv, post-SiLU q/k/v vectors and the pre-gating
`a`/`b` vectors for one token. The output is the raw recurrence output before
gated RMSNorm.

## Exact recurrence

For each value head `hv`:

```text
qhat = q / (sqrt(sum(q^2) + 1e-6) * sqrt(head_k_dim))
khat = k / sqrt(sum(k^2) + 1e-6)

x     = a[hv] + dt_bias[hv]
g     = -exp(A_log[hv]) * softplus(x)
alpha = exp(g)
beta  = sigmoid(b[hv])

S1[v,k]  = alpha * S[v,k]
kv[v]    = sum_k S1[v,k] * khat[k]
S2[v,k]  = S1[v,k] + beta * (value[v] - kv[v]) * khat[k]
out[v]   = sum_k S2[v,k] * qhat[k]
```

`softplus(x)` uses the usual thresholded form `x > 20 ? x : log1p(exp(x))`.
`beta_scale` is 1, matching Qwen. The update is mathematically the transposed
version of the common matrix form

```text
S_t = alpha_t * S_{t-1} + beta_t * k_t outer (v_t - alpha_t * S_{t-1}^T k_t)
o_t = S_t^T q_t
```

when the reference state is indexed `[head][k_dim][v_dim]`. This harness stores
the transpose, `[value_heads][v_dim][k_dim]`, because rows of that layout are
contiguous in the contraction dimension and are a better CUDA access pattern.
An externally supplied nonzero Hugging Face/FLA-style state must be transposed
once before use. States normally start at zero, in which case there is nothing
to convert.

The ordering is important: the state is decayed before `kv` is computed, and
the output uses the already updated state. Moving the decay after the dot is a
different recurrence.

### Numeric types on Pascal

Pascal has very limited fp16 arithmetic throughput. fp16 is therefore storage
only:

- q/k/v/a/b inputs are fp16 and are converted to fp32 in the kernel;
- all arithmetic and accumulators are fp32;
- output is fp32;
- state can be fp32 or fp16 storage;
- fp16 state is rounded back to fp16 after every token, not kept as hidden
  fp32 state.

The fp16-state CPU reference applies the same rounding boundary. This makes it
possible to separate implementation error from the inherent accuracy cost of
fp16 state storage.

## Qwen4 shape and state cost

The relevant Qwen4-35B-A3B linear-attention dimensions are:

| quantity | value |
|---|---:|
| key heads | 16 |
| value heads | 32 |
| key head dim | 128 |
| value head dim | 128 |
| key width | 2048 |
| value width | 4096 |
| GDN layers | 30 |

One full-layer state is `32 * 128 * 128` elements:

| state format | state/layer | read+write state traffic/layer-token | state across 30 layers |
|---|---:|---:|---:|
| fp32 | 2.0 MiB | 4.0 MiB | 60 MiB/sequence |
| fp16 | 1.0 MiB | 2.0 MiB | 30 MiB/sequence |

The benchmark's logical byte count also includes q, k, v, gates, gate parameters,
and the fp32 output. For one full Qwen4 layer step those totals are 4,227,456
bytes with fp32 state and 2,130,304 bytes with fp16 state.

### Key-head broadcast order

The authoritative Hugging Face Qwen3.5/Qwen4-style reference uses grouped value
attention: `repeat_interleave(num_v_heads / num_key_heads)` for q and k. With
32 value heads and 16 key heads, value heads `2*i` and `2*i+1` use key head `i`.
That is `GDN_KV_CONSECUTIVE` and is the correct mode for the HF/vLLM logical
layout.

`GDN_KV_MODULO` is retained as an explicit comparison mode for runtimes or
unpacked layouts that use tiled-repeat broadcast (`key_head = value_head %
key_heads`). Do not mix the two accidentally: they produce different models.
Correctness tests cover both indexing modes against matching references.

Useful primary references:

- Hugging Face `modeling_qwen3_5.py` at commit `cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9`, especially `torch_recurrent_gated_delta_rule` and the consecutive `repeat_interleave` broadcast.
- vLLM PR 71659 merge commit `937ab3837e9b19af5e79681c800e3c2edd3920e5` and its vendored FLA recurrent kernels.
- FLA commit `de713d5bfddf1d7835258d259e63f75c19059f89`.
- Gated Delta Networks, arXiv:2412.06464.

## Kernel implementations

### `naive`

One thread owns one state row. The thread serially walks all 128 columns twice
and recomputes q/k normalization for every row. This is simple and useful as a
correctness cross-check, but it is deliberately not a performance implementation.

### `opt_r1`, `opt_r2`, `opt_r4`

The optimized kernel assigns a warp to a tile of one, two, or four state rows
from the same value head. For `opt_r4`:

- eight lanes cooperate on each row;
- each lane accesses four-element vectors, so state accesses are 16 bytes per
  lane for fp32 state and 8 bytes per lane for fp16 state;
- xor shuffles reduce within the eight-lane row group;
- the four rows in a warp share the same normalized q/k values;
- no shared memory or block synchronization is used in the main recurrence;
- gates are computed once per warp rather than once per row;
- blocks contain two warps.

The q vector is read once for the normalization sum and read again after the
state update rather than keeping all normalized q vectors live in registers.
On this small input the second read is cache-resident, and the lower register
pressure was measurably faster on P40. All three row tiles are still compiled
and benchmarked; `opt_r4` is the fastest full-layer variant in the validation
runs.

State, q, and k base pointers must be sufficiently aligned for vector accesses
(16-byte alignment is the safe requirement). Memory returned by `cudaMalloc`
satisfies this. Rows are naturally aligned because the Qwen4 row widths are
512 bytes for fp32 state and 256 bytes for fp16 state.

## Chunked prefill scan

`gdn_prefill.cu` implements the parallel prefill scan. It is mathematically
the same recurrence, reorganized with the chunk-local WY representation; it is
not an fp16 or sparsity approximation. The public input/output arrays keep the
same token-major layout as decode. The state remains in this harness'
transposed layout `[value_head][V][K]` (not the `[H][K][V]` layout commonly
used in FLA/Hugging Face diagrams), and `out` is fp32 for every prompt token.

For each chunk the implementation:

1. converts normalized fp16 q/k to fp32 and forms an inclusive cumulative sum
   of the log decay `g` inside the chunk;
2. forms the strictly lower-triangular matrix
   `A[i,j] = beta_i exp(g_i - g_j) (k_i . k_j)`;
3. computes `(I + A)^-1` with a custom batched triangular-inverse kernel;
4. forms the WY tensors `w` and `u` and uses a sequential cross-chunk state
   kernel for `z = u - w H0^T`, decay scaling, and
   `H1 = exp(g_last) H0 + sum_i exp(g_last - g_i) z_i k_i^T`;
5. writes each token output as the entering-state contribution plus the
   causal intra-chunk quadratic correction.

The dense batched matrix multiplies use statically linked fp32 cuBLAS. The
triangular inverse, normalization/gating, cross-chunk state scan, and state
scaling are custom Pascal kernels. The final partial chunk is launched with
its real row count for output GEMMs; this is required because writing padded
scratch rows directly into the compact token output would corrupt adjacent
device allocations.

Chunk size is a correctness/performance tradeoff. The implementation supports
64, 128, and 256. Chunk 64 is currently the useful operating point; larger
chunks increase the quadratic/inverse work and the triangular inverse is not
yet competitive on Pascal.

The API accepts an fp16 or fp32 state object at the prefill boundary, but all
scan arithmetic is fp32. With fp16 storage the initial state is rounded once
on input and the final state once on output; unlike decode, fp16 rounding is
not applied after every token inside the scan. A serving integration that
uses fp16 decode state should therefore treat prefill-to-decode state
rounding as a boundary conversion, not as bit-identical token-by-token
recurrence state.

## Build and test

Requirements: CUDA 12.x `nvcc` and a Pascal `sm_61` GPU. The Makefile uses
`-arch=sm_61` and statically links the CUDA runtime and cuBLAS, so the resulting
binaries do not need the build container's CUDA shared libraries. Static cuBLAS
makes the binaries large, but keeps deployment independent of the host CUDA
installation.

```sh
cd gdn
make -j
./build/correctness --device 0
./build/bench --device 0
```

Useful options:

```sh
./build/correctness --device 0 --quick
./build/bench --device 0 --iters 200
./build/bench --device 0 --quick
./build/bench --device 0 --prefill-only
```

`bench` runs decode and prefill benchmarks by default. Use `--no-prefill` for
the original decode-only harness or `--prefill-only` for the prompt-length
scan comparison.

`correctness` emits CSV rows. Important columns are implementation error against
the matching-reference state type, then the inherent fp16-state error against
the fp32-state reference. `bench` also emits CSV. It reports logical bytes,
theoretical time at 346 GB/s, effective logical bandwidth, and state-only
bandwidth.

## Correctness validation

Validation was run on a Tesla P40. The tests include random inputs, repeated-key
structure, magnitude outliers, weak decay, tiny q/k vectors, one-step full-Qwen4
width, consecutive and modulo key mapping, and long recurrent drift. All rows
passed with zero non-finite outputs.

Selected rows for `opt_r4` are shown here. `impl_*` is error against the CPU
reference with the same state storage type. `fp16 storage inherent` compares a
separate fp16-state CPU reference against the fp32-state CPU reference; it is
not a kernel implementation error.

| case | steps | state | impl output rel L2 | impl final-state rel L2 | fp16 storage inherent output rel L2 | fp16 storage inherent state rel L2 |
|---|---:|---|---:|---:|---:|---:|
| one-step Qwen4 random | 1 | fp32 | 2.85e-7 | 7.70e-8 | - | - |
| one-step Qwen4 random | 1 | fp16 | 2.76e-7 | 5.07e-6 | 1.95e-4 | 2.67e-4 |
| 1000-step random single head | 1000 | fp32 | 2.74e-7 | 2.24e-7 | - | - |
| 1000-step random single head | 1000 | fp16 | 5.90e-6 | 7.34e-6 | 1.29e-4 | 2.15e-4 |
| 1000-step repeated-key single head | 1000 | fp32 | 4.03e-7 | 2.15e-7 | - | - |
| 1000-step repeated-key single head | 1000 | fp16 | 4.02e-4 | 3.30e-4 | 7.18e-4 | 5.49e-4 |
| 1000-step weak-decay single head | 1000 | fp32 | 3.26e-7 | 1.69e-7 | - | - |
| 1000-step weak-decay single head | 1000 | fp16 | 3.92e-4 | 4.67e-4 | 6.26e-4 | 6.67e-4 |
| 128-step Qwen4 random | 128 | fp32 | 2.98e-7 | 1.86e-7 | - | - |
| 128-step Qwen4 random | 128 | fp16 | 8.13e-5 | 1.35e-4 | 4.73e-4 | 5.51e-4 |
| 128-step Qwen4 outlier | 128 | fp32 | 3.18e-7 | 1.98e-7 | - | - |
| 128-step Qwen4 outlier | 128 | fp16 | 1.67e-5 | 5.32e-5 | 2.60e-4 | 7.85e-4 |

For the fp16 output trajectory in the worst 1000-step single-head cases, the
inherent fp16-storage relative L2 error stayed below about 8e-4 at steps 1, 10,
100, and 1000. These are synthetic stress distributions, not measured model
activations. They support fp16 state as numerically plausible for decode-state
capacity experiments, but they do not prove end-to-end model quality. That
still needs perplexity or task validation with real weights and real prompts.

### Chunked prefill correctness

The full harness also compares chunked prefill token outputs and final states
against the fp32 sequential CPU recurrence. Cases cover chunk sizes 64, 128,
and 256; exact chunks; lengths one row below and one row above chunk
boundaries; a one-token prompt; repeated keys, outliers, weak decay, and tiny
q/k vectors; grouped h2/k1 and full-Qwen4 h32/k16 shapes; and consecutive plus
modulo key-head mapping. The full run ended with `correctness_failures=0` and
zero non-finite outputs.

Selected full-Qwen4 or stress rows are:

| case | length | chunk | output rel L2 | final-state rel L2 |
|---|---:|---:|---:|---:|
| random h32/k16 consecutive | 130 | 64 | 4.48e-7 | 2.78e-7 |
| random h32/k16 modulo | 67 | 64 | 4.28e-7 | 3.03e-7 |
| outlier h32/k16 consecutive | 130 | 128 | 3.77e-7 | 4.60e-7 |
| weak-decay h32/k16 consecutive | 300 | 256 | 5.97e-7 | 5.20e-7 |
| repeated-key h1/k1 | 130 | 64 | 5.43e-7 | 2.92e-7 |
| weak-decay h1/k1 | 130 | 64 | 4.47e-7 | 3.57e-7 |
| tiny-qk h1/k1 | 67 | 64 | 6.44e-7 | 9.97e-8 |
| random h1/k1 non-multiple | 65 | 64 | 1.21e-6 | 8.60e-8 |

These errors are fp32 reassociation-level differences, not bitwise equality.
The scan and recurrence use different floating-point operation orders, so exact
bitwise agreement is not expected; the observed errors are at normal fp32
roundoff scale even for repeated-key/outlier stress inputs. The worst shown
output error, 1.21e-6 for a non-multiple single-head case, remains far below
the harness threshold and is small compared with the inherent fp16-state error
measured for decode.

Two fp16-state boundary cases also passed. Their CPU reference rounds the input
state to fp16, runs the recurrence internally in fp32, and rounds the final
state once, matching the prefill API contract. The h1/k1 length-65 case had
output/final-state relative L2 errors of 1.21e-6/1.80e-6; the h32/k16 length-130
case had 4.47e-7/1.24e-5. This validates the half load/store boundary only. It
is not evidence that fp16 prefill state is bit-compatible with decode's
token-by-token fp16 state rotation.

## Benchmark methodology

Validation GPU properties reported by the harness:

- Tesla P40, 30 SMs, `sm_61`;
- 3 MiB L2;
- 1531 MHz graphics clock in the run;
- 346 GB/s nominal GDDR5 bandwidth.

The benchmark mutates state in place, as decode does. `qwen4_layer` repeatedly
runs the same layer state. Because one fp32 layer state is 2 MiB and fp16 is
1 MiB, much of it can remain in the 3 MiB L2. This is a useful cache-resident
upper bound but is not representative of a full model token.

`qwen4_30layer_rotation` cycles through 30 independent layer states on every
model-token iteration. The total state working set is 60 MiB for fp32 or 30
MiB for fp16, so state reuse is not L2-resident. This is a better first-order
model of running the 30 GDN layers once per decode token. It still omits the
intervening conv/projection/attention/MoE memory traffic, so it is not a full
engine prediction.

`us_per_layer_step` is the measured per-layer recurrence time. In the rotation
rows, `ms_per_token` is the total time for 30 GDN layer launches and
`model_tokens_per_s` is the inverse of that total. These are upper bounds for
the recurrence portion only.

For prefill, `bench --prefill-only` compares a sequential loop of the fp16
`opt_r4` decode recurrence with the fp32 chunked scan. Inputs are generated on
device. Reported time is per one logical Qwen4 GDN layer for the whole prompt;
`tokens_per_s` is the inverse per-layer rate. This is a kernel-only comparison
and excludes conv1d, projections, output norm/gate, attention layers, MoE work,
and engine batching. Workspace is additional temporary memory, not persistent
KV/state memory.

## Measured performance

Validation run on the Tesla P40 described above, 200 timed iterations.

### Full Qwen4 layer, cache-best repeated state

| state | implementation | us/layer step | effective logical GB/s | state-only GB/s | speedup vs naive |
|---|---|---:|---:|---:|---:|
| fp32 | naive | 112.23 | 37.67 | 37.37 | 1.00x |
| fp32 | opt_r1 | 12.90 | 327.67 | 325.10 | 8.70x |
| fp32 | opt_r2 | 9.79 | 431.87 | 428.48 | 11.47x |
| fp32 | opt_r4 | 7.25 | 582.71 | 578.14 | 15.47x |
| fp16 | naive | 94.35 | 22.58 | 22.23 | 1.00x |
| fp16 | opt_r1 | 11.04 | 192.99 | 189.98 | 8.55x |
| fp16 | opt_r2 | 7.68 | 277.39 | 273.07 | 12.29x |
| fp16 | opt_r4 | 5.61 | 379.63 | 373.72 | 16.81x |

Effective bandwidth above 346 GB/s is not a claim of impossible DRAM traffic.
It is the expected signature of the 2 MiB/1 MiB repeated state being served
partly by L2 in this cache-best test.

### Thirty independent Qwen4 layer states, rotation

| state | implementation | ms per 30-layer token | us/layer step | model tokens/s upper bound | state-only GB/s | speedup vs naive |
|---|---|---:|---:|---:|---:|---:|
| fp32 | naive | 2.980 | 99.33 | 335.6 | 42.23 | 1.00x |
| fp32 | opt_r1 | 0.542 | 18.06 | 1846.1 | 232.29 | 5.50x |
| fp32 | opt_r2 | 0.545 | 18.16 | 1835.7 | 230.99 | 5.47x |
| fp32 | opt_r4 | 0.488 | 16.26 | 2050.5 | 258.01 | 6.11x |
| fp16 | naive | 2.831 | 94.37 | 353.2 | 22.22 | 1.00x |
| fp16 | opt_r1 | 0.375 | 12.51 | 2663.7 | 167.58 | 7.54x |
| fp16 | opt_r2 | 0.368 | 12.28 | 2714.2 | 170.76 | 7.68x |
| fp16 | opt_r4 | 0.257 | 8.56 | 3893.2 | 244.94 | 11.02x |

At the nominal 346 GB/s, the logical-byte lower bounds are 12.22 us with fp32
state and 6.16 us with fp16 state per layer. The best rotation times are 16.26
us and 8.56 us. The gap includes kernel launch/tail overhead, read/write
turnaround, conversion and arithmetic, and the difference between nominal and
achievable GDDR5 bandwidth. The fp16 kernel is nevertheless about 1.90x faster
than fp32 state in the rotation test, close to the ideal 2x state-traffic
reduction.

### Chunked prefill versus sequential decode recurrence

Full-range validation run, fp16 decode-state sequential baseline versus fp32
chunked prefill scan. Time is per one logical Qwen4 GDN layer.

| prompt length | sequential fp16 ms | chunk64 ms / speedup | chunk128 ms / speedup | chunk256 ms / speedup |
|---:|---:|---:|---:|---:|
| 512 | 3.38 | 3.21 / 1.05x | 5.58 / 0.61x | 14.82 / 0.23x |
| 1024 | 6.82 | 5.19 / 1.31x | 8.83 / 0.77x | 21.02 / 0.32x |
| 2048 | 12.67 | 9.29 / 1.36x | 16.96 / 0.75x | 43.73 / 0.29x |
| 4096 | 23.26 | 17.52 / 1.33x | 32.66 / 0.71x | 82.30 / 0.28x |
| 8192 | 46.22 | 35.53 / 1.30x | 65.60 / 0.70x | 167.09 / 0.28x |
| 16384 | 92.50 | 70.21 / 1.32x | 130.55 / 0.71x | 334.70 / 0.28x |
| 32768 | 185.00 | 138.36 / 1.34x | 257.58 / 0.72x | 653.39 / 0.28x |

Chunk64 crosses over at roughly 512-1024 prompt tokens and reaches about 237k
kernel-only tokens/s at length 32768, compared with about 177k tokens/s for
the sequential fp16 recurrence. This is a real but modest 1.34x recurrence-layer
speedup, not the order-of-magnitude gain a tensor-core architecture should
eventually provide. Chunks 128 and 256 are currently slower than sequential
decode because the quadratic/inverse work grows faster than the small-matrix
kernels can exploit it on Pascal.

The workspace is large: 68.1 MiB at length 512, 545 MiB at 4096, and 4360 MiB
at 32768 for chunk64/256 (4104 MiB for chunk128). This follows from materializing
per-head/per-chunk fp32 intermediates for the batched formulation. It fits the
24 GiB P40 validation card but is the main integration concern. A production
version should fuse/stream the cross-chunk scan and reuse grouped-key
intermediates before accepting long prompts in a memory-constrained engine.

### Smaller shapes

The single-head and two-value-head cases are dominated by fixed launch and
tail costs, so their effective bandwidth is not a memory-system result. They
are still useful regression shapes. In the same run, `opt_r4` took about 3.80
us for one fp32 value head, 3.73 us for one fp16 value head, 4.07 us for one
fp32 key group of two value heads, and 3.95 us for the fp16 form. The naive
kernel took about 49 us for either single-head storage type.

## Prefill/decode boundary

`gdn_decode_sequence` still exists as a correctness and baseline utility, but it
is no longer the only prefill path. `gdn_prefill_chunked` computes every prompt
output and leaves the final recurrence state in the same `[value_head][V][K]`
layout consumed by decode. A serving integration can therefore run chunked
prefill once, keep or convert the final state to the decode storage type, and
then use `gdn_decode`/`gdn_decode_sequence` for subsequent generated tokens.

The fp32 scan is mathematically equivalent to the recurrence up to fp32
reassociation. It is not bitwise identical to sequential fp32 because matrix
multiplication and the chunk scan reorder additions. The fp16-state decode
path additionally rounds at state boundaries, so fp16 prefill/decode equality
is not expected or claimed. End-to-end quality still requires real-model
validation.

## Limitations

- Only square 128 x 128 heads are supported by the optimized kernel.
- `value_heads` must be a multiple of `key_heads`; Qwen4's ratio of two is the
  main target.
- One sequence is processed per launch. Batching is not implemented.
- The API assumes q/k/v have already been unpacked into logical contiguous head
  order after conv1d/SiLU.
- The output gate `z`, RMSNormGated, output projection, conv state, and all
  non-GDN model work are outside this harness.
- The rotation benchmark is a controlled memory-locality experiment, not a full
  model tokens/s claim.
- fp16 state halves memory traffic and passed the stress tests above, but model
  quality validation with real weights is still required before using it in a
  serving engine.
- Prefill currently uses fp32 cuBLAS plus custom fp32 kernels. It is only about
  1.3x faster than the optimized sequential fp16 recurrence at long lengths;
  Pascal lacks tensor-core acceleration for the dense chunk operations.
- Prefill workspace is linear in prompt length and head count. The measured
  implementation is a validation vehicle, not a memory-optimal production
  kernel. Fusing or streaming intermediate chunk state is future work.
- Static cuBLAS linkage makes binaries hundreds of MiB, although device-side
  temporary memory is the more important deployment cost.
