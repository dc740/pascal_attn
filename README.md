# dp4a-attention — Pascal INT8 dp4a decode attention (exploratory, superseded)

Standalone CUDA experiment for decode-phase LLM attention on NVIDIA Pascal
sm_61, with the Tesla P40 (GP102, compute capability 6.1) as the target card.
The kernel compares an INT8 KV-cache implementation using `dp4a` with a
same-structure fp16 KV-cache baseline. This repository is self-contained: no
PyTorch or Python build step is required.

This is the `dp4a-attention` branch of the `pascal_attn` kernel-research
repository, where each kernel is validated standalone before integration into
the [dc740/vllm](https://github.com/dc740/vllm) fork.

Status: research code, deliberately not integrated. Correctness, accuracy,
and benchmark tables below are the evidence for the design; they are not
extrapolated vendor numbers. Two findings decide the status:

- The accuracy measurements below show symmetric per-token INT8 K/V is not
  accuracy-safe under outlier/offset stress distributions even with an exact
  fp32 query, and the residual-query dp4a variant — the only accurate
  integer path — reaches 1.33-1.43x at 64k context rather than the 2x the
  byte ratio suggests. The mechanism works; the accuracy/performance
  envelope is weak.
- Long-context decode attention work continued instead on the sparse
  attention direction (the `qsa-attention` branch: exact top-k block
  selection, 13x over dense at 256k), which attacks the same cost by reading
  fewer tokens rather than fewer bytes per token and carries no quantization
  accuracy cost. No INT8-KV attention kernel is integrated in the vLLM fork.

The branch is kept as the complete evidence record: the kernel, the lane-map
and split-decode design notes, the stress-distribution accuracy method, and
the integration-requirements list remain directly reusable if a grouped-scale
or mixed-precision KV quantization design is ever evaluated.

## Why sm_61 is different

The Tesla P40 combines these approximate peaks:

- 346 GB/s GDDR5 memory bandwidth
- 12 TFLOPS fp32
- 47 TOPS INT8 through `dp4a`
- no tensor cores
- no `cp.async`
- fp16 arithmetic at a small fraction of the fp32 rate

fp16 is therefore treated as a storage format only. All floating-point math in
the fp16 baseline is fp32. Decode attention is normally limited by reads of
the KV cache, so INT8 KV storage can help in two ways: it halves the K/V byte
stream and `dp4a` can evaluate the integer part of the QK dot product at high
rate.

Per-token bytes for one head, K and V combined, with two fp32 scale values:

| head_dim | fp16 KV bytes | INT8 KV + scales | byte ratio |
|---:|---:|---:|---:|
| 64 | 256 | 136 | 1.88x |
| 128 | 512 | 264 | 1.94x |

fp16 scales would save another four bytes per token, but fp32 scales are used
here because they remove one avoidable quantization error source and the
capacity difference is small.

## Kernel design

The implemented problem is one decode query token attending to `seq_len`
cached causal tokens. Since the cached tokens are all earlier than the query,
no extra causal mask is needed.

Input layout is contiguous row-major:

- q: `[batch][q_heads][head_dim]`
- K/V: `[batch][kv_heads][seq_len][head_dim]`
- K/V scales: `[batch][kv_heads][seq_len]`
- output: `[batch][q_heads][head_dim]`

head_dim 64 and 128 are implemented. `q_heads` must be an integer multiple of
`kv_heads`. Query heads sharing one KV head are adjacent, as in normal GQA
layouts.

### Split decode and online softmax

Each warp owns one contiguous sequence chunk for one query head, or for a
tile of two/four adjacent query heads. It keeps an online softmax state
`(m, l, acc)` in registers and writes one partial per chunk. A small second
kernel merges partials across chunks. There is no shared-memory tile and no
block synchronization in the main kernel.

The sequence chunk size is chosen at launch time so short sequences create
enough warps to fill the 30 SMs of a P40 while long sequences avoid an
excessively large reduction tree.

### Warp lane map

K and V rows are contiguous. One warp-wide 16-byte-per-lane load covers 512
contiguous bytes of the KV stream. Depending on row size, that covers:

| format | head_dim | bytes/row | lanes/token | tokens/warp load |
|---|---:|---:|---:|---:|
| fp16 | 64 | 128 | 8 | 4 |
| fp16 | 128 | 256 | 16 | 2 |
| INT8 | 64 | 64 | 4 | 8 |
| INT8 | 128 | 128 | 8 | 4 |

The lanes inside one token group reduce the QK dot with xor shuffles. The
same lane-column assignment is kept for V accumulation, so output dimensions
do not need a full cross-lane transpose. Only the token groups are reduced at
the end of a warp chunk.

### GQA query tiling

When the GQA group size is divisible by two or four, one warp can process
that many adjacent query heads against the same loaded K/V bytes. This is a
real memory-traffic optimization, not just indexing support. It increases
register pressure, so the benchmark reports the exact tile size used. The
current template instantiations are 1, 2, and 4.

### Quantization

K and V use symmetric per-token-per-head INT8 quantization:

```text
scale = absmax(row) / 127
q = round(row / scale)
```

The cache is assumed to store post-RoPE K values. Quantization is part of
cache creation in a real inference engine; the benchmark harness prequantizes
K/V because attention itself only reads the cache.

The query is quantized dynamically per head. Three variants are implemented:

- `int8_fp32q`: INT8 K/V, but QK arithmetic stays fp32. This is the accuracy
  ceiling for the quantized cache and isolates the memory-capacity benefit.
- `int8_dp4a_q8`: plain INT8 query, one `dp4a` term.
- `int8_dp4a_resq`: INT8 query plus an INT8 residual term, two `dp4a` terms.
  If `s0` is the first query scale, the residual scale is `s0 / 256`. This
  reduces worst-case query representation error by roughly a factor of 256
  while only doubling the already inexpensive integer QK work. The power-of-two
  ratio also lets the kernel combine the two integer dots before the warp
  reduction as `256 * dot0 + dot1` without introducing a scale mismatch.

The V weighted sum remains fp32. Probabilities are continuous values, so
`dp4a` has no correct low-cost use there without introducing another lossy
probability quantization step.

## Target-model shape check

The target model families that motivated this work are not all conventional
head_dim-64/128 attention. These shapes come from their model metadata:

| model family | attention shape relevant to this kernel |
|---|---|
| Kimi K2.5 | MLA, 64 query heads, one latent KV head, K cache row width 576 (512 latent + 64 rope) |
| Kimi K3 | hybrid KDA/MLA, 96 query heads; MLA full layers use latent width 576, while KDA recurrent layers use head_dim 128 but are not softmax attention |
| GLM-5.3 | sparse MLA, 64 query heads, latent K row width 576; sparse indexer heads use head_dim 128 |
| GLM-5.3-Flash | hybrid KDA/MLA plus sparse indexer; indexer head_dim 128 |
| Qwen3.8-27B | conventional GQA, 24 query heads and 4 KV heads, but head_dim 256 |

Conclusion: this head_dim 64/128 kernel is directly relevant to conventional
MHA/GQA decode attention and to head_dim-128 indexer-like attention. It is
not a drop-in MLA latent-cache kernel for Kimi or GLM full attention. MLA
needs either a wide-row variant (for example width 576) or the model-specific
absorbed/projected representation used by the serving engine.

## Build and test

Requirements: CUDA 12.x `nvcc`, a Pascal sm_61 GPU, and enough free GPU
memory for the test allocation. The Makefile statically links the CUDA
runtime so the binaries can run outside the build container.

```sh
make -j
./build/correctness --device 0
./build/bench --device 0
```

Useful benchmark options:

```sh
./build/bench --device 0 --qtile 2 --iters 50
./build/bench --device 0 --qtile 4 --iters 50
./build/bench --device 0 --dim 128 --n 65536
./build/bench --device 0 --mha          # add smaller MHA comparison shapes
./build/bench --device 0 --quick
```

The correctness harness prints one CSV row per implementation and test case:
`fp16`, `int8_fp32q`, `int8_dp4a_q8`, and `int8_dp4a_resq`. For each row it
reports both implementation error against the exactly dequantized reference
and end accuracy error against the original fp32 reference. The latter is the
quantization accuracy result; the former is only a kernel-correctness check.

## Accuracy results

The synthetic distributions are deliberately unfriendly to INT8 rather than
simple unit Gaussian data. The outlier cases use lognormal per-channel scales,
roughly 1/32 of channels scaled by another 8x-26x, and about 4% of token rows
scaled by a further 2.5x-7.5x. The offset case adds signed constant offsets to
outlier channels. The adversarial case copies a scaled query into one key row,
producing a high-confidence attention peak. These are stress distributions,
not measured traces from one production model.

These tables are populated from `build/correctness` on the validation GPU.
`logit` is the scaled QK logit. `prob L1` is the mean L1 distance between the
reference and quantized softmax probability vectors. Output error is measured
after the V weighted sum.

The full sweep passes: `correctness_failures=0`. The kernel's implementation
error against the separately dequantized CPU reference is small: worst relative
L2 is 5.85e-6 across all implementations and cases, and the worst absolute
output difference is 4.65e-4 for fp16 (3.67e-4 for the INT8 kernels). The
elementwise CPU/CUDA query-quantization check reports at most one differing
residual byte in one case; that check is intentionally stricter than the
attention-output comparison.

`fp32q` keeps the query exact, so its output error is the error caused by the
INT8 K/V cache alone. `resq` should ideally track it; `q8` shows the cost of
using only one INT8 query term.

|dist|D|N|fp32q out relL2|q8 out relL2|resq out relL2|q8 q-logit err|resq q-logit err|resq prob L1|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|normal|64|37|0.00886|0.0103|0.00886|0.0275|8.07e-05|0.00553|
|outlier|64|1024|0.0165|0.0165|0.0165|2.4|0.00748|0.000299|
|adversarial|64|1024|0.0831|0.0739|0.0833|8.16|0.0234|0.0482|
|normal|128|37|0.00838|0.00929|0.00838|0.0184|8.16e-05|0.00552|
|outlier|128|1024|0.257|0.272|0.256|11.9|0.0485|0.212|
|adversarial|128|1024|0.0195|0.0195|0.0195|16.8|0.0493|3.36e-06|
|offset|64|2048|0.258|0.0294|0.259|7.97|0.0306|0.176|
|offset|128|2048|0.0394|0.34|0.0394|55.3|0.226|0.0209|
|outlier|64|4096|0.0394|0.133|0.0397|1.61|0.00763|0.0339|
|outlier|128|4096|0.269|0.521|0.269|13.3|0.0602|0.127|

Findings:

- Plain q8 query quantization is not robust. Its isolated query-only logit
  error reaches 55.3 and its output relative L2 reaches 0.521. It is only
  interesting as a performance bound.
- Residual query quantization reduces the isolated query-only logit error to
  at most 0.226 in this sweep and tracks the fp32-query INT8-KV result almost
  exactly in most cases. This is the only dp4a variant worth considering for
  accuracy-sensitive use.
- The remaining error is dominated by K/V quantization. Under the synthetic
  outlier/offset distributions, even fp32-query INT8-KV output relative L2
  reaches 0.269 and probability L1 reaches 0.213. Symmetric per-token INT8 is
  therefore not accuracy-safe for these stress distributions without better
  calibration, channel normalization, grouped scales, or mixed precision.
- The fp16 storage baseline has much lower error: output relative L2 ranges
  from 1.34e-4 to 4.50e-3 over the same cases.

## Performance results

Primary benchmark shape: batch 1, 32 query heads, 4 KV heads (GQA group 8).
The fp16 baseline uses fp16 storage and fp32 arithmetic, the correct Pascal
baseline. The reported logical bandwidth counts one KV stream per query-head
tile; with `qtile=4`, four query heads share each physical stream in the main
kernel. Unique bandwidth instead counts only the bytes of the resident KV
cache once.

Measured on a Tesla P40 (30 SMs, reported clocks 1531 MHz core / 3615 MHz
memory), CUDA 12.9.1, batch 1, 32 query heads, 4 KV heads. Each row is the
faster of qtile 2 and 4 from 50 timed iterations after five warmup launches.
The q8 variant is shown because it sets the practical performance bound; the
residual variant is the accuracy-viable dp4a result.

|D|N|impl|tile|ms|logical GB/s|unique GB/s|speedup|
|---:|---:|---|---:|---:|---:|---:|---:|
|64|1024|fp16|2|0.022486|186.53|46.63|1.000x|
|64|1024|int8_fp32q|4|0.021381|52.11|26.05|1.052x|
|64|1024|int8_dp4a_q8|2|0.020460|108.91|27.23|1.099x|
|64|1024|int8_dp4a_resq|2|0.020705|107.62|26.90|1.086x|
|64|4096|fp16|4|0.040346|207.92|103.96|1.000x|
|64|4096|int8_fp32q|2|0.040858|218.15|54.54|0.987x|
|64|4096|int8_dp4a_q8|4|0.028856|154.44|77.22|1.398x|
|64|4096|int8_dp4a_resq|2|0.034304|259.82|64.96|1.176x|
|64|16384|fp16|4|0.113971|294.41|147.21|1.000x|
|64|16384|int8_fp32q|4|0.117555|151.64|75.82|0.970x|
|64|16384|int8_dp4a_q8|4|0.065922|270.41|135.20|1.729x|
|64|16384|int8_dp4a_resq|2|0.090312|394.76|98.69|1.262x|
|64|65536|fp16|4|0.398582|336.74|168.37|1.000x|
|64|65536|int8_fp32q|4|0.397292|179.47|89.74|1.003x|
|64|65536|int8_dp4a_q8|4|0.198922|358.45|179.22|2.004x|
|64|65536|int8_dp4a_resq|2|0.298742|477.36|119.34|1.334x|
|128|1024|fp16|2|0.034939|240.09|60.02|1.000x|
|128|1024|int8_fp32q|2|0.030884|140.05|35.01|1.131x|
|128|1024|int8_dp4a_q8|2|0.028216|153.29|38.32|1.238x|
|128|1024|int8_dp4a_resq|2|0.028365|152.49|38.12|1.232x|
|128|4096|fp16|4|0.067763|247.59|123.79|1.000x|
|128|4096|int8_fp32q|2|0.069099|250.39|62.60|0.981x|
|128|4096|int8_dp4a_q8|4|0.046879|184.53|92.27|1.445x|
|128|4096|int8_dp4a_resq|2|0.056484|306.31|76.58|1.200x|
|128|16384|fp16|4|0.201523|333.01|166.50|1.000x|
|128|16384|int8_fp32q|2|0.191570|361.26|90.31|1.052x|
|128|16384|int8_dp4a_q8|4|0.110182|314.05|157.03|1.829x|
|128|16384|int8_dp4a_resq|2|0.146739|471.63|117.91|1.373x|
|128|65536|fp16|4|0.723538|371.00|185.50|1.000x|
|128|65536|int8_fp32q|2|0.690237|401.06|100.26|1.048x|
|128|65536|int8_dp4a_q8|4|0.357253|387.43|193.72|2.025x|
|128|65536|int8_dp4a_resq|2|0.504566|548.64|137.16|1.434x|

Logical GB/s counts the KV stream once per query-head tile. It can exceed the
P40's 346 GB/s DRAM rating because multiple tiles sharing a KV head can hit
L2 and because the metric is a workload model, not a hardware counter. Unique
GB/s counts the resident KV cache once. At N=1024 the working set is close to
L2 size, so the short-sequence rows are less representative of DRAM-bound
serving than the 16k/64k rows.

The result is positive but more nuanced than a blanket 2x:

- `int8_dp4a_q8` reaches 2.004x/2.025x at 64k, but its accuracy is not safe.
- `int8_dp4a_resq` reaches 1.334x/1.434x at 64k while preserving most of the
  INT8-KV accuracy. qtile 2 is faster than qtile 4 for this variant because
  qtile 4 raises register pressure enough to lose occupancy.
- `int8_fp32q` barely wins despite reading fewer bytes; its fp32 QK work hides
  most of the bandwidth gain. This confirms that the integer QK path matters,
  not just smaller storage.
- Fixed launch, query-quantization, and reduction overhead dominates the
  1024-token rows.
- A `PA_FAST_EXP` build was measured selectively; `__expf` changed the tested
  long-context residual time by only about 2%, so the default build keeps
  `expf`.

## vLLM integration notes

The current kernel is deliberately contiguous-cache and standalone. A serving
engine integration still needs:

1. Block-table indirection. vLLM paged KV caches are block/table based rather
   than one contiguous `[seq][dim]` array. The warp chunk loop must either
   walk block tables directly or use a gather/staging step.
2. The exact vLLM cache layout. Legacy CUDA paged attention stores K in a
   vectorized layout and V in a different token-major layout. The lane map
   here should be preserved, but indexing needs to be rewritten around
   `block_size` and the engine's x-vector width.
3. Query input dtype conversion. Production decode usually provides fp16 or
   bf16 query rows, not fp32. The dynamic quantization kernel should accept
   the engine dtype directly and should be fused or launched together with
   the attention kernel.
4. KV quantization on cache append. Every token insertion needs the same
   symmetric row quantization and scale store. That cost is small but belongs
   in the cache write path, not attention.
5. Batch/grid mapping. This prototype is tuned and validated at batch 1.
   Batched decode needs occupancy and memory-capacity measurements, especially
   at large `seq_len * batch`.
6. MLA is separate work. A width-576 latent cache does not fit the current
   64/128 templates.

## Limitations

- Symmetric per-token quantization is vulnerable to extreme outlier tokens
  and channels. The adversarial correctness tests intentionally expose this.
  The residual-query variant fixes only query representation error, not K/V
  quantization error.
- Batch is implemented but not benchmarked as a primary shape.
- Only head_dim 64 and 128 are instantiated.
- Scale tensors are fp32. fp16 scales are possible but intentionally not the
  first implementation.
- The main kernel is optimized for decode (`q_len=1`), not prefill.
