# Qwen Sparse Attention decode harness for Pascal

This directory is a standalone CUDA/C++ harness for the decode-time form of
Qwen4's Qwen Sparse Attention (QSA). It targets Pascal `sm_61` (tested on a
Tesla P40) and has no PyTorch or Python runtime dependency.

The harness is decode-first: it benchmarks one query token attending to an
already materialized KV cache. The sparse path starts from the current hidden
state, runs a small indexer, selects compressed KV blocks, expands them to
token positions, and then runs exact softmax attention over those positions.
It is not a serving integration and does not implement prefill.

## Qwen4 dimensions and semantics

The dimensions are taken from the Qwen4-35B-A3B GGUF metadata and the vLLM
Qwen4Exp reference implementation:

| quantity | value |
| --- | ---: |
| hidden size | 2048 |
| main query heads | 16 |
| main KV heads | 2 |
| main head dim | 256 |
| main softmax scale | 1/sqrt(256) |
| indexer query heads | 4 |
| indexer key heads | 1 |
| indexer head dim | 128 |
| indexer rotary width | 64 |
| compression ratio | 4 tokens/block |
| token budget | 2048 |
| selected complete blocks | 512 |

Implemented reference semantics:

- The indexer projection produces four 128-wide query heads followed by one
  shared 128-wide raw key.
- Gemma-style RMSNorm uses zero-centered weights (`1 + weight`).
- RoPE uses the NeoX pair layout over the first 64 dimensions, with the
  remaining 64 dimensions unchanged. The rope base used by Qwen4 is
  10000000.
- Complete groups of four raw keys are mean-pooled before normalization and
  RoPE. The compressed key receives the position of the first token in the
  group.
- A compressed-block score is `sum_h relu(dot(q_h, k_block))` over the four
  indexer heads. There is no additional scale in the reference kernel; any
  positive constant scale would not change the top-k set in any case.
- The exact top 512 complete blocks are selected. They expand back to 2048
  token positions, followed by the visible tokens in the query's incomplete
  trailing block. The index region is therefore up to `2048 + 4 - 1 = 2051`
  entries. This harness stores the valid-entry count separately rather than
  in vLLM's trailing packed column.
- Main attention is exact softmax attention over only those token positions.
  It uses the 16:2 GQA mapping and applies Qwen4's sigmoid output gate in
  the reduction kernel.

Differences intentionally made for this portable Pascal harness:

- K/V, indexer queries, and compressed indexer keys are fp16. Arithmetic is
  fp32. The production reference path uses bf16 or fp8 for some tensors, so
  bit-exact equality with that path is not a goal.
- The cache is contiguous and indexed as a power-of-two ring. Paged-cache,
  append-boundary raw-key state, MRoPE positions, MTP reuse, and prefill are
  outside this harness.
- Top-k output order is unspecified. Exact ties may select any valid tied
  indices; the test checks the selected set by score sum and uniqueness for
  tie cases rather than imposing an order.

## Layout

- `include/pascal_qsa.h` - public harness interface and model constants.
- `src/qsa_kernels.cu` - fp16 attention, indexer projection/prepare/scoring,
  exact top-k, and block expansion kernels.
- `src/harness_common.cpp` - CPU fp32 references and test utilities.
- `src/correctness.cu` - CPU-reference correctness tests.
- `src/bench.cu` - decode benchmark for dense and sparse paths.
- `Makefile` - static CUDA binary build.

## Build and run

Build for Pascal with CUDA 12.x:

```sh
make -C qsa -j4
```

Run correctness:

```sh
qsa/build/correctness --device 0
```

Run the full benchmark sweep:

```sh
qsa/build/bench --device 0 --iters 20
```

Useful benchmark options:

- `--n 65536` - one sequence length only.
- `--quick` - only 4k, 64k, and 256k, and only qtile 4/8.
- `--qtile 2` - test one query-head tile size.
- `--chunks N` - override dense split-K chunk count.
- `--sparse-chunks N` - override sparse split-K chunk count (default 64).

## Correctness status

The final validation run on Tesla P40 finished with:

```text
correctness_failures=0
```

The tests cover dense and sparse attention (including adverse channel scales),
indexer projection, normalization/RoPE preparation, compressed-key scoring,
exact top-k with continuous and mass-tied inputs, block expansion edge cases,
and end-to-end indexer token-set agreement for sequences both below and above
the 2048-token budget.

## Measurement methodology

Measurements were made on one Tesla P40 (`sm_61`, 3 MiB L2, nominal GDDR5
bandwidth about 346 GB/s) with statically linked CUDA 12.9 binaries. GPU jobs
were serialized.

Important methodology details:

- Logical sequence lengths are 4k through 256k. The physical cache ring is
  capped at 32768 rows to keep the whole benchmark device allocation below
  100 MiB. At 256k, logical positions alias into this ring. Dense rows are
  revisited only after a 64 MiB K/V cycle, much larger than L2, so the dense
  streaming measurement is still meaningful.
- The sparse attention microbenchmark rotates through eight disjoint,
  randomly shuffled selections of 512 four-token blocks. This prevents the
  same roughly 2 MiB selected working set from staying hot in L2 across
  iterations.
- The sparse total includes indexer projection, prepare, scoring, exact
  top-k, expansion, and sparse attention. It does not include the large main
  model projections or cache writes; those are identical for dense and sparse
  attention at this kernel boundary.
- Dense and sparse split-K chunk counts are tuned per context in the bench.
  Query-head tile sizes 1, 2, 4, and 8 are swept; the summary uses the best
  result independently for dense and sparse attention.
- Synthetic uncorrelated data is used. These are kernel cost measurements,
  not model-quality measurements.

## Measured cost curves

Representative P40 results, using the best measured qtile per row:

| logical ctx | dense ms | best dense qtile | sparse attention ms | best sparse qtile | sparse total ms | dense/sparse total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 0.0876 | 2 | 0.0637 | 2 | 0.1102 | 0.80x |
| 8192 | 0.1468 | 2 | 0.0606 | 2 | 0.1047 | 1.40x |
| 16384 | 0.2658 | 2 | 0.0564 | 2 | 0.0992 | 2.68x |
| 32768 | 0.4610 | 2 | 0.0562 | 2 | 0.1091 | 4.23x |
| 65536 | 0.8487 | 2 | 0.0561 | 2 | 0.1200 | 7.07x |
| 131072 | 1.6595 | 4 | 0.0561 | 2 | 0.1420 | 11.7x |
| 262144 | 2.3920 | 2 | 0.0559 | 2 | 0.1838 | 13.0x |

The sparse attention timings above use the rotating eight-selection
microbenchmark. The end-to-end sparse total uses the selection produced by
the indexer in the same streamed pipeline.

At 256k the measured indexer stages were approximately:

| stage | time |
| --- | ---: |
| indexer projection | 0.0055 ms |
| normalization/RoPE prepare | 0.0063 ms |
| compressed-key scoring | 0.0613 ms |
| exact top-512 block selection | 0.0311 ms |
| block expansion | 0.0044 ms |

Thus sparse attention itself is nearly constant because the token budget is
fixed at 2048, while compressed-key scoring and top-k still grow with context.
The indexer is nevertheless much cheaper than dense fp16 main-KV attention at
long context because it reads one shared 128-wide key per four tokens rather
than two 256-wide K and V rows per token.

## Performance observations and limitations

- Query-head tile 2 is generally the best Pascal compromise. Tile 8 removes
  duplicate KV traffic across the GQA group but needs about 180 registers per
  thread and loses too much occupancy. Tile 4 uses about 100-107 registers;
  tile 2 uses about 64.
- Dense split-K parallelism matters more than reduction cost at long context.
  The benchmark uses larger dense chunk counts at larger sequence lengths;
  1024 chunks was fastest at 256k in the local sweep. Sparse attention uses
  64 chunks, the measured optimum for its fixed 2048-item working set.
- The exact top-k implementation uses a 4096-bin fp16 coarse histogram and
  exact fp32 refinement of the threshold bin. It is correct for mass ties,
  but it is a one-block kernel and leaves performance on the table compared
  with a multi-block persistent implementation.
- Compressed-key scoring reaches roughly 270 GB/s at long context and is now
  the largest indexer stage. fp8 compressed keys would reduce this traffic,
  but that is a different accuracy/implementation tradeoff and is not included.
- Main-KV int8 quantization is also not included. This harness is the fp16
  baseline requested for the sparse-versus-dense comparison.
- The sparse speedup at 4k is negative because fixed indexer and kernel-launch
  overhead exceeds the small dense attention cost. The measured crossover is
  between 4k and 8k for one decode query on the P40.
- This is not a production serving kernel: it does not handle batched decode,
  paged KV, raw-indexer cache append boundaries, prefill, MRoPE coordinate
  selection, or MTP index reuse.
