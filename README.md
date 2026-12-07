# qsa-attention — Qwen Sparse Attention decode harness for Pascal

This branch is a standalone CUDA harness for decode-time Qwen Sparse
Attention (QSA) — the sparse attention mechanism of Qwen4 hybrid models — on
a Tesla P40 (Pascal sm61, compute capability 6.1). It measures the exact
sparse-versus-dense cost curve for one decode query token from 4k to 256k
context.

The full documentation — reference semantics, layout, methodology,
per-stage indexer costs, performance observations — is in
[`qsa/README.md`](qsa/README.md). This file is the branch-level orientation.

## What is here

- `qsa/src/qsa_kernels.cu` — the full sparse pipeline as Pascal-adapted fp16
  kernels with fp32 arithmetic: dense fp16 attention baseline, indexer
  projection, normalization/RoPE preparation, compressed-key scoring, exact
  top-k block selection (fp16 coarse histogram + exact fp32 threshold
  refinement), block expansion, and exact softmax attention over the
  selected positions with the Qwen4 sigmoid output gate.
- `qsa/src/correctness.cu` / `qsa/src/bench.cu` — CPU-reference correctness
  (`correctness_failures=0` on the validation run) and the decode cost-curve
  benchmark.
- `qsa/include/pascal_qsa.h` — public interface and the Qwen4-35B-A3B model
  constants.

## Why it exists

Long-context decode attention cost is dominated by reading the KV cache.
There are two attacks: fewer bytes per token (the int8-KV direction explored
in `dp4a-attention`) or fewer tokens read. QSA is the second: a small indexer
scores compressed four-token blocks, an exact top-512 selection picks 2048
token positions, and exact softmax attention runs over only those positions —
so sparse attention cost is nearly constant in context length while dense
cost grows linearly. This harness establishes whether the mechanism actually
pays on Pascal's bandwidth, and where the crossover is.

Implemented semantics match the reference exactly: mean-pool complete groups
of four raw keys before normalization and RoPE, compressed keys take the
first token position of the group, block score is `sum_h relu(dot(q_h,
k_block))` over the four indexer heads, exact top-k, expansion to token
positions plus the visible trailing partial block, and exact softmax
attention over the selection. Pascal adaptations are deliberate and
documented: fp16 storage with fp32 arithmetic (the production reference uses
bf16/fp8 for some tensors, so bit-exactness with it is not the goal — the
fp32-arithmetic fp16 path is what sm61 can actually run fast), contiguous
ring cache instead of paged KV.

## Headline measured results (Tesla P40, best qtile per row)

| logical ctx | dense ms | sparse total ms | dense/sparse |
|---:|---:|---:|---:|
| 4096 | 0.0876 | 0.1102 | 0.80x — sparse loses |
| 8192 | 0.1468 | 0.1047 | 1.40x |
| 16384 | 0.2658 | 0.0992 | 2.68x |
| 65536 | 0.8487 | 0.1200 | 7.07x |
| 131072 | 1.6595 | 0.1420 | 11.7x |
| 262144 | 2.3920 | 0.1838 | 13.0x |

Sparse total includes the whole indexer pipeline (projection, prepare,
scoring, top-k, expansion) plus sparse attention — per layer per decode
token. Sparse attention itself is nearly constant (about 0.056 ms) because
the token budget is fixed at 2048; the context-dependent residue is
compressed-key scoring (0.061 ms at 256k) and exact top-k (0.031 ms), which
still grow with context but read one shared 128-wide key per four tokens
instead of two 256-wide K/V rows per token.

## Honest negatives

- The sparse speedup at 4k is negative (0.80x): fixed indexer and launch
  overhead exceeds the small dense cost. The measured crossover for one
  decode query is between 4k and 8k. Serving short contexts through the
  sparse path is a loss.
- The exact top-k is a one-block kernel; correct for mass ties, but leaves
  performance on the table versus a multi-block persistent implementation.
- Compressed-key scoring (~270 GB/s at long context) is the largest indexer
  stage; fp8 compressed keys would halve that traffic but are a different
  accuracy tradeoff, not included.
- Not a production kernel: no batched decode, no paged KV, no cache-append
  boundary handling, no prefill, no MRoPE coordinate selection, no MTP index
  reuse. Synthetic uncorrelated data — these are kernel cost measurements,
  not model-quality measurements.
- int8/fp8 main-KV quantization is deliberately not included; this is the
  fp16 baseline for the sparse-versus-dense comparison.

## How it fits

The indexer/selection/expansion numerics validated here are consumed by the
QSA integration in [dc740/vllm](https://github.com/dc740/vllm) branch
`qwen4-moe-prefill-qsa` (`vllm/models/qwen4_exp` ops). The
`qsa-deep-validation` branch of this repository builds the stage-by-stage
proof of that integration's numerics against an independent fp32 reference.
The harness query-head tiling analysis (tile 2 as the Pascal compromise at
about 64 registers, tile 4/8 losing occupancy) is the evidence base for the
integration kernel configuration.
