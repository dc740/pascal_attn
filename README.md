# gdn-chunked-prefill — chunked WY-scan prefill for Gated DeltaNet

This branch extends the GDN decode harness with the prefill side: a chunked
WY-representation parallel scan for the Qwen3.5/Qwen4-style Gated DeltaNet
recurrence on a Tesla P40 (Pascal sm61, compute capability 6.1).

The full documentation is in [`gdn/README.md`](gdn/README.md); the
prefill-specific sections are "Chunked prefill scan" and the prefill rows of
"Measured performance". This file is the branch-level orientation.

## What is here (beyond gdn-recurrence)

- `gdn/gdn_prefill.cu` — the chunked prefill scan: chunk-local cumulative log
  decay, strictly-lower-triangular `A` matrix, custom batched triangular
  inverse, WY tensor formation, sequential cross-chunk state kernel, and the
  causal intra-chunk output correction. Dense batched matmuls use statically
  linked fp32 cuBLAS; the triangular inverse, gating, cross-chunk scan, and
  state scaling are custom Pascal kernels. All scan arithmetic is fp32.
- The decode kernels, correctness harness, and benchmark are unchanged; the
  bench gains `--prefill-only` / `--no-prefill` modes.

## Why it exists

Decode recurrence throughput does not help prompt processing: running the
one-token recurrence sequentially costs about 172 ms for a 1024-token prompt
across 30 GDN layers. The standard answer is the chunked WY representation,
which turns most of the scan into dense matmuls. The open question on Pascal
was whether that is a win at all — Pascal has no tensor cores, so the dense
chunk operations run at fp32 SIMT rates, and the quadratic intra-chunk work
grows fast.

## Headline measured results (Tesla P40)

Per one logical Qwen4 GDN layer, fp32 chunked scan versus the sequential
fp16 decode recurrence as baseline:

| prompt length | sequential fp16 | chunk64 | chunk128 | chunk256 |
|---:|---:|---:|---:|---:|
| 1024 | 6.82 ms | 5.19 ms / 1.31x | 0.77x | 0.32x |
| 8192 | 46.22 ms | 35.53 ms / 1.30x | 0.70x | 0.28x |
| 32768 | 185.00 ms | 138.36 ms / 1.34x | 0.72x | 0.28x |

- Chunk64 crosses over at roughly 512-1024 prompt tokens and reaches about
  237k kernel-only tokens/s at length 32768 — a real but modest ~1.3x
  recurrence-layer speedup, not the order-of-magnitude gain a tensor-core
  architecture would provide.
- Chunks 128/256 are consistently slower than sequential decode: the
  quadratic/inverse work grows faster than the small-matrix kernels can
  exploit on Pascal. Chunk 64 is the only useful operating point.
- The fp32 scan is mathematically equivalent to the recurrence up to fp32
  reassociation — it is not an fp16 or sparsity approximation, and not
  bitwise identical to the sequential scan.

## Honest negatives — read before integrating

- The workspace is the blocker: 68.1 MiB at 512 tokens, 545 MiB at 4096,
  4360 MiB at 32768 (chunk64), from materializing per-head/per-chunk fp32
  intermediates. It fits the 24 GiB validation card but is the main
  integration concern; a production version needs a fused/streamed
  cross-chunk scan and reused grouped-key intermediates.
- ~1.3x is the whole prize at current kernel quality. Whether that justifies
  the workspace and complexity is an engine-level decision; the vLLM
  integration design note (`csrc/pascal/gdn_decode.md` in
  [dc740/vllm](https://github.com/dc740/vllm)) accordingly treats prefill as
  future work needing a streaming/fused rework, while the decode recurrence
  from `gdn-recurrence` is what shipped.
- fp16-state prefill rounds only at the boundary, not per token — a serving
  integration using fp16 decode state must treat prefill-to-decode as a
  boundary conversion, not bit-identical recurrence state.
- Static cuBLAS linkage makes binaries hundreds of MiB.

## How it fits

Sits directly on `gdn-recurrence` (same harness, same recurrence semantics,
same state layout `[value_head][V][K]` consumed by decode). A serving
integration can run chunked prefill once, convert the final state, and decode
with the validated `opt_r4` kernel — the pieces are layout-compatible by
design.
