# gdn-recurrence — Gated DeltaNet decode recurrence for Pascal

This branch is a standalone CUDA harness for the Qwen3.5/Qwen4-style Gated
DeltaNet (GDN) decode recurrence on a Tesla P40 (Pascal sm61, compute
capability 6.1) — the linear-attention state update that hybrid models run
once per layer per generated token.

The full documentation — exact recurrence semantics, numeric-type policy,
kernel design, correctness tables, benchmark methodology — is in
[`gdn/README.md`](gdn/README.md). This file is the branch-level orientation.

## What is here

- `gdn/gdn_kernel.cu` — the recurrence kernels: `naive` (correctness
  cross-check) and `opt_r1`/`opt_r2`/`opt_r4` (warp-per-row-tile optimized,
  fp32 or fp16 state storage).
- `gdn/correctness.cu` / `gdn/bench.cu` — CPU-reference correctness harness
  and benchmark, both CSV-emitting.
- `gdn/Makefile` — CUDA 12.x build for `sm_61`, statically linked.

## Why it exists

Hybrid linear-attention models (Qwen3.5-4B: 24 GDN layers out of 32; Qwen4
35B: 30 GDN layers) spend decode time in two places: weight GEMMs and this
recurrence. The recurrence is pure state traffic — for one full Qwen4 layer,
4.0 MiB read+write per token with fp32 state, 2.0 MiB with fp16 state — so on
a bandwidth-bound card the kernel quality is the memory-system quality. On
Pascal, fp16 arithmetic is too slow to use as a compute format, so every
floating-point operation here is fp32; fp16 is state storage only, with the
fp16-state reference applying the same rounding boundary so implementation
error and inherent storage error are measured separately.

The harness implements the exact recurrence (decay before the kv dot, output
from the already-updated state, consecutive key-head broadcast matching the
HF/vLLM `repeat_interleave` layout) and stores state transposed as
`[value_head][V][K]` — which happens to be exactly the vLLM Triton FLA cache
layout, a fact the integration later exploits.

## Headline measured results (Tesla P40)

Correctness: implementation error against the matching-reference state type
is at fp32 noise level (output rel L2 about 3e-7 over 1000-step drift tests);
the inherent fp16-state storage error stays below about 8e-4 output rel L2 in
the worst 1000-step stress cases. fp16 state is therefore numerically
plausible for decode — pending real-model quality validation, which is
explicitly not claimed here.

Performance (`opt_r4`, the fastest variant):

| benchmark | fp32 state | fp16 state | vs naive |
|---|---:|---:|---:|
| full Qwen4 layer, cache-best repeated state | 7.25 us/step | 5.61 us/step | 15.5x / 16.8x |
| 30 independent layer states in rotation | 16.26 us/layer | 8.56 us/layer | 6.1x / 11.0x |

The rotation benchmark (60/30 MiB working set, not L2-resident) is the
honest first-order model of a full model token: 0.257 ms per 30-layer token
with fp16 state, a 3893 tokens/s upper bound for the recurrence portion only.
fp16 state is about 1.90x faster than fp32 in rotation — close to the ideal
2x state-traffic reduction — and halves per-sequence state memory (30 MiB
versus 60 MiB across 30 layers).

## How it fits

This kernel is integrated in [dc740/vllm](https://github.com/dc740/vllm)
branch `pascal-gdn-integration` as `csrc/pascal/gdn_decode.cu`: the validated
`opt_r4` arithmetic, lane mapping, and access pattern are copied verbatim,
extended with the sequence dimension and device-side state-slot indexing for
continuous batching. Because the vLLM Triton cache layout already matches the
harness layout exactly, no state conversion is needed at any boundary — the
kernel drops into `_forward_core_decode_non_spec` in place of the Triton
packed recurrence on pre-sm70 CUDA. The design note in the vLLM tree
(`csrc/pascal/gdn_decode.md`) documents the seam.

The prefill-side continuation of this research is the `gdn-chunked-prefill`
branch.

## Honest negatives

- Decode only: prefill through this kernel is sequential per token, about
  172 ms for a 1024-token prompt across 30 layers — not acceptable, and the
  reason the chunked-prefill branch exists.
- fp16 state passed synthetic stress tests but has no real-model quality
  validation here; fp32 state is the quality reference.
- Only square 128x128 heads, one sequence per launch, no batching, and the
  conv1d/SiLU/gating/output-projection stages are outside the harness.
- The rotation benchmark is a controlled memory-locality experiment, not a
  full model tokens/s claim.
