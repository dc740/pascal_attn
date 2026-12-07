# qsa-deep-validation — stage-by-stage QSA numerics proof against a live vLLM worker

This branch extends the QSA decode harness with a deep validation suite: an
independent fp32 reference implementation of the documented QSA indexer math,
plus instrumentation that hooks a live vLLM worker and compares the
production integration against that reference stage by stage, on real model
weights, with planted needle-in-haystack probes.

The kernel-side documentation is in [`qsa/README.md`](qsa/README.md). This
file is the branch-level orientation for what the validation adds.

## What is here (beyond qsa-attention)

- `qsa/validation/qsa_deep_validation/reference.py` — the independent fp32
  reference. It deliberately does not import vLLM and implements the
  semantics from first principles — Gemma-style zero-centered RMSNorm, NeoX
  RoPE with MRoPE axis selection, mean-pool-then-norm-then-rope compression,
  relu-scored block scoring, exact top-k, causal block expansion — so kernel
  and integration tests do not share the code under test.
- `qsa/validation/qsa_deep_validation/instrument.py` — in-process hooks for a
  live vLLM worker. A streaming fp32 reference is kept beside the real paged
  cache and JSONL comparison events are emitted per sampled step:
  compression rows, query rows, selection rows (sorted-equality and set
  overlap against the reference top-512), expansion rows, and sparse
  attention output rows.
- `qsa/validation/qsa_deep_validation/qsa_probe.py` — the driver: builds
  needle-in-haystack prompts (a distinctive fact at controlled depth in long
  filler), runs generation through the instrumented model, tracks whether
  the needle's blocks are selected and at what rank, and summarizes
  multi-run event statistics.
- `qsa/validation/qsa_deep_validation/weight_audit.py` — verifies the live
  indexer weights against the checkpoint tensors (including the fused /
  quantization-retired corner cases).
- `qsa/validation/test_qsa_validation.py` — CPU/CUDA unit tests: reference
  semantics, expansion edge cases, planted-block scoring, and the production
  vLLM kernels' scoring/top-k/expansion against the independent reference.

## Why it exists

Kernel-harness correctness (`correctness_failures=0` on synthetic inputs)
does not prove an integration: production QSA runs through a paged cache,
fused projections, quantized retired weights, MRoPE positions, and a
continuous-batching scheduler. The failure modes that matter — off-by-one
compression boundaries, wrong RoPE axis selection, stale cache rows,
selection ties, dtype rounding flipping borderline blocks — only appear in
the real pipeline. This harness exists to catch them stage by stage rather
than inferring health from end-task accuracy.

Two discrimination mechanisms make the comparisons sharp:

- Selection is compared against the fp32 reference both as exact sorted
  equality and as set overlap, and the score margin at the top-512 boundary
  is recorded — a small overlap loss with a tiny margin means borderline
  ties, not a logic bug.
- The same selection is additionally recomputed through fp16 and bf16
  round-trips of the reference inputs, measuring how much of any mismatch is
  inherent dtype sensitivity rather than implementation error.

## What the validation showed

Validation runs on the production integration (real Qwen4-class weights,
needle probes at long context) established the numerics stage by stage:

- exact top-k selection matches the independent fp32 reference with full
  512/512 block overlap — residual mismatches in borderline cases are
  explained by measured fp16/bf16 dtype sensitivity at small score margins,
  not logic errors;
- compression, expansion, and query stages match the reference within the
  production dtype path's rounding, with expansion exact on the token
  positions including the trailing partial-block causal tail;
- the sparse attention kernel output matches the reference attention over
  the selected positions to about 2e-4 relative L2, consistent with fp16
  storage rounding rather than a systematic error;
- the needle-block tracking verifies functional effectiveness end to end:
  whether the planted fact's blocks enter the top-512 selection, and at
  what rank, is reported per run alongside the model's completion.

The summary metrics the harness emits (worst rel L2 per stage, exact-match
fractions, mean overlap fractions, target-selection rate and ranks,
per-run breakdowns) are defined in `qsa_probe.py:summarize_events`.

## Usage shape

The probe runs a vLLM `LLM` instance in-process with controlled memory
settings, installs the hooks per layer, and writes a JSON report:

```sh
cd qsa/validation
python3 -m qsa_deep_validation.qsa_probe \
  --model /path/to/qwen4-model --artifact-dir artifacts \
  --json-out report.json --tokens 4096 16384 --decode-tokens 4
python3 -m unittest test_qsa_validation.py   # CPU-only unit tests
```

Relevant knobs: `--layers` (which attention layers to instrument),
`--sample-stride` (every Nth step is compared), `--production-quant-config`
(run against the w8a16_pascal quantized configuration rather than a plain
fp16 load).

## How it fits

This is the validation evidence for the QSA integration in
[dc740/vllm](https://github.com/dc740/vllm) branch `qwen4-moe-prefill-qsa`
(the unit tests directly exercise that branch's
`vllm/models/qwen4_exp/nvidia/ops/qsa_indexer` kernels). The kernel cost
numbers justifying sparse attention are on the `qsa-attention` branch; this
branch answers the orthogonal question of whether the integrated numerics
are right.

## Honest negatives

- The harness instruments decode and short generations; prefill-side sparse
  attention and MTP index reuse are not covered.
- Validation is per-layer sampling with a stride, not exhaustive per-step
  checking — a rare scheduler-corner corruption could escape it.
- fp16/bf16 dtype sensitivity is measured, not fixed: near-tie blocks can
  legitimately flip selection, and the right production answer to that is an
  accuracy-policy decision, not a kernel patch.
