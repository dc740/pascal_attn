# w8a16-converter — offline W8A16 checkpoint converter

This branch adds the offline checkpoint converter for the `w8a16_pascal`
format: a Python tool that rewrites an HF safetensors checkpoint into a
prequantized int8+scales checkpoint, so the serving engine never pays the
load-time quantization pass or carries the fp16 weights. It builds on the
`real-model-accuracy` milestone of the GEMM research line (the decode harness
is in `gemm/`, documented in [`gemm/README.md`](gemm/README.md)).

## What is here

- `convert/convert_w8a16.py` — the converter. CPU-only, streaming row chunks,
  no calibration data.
- `convert/test_convert_w8a16.py` — unit tests: quantization contract,
  fp16-input rounding rule, tensor selection, end-to-end checkpoint format,
  metadata validation.

## Why it exists

The first vLLM integration quantized weights on load: one absmax+scale pass
per matrix during `process_weights_after_loading`, with the fp16 matrix
retained as a prefill fallback. That costs load time and memory. An offline
converter halves checkpoint size, removes the load-time pass entirely, and —
because the quantization contract is bit-exact — produces a serving artifact
whose numerics are identical to the on-load path rather than approximately
similar.

## The format contract

The output keeps the original unfused HF checkpoint layout. Each selected
fp16/bf16 `*.weight` projection matrix (q/k/v/o, gate/up/down, plus
already-fused variants) is replaced by:

- `*.weight_int8` — row-major contiguous int8 `[N, kpad]`, where `kpad` is K
  zero-padded to a multiple of 512;
- `*.weight_scales` — fp32 `[N, kpad/G]` for group size G (default 16;
  supported 0/16/32/64/128/256/512, 0 meaning one scale per row).

Quantization is symmetric, round-to-nearest, clamped to +/-127, scale
`absmax/127` per output row per input group. Every other tensor is copied in
fp16, so embeddings and `lm_head` keep the validated fp16 behavior.
`config.json` declares `quant_method: w8a16_pascal`, `checkpoint_format:
int8`, format version 1, and the fixed layout metadata; the loader rejects
missing or inconsistent metadata.

Two details exist purely for bit-exactness and should not be "cleaned up":

- The input is rounded to fp16 before scaling, because the runtime on-load
  path quantizes the loaded fp16 parameter, not the original bf16/fp32
  checkpoint value.
- The scale computation uses an exact reciprocal-multiply spelling; scalar
  division can round differently.

Row-wise scales make later splitting or concatenation of fused projections
exact, so the converter can stay layout-faithful while the engine fuses.

## Usage

```sh
python3 convert/convert_w8a16.py /path/to/fp16-checkpoint /path/to/output \
  --group-size 16
python3 -m unittest test_convert_w8a16.py   # from convert/
```

`--include-regex` extends the projection-name selection for checkpoints with
nonstandard module names. The output directory must be empty; already
quantized inputs are rejected.

## Validation

The bit-exactness claim is validated end-to-end in the consuming vLLM branch
[dc740/vllm](https://github.com/dc740/vllm) `w8a16-prequantized-checkpoint`:
on Qwen3-4B-Instruct-2507, all 144 fused LinearBase int8/scale pairs from the
converted checkpoint are SHA256-identical to the on-load quantized model, and
greedy generations plus prompt/output top-5 logprobs are exactly identical
(max difference 0.0). The practical effect measured there: model weight
loading drops from 12.39 GiB to 5.12 GiB and from about 4.5 s to 1.4 s after
page-cache warmup, with decode unchanged at about 48 tok/s (run-to-run noise
versus on-load).

## How it fits

The converter produces the checkpoint format consumed by both vLLM decode
integration branches (`w8a16-linear-prototype` on-load mode auto-detects
prequantized checkpoints too) and the `prefill-int8-gemm` branch — the W8A8
prefill GEMM reuses the same int8 `[N, kpad]` + fp32 scales format at group
64 exactly, so one converted checkpoint serves both decode and prefill
kernels. Note the group-size implication: a group-16 checkpoint is the
decode-quality default, while the dp4a prefill path requires group 64.

## Honest negatives

- The converter is offline weight repacking only; it does not solve
  activation quantization (W8A16 has none — that is the point of the format).
- Quality of vision-tower and MTP weights in hybrid/multimodal checkpoints
  is unvalidated; they are quantized for format uniformity but unused in
  text-only serving.
- No calibration, clipping, or mixed-precision fallback is applied. The
  format is symmetric per-group int8 or nothing; models whose weights do not
  fit that envelope need a different answer.
