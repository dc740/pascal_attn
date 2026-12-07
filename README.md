# pascal_attn — kernel research for Pascal P40 inference

Standalone CUDA kernel research and validation harnesses for LLM inference on
NVIDIA Pascal `sm_61` (compute capability 6.1), with the Tesla P40 as the
target card. Every kernel here is developed and validated standalone —
correctness against CPU or independent fp32 references, accuracy under
stress distributions and on real model weights, and measured performance —
before integration into the vLLM fork at
[github.com/dc740/vllm](https://github.com/dc740/vllm).

This is a research repository, not a library. There is no installable package
and no stable API. Numbers reported in the branch documentation are measured
on real hardware and include the negative results.

## Why Pascal needs its own kernels

The Tesla P40 (GP102) combines:

- 346 GB/s GDDR5 memory bandwidth
- 12 TFLOPS fp32
- 47 TOPS INT8 through the `dp4a` instruction — the one dense-arithmetic
  weapon the architecture has
- no tensor cores, no `cp.async`, no tensor-memory acceleration of any kind
- fp16 arithmetic at a small fraction of the fp32 rate, so fp16 is a storage
  format only and all floating-point math is fp32

Decode-phase inference is bandwidth-bound, so int8 weight storage buys close
to 2x on its own; prefill is compute-bound, and `dp4a` is the only path to
more arithmetic throughput than fp32 SIMT. Both facts shape every kernel in
this repository.

## Repository layout: the branches are the content

`main` carries no code. Each branch is a self-contained kernel development
and validation line, typically one standalone harness (CUDA + C++, no PyTorch
build step for the kernel itself) plus correctness/benchmark binaries and
measured results in the tree. The GEMM branches form one chronological line
of research; each milestone branch builds on the previous one.

| branch | contents | headline measured results |
|---|---|---|
| `dp4a-attention` | int8 KV-cache decode attention prototype, fp16 baseline, residual-query dp4a variants | accuracy-negative: per-token symmetric int8 KV not safe on stress distributions; 1.33-1.43x at 64k for the accuracy-viable variant; not integrated |
| `dp4a-gemm` | first W8A8 `dp4a` decode GEMV/GEMM harness, synthetic-distribution validation | bandwidth-bound batch-1, ~2x over fp16 at 296-310 GB/s; residual-int8 activation scheme |
| `real-model-accuracy` | milestone: W8A16 dequantize kernel + validation on real Qwen3-4B weights and teacher-forced end-to-end quality gates | group-16 W8A16 costs about +0.08% WikiText-2 perplexity; no catastrophic compounding across 36 layers |
| `w8a16-converter` | offline checkpoint converter writing prequantized int8+scales checkpoints | bit-exact contract with the vLLM on-load quantization path; halves checkpoint size and load-time work |
| `w8a16-gemm` | the decode GEMM line tip: W8A8 + W8A16 harness, plus prefill W8A8 feasibility study on a real hybrid model | W8A16 272-310 GB/s at batch 1, ship verdict for decode batch 1-4; CUTLASS sm61 tiled dp4a core probe 22-24 TOPS |
| `prefill-int8-gemm` | production-shaped tiled grouped W8A8 prefill GEMM with epilogue and quantizer | 19-21 TOPS core, 14-16 TOPS all-inclusive vs 5.9 effective fp16 TFLOP/s production baseline; epilogue regression documented |
| `gdn-recurrence` | Gated DeltaNet decode recurrence (Qwen3.5/Qwen4 hybrid linear attention) | opt_r4 15.5x/16.8x over naive cache-best, fp16 state ~1.9x over fp32 state in rotation; validated against exact recurrence |
| `gdn-chunked-prefill` | adds the chunked WY-representation prefill scan | real but modest ~1.3x over sequential decode recurrence at long lengths; large workspace documented as the integration blocker |
| `qsa-attention` | Qwen Sparse Attention decode harness: indexer, exact top-k block selection, expansion, sparse attention | 13.0x over dense at 256k context per layer; crossover against dense between 4k and 8k |
| `qsa-deep-validation` | adds a stage-by-stage validation harness instrumenting a live vLLM worker against an independent fp32 reference | indexer compression/selection/expansion numerics proven stage by stage on real weights |

## Integration into vLLM

Kernels graduate from this repository into branches of
[github.com/dc740/vllm](https://github.com/dc740/vllm). The mapping as it
stands:

| research branch | consumed in vLLM branch | integration artifact |
|---|---|---|
| `w8a16-gemm` | `w8a16-linear-prototype` | `csrc/pascal/w8a16_gemm.cu` decode linear kernel, batch 1-8 |
| `w8a16-converter` | `w8a16-prequantized-checkpoint` | prequantized int8 checkpoint loading, `w8a16_pascal` quant method |
| `prefill-int8-gemm` | `prefill-int8-gemm` | `csrc/pascal/w8a8_prefill_gemm.cu` grouped dp4a prefill GEMM |
| `gdn-recurrence` | `pascal-gdn-integration` | `csrc/pascal/gdn_decode.cu` replacing the Triton FLA decode recurrence on pre-sm70 |
| `qsa-attention` / `qsa-deep-validation` | `qwen4-moe-prefill-qsa` | QSA indexer/selection/attention ops under `vllm/models/qwen4_exp` |

The `pascal-production` vLLM branch is where the validated pieces are
combined for deployment. `dp4a-attention` is intentionally not integrated:
its own accuracy measurements argue against per-token symmetric int8 KV, and
the sparse-attention direction (fewer tokens read) superseded the
quantized-KV direction (fewer bytes per token) for long-context decode.

## Build idioms shared by all harnesses

- CUDA 12.x `nvcc`, `-arch=sm_61`. Newer toolkits that dropped sm_61 cannot
  build these kernels.
- CUDA runtime (and cuBLAS where used) statically linked, so binaries built
  in a devel container run on hosts with only the NVIDIA driver.
- No PyTorch or Python dependency for the CUDA harnesses themselves; the
  Python utilities (quality simulation, converter, deep validation) are
  CPU-or-torch-level validation tools, not kernel build steps.

See each branch's own README for exact build, validation, and measurement
documentation.
