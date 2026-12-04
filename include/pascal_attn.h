#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// Decode-only attention for one query token per batch/head.
// Layouts are contiguous row-major:
//   q:  [batch][q_heads][head_dim]
//   kv: [batch][kv_heads][seq_len][head_dim]
//   kv scales: [batch][kv_heads][seq_len]
//   out: [batch][q_heads][head_dim]
//
// Partial layout is [batch][q_heads][chunks_per_head][head_dim + 2].
// The last two floats in each partial row are the online-softmax max and sum.
// head_dim must be 64 or 128. q_heads must be an integer multiple of kv_heads.

struct pa_shape {
    int batch;
    int q_heads;
    int kv_heads;
    int seq_len;
    int head_dim;
};

enum pa_qmode {
    PA_Q_FP32 = 0,       // int8 K/V, fp32 query arithmetic
    PA_Q8 = 1,           // int8 query, one dp4a pass
    PA_Q8_RESIDUAL = 2,  // int8 query plus int8 residual, two dp4a passes
};

int pa_choose_chunk_tokens(int seq_len, int q_heads, int head_dim, int device);
int pa_chunks_per_head(int seq_len, int chunk_tokens);
size_t pa_partial_floats(const pa_shape& shape, int chunks_per_head);

void pa_quantize_query(
    const float* q,
    int8_t* q0,
    int8_t* q1,
    float* scale0,
    float* scale1,
    int batch,
    int q_heads,
    int head_dim,
    bool residual,
    cudaStream_t stream);

void pa_attention_int8(
    const float* q,
    const int8_t* k,
    const int8_t* v,
    const float* k_scale,
    const float* v_scale,
    int8_t* q0,
    int8_t* q1,
    float* q_scale0,
    float* q_scale1,
    float* partials,
    float* out,
    const pa_shape& shape,
    float softmax_scale,
    pa_qmode qmode,
    int chunk_tokens,
    int q_tile,
    cudaStream_t stream);

void pa_attention_fp16(
    const __half* q,
    const __half* k,
    const __half* v,
    float* partials,
    float* out,
    const pa_shape& shape,
    float softmax_scale,
    int chunk_tokens,
    int q_tile,
    cudaStream_t stream);
