#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

struct gdn_shape {
    int key_heads;
    int value_heads;
    int head_k_dim;
    int head_v_dim;
};

enum gdn_state_dtype {
    GDN_STATE_F32 = 0,
    GDN_STATE_F16 = 1,
};

enum gdn_kv_map {
    // HF/vLLM grouped value attention: value heads 2*i and 2*i+1 use key head i
    // for the Qwen4 ratio of two value heads per key head.
    GDN_KV_CONSECUTIVE = 0,
    // Tiled-repeat expansion: key_head = value_head % key_heads. Keep this
    // explicit because runtimes have not all used the same broadcast order.
    GDN_KV_MODULO = 1,
};

enum gdn_impl {
    GDN_IMPL_NAIVE = 0,
    GDN_IMPL_OPT_R1 = 1,
    GDN_IMPL_OPT_R2 = 2,
    GDN_IMPL_OPT_R4 = 3,
};

bool gdn_shape_supported(const gdn_shape& shape);
std::size_t gdn_state_elements(const gdn_shape& shape);
std::size_t gdn_state_bytes(const gdn_shape& shape, gdn_state_dtype dtype);
std::size_t gdn_output_elements(const gdn_shape& shape);
std::size_t gdn_qk_elements(const gdn_shape& shape);
std::size_t gdn_gate_elements(const gdn_shape& shape);

const char* gdn_impl_name(gdn_impl impl);
const char* gdn_state_dtype_name(gdn_state_dtype dtype);
const char* gdn_kv_map_name(gdn_kv_map map);

// One decode token. q and k are [key_heads][head_k_dim] fp16, v is
// [value_heads][head_v_dim] fp16, and a/b are [value_heads] fp16.
// A_log and dt_bias are [value_heads] fp32. state is
// [value_heads][head_v_dim][head_k_dim] in the selected storage type.
// out is fp32 [value_heads][head_v_dim].
void gdn_decode_step(const __half* q,
                     const __half* k,
                     const __half* v,
                     const __half* a,
                     const __half* b,
                     const float* A_log,
                     const float* dt_bias,
                     void* state,
                     float* out,
                     const gdn_shape& shape,
                     gdn_state_dtype state_dtype,
                     gdn_kv_map kv_map,
                     gdn_impl impl,
                     cudaStream_t stream);

// Run a token-major input sequence through one-token decode launches. Arrays use
// token stride key_heads*head_k_dim, value_heads*head_v_dim, or value_heads.
void gdn_decode_sequence(const __half* q,
                         const __half* k,
                         const __half* v,
                         const __half* a,
                         const __half* b,
                         const float* A_log,
                         const float* dt_bias,
                         void* state,
                         float* out,
                         const gdn_shape& shape,
                         int steps,
                         gdn_state_dtype state_dtype,
                         gdn_kv_map kv_map,
                         gdn_impl impl,
                         cudaStream_t stream);

// Chunked prefill scan. chunk_size must be 64, 128, or 256. The scan keeps all
// arithmetic in fp32. state may use fp16 storage at the input/output boundary,
// but unlike the decode recurrence it does not round the state after every
// token inside the scan. workspace must be device memory of at least
// gdn_prefill_workspace_bytes(). Arrays use the same token-major layout as
// gdn_decode_sequence and out receives every token in fp32.
std::size_t gdn_prefill_workspace_bytes(const gdn_shape& shape,
                                        int steps,
                                        int chunk_size);

void gdn_prefill_chunked(const __half* q,
                         const __half* k,
                         const __half* v,
                         const __half* a,
                         const __half* b,
                         const float* A_log,
                         const float* dt_bias,
                         void* state,
                         float* out,
                         const gdn_shape& shape,
                         int steps,
                         int chunk_size,
                         gdn_state_dtype state_dtype,
                         gdn_kv_map kv_map,
                         void* workspace,
                         std::size_t workspace_bytes,
                         cudaStream_t stream);
