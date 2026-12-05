#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

// Decode-only Qwen Sparse Attention research interface for one query token.
// Main-attention layouts are contiguous row-major:
//   q/gate/out: [q_heads][head_dim]
//   k/v:        [kv_heads][cache_rows][head_dim]
//   indices:    [selection_width], logical token ids, invalid entries are -1
// cache_rows must be a power of two. Benchmarks may use it as a ring when the
// logical sequence is larger; correctness tests size it to the full sequence.

struct qsa_attention_shape {
    int q_heads;
    int kv_heads;
    int head_dim;
    int seq_len;
    int cache_rows;
    int items;       // dense seq_len, or sparse valid index count
    int chunks;
    int chunk_items;
};

struct qsa_model_dims {
    int hidden_size = 2048;
    int q_heads = 16;
    int kv_heads = 2;
    int head_dim = 256;
    int indexer_heads = 4;
    int indexer_kv_heads = 1;
    int indexer_dim = 128;
    int indexer_rotary_dim = 64;
    int compress_ratio = 4;
    int token_topk = 2048;
    int projection_width = 640;  // (4 + 1) * 128
};

constexpr int qsa_output_width(int token_topk, int compress_ratio) {
    return token_topk + compress_ratio - 1;
}

int qsa_choose_chunk_items(int items, int chunks);
size_t qsa_partial_floats(int q_heads, int chunks, int head_dim);
int qsa_next_power_of_two(int x);

void qsa_attention_fp16(
    const __half* q,
    const __half* k,
    const __half* v,
    const __half* gate,
    const int* indices,
    float* partials,
    float* out,
    const qsa_attention_shape& shape,
    float softmax_scale,
    bool sparse,
    int q_tile,
    cudaStream_t stream);

void qsa_indexer_project_fp16(
    const __half* hidden,
    const __half* weight,
    float* projection,
    int hidden_size,
    int output_width,
    cudaStream_t stream);

// One small decode-time prepare kernel. raw_group is [compress_ratio][dim]
// and contains the complete raw-key group when write_compressed is true.
// It is a reference cache-update path, not a production circular-cache walker.
void qsa_indexer_prepare(
    const float* projection_qk,
    const float* raw_group,
    const float* q_norm_weight,
    const float* k_norm_weight,
    __half* q_out,
    __half* compressed_key,
    int position,
    bool write_compressed,
    int indexer_heads,
    int dim,
    int rotary_dim,
    int compress_ratio,
    float rope_base,
    float eps,
    cudaStream_t stream);

void qsa_indexer_score_fp16(
    const __half* q,
    const __half* compressed_keys,
    float* logits,
    int blocks,
    int indexer_heads,
    int dim,
    int rows_per_warp,
    cudaStream_t stream);

// Selects k largest non-negative fp32 logits. The output order is unspecified;
// ties are valid but not resolved in index order. out has exactly k columns.
void qsa_topk_radix(
    const float* logits,
    int n,
    int k,
    int* out,
    cudaStream_t stream);

// Expands selected compressed blocks for one decode row. output has
// token_topk + compress_ratio - 1 entries. valid_count is one int.
void qsa_expand_selection(
    const int* block_indices,
    int visible_blocks,
    int query_position,
    int compress_ratio,
    int token_topk,
    int* output,
    int* valid_count,
    cudaStream_t stream);
