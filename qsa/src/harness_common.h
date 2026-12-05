#pragma once

#include "pascal_qsa.h"

#include <cstddef>
#include <cstdint>
#include <vector>

enum class qsa_dist {
    normal,
    outlier_channels,
    adversarial_key,
};

struct compare_result {
    double max_abs;
    double rmse;
    double rel_l2;
    double max_rel;
};

void fill_random(std::vector<float>& x, uint32_t seed, qsa_dist dist = qsa_dist::normal);
void quantize_half(const std::vector<float>& src, std::vector<__half>& dst);
void dequantize_half(const std::vector<__half>& src, std::vector<float>& dst);
compare_result compare_vectors(const float* test, const float* ref, size_t n);

// CPU fp32 references. k/v use [kv_heads][rows][dim]. When indices is null,
// positions 0..count-1 are used. token_to_row applies the same power-of-two
// physical-row wrap as the CUDA kernel.
void reference_attention_fp32(
    const float* q,
    const float* k,
    const float* v,
    const float* gate,
    const int* indices,
    int count,
    float* out,
    int q_heads,
    int kv_heads,
    int rows,
    int dim,
    float softmax_scale);

void reference_indexer_project(
    const float* hidden,
    const float* weight,
    float* projection,
    int hidden_size,
    int output_width);

void reference_gemma_rmsnorm_rope(
    const float* input,
    const float* norm_weight,
    float* output,
    int rows,
    int dim,
    int rotary_dim,
    const int* positions,
    float rope_base,
    float eps);

void reference_compress_key(
    const float* raw_group,
    const float* norm_weight,
    float* output,
    int compress_ratio,
    int dim,
    int rotary_dim,
    int first_position,
    float rope_base,
    float eps);

void reference_indexer_scores(
    const float* q,
    const float* keys,
    float* logits,
    int blocks,
    int heads,
    int dim);

std::vector<int> reference_topk_indices(const float* logits, int n, int k);

void reference_expand_selection(
    const int* block_indices,
    int visible_blocks,
    int query_position,
    int compress_ratio,
    int token_topk,
    int* output,
    int* valid_count);

std::vector<int> sorted_nonnegative(const std::vector<int>& x);
bool same_integer_set(const std::vector<int>& a, const std::vector<int>& b);
uint32_t next_u32(uint32_t& state);
float uniform01(uint32_t& state);
