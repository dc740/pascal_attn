#pragma once

#include "pascal_attn.h"

#include <cstddef>
#include <cstdint>
#include <vector>

enum class dist_kind {
    normal,
    outlier_channels,
    offset_channels,
    adversarial_key,
};

void generate_data(
    std::vector<float>& q,
    std::vector<float>& k,
    std::vector<float>& v,
    const pa_shape& shape,
    dist_kind kind,
    uint32_t seed);

void quantize_symmetric_rows(
    const float* src,
    int8_t* dst,
    float* scales,
    size_t rows,
    int dim);

void quantize_half_rows(
    const float* src,
    __half* dst,
    size_t rows,
    int dim);

void dequantize_symmetric_rows(
    const int8_t* src,
    const float* scales,
    float* dst,
    size_t rows,
    int dim);

void dequantize_half_rows(
    const __half* src,
    float* dst,
    size_t rows,
    int dim);

void reconstruct_query_rows(
    const float* q_fp32,
    const int8_t* q0,
    const int8_t* q1,
    const float* scale0,
    const float* scale1,
    float* dst,
    size_t rows,
    int dim,
    pa_qmode mode);

void reference_attention(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    const pa_shape& shape,
    float softmax_scale);

struct compare_result {
    double max_abs;
    double rmse;
    double rel_l2;
    double max_rel;
};

compare_result compare_vectors(
    const float* test,
    const float* ref,
    size_t n);

struct softmax_error {
    double max_logit_abs;
    double max_prob_abs;
    double mean_prob_l1;
    double max_kl;
};

softmax_error compare_attention_distributions(
    const float* q_ref,
    const float* k_ref,
    const float* v_ref,
    const float* q_test,
    const float* k_test,
    const float* v_test,
    const pa_shape& shape,
    float softmax_scale);
