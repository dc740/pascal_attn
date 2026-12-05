#pragma once

#include "gdn_kernel.h"

#include <cstddef>
#include <cstdint>
#include <vector>

struct compare_result {
    double max_abs;
    double rel_l2;
    double max_rel;
    double rms_abs;
    int finite_failures;
};

enum class input_dist {
    random,
    repeated_key,
    outlier,
    weak_decay,
    tiny_qk,
};

const char* input_dist_name(input_dist dist);

struct input_case {
    gdn_shape shape;
    int steps;
    std::vector<__half> q;
    std::vector<__half> k;
    std::vector<__half> v;
    std::vector<__half> a;
    std::vector<__half> b;
    std::vector<float> A_log;
    std::vector<float> dt_bias;
    std::vector<float> initial_state;
};

input_case generate_input_case(const gdn_shape& shape,
                               int steps,
                               input_dist dist,
                               uint32_t seed);

// CPU fp32 reference. Inputs are the exact values represented by the fp16
// arrays. State arithmetic is fp32. The fp16-state variant rounds the state
// back to fp16 after every token, matching decode-time fp16 storage.
void reference_sequence_fp32_state(const input_case& input,
                                   gdn_kv_map kv_map,
                                   std::vector<float>& final_state,
                                   std::vector<float>& outputs);

void reference_sequence_fp16_state(const input_case& input,
                                   gdn_kv_map kv_map,
                                   std::vector<float>& final_state,
                                   std::vector<float>& outputs);

compare_result compare_vectors(const float* got, const float* ref, std::size_t n);
compare_result compare_vectors(const std::vector<float>& got, const std::vector<float>& ref);

std::vector<float> half_vector_to_float(const std::vector<__half>& src);
std::vector<__half> float_vector_to_half(const std::vector<float>& src);
