#include "harness_common.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

uint32_t next_u32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

float uniform01(uint32_t& state) {
    return (float) ((next_u32(state) >> 8) * (1.0 / 16777216.0));
}

static float normal01(uint32_t& state) {
    const float u1 = std::max(uniform01(state), 1.0e-7f);
    const float u2 = uniform01(state);
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
}

void fill_random(std::vector<float>& x, uint32_t seed, qsa_dist dist) {
    uint32_t state = seed ? seed : 1;
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = normal01(state);
    }
    if (dist == qsa_dist::outlier_channels) {
        for (size_t i = 0; i < x.size(); ++i) {
            const size_t channel = i & 255;
            if ((channel % 61) == 0) {
                x[i] *= 8.0f + (float) (channel % 5);
            } else if ((channel % 17) == 0) {
                x[i] *= 2.5f;
            }
        }
    } else if (dist == qsa_dist::adversarial_key) {
        for (size_t i = 0; i < x.size(); ++i) {
            if ((i & 511) == 0) {
                x[i] += 2.0f;
            }
        }
    }
}

void quantize_half(const std::vector<float>& src, std::vector<__half>& dst) {
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = __float2half(src[i]);
    }
}

void dequantize_half(const std::vector<__half>& src, std::vector<float>& dst) {
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = __half2float(src[i]);
    }
}

compare_result compare_vectors(const float* test, const float* ref, size_t n) {
    compare_result r{0.0, 0.0, 0.0, 0.0};
    double se = 0.0;
    double sr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = test[i];
        const double b = ref[i];
        const double d = a - b;
        const double ad = std::abs(d);
        const double ab = std::abs(b);
        r.max_abs = std::max(r.max_abs, ad);
        if (ab > 1.0e-8) {
            r.max_rel = std::max(r.max_rel, ad / ab);
        }
        se += d * d;
        sr += b * b;
    }
    r.rmse = n ? std::sqrt(se / (double) n) : 0.0;
    r.rel_l2 = sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
    return r;
}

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
    float softmax_scale) {
    const int group = q_heads / kv_heads;
    std::vector<float> scores(count);
    for (int qh = 0; qh < q_heads; ++qh) {
        const int kvh = qh / group;
        int valid = 0;
        float max_score = -3.0e38f;
        for (int i = 0; i < count; ++i) {
            const int logical = indices ? indices[i] : i;
            if (logical < 0) {
                continue;
            }
            const int row = logical & (rows - 1);
            const float* kr = k + ((size_t) kvh * rows + row) * dim;
            const float* qr = q + (size_t) qh * dim;
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d) {
                dot += qr[d] * kr[d];
            }
            scores[valid++] = dot * softmax_scale;
            max_score = std::max(max_score, scores[valid - 1]);
        }
        float denom = 0.0f;
        for (int i = 0; i < valid; ++i) {
            scores[i] = std::exp(scores[i] - max_score);
            denom += scores[i];
        }
        for (int d = 0; d < dim; ++d) {
            double acc = 0.0;
            int j = 0;
            for (int i = 0; i < count; ++i) {
                const int logical = indices ? indices[i] : i;
                if (logical < 0) {
                    continue;
                }
                const int row = logical & (rows - 1);
                acc += (double) scores[j++] * v[((size_t) kvh * rows + row) * dim + d];
            }
            float o = denom > 0.0f ? (float) (acc / denom) : 0.0f;
            if (gate) {
                const float g = gate[(size_t) qh * dim + d];
                o *= 1.0f / (1.0f + std::exp(-g));
            }
            out[(size_t) qh * dim + d] = o;
        }
    }
}

void reference_indexer_project(
    const float* hidden,
    const float* weight,
    float* projection,
    int hidden_size,
    int output_width) {
    for (int o = 0; o < output_width; ++o) {
        double acc = 0.0;
        for (int i = 0; i < hidden_size; ++i) {
            acc += (double) weight[(size_t) o * hidden_size + i] * hidden[i];
        }
        projection[o] = (float) acc;
    }
}

void reference_gemma_rmsnorm_rope(
    const float* input,
    const float* norm_weight,
    float* output,
    int rows,
    int dim,
    int rotary_dim,
    const int* positions,
    float rope_base,
    float eps) {
    const int half_rot = rotary_dim / 2;
    for (int row = 0; row < rows; ++row) {
        const float* x = input + (size_t) row * dim;
        float* y = output + (size_t) row * dim;
        double ss = 0.0;
        for (int i = 0; i < dim; ++i) {
            ss += (double) x[i] * x[i];
        }
        const float inv = (float) (1.0 / std::sqrt(ss / dim + eps));
        std::vector<float> normalized(dim);
        for (int i = 0; i < dim; ++i) {
            normalized[i] = x[i] * inv * (1.0f + norm_weight[i]);
        }
        const double pos = positions ? (double) positions[row] : 0.0;
        for (int i = 0; i < half_rot; ++i) {
            const double angle = pos * std::pow((double) rope_base, -2.0 * i / rotary_dim);
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            const float x0 = normalized[i];
            const float x1 = normalized[i + half_rot];
            y[i] = (float) (x0 * c - x1 * s);
            y[i + half_rot] = (float) (x1 * c + x0 * s);
        }
        for (int i = rotary_dim; i < dim; ++i) {
            y[i] = normalized[i];
        }
    }
}

void reference_compress_key(
    const float* raw_group,
    const float* norm_weight,
    float* output,
    int compress_ratio,
    int dim,
    int rotary_dim,
    int first_position,
    float rope_base,
    float eps) {
    std::vector<float> mean(dim, 0.0f);
    for (int r = 0; r < compress_ratio; ++r) {
        for (int i = 0; i < dim; ++i) {
            mean[i] += raw_group[(size_t) r * dim + i];
        }
    }
    for (int i = 0; i < dim; ++i) {
        mean[i] /= (float) compress_ratio;
    }
    reference_gemma_rmsnorm_rope(mean.data(), norm_weight, output, 1, dim,
                                 rotary_dim, &first_position, rope_base, eps);
}

void reference_indexer_scores(
    const float* q,
    const float* keys,
    float* logits,
    int blocks,
    int heads,
    int dim) {
    for (int b = 0; b < blocks; ++b) {
        float total = 0.0f;
        for (int h = 0; h < heads; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d) {
                dot += q[(size_t) h * dim + d] * keys[(size_t) b * dim + d];
            }
            total += std::max(dot, 0.0f);
        }
        logits[b] = total;
    }
}

std::vector<int> reference_topk_indices(const float* logits, int n, int k) {
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [logits](int a, int b) {
        if (logits[a] != logits[b]) {
            return logits[a] > logits[b];
        }
        return a < b;
    });
    const int width = std::min(n, k);
    std::vector<int> out(k, -1);
    for (int i = 0; i < width; ++i) {
        out[i] = order[i];
    }
    return out;
}

void reference_expand_selection(
    const int* block_indices,
    int visible_blocks,
    int query_position,
    int compress_ratio,
    int token_topk,
    int* output,
    int* valid_count) {
    const int block_topk = token_topk / compress_ratio;
    const int output_width = token_topk + compress_ratio - 1;
    const int complete_blocks = std::min(visible_blocks, block_topk);
    const int expanded_count = complete_blocks * compress_ratio;
    const int visible_tokens = query_position + 1;
    const int tail_start = (visible_tokens / compress_ratio) * compress_ratio;
    const int tail_count = visible_tokens - tail_start;
    for (int c = 0; c < output_width; ++c) {
        int token = -1;
        if (c < expanded_count) {
            const int rank = c / compress_ratio;
            const int off = c % compress_ratio;
            const int block = block_indices[rank];
            if (block >= 0) {
                token = block * compress_ratio + off;
            }
        } else {
            const int tail_offset = c - expanded_count;
            if (tail_offset < tail_count && tail_offset < compress_ratio - 1) {
                token = tail_start + tail_offset;
            }
        }
        output[c] = token;
    }
    *valid_count = expanded_count + tail_count;
}

std::vector<int> sorted_nonnegative(const std::vector<int>& x) {
    std::vector<int> out;
    out.reserve(x.size());
    for (int v : x) {
        if (v >= 0) {
            out.push_back(v);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

bool same_integer_set(const std::vector<int>& a, const std::vector<int>& b) {
    return sorted_nonnegative(a) == sorted_nonnegative(b);
}
