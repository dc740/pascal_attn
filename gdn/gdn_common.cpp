#include "gdn_common.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace {

float host_softplus(float x) {
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

float host_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

int host_key_head_for(int hv, int hk, int hv_count, gdn_kv_map map) {
    if (map == GDN_KV_MODULO) {
        return hv % hk;
    }
    return hv / (hv_count / hk);
}

template <bool ROUND_STATE_FP16>
void reference_sequence_impl(const input_case& input,
                             gdn_kv_map kv_map,
                             std::vector<float>& final_state,
                             std::vector<float>& outputs) {
    const gdn_shape& shape = input.shape;
    const int hk = shape.key_heads;
    const int hv_count = shape.value_heads;
    const int K = shape.head_k_dim;
    const int V = shape.head_v_dim;
    const std::size_t qk_stride = (std::size_t) hk * K;
    const std::size_t v_stride = (std::size_t) hv_count * V;
    const std::size_t gate_stride = (std::size_t) hv_count;
    const float scale = 1.0f / std::sqrt((float) K);

    std::vector<float> state(input.initial_state);
    if (ROUND_STATE_FP16) {
        for (float& x : state) {
            x = __half2float(__float2half(x));
        }
    }
    outputs.assign((std::size_t) input.steps * v_stride, 0.0f);

    std::vector<float> qn(qk_stride);
    std::vector<float> kn(qk_stride);
    std::vector<float> row(K);

    for (int t = 0; t < input.steps; ++t) {
        const __half* qin = input.q.data() + t * qk_stride;
        const __half* kin = input.k.data() + t * qk_stride;
        const __half* vin = input.v.data() + t * v_stride;
        const __half* ain = input.a.data() + t * gate_stride;
        const __half* bin = input.b.data() + t * gate_stride;

        for (int h = 0; h < hk; ++h) {
            float qss = 0.0f;
            float kss = 0.0f;
            for (int i = 0; i < K; ++i) {
                const float qx = __half2float(qin[h * K + i]);
                const float kx = __half2float(kin[h * K + i]);
                qn[h * K + i] = qx;
                kn[h * K + i] = kx;
                qss += qx * qx;
                kss += kx * kx;
            }
            const float qscale = (1.0f / std::sqrt(qss + 1.0e-6f)) * scale;
            const float kscale = 1.0f / std::sqrt(kss + 1.0e-6f);
            for (int i = 0; i < K; ++i) {
                qn[h * K + i] *= qscale;
                kn[h * K + i] *= kscale;
            }
        }

        for (int hv = 0; hv < hv_count; ++hv) {
            const int kh = host_key_head_for(hv, hk, hv_count, kv_map);
            const float x = __half2float(ain[hv]) + input.dt_bias[hv];
            const float g = -std::exp(input.A_log[hv]) * host_softplus(x);
            const float alpha = std::exp(g);
            const float beta = host_sigmoid(__half2float(bin[hv]));
            const float* qh = qn.data() + kh * K;
            const float* kh_ptr = kn.data() + kh * K;

            for (int row_index = 0; row_index < V; ++row_index) {
                float* state_row = state.data() + ((std::size_t) hv * V + row_index) * K;
                float kv = 0.0f;
                for (int i = 0; i < K; ++i) {
                    row[i] = alpha * state_row[i];
                    kv += row[i] * kh_ptr[i];
                }
                const float value = __half2float(vin[hv * V + row_index]);
                const float delta = (value - kv) * beta;
                float output = 0.0f;
                for (int i = 0; i < K; ++i) {
                    row[i] += kh_ptr[i] * delta;
                    output += row[i] * qh[i];
                }
                outputs[t * v_stride + hv * V + row_index] = output;
                for (int i = 0; i < K; ++i) {
                    state_row[i] = ROUND_STATE_FP16 ? __half2float(__float2half(row[i])) : row[i];
                }
            }
        }
    }
    final_state = std::move(state);
}

} // namespace

const char* input_dist_name(input_dist dist) {
    switch (dist) {
        case input_dist::random: return "random";
        case input_dist::repeated_key: return "repeated_key";
        case input_dist::outlier: return "outlier";
        case input_dist::weak_decay: return "weak_decay";
        case input_dist::tiny_qk: return "tiny_qk";
    }
    return "unknown";
}

input_case generate_input_case(const gdn_shape& shape,
                               int steps,
                               input_dist dist,
                               uint32_t seed) {
    input_case input;
    input.shape = shape;
    input.steps = steps;
    const std::size_t qkn = (std::size_t) steps * shape.key_heads * shape.head_k_dim;
    const std::size_t vn = (std::size_t) steps * shape.value_heads * shape.head_v_dim;
    const std::size_t gn = (std::size_t) steps * shape.value_heads;
    input.q.resize(qkn);
    input.k.resize(qkn);
    input.v.resize(vn);
    input.a.resize(gn);
    input.b.resize(gn);
    input.A_log.resize(shape.value_heads);
    input.dt_bias.resize(shape.value_heads);
    input.initial_state.resize(gdn_state_elements(shape));

    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);

    const int hk = shape.key_heads;
    const int K = shape.head_k_dim;
    std::vector<float> base_key((std::size_t) hk * K, 0.0f);
    for (float& x : base_key) {
        x = normal(rng);
    }

    for (std::size_t idx = 0; idx < qkn; ++idx) {
        const int i = (int) (idx % K);
        const int h = (int) ((idx / K) % hk);
        float qx = normal(rng);
        float kx = normal(rng);
        if (dist == input_dist::repeated_key) {
            kx = base_key[h * K + i] + 0.02f * normal(rng);
        } else if (dist == input_dist::outlier) {
            if ((idx % 61) == 0) {
                qx *= 8.0f;
                kx *= 8.0f;
            } else {
                qx *= 0.35f;
                kx *= 0.35f;
            }
        } else if (dist == input_dist::tiny_qk) {
            qx *= 1.0e-5f;
            kx *= 1.0e-5f;
        }
        input.q[idx] = __float2half(qx);
        input.k[idx] = __float2half(kx);
    }

    for (std::size_t idx = 0; idx < vn; ++idx) {
        float x = normal(rng);
        if (dist == input_dist::outlier) {
            x *= 0.4f;
            if ((idx % 4096) < 128) {
                x *= 5.0f;
            }
        }
        input.v[idx] = __float2half(x);
    }

    for (std::size_t idx = 0; idx < gn; ++idx) {
        float av = -3.0f + 4.0f * unit(rng);
        float bv = -3.0f + 6.0f * unit(rng);
        if (dist == input_dist::weak_decay) {
            av = -6.0f + 3.0f * unit(rng);
            bv = 0.5f + 4.0f * unit(rng);
        } else if (dist == input_dist::repeated_key) {
            av = -4.5f + 3.5f * unit(rng);
            bv = -1.0f + 4.0f * unit(rng);
        }
        input.a[idx] = __float2half(av);
        input.b[idx] = __float2half(bv);
    }

    for (int hv = 0; hv < shape.value_heads; ++hv) {
        // HF initializes A in roughly [0.01, 16]. Keep the same mechanism but
        // weight the distribution toward the slower decays that stress state drift.
        const float lo = std::log(0.02f);
        const float hi = std::log(4.0f);
        input.A_log[hv] = lo + (hi - lo) * unit(rng);
        input.dt_bias[hv] = 0.5f + unit(rng);
    }
    for (float& x : input.initial_state) {
        x = 0.1f * normal(rng);
    }
    return input;
}

void reference_sequence_fp32_state(const input_case& input,
                                   gdn_kv_map kv_map,
                                   std::vector<float>& final_state,
                                   std::vector<float>& outputs) {
    reference_sequence_impl<false>(input, kv_map, final_state, outputs);
}

void reference_sequence_fp16_state(const input_case& input,
                                   gdn_kv_map kv_map,
                                   std::vector<float>& final_state,
                                   std::vector<float>& outputs) {
    reference_sequence_impl<true>(input, kv_map, final_state, outputs);
}

compare_result compare_vectors(const float* got, const float* ref, std::size_t n) {
    compare_result r{0.0, 0.0, 0.0, 0.0, 0};
    double diff2 = 0.0;
    double ref2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) {
            ++r.finite_failures;
        }
        const double d = (double) got[i] - ref[i];
        const double ad = std::abs(d);
        const double ar = std::abs((double) ref[i]);
        r.max_abs = std::max(r.max_abs, ad);
        r.max_rel = std::max(r.max_rel, ad / std::max(1.0e-12, ar));
        diff2 += d * d;
        ref2 += (double) ref[i] * ref[i];
    }
    r.rel_l2 = std::sqrt(diff2 / std::max(1.0e-30, ref2));
    r.rms_abs = std::sqrt(diff2 / std::max<std::size_t>(1, n));
    return r;
}

compare_result compare_vectors(const std::vector<float>& got, const std::vector<float>& ref) {
    return compare_vectors(got.data(), ref.data(), std::min(got.size(), ref.size()));
}

std::vector<float> half_vector_to_float(const std::vector<__half>& src) {
    std::vector<float> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        out[i] = __half2float(src[i]);
    }
    return out;
}

std::vector<__half> float_vector_to_half(const std::vector<float>& src) {
    std::vector<__half> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        out[i] = __float2half(src[i]);
    }
    return out;
}
