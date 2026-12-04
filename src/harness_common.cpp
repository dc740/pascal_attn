#include "harness_common.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace {

void fill_rows_outlier(
    float* x,
    size_t rows,
    int dim,
    std::mt19937& rng,
    bool offsets) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::lognormal_distribution<float> lognormal(0.0f, 0.45f);

    std::vector<float> channel_scale(dim);
    for (int d = 0; d < dim; ++d) {
        channel_scale[d] = lognormal(rng);
    }

    const int outlier_count = std::max(1, dim / 32);
    for (int n = 0; n < outlier_count; ++n) {
        const int d = (int) (uniform(rng) * dim) % dim;
        channel_scale[d] *= 8.0f + 18.0f * uniform(rng);
    }

    std::vector<float> channel_offset(dim, 0.0f);
    if (offsets) {
        for (int n = 0; n < outlier_count; ++n) {
            const int d = (int) (uniform(rng) * dim) % dim;
            channel_offset[d] = (uniform(rng) < 0.5f ? -1.0f : 1.0f) * (1.0f + 2.0f * uniform(rng));
        }
    }

    for (size_t row = 0; row < rows; ++row) {
        float token_scale = 1.0f;
        if (uniform(rng) < 0.04f) {
            token_scale = 2.5f + 5.0f * uniform(rng);
        }
        for (int d = 0; d < dim; ++d) {
            x[row * dim + d] = (normal(rng) * channel_scale[d] + channel_offset[d]) * token_scale;
        }
    }
}

}  // namespace

void generate_data(
    std::vector<float>& q,
    std::vector<float>& k,
    std::vector<float>& v,
    const pa_shape& shape,
    dist_kind kind,
    uint32_t seed) {
    const int d = shape.head_dim;
    const size_t qrows = (size_t) shape.batch * shape.q_heads;
    const size_t kvrows = (size_t) shape.batch * shape.kv_heads * shape.seq_len;
    q.resize(qrows * d);
    k.resize(kvrows * d);
    v.resize(kvrows * d);

    std::mt19937 rng(seed);
    if (kind == dist_kind::normal) {
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (float& x : q) x = normal(rng);
        for (float& x : k) x = normal(rng);
        for (float& x : v) x = normal(rng);
        return;
    }

    const bool offsets = kind == dist_kind::offset_channels;
    fill_rows_outlier(q.data(), qrows, d, rng, offsets);
    fill_rows_outlier(k.data(), kvrows, d, rng, offsets);
    fill_rows_outlier(v.data(), kvrows, d, rng, offsets);

    if (kind == dist_kind::adversarial_key) {
        std::normal_distribution<float> noise(0.0f, 0.01f);
        const int group = shape.q_heads / shape.kv_heads;
        for (int b = 0; b < shape.batch; ++b) {
            for (int kvh = 0; kvh < shape.kv_heads; ++kvh) {
                const int qh = kvh * group;
                const int token = std::max(0, shape.seq_len / 3);
                float* krow = k.data() + (((size_t) b * shape.kv_heads + kvh) * shape.seq_len + token) * d;
                const float* qrow = q.data() + ((size_t) b * shape.q_heads + qh) * d;
                for (int i = 0; i < d; ++i) {
                    krow[i] = 2.0f * qrow[i] + noise(rng);
                }
            }
        }
    }
}

void quantize_symmetric_rows(
    const float* src,
    int8_t* dst,
    float* scales,
    size_t rows,
    int dim) {
    for (size_t row = 0; row < rows; ++row) {
        float amax = 0.0f;
        for (int i = 0; i < dim; ++i) {
            amax = std::max(amax, std::fabs(src[row * dim + i]));
        }
        const float scale = amax * (1.0f / 127.0f);
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        scales[row] = scale;
        for (int i = 0; i < dim; ++i) {
            int qv = (int) std::nearbyintf(src[row * dim + i] * inv);
            qv = std::max(-127, std::min(127, qv));
            dst[row * dim + i] = (int8_t) qv;
        }
    }
}

void quantize_half_rows(
    const float* src,
    __half* dst,
    size_t rows,
    int dim) {
    const size_t n = rows * (size_t) dim;
    for (size_t i = 0; i < n; ++i) {
        dst[i] = __float2half(src[i]);
    }
}

void dequantize_symmetric_rows(
    const int8_t* src,
    const float* scales,
    float* dst,
    size_t rows,
    int dim) {
    for (size_t row = 0; row < rows; ++row) {
        const float scale = scales[row];
        for (int i = 0; i < dim; ++i) {
            dst[row * dim + i] = (float) src[row * dim + i] * scale;
        }
    }
}

void dequantize_half_rows(
    const __half* src,
    float* dst,
    size_t rows,
    int dim) {
    const size_t n = rows * (size_t) dim;
    for (size_t i = 0; i < n; ++i) {
        dst[i] = __half2float(src[i]);
    }
}

void reconstruct_query_rows(
    const float* q_fp32,
    const int8_t* q0,
    const int8_t* q1,
    const float* scale0,
    const float* scale1,
    float* dst,
    size_t rows,
    int dim,
    pa_qmode mode) {
    for (size_t row = 0; row < rows; ++row) {
        for (int i = 0; i < dim; ++i) {
            if (mode == PA_Q_FP32) {
                dst[row * dim + i] = q_fp32[row * dim + i];
            } else {
                float x = (float) q0[row * dim + i] * scale0[row];
                if (mode == PA_Q8_RESIDUAL) {
                    x += (float) q1[row * dim + i] * scale1[row];
                }
                dst[row * dim + i] = x;
            }
        }
    }
}

void reference_attention(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    const pa_shape& shape,
    float softmax_scale) {
    const int d = shape.head_dim;
    const int n = shape.seq_len;
    const int group = shape.q_heads / shape.kv_heads;
    std::vector<float> scores(n);

    for (int b = 0; b < shape.batch; ++b) {
        for (int qh = 0; qh < shape.q_heads; ++qh) {
            const int kvh = qh / group;
            const float* qrow = q + ((size_t) b * shape.q_heads + qh) * d;
            const float* kbase = k + ((size_t) b * shape.kv_heads + kvh) * (size_t) n * d;
            const float* vbase = v + ((size_t) b * shape.kv_heads + kvh) * (size_t) n * d;
            float max_score = -3.0e38f;
            for (int t = 0; t < n; ++t) {
                float dot = 0.0f;
                for (int i = 0; i < d; ++i) {
                    dot += qrow[i] * kbase[(size_t) t * d + i];
                }
                scores[t] = dot * softmax_scale;
                max_score = std::max(max_score, scores[t]);
            }
            float sum = 0.0f;
            for (int t = 0; t < n; ++t) {
                scores[t] = expf(scores[t] - max_score);
                sum += scores[t];
            }
            float* orow = out + ((size_t) b * shape.q_heads + qh) * d;
            for (int i = 0; i < d; ++i) {
                orow[i] = 0.0f;
            }
            for (int t = 0; t < n; ++t) {
                const float w = scores[t];
                for (int i = 0; i < d; ++i) {
                    orow[i] += w * vbase[(size_t) t * d + i];
                }
            }
            for (int i = 0; i < d; ++i) {
                orow[i] = sum > 0.0f ? orow[i] / sum : 0.0f;
            }
        }
    }
}

compare_result compare_vectors(
    const float* test,
    const float* ref,
    size_t n) {
    compare_result r{0.0, 0.0, 0.0, 0.0};
    double sq = 0.0;
    double refsq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double diff = (double) test[i] - ref[i];
        const double aref = std::fabs((double) ref[i]);
        r.max_abs = std::max(r.max_abs, std::fabs(diff));
        if (aref > 1.0e-6) {
            r.max_rel = std::max(r.max_rel, std::fabs(diff) / aref);
        }
        sq += diff * diff;
        refsq += (double) ref[i] * ref[i];
    }
    r.rmse = n ? std::sqrt(sq / n) : 0.0;
    r.rel_l2 = refsq > 0.0 ? std::sqrt(sq / refsq) : 0.0;
    return r;
}

softmax_error compare_attention_distributions(
    const float* q_ref,
    const float* k_ref,
    const float* v_ref,
    const float* q_test,
    const float* k_test,
    const float* v_test,
    const pa_shape& shape,
    float softmax_scale) {
    (void) v_ref;
    (void) v_test;
    const int d = shape.head_dim;
    const int n = shape.seq_len;
    const int group = shape.q_heads / shape.kv_heads;
    std::vector<float> sr(n), st(n), pr(n), pt(n);
    softmax_error result{0.0, 0.0, 0.0, 0.0};
    double l1_sum = 0.0;
    size_t heads = 0;

    for (int b = 0; b < shape.batch; ++b) {
        for (int qh = 0; qh < shape.q_heads; ++qh) {
            const int kvh = qh / group;
            const float* qr = q_ref + ((size_t) b * shape.q_heads + qh) * d;
            const float* qt = q_test + ((size_t) b * shape.q_heads + qh) * d;
            const float* kr = k_ref + ((size_t) b * shape.kv_heads + kvh) * (size_t) n * d;
            const float* kt = k_test + ((size_t) b * shape.kv_heads + kvh) * (size_t) n * d;
            float mr = -3.0e38f;
            float mt = -3.0e38f;
            for (int t = 0; t < n; ++t) {
                float dr = 0.0f;
                float dt = 0.0f;
                for (int i = 0; i < d; ++i) {
                    dr += qr[i] * kr[(size_t) t * d + i];
                    dt += qt[i] * kt[(size_t) t * d + i];
                }
                sr[t] = dr * softmax_scale;
                st[t] = dt * softmax_scale;
                mr = std::max(mr, sr[t]);
                mt = std::max(mt, st[t]);
                result.max_logit_abs = std::max(result.max_logit_abs, (double) std::fabs(sr[t] - st[t]));
            }
            float sumr = 0.0f;
            float sumt = 0.0f;
            for (int t = 0; t < n; ++t) {
                pr[t] = expf(sr[t] - mr);
                pt[t] = expf(st[t] - mt);
                sumr += pr[t];
                sumt += pt[t];
            }
            double l1 = 0.0;
            double kl = 0.0;
            for (int t = 0; t < n; ++t) {
                pr[t] /= sumr;
                pt[t] /= sumt;
                l1 += std::fabs((double) pr[t] - pt[t]);
                result.max_prob_abs = std::max(result.max_prob_abs, (double) std::fabs(pr[t] - pt[t]));
                if (pr[t] > 0.0f) {
                    kl += (double) pr[t] * std::log((double) pr[t] / std::max((double) pt[t], 1.0e-30));
                }
            }
            l1_sum += l1;
            result.max_kl = std::max(result.max_kl, kl);
            ++heads;
        }
    }
    result.mean_prob_l1 = heads ? l1_sum / heads : 0.0;
    return result;
}
