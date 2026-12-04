#include "harness_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t err_ = (x); \
    if (err_ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
        std::exit(2); \
    } \
} while (0)

struct test_case {
    int dim;
    int seq_len;
    int q_heads;
    int kv_heads;
    dist_kind dist;
    int q_tile;
};

static const char* dist_name(dist_kind d) {
    switch (d) {
        case dist_kind::normal: return "normal";
        case dist_kind::outlier_channels: return "outlier";
        case dist_kind::offset_channels: return "offset";
        case dist_kind::adversarial_key: return "adversarial";
    }
    return "unknown";
}

static const char* mode_name(int mode) {
    switch (mode) {
        case 0: return "fp16";
        case 1: return "int8_fp32q";
        case 2: return "int8_dp4a_q8";
        case 3: return "int8_dp4a_resq";
    }
    return "unknown";
}

template <typename T>
T* device_alloc(size_t n) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    return reinterpret_cast<T*>(p);
}

template <typename T>
void copy_to_device(T* dst, const std::vector<T>& src) {
    CUDA_CHECK(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}

template <typename T>
void copy_to_host(std::vector<T>& dst, const T* src) {
    CUDA_CHECK(cudaMemcpy(dst.data(), src, dst.size() * sizeof(T), cudaMemcpyDeviceToHost));
}

struct int8_case_result {
    compare_result impl;
    compare_result accuracy;
    softmax_error softmax;
    softmax_error qonly_softmax;
    int q_errors;
};

static int8_case_result run_int8_mode(
    const pa_shape& shape,
    dist_kind dist,
    uint32_t seed,
    pa_qmode mode,
    int q_tile,
    int chunk_tokens,
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const std::vector<float>& ref_fp32,
    const std::vector<int8_t>& kq,
    const std::vector<int8_t>& vq,
    const std::vector<float>& ks,
    const std::vector<float>& vs,
    cudaStream_t stream) {
    const int d = shape.head_dim;
    const size_t qrows = (size_t) shape.batch * shape.q_heads;
    const size_t kvrows = (size_t) shape.batch * shape.kv_heads * shape.seq_len;
    const int chunks = pa_chunks_per_head(shape.seq_len, chunk_tokens);

    float* dq = device_alloc<float>(q.size());
    int8_t* dk = device_alloc<int8_t>(kq.size());
    int8_t* dv = device_alloc<int8_t>(vq.size());
    float* dks = device_alloc<float>(ks.size());
    float* dvs = device_alloc<float>(vs.size());
    int8_t* dq0 = device_alloc<int8_t>(q.size());
    int8_t* dq1 = device_alloc<int8_t>(q.size());
    float* dqs0 = device_alloc<float>(qrows);
    float* dqs1 = device_alloc<float>(qrows);
    float* dpart = device_alloc<float>(pa_partial_floats(shape, chunks));
    float* dout = device_alloc<float>(q.size());

    copy_to_device(dq, q);
    copy_to_device(dk, kq);
    copy_to_device(dv, vq);
    copy_to_device(dks, ks);
    copy_to_device(dvs, vs);

    pa_attention_int8(dq, dk, dv, dks, dvs, dq0, dq1, dqs0, dqs1,
                      dpart, dout, shape, 1.0f / std::sqrt((float) d),
                      mode, chunk_tokens, q_tile, stream);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> out(q.size());
    std::vector<int8_t> hq0(q.size());
    std::vector<int8_t> hq1(q.size(), 0);
    std::vector<float> hqs0(qrows);
    std::vector<float> hqs1(qrows, 0.0f);
    copy_to_host(out, dout);
    if (mode != PA_Q_FP32) {
        copy_to_host(hq0, dq0);
        copy_to_host(hqs0, dqs0);
        if (mode == PA_Q8_RESIDUAL) {
            copy_to_host(hq1, dq1);
            copy_to_host(hqs1, dqs1);
        }
    }

    std::vector<float> kdq(k.size());
    std::vector<float> vdq(v.size());
    dequantize_symmetric_rows(kq.data(), ks.data(), kdq.data(), kvrows, d);
    dequantize_symmetric_rows(vq.data(), vs.data(), vdq.data(), kvrows, d);
    std::vector<float> qrec(q.size());
    reconstruct_query_rows(q.data(), hq0.data(), hq1.data(), hqs0.data(), hqs1.data(),
                           qrec.data(), qrows, d, mode);
    std::vector<float> ref_quant(q.size());
    reference_attention(qrec.data(), kdq.data(), vdq.data(), ref_quant.data(), shape,
                        1.0f / std::sqrt((float) d));

    int q_errors = 0;
    if (mode != PA_Q_FP32) {
        std::vector<int8_t> eq0(q.size());
        std::vector<float> eqs0(qrows);
        quantize_symmetric_rows(q.data(), eq0.data(), eqs0.data(), qrows, d);
        for (size_t i = 0; i < q.size(); ++i) {
            q_errors += hq0[i] != eq0[i];
        }
        for (size_t i = 0; i < qrows; ++i) {
            q_errors += hqs0[i] != eqs0[i];
        }
        if (mode == PA_Q8_RESIDUAL) {
            for (size_t row = 0; row < qrows; ++row) {
                const float s0 = eqs0[row];
                const float s1 = s0 * 0.00390625f;
                const float inv1 = s1 > 0.0f ? 1.0f / s1 : 0.0f;
                q_errors += hqs1[row] != s1;
                for (int i = 0; i < d; ++i) {
                    const float res = q[row * d + i] - (float) eq0[row * d + i] * s0;
                    int r1 = (int) std::nearbyintf(res * inv1);
                    r1 = std::max(-127, std::min(127, r1));
                    q_errors += hq1[row * d + i] != (int8_t) r1;
                }
            }
        }
    }

    int8_case_result result;
    result.q_errors = q_errors;
    result.impl = compare_vectors(out.data(), ref_quant.data(), q.size());
    result.accuracy = compare_vectors(out.data(), ref_fp32.data(), q.size());
    result.softmax = compare_attention_distributions(q.data(), k.data(), v.data(),
                                                     qrec.data(), kdq.data(), vdq.data(),
                                                     shape, 1.0f / std::sqrt((float) d));
    result.qonly_softmax = compare_attention_distributions(q.data(), k.data(), v.data(),
                                                           qrec.data(), k.data(), v.data(),
                                                           shape, 1.0f / std::sqrt((float) d));

    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(dks);
    cudaFree(dvs);
    cudaFree(dq0);
    cudaFree(dq1);
    cudaFree(dqs0);
    cudaFree(dqs1);
    cudaFree(dpart);
    cudaFree(dout);
    (void) seed;
    (void) dist;
    return result;
}

static int8_case_result run_fp16_mode(
    const pa_shape& shape,
    int q_tile,
    int chunk_tokens,
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const std::vector<float>& ref_fp32,
    cudaStream_t stream) {
    const int d = shape.head_dim;
    const size_t qrows = (size_t) shape.batch * shape.q_heads;
    const size_t kvrows = (size_t) shape.batch * shape.kv_heads * shape.seq_len;
    const int chunks = pa_chunks_per_head(shape.seq_len, chunk_tokens);

    std::vector<__half> qh(q.size());
    std::vector<__half> kh(k.size());
    std::vector<__half> vh(v.size());
    quantize_half_rows(q.data(), qh.data(), qrows, d);
    quantize_half_rows(k.data(), kh.data(), kvrows, d);
    quantize_half_rows(v.data(), vh.data(), kvrows, d);

    __half* dq = device_alloc<__half>(qh.size());
    __half* dk = device_alloc<__half>(kh.size());
    __half* dv = device_alloc<__half>(vh.size());
    float* dpart = device_alloc<float>(pa_partial_floats(shape, chunks));
    float* dout = device_alloc<float>(q.size());
    copy_to_device(dq, qh);
    copy_to_device(dk, kh);
    copy_to_device(dv, vh);

    pa_attention_fp16(dq, dk, dv, dpart, dout, shape,
                      1.0f / std::sqrt((float) d), chunk_tokens, q_tile, stream);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> out(q.size());
    copy_to_host(out, dout);
    std::vector<float> qdq(q.size());
    std::vector<float> kdq(k.size());
    std::vector<float> vdq(v.size());
    dequantize_half_rows(qh.data(), qdq.data(), qrows, d);
    dequantize_half_rows(kh.data(), kdq.data(), kvrows, d);
    dequantize_half_rows(vh.data(), vdq.data(), kvrows, d);
    std::vector<float> ref_quant(q.size());
    reference_attention(qdq.data(), kdq.data(), vdq.data(), ref_quant.data(), shape,
                        1.0f / std::sqrt((float) d));

    int8_case_result result;
    result.q_errors = 0;
    result.impl = compare_vectors(out.data(), ref_quant.data(), q.size());
    result.accuracy = compare_vectors(out.data(), ref_fp32.data(), q.size());
    result.softmax = compare_attention_distributions(q.data(), k.data(), v.data(),
                                                     qdq.data(), kdq.data(), vdq.data(),
                                                     shape, 1.0f / std::sqrt((float) d));
    result.qonly_softmax = compare_attention_distributions(q.data(), k.data(), v.data(),
                                                           qdq.data(), k.data(), v.data(),
                                                           shape, 1.0f / std::sqrt((float) d));

    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(dpart);
    cudaFree(dout);
    return result;
}

int main(int argc, char** argv) {
    int device = 0;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--device") && i + 1 < argc) {
            device = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--quick")) {
            quick = true;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp device_prop;
    CUDA_CHECK(cudaGetDeviceProperties(&device_prop, device));
    std::fprintf(stderr, "device=%d name=%s sm=%d l2_bytes=%d clock_khz=%d memory_clock_khz=%d\n",
                 device, device_prop.name, device_prop.multiProcessorCount,
                 device_prop.l2CacheSize, device_prop.clockRate, device_prop.memoryClockRate);

    std::vector<test_case> cases = {
        {64, 37, 4, 4, dist_kind::normal, 1},
        {64, 1024, 8, 2, dist_kind::outlier_channels, 4},
        {64, 1024, 8, 2, dist_kind::adversarial_key, 4},
        {128, 37, 4, 4, dist_kind::normal, 1},
        {128, 1024, 8, 2, dist_kind::outlier_channels, 4},
        {128, 1024, 8, 2, dist_kind::adversarial_key, 4},
    };
    if (!quick) {
        cases.push_back({64, 2048, 8, 8, dist_kind::offset_channels, 1});
        cases.push_back({128, 2048, 8, 8, dist_kind::offset_channels, 1});
        cases.push_back({64, 4096, 8, 4, dist_kind::outlier_channels, 2});
        cases.push_back({128, 4096, 8, 4, dist_kind::outlier_channels, 2});
    }

    std::printf("impl,dist,D,N,Hq,Hkv,qtile,impl_max_abs,impl_rel_l2,acc_max_abs,acc_rel_l2,acc_max_rel,logit_max_abs,prob_max_abs,prob_mean_l1,prob_max_kl,qonly_logit_max_abs,qonly_prob_max_abs,qonly_prob_mean_l1,qonly_prob_max_kl,q_errors\n");
    int failures = 0;
    uint32_t seed = 17;
    for (const test_case& tc : cases) {
        pa_shape shape{1, tc.q_heads, tc.kv_heads, tc.seq_len, tc.dim};
        std::vector<float> q, k, v;
        generate_data(q, k, v, shape, tc.dist, seed);
        seed += 101;

        std::vector<float> ref_fp32(q.size());
        reference_attention(q.data(), k.data(), v.data(), ref_fp32.data(), shape,
                            1.0f / std::sqrt((float) tc.dim));

        const size_t kvrows = (size_t) shape.batch * shape.kv_heads * shape.seq_len;
        std::vector<int8_t> kq(k.size());
        std::vector<int8_t> vq(v.size());
        std::vector<float> ks(kvrows);
        std::vector<float> vs(kvrows);
        quantize_symmetric_rows(k.data(), kq.data(), ks.data(), kvrows, tc.dim);
        quantize_symmetric_rows(v.data(), vq.data(), vs.data(), kvrows, tc.dim);

        const int chunk_tokens = 64;
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        int8_case_result r0 = run_fp16_mode(shape, tc.q_tile, chunk_tokens, q, k, v, ref_fp32, stream);
        int8_case_result results[4];
        results[0] = r0;
        results[1] = run_int8_mode(shape, tc.dist, seed, PA_Q_FP32, tc.q_tile, chunk_tokens,
                                   q, k, v, ref_fp32, kq, vq, ks, vs, stream);
        results[2] = run_int8_mode(shape, tc.dist, seed, PA_Q8, tc.q_tile, chunk_tokens,
                                   q, k, v, ref_fp32, kq, vq, ks, vs, stream);
        results[3] = run_int8_mode(shape, tc.dist, seed, PA_Q8_RESIDUAL, tc.q_tile, chunk_tokens,
                                   q, k, v, ref_fp32, kq, vq, ks, vs, stream);

        for (int mode = 0; mode < 4; ++mode) {
            const int8_case_result& r = results[mode];
            std::printf("%s,%s,%d,%d,%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d\n",
                        mode_name(mode), dist_name(tc.dist), tc.dim, tc.seq_len,
                        tc.q_heads, tc.kv_heads, tc.q_tile,
                        r.impl.max_abs, r.impl.rel_l2,
                        r.accuracy.max_abs, r.accuracy.rel_l2, r.accuracy.max_rel,
                        r.softmax.max_logit_abs, r.softmax.max_prob_abs,
                        r.softmax.mean_prob_l1, r.softmax.max_kl,
                        r.qonly_softmax.max_logit_abs, r.qonly_softmax.max_prob_abs,
                        r.qonly_softmax.mean_prob_l1, r.qonly_softmax.max_kl, r.q_errors);
            const int q_error_limit = (int) std::max<size_t>(4, q.size() / 256);
            if (r.q_errors > q_error_limit || r.impl.rel_l2 > 2.0e-3 || r.impl.max_abs > 2.0e-2) {
                ++failures;
            }
        }
        CUDA_CHECK(cudaStreamDestroy(stream));
        std::fflush(stdout);
    }
    std::printf("correctness_failures=%d\n", failures);
    return failures ? 1 : 0;
}
