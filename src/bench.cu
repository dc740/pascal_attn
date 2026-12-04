#include "harness_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t err_ = (x); \
    if (err_ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
        std::exit(2); \
    } \
} while (0)

struct bench_shape {
    int dim;
    int seq_len;
    int q_heads;
    int kv_heads;
    const char* label;
};

struct bench_row {
    bench_shape shape;
    int q_tile;
    const char* impl;
    float ms;
    double logical_gbs;
    double unique_gbs;
    double speedup;
};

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
void repeat_fill(std::vector<T>& x, const std::vector<T>& pattern) {
    size_t pos = 0;
    while (pos < x.size()) {
        const size_t n = std::min(pattern.size(), x.size() - pos);
        std::memcpy(x.data() + pos, pattern.data(), n * sizeof(T));
        pos += n;
    }
}

static int effective_q_tile(const pa_shape& s, int requested) {
    if (s.q_heads % s.kv_heads != 0) {
        return 1;
    }
    const int group = s.q_heads / s.kv_heads;
    if ((requested == 2 || requested == 4) && group % requested == 0 && s.q_heads % requested == 0) {
        return requested;
    }
    return 1;
}

static float time_kernel(int warmup, int iters, cudaStream_t stream, void (*fn)(void*), void* ctx) {
    for (int i = 0; i < warmup; ++i) {
        fn(ctx);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < iters; ++i) {
        fn(ctx);
    }
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaGetLastError());
    return ms / iters;
}

struct fp16_ctx {
    const __half* q;
    const __half* k;
    const __half* v;
    float* partials;
    float* out;
    pa_shape shape;
    float scale;
    int chunk_tokens;
    int q_tile;
    cudaStream_t stream;
};

struct int8_ctx {
    const float* q;
    const int8_t* k;
    const int8_t* v;
    const float* ks;
    const float* vs;
    int8_t* q0;
    int8_t* q1;
    float* qs0;
    float* qs1;
    float* partials;
    float* out;
    pa_shape shape;
    float scale;
    pa_qmode mode;
    int chunk_tokens;
    int q_tile;
    cudaStream_t stream;
};

static void launch_fp16(void* p) {
    fp16_ctx* c = reinterpret_cast<fp16_ctx*>(p);
    pa_attention_fp16(c->q, c->k, c->v, c->partials, c->out, c->shape,
                      c->scale, c->chunk_tokens, c->q_tile, c->stream);
}

static void launch_int8(void* p) {
    int8_ctx* c = reinterpret_cast<int8_ctx*>(p);
    pa_attention_int8(c->q, c->k, c->v, c->ks, c->vs, c->q0, c->q1,
                      c->qs0, c->qs1, c->partials, c->out, c->shape,
                      c->scale, c->mode, c->chunk_tokens, c->q_tile, c->stream);
}

static void print_row(const bench_row& r) {
    std::printf("%s,%d,%d,%d,%d,%d,%s,%.6f,%.2f,%.2f,%.3f\n",
                r.shape.label, r.shape.dim, r.shape.seq_len, r.shape.q_heads,
                r.shape.kv_heads, r.q_tile, r.impl, r.ms,
                r.logical_gbs, r.unique_gbs, r.speedup);
    std::fflush(stdout);
}

static bool enough_memory(size_t bytes) {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes > bytes + 64ull * 1024 * 1024;
}

int main(int argc, char** argv) {
    int device = 0;
    int requested_qtile = 4;
    int iters = 30;
    bool quick = false;
    bool include_mha = false;
    int only_n = 0;
    int only_dim = 0;
    int chunk_override = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--device") && i + 1 < argc) {
            device = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--qtile") && i + 1 < argc) {
            requested_qtile = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--chunk") && i + 1 < argc) {
            chunk_override = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--n") && i + 1 < argc) {
            only_n = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--dim") && i + 1 < argc) {
            only_dim = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--quick")) {
            quick = true;
        } else if (!std::strcmp(argv[i], "--mha")) {
            include_mha = true;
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

    std::vector<int> lens = quick ? std::vector<int>{4096, 16384}
                                  : std::vector<int>{1024, 4096, 16384, 65536};
    std::vector<bench_shape> shapes;
    for (int dim : {64, 128}) {
        for (int n : lens) {
            if ((only_n && n != only_n) || (only_dim && dim != only_dim)) {
                continue;
            }
            shapes.push_back({dim, n, 32, 4, "gqa8"});
        }
    }
    if (include_mha) {
        for (int dim : {64, 128}) {
            for (int n : lens) {
                if ((only_n && n != only_n) || (only_dim && dim != only_dim)) {
                    continue;
                }
                if (dim == 128 && n == 65536) {
                    continue;
                }
                shapes.push_back({dim, n, 8, 8, "mha8"});
            }
        }
    }

    std::printf("label,D,N,Hq,Hkv,qtile,impl,ms,logical_GBps,unique_GBps,speedup_vs_fp16\n");
    std::vector<bench_row> rows;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    for (const bench_shape& bs : shapes) {
        pa_shape shape{1, bs.q_heads, bs.kv_heads, bs.seq_len, bs.dim};
        const int qtile = effective_q_tile(shape, requested_qtile);
        const int chunk_tokens = chunk_override > 0 ? chunk_override : pa_choose_chunk_tokens(bs.seq_len, bs.q_heads / qtile, bs.dim, device);
        const int chunks = pa_chunks_per_head(bs.seq_len, chunk_tokens);
        const size_t qrows = (size_t) shape.batch * shape.q_heads;
        const size_t kvrows = (size_t) shape.batch * shape.kv_heads * shape.seq_len;
        const size_t qn = qrows * bs.dim;
        const size_t kvn = kvrows * bs.dim;
        const float scale = 1.0f / std::sqrt((float) bs.dim);

        std::vector<float> q(qn);
        for (size_t i = 0; i < qn; ++i) {
            q[i] = 0.17f * std::sin((double) i * 0.37) + 0.11f * std::cos((double) i * 0.11);
        }

        double logical_bytes_fp16 = (double) (shape.q_heads / qtile) * bs.seq_len * bs.dim * 2.0 * 2.0;
        double logical_bytes_int8 = (double) (shape.q_heads / qtile) * bs.seq_len * bs.dim * 2.0;
        logical_bytes_int8 += (double) (shape.q_heads / qtile) * bs.seq_len * 4.0 * 2.0;
        const double unique_bytes_fp16 = (double) shape.kv_heads * bs.seq_len * bs.dim * 2.0 * 2.0;
        const double unique_bytes_int8 = (double) shape.kv_heads * bs.seq_len * bs.dim * 2.0 +
                                         (double) shape.kv_heads * bs.seq_len * 4.0 * 2.0;

        float fp16_ms = -1.0f;
        const size_t fp16_bytes = kvn * sizeof(__half) * 2 + qn * sizeof(__half) +
                                  pa_partial_floats(shape, chunks) * sizeof(float) + qn * sizeof(float);
        if (!enough_memory(fp16_bytes)) {
            std::fprintf(stderr, "skip fp16 %s D=%d N=%d: insufficient free memory\n", bs.label, bs.dim, bs.seq_len);
        } else {
            std::vector<__half> qh(qn);
            std::vector<__half> kh(kvn);
            std::vector<__half> vh(kvn);
            std::vector<__half> hp(4096);
            for (size_t i = 0; i < hp.size(); ++i) {
                hp[i] = __float2half(0.19f * std::sin((double) i * 0.23) + 0.07f * std::cos((double) i * 0.05));
            }
            repeat_fill(qh, hp);
            repeat_fill(kh, hp);
            repeat_fill(vh, hp);

            __half* dq = device_alloc<__half>(qn);
            __half* dk = device_alloc<__half>(kvn);
            __half* dv = device_alloc<__half>(kvn);
            float* dpart = device_alloc<float>(pa_partial_floats(shape, chunks));
            float* dout = device_alloc<float>(qn);
            copy_to_device(dq, qh);
            copy_to_device(dk, kh);
            copy_to_device(dv, vh);
            fp16_ctx ctx{dq, dk, dv, dpart, dout, shape, scale, chunk_tokens, qtile, stream};
            fp16_ms = time_kernel(5, iters, stream, launch_fp16, &ctx);
            cudaFree(dq);
            cudaFree(dk);
            cudaFree(dv);
            cudaFree(dpart);
            cudaFree(dout);

            const double sec = fp16_ms * 1.0e-3;
            rows.push_back({bs, qtile, "fp16", fp16_ms,
                            logical_bytes_fp16 / sec * 1.0e-9,
                            unique_bytes_fp16 / sec * 1.0e-9, 1.0});
        }

        const size_t int8_bytes = kvn * 2 + kvrows * sizeof(float) * 2 + qn * sizeof(float) +
                                  qn * 2 + qrows * sizeof(float) * 2 +
                                  pa_partial_floats(shape, chunks) * sizeof(float) + qn * sizeof(float);
        if (!enough_memory(int8_bytes)) {
            std::fprintf(stderr, "skip int8 %s D=%d N=%d: insufficient free memory\n", bs.label, bs.dim, bs.seq_len);
            continue;
        }

        std::vector<int8_t> kq(kvn), vq(kvn);
        std::vector<int8_t> bp(4096);
        for (size_t i = 0; i < bp.size(); ++i) {
            bp[i] = (int8_t) ((int) ((i * 37 + i / 7 * 11) % 255) - 127);
        }
        repeat_fill(kq, bp);
        repeat_fill(vq, bp);
        std::vector<float> ks(kvrows, 0.018f);
        std::vector<float> vs(kvrows, 0.021f);

        float* dq32 = device_alloc<float>(qn);
        int8_t* dk8 = device_alloc<int8_t>(kvn);
        int8_t* dv8 = device_alloc<int8_t>(kvn);
        float* dks = device_alloc<float>(kvrows);
        float* dvs = device_alloc<float>(kvrows);
        int8_t* dq0 = device_alloc<int8_t>(qn);
        int8_t* dq1 = device_alloc<int8_t>(qn);
        float* dqs0 = device_alloc<float>(qrows);
        float* dqs1 = device_alloc<float>(qrows);
        float* dpart = device_alloc<float>(pa_partial_floats(shape, chunks));
        float* dout = device_alloc<float>(qn);
        copy_to_device(dq32, q);
        copy_to_device(dk8, kq);
        copy_to_device(dv8, vq);
        copy_to_device(dks, ks);
        copy_to_device(dvs, vs);

        const struct {
            pa_qmode mode;
            const char* name;
        } modes[] = {
            {PA_Q_FP32, "int8_fp32q"},
            {PA_Q8, "int8_dp4a_q8"},
            {PA_Q8_RESIDUAL, "int8_dp4a_resq"},
        };
        for (const auto& mo : modes) {
            int8_ctx ctx{dq32, dk8, dv8, dks, dvs, dq0, dq1, dqs0, dqs1,
                         dpart, dout, shape, scale, mo.mode, chunk_tokens, qtile, stream};
            const float ms = time_kernel(5, iters, stream, launch_int8, &ctx);
            const double sec = ms * 1.0e-3;
            rows.push_back({bs, qtile, mo.name, ms,
                            logical_bytes_int8 / sec * 1.0e-9,
                            unique_bytes_int8 / sec * 1.0e-9,
                            fp16_ms > 0.0f ? fp16_ms / ms : 0.0});
        }

        cudaFree(dq32);
        cudaFree(dk8);
        cudaFree(dv8);
        cudaFree(dks);
        cudaFree(dvs);
        cudaFree(dq0);
        cudaFree(dq1);
        cudaFree(dqs0);
        cudaFree(dqs1);
        cudaFree(dpart);
        cudaFree(dout);

        for (const bench_row& r : rows) {
            print_row(r);
        }
        rows.clear();
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
