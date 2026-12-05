#include "gdn_common.h"

#include <cuda_runtime.h>

#include <algorithm>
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

template <typename T>
T* device_alloc(std::size_t n) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    return reinterpret_cast<T*>(p);
}

template <typename T>
void copy_to_device(T* dst, const std::vector<T>& src) {
    CUDA_CHECK(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}

struct bench_shape {
    const char* label;
    gdn_shape shape;
    bool rotate30;
};

__device__ __forceinline__ float bench_hash_unit(unsigned long long x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    x ^= x >> 31;
    return (float) ((x >> 40) & 0xffffffu) * (1.0f / 16777216.0f);
}

__global__ void bench_init_half_kernel(__half* p, std::size_t n, unsigned long long seed,
                                       float center, float width) {
    const std::size_t idx = (std::size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    p[idx] = __float2half(center + width * (2.0f * bench_hash_unit(seed + idx) - 1.0f));
}

static void bench_init_half(__half* p, std::size_t n, unsigned long long seed,
                            float center, float width, cudaStream_t stream) {
    const int threads = 256;
    const std::size_t blocks = (n + threads - 1) / threads;
    bench_init_half_kernel<<<(unsigned int) blocks, threads, 0, stream>>>(p, n, seed, center, width);
}

static double logical_bytes_per_layer_step(const gdn_shape& shape, gdn_state_dtype dtype) {
    const double state_rw = 2.0 * (double) gdn_state_bytes(shape, dtype);
    const double qk = 2.0 * (double) gdn_qk_elements(shape) * sizeof(__half);
    const double v = (double) gdn_output_elements(shape) * sizeof(__half);
    const double ab = 2.0 * (double) gdn_gate_elements(shape) * sizeof(__half);
    const double gate_params = 2.0 * (double) gdn_gate_elements(shape) * sizeof(float);
    const double out = (double) gdn_output_elements(shape) * sizeof(float);
    return state_rw + qk + v + ab + gate_params + out;
}

template <typename F>
static float time_launches(int warmup, int iters, cudaStream_t stream, F&& fn) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < iters; ++i) {
        fn();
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

static void run_prefill_bench(int quick, cudaStream_t stream) {
    const gdn_shape shape{16, 32, 128, 128};
    const int max_len = quick ? 8192 : 32768;
    std::vector<int> lengths;
    for (int len = 512; len <= max_len; len *= 2) {
        lengths.push_back(len);
    }

    const std::size_t qk_tokens = gdn_qk_elements(shape);
    const std::size_t v_tokens = gdn_output_elements(shape);
    const std::size_t gate_tokens = gdn_gate_elements(shape);
    const std::size_t qk_count = (std::size_t) max_len * qk_tokens;
    const std::size_t v_count = (std::size_t) max_len * v_tokens;
    const std::size_t gate_count = (std::size_t) max_len * gate_tokens;
    const std::size_t out_count = v_count;

    __half* dq = device_alloc<__half>(qk_count);
    __half* dk = device_alloc<__half>(qk_count);
    __half* dv = device_alloc<__half>(v_count);
    __half* da = device_alloc<__half>(gate_count);
    __half* db = device_alloc<__half>(gate_count);
    float* dA = device_alloc<float>(gate_tokens);
    float* ddt = device_alloc<float>(gate_tokens);
    float* dout = device_alloc<float>(out_count);
    void* dstate16 = nullptr;
    void* dstate32 = nullptr;
    CUDA_CHECK(cudaMalloc(&dstate16, gdn_state_bytes(shape, GDN_STATE_F16)));
    CUDA_CHECK(cudaMalloc(&dstate32, gdn_state_bytes(shape, GDN_STATE_F32)));

    bench_init_half(dq, qk_count, 101, 0.0f, 1.0f, stream);
    bench_init_half(dk, qk_count, 202, 0.0f, 1.0f, stream);
    bench_init_half(dv, v_count, 303, 0.0f, 1.0f, stream);
    bench_init_half(da, gate_count, 404, -1.0f, 2.0f, stream);
    bench_init_half(db, gate_count, 505, 0.0f, 3.0f, stream);

    input_case params = generate_input_case(shape, 1, input_dist::random, 881);
    copy_to_device(dA, params.A_log);
    copy_to_device(ddt, params.dt_bias);
    CUDA_CHECK(cudaMemcpy(dstate32, params.initial_state.data(),
                          params.initial_state.size() * sizeof(float), cudaMemcpyHostToDevice));
    const std::vector<__half> init16 = float_vector_to_half(params.initial_state);
    CUDA_CHECK(cudaMemcpy(dstate16, init16.data(), init16.size() * sizeof(__half),
                          cudaMemcpyHostToDevice));

    std::size_t workspace_bytes = 0;
    for (int chunk : {64, 128, 256}) {
        workspace_bytes = std::max(workspace_bytes,
                                   gdn_prefill_workspace_bytes(shape, max_len, chunk));
    }
    void* workspace = nullptr;
    CUDA_CHECK(cudaMalloc(&workspace, workspace_bytes));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Prime decode module loading outside the measured rows.
    gdn_decode_sequence(dq, dk, dv, da, db, dA, ddt, dstate16, dout, shape, 64,
                        GDN_STATE_F16, GDN_KV_CONSECUTIVE, GDN_IMPL_OPT_R4, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::printf("prefill_mode,length,chunk,state,impl,ms_per_qwen4_layer,tokens_per_ms,tokens_per_s,speedup_vs_seq_fp16,workspace_MiB\n");
    for (int len : lengths) {
        auto seq_fp16 = [&]() {
            gdn_decode_sequence(dq, dk, dv, da, db, dA, ddt, dstate16, dout, shape, len,
                                GDN_STATE_F16, GDN_KV_CONSECUTIVE, GDN_IMPL_OPT_R4, stream);
        };
        const float seq_ms = time_launches(0, 1, stream, seq_fp16);
        std::printf("sequential,%d,0,fp16_state,opt_r4,%.8f,%.4f,%.1f,1.000,0.0\n",
                    len, seq_ms, len / seq_ms, len * 1000.0 / seq_ms);
        std::fflush(stdout);

        for (int chunk : {64, 128, 256}) {
            const std::size_t ws = gdn_prefill_workspace_bytes(shape, len, chunk);
            auto prefill = [&]() {
                gdn_prefill_chunked(dq, dk, dv, da, db, dA, ddt, dstate32, dout, shape, len,
                                    chunk, GDN_STATE_F32, GDN_KV_CONSECUTIVE,
                                    workspace, workspace_bytes, stream);
            };
            const int reps = len >= 8192 ? 1 : 3;
            const float ms = time_launches(1, reps, stream, prefill);
            std::printf("chunked,%d,%d,fp32_state,wy_scan,%.8f,%.4f,%.1f,%.3f,%.1f\n",
                        len, chunk, ms, len / ms, len * 1000.0 / ms, seq_ms / ms,
                        ws / 1048576.0);
            std::fflush(stdout);
        }
    }

    cudaFree(workspace);
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(da);
    cudaFree(db);
    cudaFree(dA);
    cudaFree(ddt);
    cudaFree(dout);
    cudaFree(dstate16);
    cudaFree(dstate32);
}

static void print_bench_row(const char* label,
                            const gdn_shape& shape,
                            int launches_per_token,
                            gdn_state_dtype dtype,
                            gdn_impl impl,
                            float ms_per_token,
                            float naive_ms) {
    const double bytes_layer = logical_bytes_per_layer_step(shape, dtype);
    const double sec = (double) ms_per_token * 1.0e-3;
    const double eff = bytes_layer * launches_per_token / sec * 1.0e-9;
    const double state_bytes = 2.0 * (double) gdn_state_bytes(shape, dtype);
    const double state_gbs = state_bytes * launches_per_token / sec * 1.0e-9;
    const double min_us_layer = bytes_layer / 346.0e9 * 1.0e6;
    const double speedup = naive_ms > 0.0f ? naive_ms / ms_per_token : 1.0;
    std::printf("%s,%d,%d,%s,%s,%d,%.8f,%.4f,%.1f,%.1f,%.0f,%.4f,%.2f,%.2f,%.3f\n",
                label,
                shape.key_heads,
                shape.value_heads,
                gdn_state_dtype_name(dtype),
                gdn_impl_name(impl),
                launches_per_token,
                ms_per_token,
                ms_per_token * 1000.0 / launches_per_token,
                launches_per_token * 1000.0 / ms_per_token,
                1000.0 / ms_per_token,
                bytes_layer,
                min_us_layer,
                eff,
                state_gbs,
                speedup);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    int device = 0;
    int iters = 200;
    bool quick = false;
    bool prefill_only = false;
    bool no_prefill = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--device") && i + 1 < argc) {
            device = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--quick")) {
            quick = true;
        } else if (!std::strcmp(argv[i], "--prefill-only")) {
            prefill_only = true;
        } else if (!std::strcmp(argv[i], "--no-prefill")) {
            no_prefill = true;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }
    if (quick) {
        iters = std::min(iters, 80);
    }
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::fprintf(stderr, "device=%d name=%s sm=%d l2_bytes=%d clock_khz=%d memory_clock_khz=%d\n",
                 device, prop.name, prop.multiProcessorCount, prop.l2CacheSize,
                 prop.clockRate, prop.memoryClockRate);

    std::vector<bench_shape> shapes = {
        {"single_vhead", {1, 1, 128, 128}, false},
        {"single_kv_group", {1, 2, 128, 128}, false},
        {"qwen4_layer", {16, 32, 128, 128}, false},
        {"qwen4_30layer_rotation", {16, 32, 128, 128}, true},
    };
    if (quick) {
        shapes.erase(shapes.begin() + 1);
    }

    const gdn_impl impls[] = {GDN_IMPL_NAIVE, GDN_IMPL_OPT_R1, GDN_IMPL_OPT_R2, GDN_IMPL_OPT_R4};
    const gdn_state_dtype dtypes[] = {GDN_STATE_F32, GDN_STATE_F16};

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    if (!prefill_only) {
        std::printf("shape,Hk,Hv,state,impl,launches_per_token,ms_per_token,us_per_layer_step,layer_steps_per_s,model_tokens_per_s,logical_bytes_per_layer,min_us_at_346GBps,effective_GBps,state_GBps,speedup_vs_naive\n");
    }
    if (!prefill_only) for (const bench_shape& bs : shapes) {
        const int input_slots = bs.rotate30 ? 30 : 1;
        input_case input = generate_input_case(bs.shape, input_slots, input_dist::random, 7331);
        __half* dq = device_alloc<__half>(input.q.size());
        __half* dk = device_alloc<__half>(input.k.size());
        __half* dv = device_alloc<__half>(input.v.size());
        __half* da = device_alloc<__half>(input.a.size());
        __half* db = device_alloc<__half>(input.b.size());
        float* dA = device_alloc<float>(input.A_log.size());
        float* ddt = device_alloc<float>(input.dt_bias.size());
        float* dout = device_alloc<float>(gdn_output_elements(bs.shape));
        const std::size_t state_bytes_one = gdn_state_bytes(bs.shape, GDN_STATE_F32);
        void* dstate = nullptr;
        CUDA_CHECK(cudaMalloc(&dstate, state_bytes_one * input_slots));

        copy_to_device(dq, input.q);
        copy_to_device(dk, input.k);
        copy_to_device(dv, input.v);
        copy_to_device(da, input.a);
        copy_to_device(db, input.b);
        copy_to_device(dA, input.A_log);
        copy_to_device(ddt, input.dt_bias);

        const std::vector<__half> init16 = float_vector_to_half(input.initial_state);
        const std::size_t qk_stride = gdn_qk_elements(bs.shape);
        const std::size_t v_stride = gdn_output_elements(bs.shape);
        const std::size_t gate_stride = gdn_gate_elements(bs.shape);
        const int launches = input_slots;

        for (gdn_state_dtype dtype : dtypes) {
            float naive_ms = -1.0f;
            for (gdn_impl impl : impls) {
                const std::size_t state_bytes = gdn_state_bytes(bs.shape, dtype);
                if (dtype == GDN_STATE_F32) {
                    CUDA_CHECK(cudaMemcpy(dstate, input.initial_state.data(),
                                          input.initial_state.size() * sizeof(float), cudaMemcpyHostToDevice));
                } else {
                    CUDA_CHECK(cudaMemcpy(dstate, init16.data(), init16.size() * sizeof(__half),
                                          cudaMemcpyHostToDevice));
                }
                for (int slot = 1; slot < input_slots; ++slot) {
                    CUDA_CHECK(cudaMemcpy((char*) dstate + slot * state_bytes, dstate, state_bytes,
                                          cudaMemcpyDeviceToDevice));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));

                auto launch_token = [&]() {
                    for (int slot = 0; slot < input_slots; ++slot) {
                        gdn_decode_step(dq + slot * qk_stride,
                                        dk + slot * qk_stride,
                                        dv + slot * v_stride,
                                        da + slot * gate_stride,
                                        db + slot * gate_stride,
                                        dA,
                                        ddt,
                                        (char*) dstate + slot * state_bytes,
                                        dout,
                                        bs.shape,
                                        dtype,
                                        GDN_KV_CONSECUTIVE,
                                        impl,
                                        stream);
                    }
                };
                const float ms = time_launches(bs.rotate30 ? 2 : 5, iters, stream, launch_token);
                if (impl == GDN_IMPL_NAIVE) {
                    naive_ms = ms;
                }
                print_bench_row(bs.label, bs.shape, launches, dtype, impl, ms, naive_ms);
            }
        }

        cudaFree(dq);
        cudaFree(dk);
        cudaFree(dv);
        cudaFree(da);
        cudaFree(db);
        cudaFree(dA);
        cudaFree(ddt);
        cudaFree(dout);
        cudaFree(dstate);
    }

    if (!no_prefill) {
        run_prefill_bench(quick ? 1 : 0, stream);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
