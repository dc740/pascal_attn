// Grouped W8A8 dp4a prefill GEMM and activation-quantizer harness for sm61.
// A is quantized activations [M,K] row-major. W is quantized weights [N,K]
// row-major. Both use per-64-channel fp32 scales; the integer accumulator is
// flushed through the scale product before crossing each group boundary.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#define CUDA_CHECK(expr) do { \
    cudaError_t err_ = (expr); \
    if (err_ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
        std::exit(2); \
    } \
} while (0)

#define CUBLAS_CHECK(expr) do { \
    cublasStatus_t st_ = (expr); \
    if (st_ != CUBLAS_STATUS_SUCCESS) { \
        std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st_, __FILE__, __LINE__); \
        std::exit(2); \
    } \
} while (0)

constexpr int kGroup = 64;

// One warp handles one token/group. Lane l reads elements 2*l and 2*l+1,
// so the warp covers the 64-channel group with two coalesced fp16 passes and
// writes two contiguous int8 values per lane.
__global__ void quantize_x_g64_kernel(
        const __half* __restrict__ x,
        int8_t* __restrict__ xq,
        float* __restrict__ xs,
        int M, int K, int kpad) {
    const int groups = kpad / kGroup;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= M * groups) return;

    const int m = warp / groups;
    const int g = warp - m * groups;
    const int k0 = g * kGroup;
    const int k = k0 + lane * 2;

    float v0 = 0.0f;
    float v1 = 0.0f;
    const __half* row = x + (size_t)m * K;
    if (k + 1 < K && (reinterpret_cast<uintptr_t>(row) & 3) == 0) {
        const __half2 h = *reinterpret_cast<const __half2*>(row + k);
        v0 = __low2float(h);
        v1 = __high2float(h);
    } else {
        if (k < K) v0 = __half2float(row[k]);
        if (k + 1 < K) v1 = __half2float(row[k + 1]);
    }

    float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    const float scale = amax * (1.0f / 127.0f);
    int q0 = 0;
    int q1 = 0;
    if (scale != 0.0f) {
        q0 = (int)rintf(v0 / scale);
        q1 = (int)rintf(v1 / scale);
        q0 = min(127, max(-127, q0));
        q1 = min(127, max(-127, q1));
    }

    int8_t* out = xq + (size_t)m * kpad + k;
    out[0] = (int8_t)q0;
    out[1] = (int8_t)q1;
    if (lane == 0) xs[(size_t)m * groups + g] = scale;
}

// Paired tile kernel. BMxBN=128x128 and 256 threads give an 8x8 output
// microtile per thread. Integer microtile accumulators live only for one
// 64-channel group; the persistent accumulators are fp32. The shared-memory
// row has four ints of padding. That preserves 16-byte row alignment and keeps
// the global-to-shared copies vectorized.
template<typename OutT, bool GROUP_SCALES = true>
__global__ void w8a8_gemm_g64_kernel(
        const int8_t* __restrict__ A,
        const int8_t* __restrict__ W,
        const float* __restrict__ xscales,
        const float* __restrict__ wscales,
        OutT* __restrict__ Y,
        int M, int N, int K) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int TM = 8;
    constexpr int TN = 8;
    constexpr int THREADS = 256;
    constexpr int ROW_INTS = BK / 4 + 4;
    constexpr int ROW_VECS = ROW_INTS / 4;
    constexpr int VECS_PER_ROW = BK / 16;
    constexpr int A_VECS = BM * VECS_PER_ROW;
    constexpr int W_VECS = BN * VECS_PER_ROW;
    static_assert(ROW_INTS % 4 == 0, "vector-aligned shared rows");
    static_assert(A_VECS % THREADS == 0 && W_VECS % THREADS == 0, "even tile copies");

    __shared__ int4 As[2][BM * ROW_VECS];
    __shared__ int4 Ws[2][BN * ROW_VECS];

    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int groups = K / kGroup;
    const int tiles = K / BK;

    int iacc[TM][TN];
    float facc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            facc[i][j] = 0.0f;
            iacc[i][j] = 0;
        }
    }

    // A and W have the same row count and row stride in units of int4 for
    // this tile shape. Each thread copies two vectors per matrix per stage.
    const int a_vecs_per_thread = A_VECS / THREADS;
    const int w_vecs_per_thread = W_VECS / THREADS;
    int4 areg[2];
    int4 wreg[2];
    static_assert(a_vecs_per_thread == 2 && w_vecs_per_thread == 2, "staging shape");

    auto load_tile = [&](int tile, int stage) {
#pragma unroll
        for (int r = 0; r < a_vecs_per_thread; ++r) {
            const int idx = tid + r * THREADS;
            const int row = idx / VECS_PER_ROW;
            const int vec = idx - row * VECS_PER_ROW;
            const int grow = block_m + row;
            if (grow < M) {
                areg[r] = *reinterpret_cast<const int4*>(
                    A + (size_t)grow * K + tile * BK + vec * 16);
            } else {
                areg[r] = make_int4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int r = 0; r < w_vecs_per_thread; ++r) {
            const int idx = tid + r * THREADS;
            const int row = idx / VECS_PER_ROW;
            const int vec = idx - row * VECS_PER_ROW;
            const int grow = block_n + row;
            if (grow < N) {
                wreg[r] = *reinterpret_cast<const int4*>(
                    W + (size_t)grow * K + tile * BK + vec * 16);
            } else {
                wreg[r] = make_int4(0, 0, 0, 0);
            }
        }
    };

    auto store_tile = [&](int stage) {
#pragma unroll
        for (int r = 0; r < a_vecs_per_thread; ++r) {
            const int idx = tid + r * THREADS;
            const int row = idx / VECS_PER_ROW;
            const int vec = idx - row * VECS_PER_ROW;
            As[stage][row * ROW_VECS + vec] = areg[r];
        }
#pragma unroll
        for (int r = 0; r < w_vecs_per_thread; ++r) {
            const int idx = tid + r * THREADS;
            const int row = idx / VECS_PER_ROW;
            const int vec = idx - row * VECS_PER_ROW;
            Ws[stage][row * ROW_VECS + vec] = wreg[r];
        }
    };

    load_tile(0, 0);
    store_tile(0);
    __syncthreads();

    for (int tile = 0; tile < tiles; ++tile) {
        const int stage = tile & 1;
        if (tile + 1 < tiles) load_tile(tile + 1, stage ^ 1);

        if constexpr (GROUP_SCALES) {
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) iacc[i][j] = 0;
            }
        }

        const int* Asi = reinterpret_cast<const int*>(As[stage]);
        const int* Wsi = reinterpret_cast<const int*>(Ws[stage]);
#pragma unroll
        for (int kk = 0; kk < BK / 4; ++kk) {
            int av[TM];
            int bv[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int row = ty + i * 16;
                av[i] = Asi[row * ROW_INTS + kk];
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = tx + j * 16;
                bv[j] = Wsi[col * ROW_INTS + kk];
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    iacc[i][j] = __dp4a(av[i], bv[j], iacc[i][j]);
                }
            }
        }

        if constexpr (GROUP_SCALES) {
            const int g = tile;
            float xscale[TM];
            float wscale[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int row = block_m + ty + i * 16;
                xscale[i] = row < M ? xscales[(size_t)row * groups + g] : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = block_n + tx + j * 16;
                wscale[j] = col < N ? wscales[(size_t)col * groups + g] : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    facc[i][j] = fmaf((float)iacc[i][j], xscale[i] * wscale[j], facc[i][j]);
                }
            }
        }

        if (tile + 1 < tiles) store_tile(stage ^ 1);
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = block_m + ty + i * 16;
        if (row >= M) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = block_n + tx + j * 16;
            if (col < N) {
                if constexpr (GROUP_SCALES) {
                    if constexpr (std::is_same<OutT, __half>::value) {
                        Y[(size_t)row * N + col] = __float2half(facc[i][j]);
                    } else {
                        Y[(size_t)row * N + col] = (OutT)facc[i][j];
                    }
                } else {
                    if constexpr (std::is_same<OutT, __half>::value) {
                        Y[(size_t)row * N + col] = __float2half((float)iacc[i][j]);
                    } else {
                        Y[(size_t)row * N + col] = (OutT)iacc[i][j];
                    }
                }
            }
        }
    }
}

template<typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t n_) : n(n_) { CUDA_CHECK(cudaMalloc(&p, n * sizeof(T))); }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void copy_in(const std::vector<T>& v) {
        CUDA_CHECK(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void copy_out(std::vector<T>& v) const {
        v.resize(n);
        CUDA_CHECK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

static float time_kernel_ms(const std::function<void()>& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / iters;
}

static void cpu_grouped_reference(
        const std::vector<int8_t>& A,
        const std::vector<int8_t>& W,
        const std::vector<float>& xs,
        const std::vector<float>& ws,
        std::vector<float>& Y,
        int M, int N, int K) {
    const int groups = K / kGroup;
    Y.assign((size_t)M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int g = 0; g < groups; ++g) {
                int isum = 0;
                for (int k = g * kGroup; k < (g + 1) * kGroup; ++k) {
                    isum += (int)A[(size_t)m * K + k] * (int)W[(size_t)n * K + k];
                }
                acc = std::fma((float)isum, xs[(size_t)m * groups + g] * ws[(size_t)n * groups + g], acc);
            }
            Y[(size_t)m * N + n] = acc;
        }
    }
}

static void quantize_x_cpu(
        const std::vector<__half>& x,
        std::vector<int8_t>& xq,
        std::vector<float>& xs,
        int M, int K, int kpad) {
    const int groups = kpad / kGroup;
    xq.assign((size_t)M * kpad, 0);
    xs.assign((size_t)M * groups, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < groups; ++g) {
            float amax = 0.0f;
            for (int k = g * kGroup; k < (g + 1) * kGroup; ++k) {
                float v = k < K ? __half2float(x[(size_t)m * K + k]) : 0.0f;
                amax = std::max(amax, std::fabs(v));
            }
            const float scale = amax * (1.0f / 127.0f);
            xs[(size_t)m * groups + g] = scale;
            for (int k = g * kGroup; k < (g + 1) * kGroup; ++k) {
                int q = 0;
                if (scale != 0.0f && k < K) {
                    const float v = __half2float(x[(size_t)m * K + k]);
                    q = (int)rintf(v / scale);
                    q = std::min(127, std::max(-127, q));
                }
                xq[(size_t)m * kpad + k] = (int8_t)q;
            }
        }
    }
}

static bool test_quantizer(int device) {
    struct Case { int M; int K; int mode; const char* name; };
    const Case cases[] = {
        {7, 256, 0, "normal_even"},
        {5, 257, 0, "normal_odd"},
        {3, 192, 1, "adversarial_outlier"},
        {2, 128, 2, "zeros"},
    };
    bool pass = true;
    for (const auto& c : cases) {
        const int kpad = (c.K + 511) / 512 * 512;
        const int groups = kpad / kGroup;
        std::vector<__half> x((size_t)c.M * c.K);
        std::mt19937 rng(1000 + c.K + c.mode);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (int m = 0; m < c.M; ++m) {
            for (int k = 0; k < c.K; ++k) {
                float v = dist(rng);
                if (c.mode == 1) v = (k == 17 ? 1024.0f : 0.001f * dist(rng));
                if (c.mode == 2) v = 0.0f;
                x[(size_t)m * c.K + k] = __float2half(v);
            }
        }
        DevBuf<__half> dx(x.size());
        DevBuf<int8_t> dxq((size_t)c.M * kpad);
        DevBuf<float> dxs((size_t)c.M * groups);
        dx.copy_in(x);
        CUDA_CHECK(cudaMemset(dxq.p, 0x5a, dxq.n));
        CUDA_CHECK(cudaMemset(dxs.p, 0, dxs.n * sizeof(float)));
        const int warps = c.M * groups;
        const int threads = 256;
        const int blocks = (warps * 32 + threads - 1) / threads;
        cudaSetDevice(device);
        quantize_x_g64_kernel<<<blocks, threads>>>(dx.p, dxq.p, dxs.p, c.M, c.K, kpad);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int8_t> gotq;
        std::vector<float> gots;
        dxq.copy_out(gotq);
        dxs.copy_out(gots);
        std::vector<int8_t> refq;
        std::vector<float> refs;
        quantize_x_cpu(x, refq, refs, c.M, c.K, kpad);
        int qerr = 0;
        int serr = 0;
        for (size_t i = 0; i < refq.size(); ++i) qerr += gotq[i] != refq[i];
        for (size_t i = 0; i < refs.size(); ++i) serr += std::memcmp(&gots[i], &refs[i], sizeof(float)) != 0;
        std::printf("quantizer %s M=%d K=%d qerrors=%d serrors=%d %s\n",
                    c.name, c.M, c.K, qerr, serr, (qerr == 0 && serr == 0) ? "PASS" : "FAIL");
        pass &= qerr == 0 && serr == 0;
    }
    return pass;
}

static bool test_gemm_correctness(int device) {
    struct Case { int M; int N; int K; bool unit_scales; const char* name; };
    const Case cases[] = {
        {3, 5, 512, true, "odd_unit"},
        {128, 128, 512, true, "tile_unit"},
        {130, 129, 1024, true, "ragged_unit"},
        {33, 71, 1024, false, "scaled"},
    };
    bool pass = true;
    cudaSetDevice(device);
    for (const auto& c : cases) {
        const int groups = c.K / kGroup;
        std::vector<int8_t> A((size_t)c.M * c.K), W((size_t)c.N * c.K);
        std::vector<float> xs((size_t)c.M * groups), ws((size_t)c.N * groups);
        std::mt19937 rng(2000 + c.M * 7 + c.N * 11 + c.K);
        std::uniform_int_distribution<int> idist(-20, 20);
        std::uniform_real_distribution<float> sdist(0.001f, 0.02f);
        for (auto& v : A) v = (int8_t)idist(rng);
        for (auto& v : W) v = (int8_t)idist(rng);
        for (auto& v : xs) v = c.unit_scales ? 1.0f : sdist(rng);
        for (auto& v : ws) v = c.unit_scales ? 1.0f : sdist(rng);

        DevBuf<int8_t> dA(A.size()), dW(W.size());
        DevBuf<float> dxs(xs.size()), dws(ws.size()), dY((size_t)c.M * c.N);
        dA.copy_in(A); dW.copy_in(W); dxs.copy_in(xs); dws.copy_in(ws);
        dim3 grid((c.N + 127) / 128, (c.M + 127) / 128);
        w8a8_gemm_g64_kernel<float><<<grid, 256>>>(dA.p, dW.p, dxs.p, dws.p, dY.p, c.M, c.N, c.K);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got;
        dY.copy_out(got);
        std::vector<float> ref;
        cpu_grouped_reference(A, W, xs, ws, ref, c.M, c.N, c.K);
        int exact_errors = 0;
        float max_rel = 0.0f;
        float max_abs = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            const float adiff = std::fabs(got[i] - ref[i]);
            max_abs = std::max(max_abs, adiff);
            max_rel = std::max(max_rel, adiff / std::max(1.0f, std::fabs(ref[i])));
            if (c.unit_scales && got[i] != ref[i]) ++exact_errors;
        }
        const bool ok = c.unit_scales ? exact_errors == 0 : max_rel < 2.0e-6f;
        std::printf("gemm_correctness %s exact_errors=%d max_abs=%g max_rel=%g %s\n",
                    c.name, exact_errors, max_abs, max_rel, ok ? "PASS" : "FAIL");
        pass &= ok;
    }
    return pass;
}

static void cublas_fp16_rowmajor(cublasHandle_t handle,
                                 const __half* W, const __half* X, __half* Y,
                                 int N, int K, int M) {
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                              N, M, K, &alpha,
                              W, CUDA_R_16F, K,
                              X, CUDA_R_16F, K,
                              &beta,
                              Y, CUDA_R_16F, N,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

struct Shape {
    const char* name;
    int n;
    int k;
};

int main(int argc, char** argv) {
    int device = 0;
    int iters = 30;
    bool skip_bench = false;
    if (argc > 1) device = std::atoi(argv[1]);
    if (argc > 2) iters = std::atoi(argv[2]);
    if (argc > 3 && std::string(argv[3]) == "correct-only") skip_bench = true;
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("device %d %s sm%d%d\n", device, prop.name, prop.major, prop.minor);

    if (!test_quantizer(device)) return 1;
    if (!test_gemm_correctness(device)) return 1;
    if (skip_bench) return 0;

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    const Shape shapes[] = {
        {"square4096", 4096, 4096},
        {"gdn_qkvish", 8192, 2560},
        {"gdn_outish", 2560, 4096},
        {"mlp_gate_up", 18432, 2560},
        {"mlp_down", 2560, 9216},
    };
    const int ms[] = {64, 128, 256, 1024, 4096};

    std::mt19937 rng(456);
    std::uniform_int_distribution<int> dist(-127, 127);
    std::uniform_real_distribution<float> fdist(-0.2f, 0.2f);
    std::uniform_real_distribution<float> sdist(0.001f, 0.02f);

    std::printf("shape,M,N,K,core_ms,core_tops,gemm_ms,gemm_tops,gemm_quant_ms,gemm_quant_tops,quant_ms,quant_gbps,fp16_ms,fp16_tflops,gemm_speedup,total_speedup\n");
    for (const Shape& s : shapes) {
        for (int M : ms) {
            const int N = s.n, K = s.k;
            const int groups = K / kGroup;
            std::vector<int8_t> A((size_t)M * K), W((size_t)N * K);
            std::vector<float> xs((size_t)M * groups), ws((size_t)N * groups);
            for (auto& x : A) x = (int8_t)dist(rng);
            for (auto& x : W) x = (int8_t)dist(rng);
            for (auto& x : xs) x = sdist(rng);
            for (auto& x : ws) x = sdist(rng);
            std::vector<__half> Ah((size_t)M * K), Wh((size_t)N * K);
            for (auto& x : Ah) x = __float2half(fdist(rng));
            for (auto& x : Wh) x = __float2half(fdist(rng));

            DevBuf<int8_t> dA(A.size()), dW(W.size());
            DevBuf<float> dxs(xs.size()), dws(ws.size());
            DevBuf<__half> dYh((size_t)M * N), dAh(Ah.size()), dWh(Wh.size()), dYf16((size_t)M * N);
            DevBuf<int32_t> dCore((size_t)M * N);
            dA.copy_in(A); dW.copy_in(W); dxs.copy_in(xs); dws.copy_in(ws);
            dAh.copy_in(Ah); dWh.copy_in(Wh);

            dim3 grid((N + 127) / 128, (M + 127) / 128);
            auto gemmfn = [&]() {
                w8a8_gemm_g64_kernel<__half, true><<<grid, 256>>>(dA.p, dW.p, dxs.p, dws.p, dYh.p, M, N, K);
            };
            auto corefn = [&]() {
                w8a8_gemm_g64_kernel<int32_t, false><<<grid, 256>>>(dA.p, dW.p, dxs.p, dws.p, dCore.p, M, N, K);
            };
            const int qwarps = M * groups;
            const int qblocks = (qwarps * 32 + 255) / 256;
            auto quantfn = [&]() {
                quantize_x_g64_kernel<<<qblocks, 256>>>(dAh.p, dA.p, dxs.p, M, K, K);
            };
            auto totalfn = [&]() {
                quantfn();
                gemmfn();
            };
            auto fp16fn = [&]() {
                cublas_fp16_rowmajor(handle, dWh.p, dAh.p, dYf16.p, N, K, M);
            };

            const float cms = time_kernel_ms(corefn, 3, iters);
            CUDA_CHECK(cudaGetLastError());
            const float qms = time_kernel_ms(quantfn, 3, iters);
            CUDA_CHECK(cudaGetLastError());
            const float ims = time_kernel_ms(gemmfn, 3, iters);
            CUDA_CHECK(cudaGetLastError());
            const float tms = time_kernel_ms(totalfn, 3, iters);
            CUDA_CHECK(cudaGetLastError());
            const float hms = time_kernel_ms(fp16fn, 3, std::max(3, iters / 2));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            const double ops = 2.0 * (double)M * N * K;
            const double ctops = ops / (cms * 1e-3) / 1e12;
            const double itops = ops / (ims * 1e-3) / 1e12;
            const double ttops = ops / (tms * 1e-3) / 1e12;
            const double htflops = ops / (hms * 1e-3) / 1e12;
            const double qbytes = (double)M * K * 3.0 + (double)M * groups * 4.0;
            const double qgbps = qbytes / (qms * 1e-3) / 1e9;
            std::printf("%s,%d,%d,%d,%.4f,%.3f,%.4f,%.3f,%.4f,%.3f,%.4f,%.1f,%.4f,%.3f,%.3f,%.3f\n",
                        s.name, M, N, K, cms, ctops, ims, itops, tms, ttops, qms, qgbps,
                        hms, htflops, hms / ims, hms / tms);
        }
    }
    CUBLAS_CHECK(cublasDestroy(handle));
    return 0;
}
