// W8A8 dp4a GEMV/GEMM research harness for Pascal sm61.
// Standalone CUDA/C++: no torch or Python dependency.

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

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

static inline size_t roundup_size(size_t x, size_t a) {
    return (x + a - 1) / a * a;
}

__host__ __device__ static inline float quant_scale_from_max(float maxabs) {
    return maxabs == 0.0f ? 1.0f : maxabs / 127.0f;
}

__host__ __device__ static inline int quant_round(float v) {
    int q = (int)nearbyintf(v);
    return q < -127 ? -127 : (q > 127 ? 127 : q);
}

struct Scheme {
    int group = 0;          // kernel scale partition along K; 0 means one scale per row/token
    bool group_weights = false;
    bool group_acts = false;
    const char* name = "row_token";
    bool residual_act = false;  // second int8 activation term at scale/256
};

static int scale_partitions(const Scheme& s, int kpad) {
    return s.group == 0 ? 1 : kpad / s.group;
}

static int weight_scale_count(const Scheme& s, int kpad) {
    return s.group_weights ? scale_partitions(s, kpad) : 1;
}

static int act_scale_count(const Scheme& s, int kpad) {
    return s.group_acts ? scale_partitions(s, kpad) : 1;
}

static bool valid_scheme(const Scheme& s) {
    if (s.group == 0) return !s.group_weights && !s.group_acts;
    if (s.group < 16 || s.group > 512 || (s.group % 16) != 0 || (s.group & (s.group - 1)) != 0) return false;
    return true;
}

// ---------------- int8 dp4a kernel ----------------
// W: [N,Kpad] int8 row-major, X: [batch,Kpad] int8 row-major, Y: [batch,N] fp32.
// Zero padding makes all vector loads unguarded. GROUP is a power-of-two multiple of 16.
// A warp owns one output row. Lanes read consecutive 16-byte chunks, so every
// warp iteration streams one contiguous 512-byte span of the weight row.

template<int BATCH, int GROUP, bool RESIDUAL_ACT>
__global__ void w8a8_dp4a_kernel(
        const int8_t* __restrict__ W,
        const int8_t* __restrict__ X,
        const float* __restrict__ wscales,
        const float* __restrict__ xscales,
        float* __restrict__ Y,
        int N, int kpad, int wscale_stride, int xscale_stride) {
    static_assert(GROUP == 0 || (GROUP % 16 == 0 && GROUP <= 512), "bad GROUP");
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= N) return;

    const int chunks = kpad >> 4;
    const int4* wrow = reinterpret_cast<const int4*>(W + (size_t)row * (size_t)kpad);
    const int8_t* xresbase = X + (size_t)BATCH * (size_t)kpad;

    if constexpr (GROUP == 0) {
        int acc[BATCH];
        int accr[BATCH];
#pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            acc[b] = 0;
            accr[b] = 0;
        }

        for (int c = lane; c < chunks; c += 32) {
            const int4 w = __ldg(wrow + c);
#pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                const int4* xrow = reinterpret_cast<const int4*>(X + (size_t)b * (size_t)kpad);
                const int4 a = __ldg(xrow + c);
                acc[b] = __dp4a(w.x, a.x, acc[b]);
                acc[b] = __dp4a(w.y, a.y, acc[b]);
                acc[b] = __dp4a(w.z, a.z, acc[b]);
                acc[b] = __dp4a(w.w, a.w, acc[b]);
                if constexpr (RESIDUAL_ACT) {
                    const int4* xrrow = reinterpret_cast<const int4*>(xresbase + (size_t)b * (size_t)kpad);
                    const int4 ar = __ldg(xrrow + c);
                    accr[b] = __dp4a(w.x, ar.x, accr[b]);
                    accr[b] = __dp4a(w.y, ar.y, accr[b]);
                    accr[b] = __dp4a(w.z, ar.z, accr[b]);
                    accr[b] = __dp4a(w.w, ar.w, accr[b]);
                }
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], off, 32);
                if constexpr (RESIDUAL_ACT) {
                    accr[b] += __shfl_xor_sync(0xffffffffu, accr[b], off, 32);
                }
            }
        }
        if (lane == 0) {
            const float ws = __ldg(wscales + row);
#pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                float dot = (float)acc[b];
                if constexpr (RESIDUAL_ACT) dot += (float)accr[b] * (1.0f / 256.0f);
                Y[(size_t)b * (size_t)N + row] = dot * ws * __ldg(xscales + b);
            }
        }
    } else {
        constexpr int WIDTH = GROUP / 16;
        float facc[BATCH];
#pragma unroll
        for (int b = 0; b < BATCH; ++b) facc[b] = 0.0f;

        // chunks is a multiple of 32 because kpad is a multiple of 512.
        for (int cb = 0; cb < chunks; cb += 32) {
            const int c = cb + lane;
            const int4 w = __ldg(wrow + c);
            int acc[BATCH];
            int accr[BATCH];
#pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                acc[b] = 0;
                accr[b] = 0;
            }
#pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                const int4* xrow = reinterpret_cast<const int4*>(X + (size_t)b * (size_t)kpad);
                const int4 a = __ldg(xrow + c);
                acc[b] = __dp4a(w.x, a.x, acc[b]);
                acc[b] = __dp4a(w.y, a.y, acc[b]);
                acc[b] = __dp4a(w.z, a.z, acc[b]);
                acc[b] = __dp4a(w.w, a.w, acc[b]);
                if constexpr (RESIDUAL_ACT) {
                    const int4* xrrow = reinterpret_cast<const int4*>(xresbase + (size_t)b * (size_t)kpad);
                    const int4 ar = __ldg(xrrow + c);
                    accr[b] = __dp4a(w.x, ar.x, accr[b]);
                    accr[b] = __dp4a(w.y, ar.y, accr[b]);
                    accr[b] = __dp4a(w.z, ar.z, accr[b]);
                    accr[b] = __dp4a(w.w, ar.w, accr[b]);
                }
            }

            // WIDTH lanes cover one scaling group. Reduce exactly inside that lane subslice.
#pragma unroll
            for (int off = WIDTH / 2; off > 0; off >>= 1) {
#pragma unroll
                for (int b = 0; b < BATCH; ++b) {
                    acc[b] += __shfl_down_sync(0xffffffffu, acc[b], off, WIDTH);
                    if constexpr (RESIDUAL_ACT) {
                        accr[b] += __shfl_down_sync(0xffffffffu, accr[b], off, WIDTH);
                    }
                }
            }

            if ((lane & (WIDTH - 1)) == 0) {
                const int g = c / WIDTH;
                const int wg = wscale_stride == 1 ? 0 : g;
                const int xg = xscale_stride == 1 ? 0 : g;
                const float ws = __ldg(wscales + (size_t)row * (size_t)wscale_stride + wg);
#pragma unroll
                for (int b = 0; b < BATCH; ++b) {
                    const float xs = __ldg(xscales + (size_t)b * (size_t)xscale_stride + xg);
                    float dot = (float)acc[b];
                    if constexpr (RESIDUAL_ACT) dot += (float)accr[b] * (1.0f / 256.0f);
                    facc[b] += ws * xs * dot;
                }
            }
        }

        // Group partial sums live on different leader lanes; non-leaders are zero.
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                facc[b] += __shfl_xor_sync(0xffffffffu, facc[b], off, 32);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                Y[(size_t)b * (size_t)N + row] = facc[b];
            }
        }
    }
}

template<int BATCH, int GROUP>
static inline void launch_w8a8_group(
        const int8_t* W, const int8_t* X,
        const float* ws, const float* xs, float* Y,
        int N, int kpad, int wstride, int xstride,
        bool residual_act, int blocks, int threads, cudaStream_t stream) {
    if (residual_act) {
        w8a8_dp4a_kernel<BATCH,GROUP,true><<<blocks,threads,0,stream>>>(W,X,ws,xs,Y,N,kpad,wstride,xstride);
    } else {
        w8a8_dp4a_kernel<BATCH,GROUP,false><<<blocks,threads,0,stream>>>(W,X,ws,xs,Y,N,kpad,wstride,xstride);
    }
}

template<int BATCH>
static void launch_w8a8_batch(
        const int8_t* W, const int8_t* X,
        const float* ws, const float* xs, float* Y,
        int N, int kpad, int group, int wstride, int xstride,
        bool residual_act, cudaStream_t stream = 0) {
    constexpr int THREADS = 256;
    constexpr int WPB = THREADS / 32;
    const int blocks = (N + WPB - 1) / WPB;
    switch (group) {
        case 0:   launch_w8a8_group<BATCH,0>(W,X,ws,xs,Y,N,kpad,wstride,xstride,residual_act,blocks,THREADS,stream); break;
        case 16:  launch_w8a8_group<BATCH,16>(W,X,ws,xs,Y,N,kpad,wstride,xstride,residual_act,blocks,THREADS,stream); break;
        case 32:  launch_w8a8_group<BATCH,32>(W,X,ws,xs,Y,N,kpad,wstride,xstride,residual_act,blocks,THREADS,stream); break;
        case 64:  launch_w8a8_group<BATCH,64>(W,X,ws,xs,Y,N,kpad,wstride,xstride,residual_act,blocks,THREADS,stream); break;
        case 128: launch_w8a8_group<BATCH,128>(W,X,ws,xs,Y,N,kpad,wstride,xstride,residual_act,blocks,THREADS,stream); break;
        case 256: launch_w8a8_group<BATCH,256>(W,X,ws,xs,Y,N,kpad,wstride,xstride,residual_act,blocks,THREADS,stream); break;
        case 512: launch_w8a8_group<BATCH,512>(W,X,ws,xs,Y,N,kpad,wstride,xstride,residual_act,blocks,THREADS,stream); break;
        default:
            std::fprintf(stderr, "unsupported group %d\n", group);
            std::exit(2);
    }
}

static void launch_w8a8(
        const int8_t* W, const int8_t* X,
        const float* ws, const float* xs, float* Y,
        int N, int kpad, int batch, int group, int wstride, int xstride,
        bool residual_act, cudaStream_t stream = 0) {
    switch (batch) {
        case 1: launch_w8a8_batch<1>(W,X,ws,xs,Y,N,kpad,group,wstride,xstride,residual_act,stream); break;
        case 2: launch_w8a8_batch<2>(W,X,ws,xs,Y,N,kpad,group,wstride,xstride,residual_act,stream); break;
        case 4: launch_w8a8_batch<4>(W,X,ws,xs,Y,N,kpad,group,wstride,xstride,residual_act,stream); break;
        case 8: launch_w8a8_batch<8>(W,X,ws,xs,Y,N,kpad,group,wstride,xstride,residual_act,stream); break;
        default:
            std::fprintf(stderr, "unsupported batch %d (compiled batches: 1,2,4,8)\n", batch);
            std::exit(2);
    }
}

// ---------------- quantization kernels ----------------

__device__ inline float warp_max_reduce(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    }
    return v;
}

// One warp per padded scaling group. Input rows are unpadded [rows,K], output rows [rows,kpad].
template<int GROUP>
__global__ void quantize_rows_group_kernel(
        const float* __restrict__ src,
        int8_t* __restrict__ qdst,
        float* __restrict__ scales,
        int rows, int K, int kpad, bool residual_act) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int gnum = kpad / GROUP;
    const int total = rows * gnum;
    const int wid = blockIdx.x * warps_per_block + warp;
    if (wid >= total) return;
    const int row = wid / gnum;
    const int g = wid - row * gnum;
    const int col0 = g * GROUP;

    constexpr int VPT = (GROUP + 31) / 32;
    float vals[VPT];
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < VPT; ++j) {
        const int i = lane + 32 * j;
        const int col = col0 + i;
        vals[j] = 0.0f;
        if (i < GROUP && col < K) vals[j] = __ldg(src + (size_t)row * (size_t)K + col);
        mx = fmaxf(mx, fabsf(vals[j]));
    }
    mx = warp_max_reduce(mx);
    const float scale = quant_scale_from_max(mx);
    if (lane == 0) scales[(size_t)row * (size_t)gnum + g] = scale;

    int8_t* out = qdst + (size_t)row * (size_t)kpad + col0;
    int8_t* outres = qdst + (size_t)rows * (size_t)kpad + (size_t)row * (size_t)kpad + col0;
#pragma unroll
    for (int j = 0; j < VPT; ++j) {
        const int i = lane + 32 * j;
        const int col = col0 + i;
        int q = 0;
        int qr = 0;
        if (i < GROUP && col < K) {
            const float v = vals[j];
            q = quant_round(v / scale);
            if (residual_act) {
                const float r = v - (float)q * scale;
                qr = quant_round(r / (scale * (1.0f / 256.0f)));
            }
        }
        if (i < GROUP) {
            out[i] = (int8_t)q;
            if (residual_act) outres[i] = (int8_t)qr;
        }
    }
}

// One 256-thread block per row/token, one scale for the whole K dimension.
// The block reduction is more parallel than a one-warp token quantizer; this
// matters because batch 1 otherwise exposes only one warp of quantization work.
__global__ void quantize_rows_token_kernel(
        const float* __restrict__ src,
        int8_t* __restrict__ qdst,
        float* __restrict__ scales,
        int rows, int K, int kpad, bool residual_act) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float warp_max[8];
    __shared__ float scale_shared;

    float mx = 0.0f;
    for (int col = tid; col < K; col += blockDim.x) {
        mx = fmaxf(mx, fabsf(__ldg(src + (size_t)row * (size_t)K + col)));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 32));
    }
    if (lane == 0) warp_max[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float m0 = warp_max[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) m0 = fmaxf(m0, warp_max[i]);
        const float scale = quant_scale_from_max(m0);
        warp_max[0] = scale;
        scale_shared = scale;
        scales[row] = scale;
    }
    __syncthreads();
    const float scale = scale_shared;

    int8_t* out = qdst + (size_t)row * (size_t)kpad;
    int8_t* outres = qdst + (size_t)rows * (size_t)kpad + (size_t)row * (size_t)kpad;
    for (int col = tid; col < kpad; col += blockDim.x) {
        int q = 0;
        int qr = 0;
        if (col < K) {
            const float v = __ldg(src + (size_t)row * (size_t)K + col);
            q = quant_round(v / scale);
            if (residual_act) {
                const float r = v - (float)q * scale;
                qr = quant_round(r / (scale * (1.0f / 256.0f)));
            }
        }
        out[col] = (int8_t)q;
        if (residual_act) outres[col] = (int8_t)qr;
    }
}

template<int GROUP>
static void launch_quant_rows_group(const float* src, int8_t* qdst, float* scales,
                                    int rows, int K, int kpad, bool residual_act,
                                    cudaStream_t stream = 0) {
    constexpr int THREADS = 256;
    constexpr int WPB = THREADS / 32;
    const int total_warps = rows * (kpad / GROUP);
    const int blocks = (total_warps + WPB - 1) / WPB;
    quantize_rows_group_kernel<GROUP><<<blocks,THREADS,0,stream>>>(src,qdst,scales,rows,K,kpad,residual_act);
}

static void launch_quant_rows(const float* src, int8_t* qdst, float* scales,
                              int rows, int K, int kpad, int group, bool grouped,
                              bool residual_act = false, cudaStream_t stream = 0) {
    if (!grouped) {
        constexpr int THREADS = 256;
        quantize_rows_token_kernel<<<rows,THREADS,0,stream>>>(src,qdst,scales,rows,K,kpad,residual_act);
        return;
    }
    switch (group) {
        case 16: launch_quant_rows_group<16>(src,qdst,scales,rows,K,kpad,residual_act,stream); break;
        case 32: launch_quant_rows_group<32>(src,qdst,scales,rows,K,kpad,residual_act,stream); break;
        case 64: launch_quant_rows_group<64>(src,qdst,scales,rows,K,kpad,residual_act,stream); break;
        case 128: launch_quant_rows_group<128>(src,qdst,scales,rows,K,kpad,residual_act,stream); break;
        case 256: launch_quant_rows_group<256>(src,qdst,scales,rows,K,kpad,residual_act,stream); break;
        case 512: launch_quant_rows_group<512>(src,qdst,scales,rows,K,kpad,residual_act,stream); break;
        default:
            std::fprintf(stderr, "unsupported quant group %d\n", group);
            std::exit(2);
    }
}

// Host quantization used for large static weights. It mirrors the device kernels.
static void quantize_rows_cpu(const std::vector<float>& src, int rows, int K, int kpad,
                              int group, bool grouped,
                              std::vector<int8_t>& qdst, std::vector<float>& scales,
                              const std::vector<uint8_t>* zero_cols = nullptr,
                              bool residual_act = false) {
    const int gnum = group == 0 ? 1 : kpad / group;
    const int scount = grouped ? gnum : 1;
    qdst.assign((size_t)rows * (size_t)kpad * (residual_act ? 2 : 1), 0);
    scales.assign((size_t)rows * (size_t)scount, 1.0f);

#pragma omp parallel for schedule(static)
    for (int row = 0; row < rows; ++row) {
        if (!grouped) {
            float mx = 0.0f;
            for (int col = 0; col < K; ++col) {
                if (zero_cols && (*zero_cols)[col]) continue;
                mx = std::max(mx, std::fabs(src[(size_t)row * K + col]));
            }
            const float scale = quant_scale_from_max(mx);
            scales[row] = scale;
            for (int col = 0; col < K; ++col) {
                if (!zero_cols || !(*zero_cols)[col]) {
                    const float v = src[(size_t)row * K + col];
                    const int q = quant_round(v / scale);
                    qdst[(size_t)row * kpad + col] = (int8_t)q;
                    if (residual_act) {
                        const float r = v - (float)q * scale;
                        qdst[(size_t)rows * kpad + (size_t)row * kpad + col] =
                            (int8_t)quant_round(r / (scale * (1.0f / 256.0f)));
                    }
                }
            }
        } else {
            for (int g = 0; g < gnum; ++g) {
                const int col0 = g * group;
                float mx = 0.0f;
                for (int i = 0; i < group; ++i) {
                    const int col = col0 + i;
                    if (col < K && !(zero_cols && (*zero_cols)[col])) {
                        mx = std::max(mx, std::fabs(src[(size_t)row * K + col]));
                    }
                }
                const float scale = quant_scale_from_max(mx);
                scales[(size_t)row * gnum + g] = scale;
                for (int i = 0; i < group; ++i) {
                    const int col = col0 + i;
                    if (col < K && !(zero_cols && (*zero_cols)[col])) {
                        const float v = src[(size_t)row * K + col];
                        const int q = quant_round(v / scale);
                        qdst[(size_t)row * kpad + col] = (int8_t)q;
                        if (residual_act) {
                            const float r = v - (float)q * scale;
                            qdst[(size_t)rows * kpad + (size_t)row * kpad + col] =
                                (int8_t)quant_round(r / (scale * (1.0f / 256.0f)));
                        }
                    }
                }
            }
        }
    }
}

// ---------------- fp16 baseline kernel ----------------

union Half8 {
    int4 raw;
    __half2 h2[4];
};

// fp16 weights and activations, fp32 accumulation. Same warp-per-row streaming layout.
template<int BATCH>
__global__ void fp16_gemm_kernel(
        const __half* __restrict__ W,
        const __half* __restrict__ X,
        float* __restrict__ Y,
        int N, int K) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= N) return;

    const int chunks = K >> 3;  // 8 half values in one 16-byte vector
    const int4* wrow = reinterpret_cast<const int4*>(W + (size_t)row * (size_t)K);
    float acc[BATCH];
#pragma unroll
    for (int b = 0; b < BATCH; ++b) acc[b] = 0.0f;

    for (int c = lane; c < chunks; c += 32) {
        Half8 w;
        w.raw = __ldg(wrow + c);
#pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            const int4* xrow = reinterpret_cast<const int4*>(X + (size_t)b * (size_t)K);
            Half8 a;
            a.raw = __ldg(xrow + c);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __half22float2(w.h2[j]);
                const float2 xf = __half22float2(a.h2[j]);
                acc[b] += wf.x * xf.x;
                acc[b] += wf.y * xf.y;
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], off, 32);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            Y[(size_t)b * (size_t)N + row] = acc[b];
        }
    }
}

static void launch_fp16(const __half* W, const __half* X, float* Y,
                        int N, int K, int batch, cudaStream_t stream = 0) {
    if ((K & 7) != 0) {
        std::fprintf(stderr, "fp16 baseline requires K to be a multiple of 8\n");
        std::exit(2);
    }
    constexpr int THREADS = 256;
    constexpr int WPB = THREADS / 32;
    const int blocks = (N + WPB - 1) / WPB;
    switch (batch) {
        case 1: fp16_gemm_kernel<1><<<blocks,THREADS,0,stream>>>(W,X,Y,N,K); break;
        case 2: fp16_gemm_kernel<2><<<blocks,THREADS,0,stream>>>(W,X,Y,N,K); break;
        case 4: fp16_gemm_kernel<4><<<blocks,THREADS,0,stream>>>(W,X,Y,N,K); break;
        case 8: fp16_gemm_kernel<8><<<blocks,THREADS,0,stream>>>(W,X,Y,N,K); break;
        default:
            std::fprintf(stderr, "unsupported fp16 batch %d\n", batch);
            std::exit(2);
    }
}

// ---------------- W8A16 dequantize kernel ----------------
// int8 weights [N,kpad] + fp32 scales, fp16 or fp32 activations, fp32
// accumulation. No dp4a and no activation quantization: each 16-byte weight
// chunk is expanded to fp32 in registers and multiplied by the activation.
// A 16-byte chunk never crosses a GROUP boundary (GROUP is a multiple of 16),
// so the per-lane partial for a chunk is scaled once by the group scale.
// For GROUP=0 the row scale is applied after the warp reduction.

union Char16 {
    int4 raw;
    char4 c[4];
};

// Loads 16 activation values of type T starting at base + c*16 and returns
// them as fp32. Two 16-byte loads for half, four for float.
template<typename T>
struct ActVec16;

template<>
struct ActVec16<__half> {
    float v[16];
    __device__ inline void load(const __half* p, int chunk) {
        Half8 a0, a1;
        const int4* q = reinterpret_cast<const int4*>(p) + chunk * 2;
        a0.raw = __ldg(q);
        a1.raw = __ldg(q + 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(a0.h2[j]);
            const float2 f1 = __half22float2(a1.h2[j]);
            v[j * 2] = f0.x;
            v[j * 2 + 1] = f0.y;
            v[8 + j * 2] = f1.x;
            v[8 + j * 2 + 1] = f1.y;
        }
    }
};

template<>
struct ActVec16<float> {
    float v[16];
    __device__ inline void load(const float* p, int chunk) {
        const float4* q = reinterpret_cast<const float4*>(p) + chunk * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 f = __ldg(q + j);
            v[j * 4] = f.x;
            v[j * 4 + 1] = f.y;
            v[j * 4 + 2] = f.z;
            v[j * 4 + 3] = f.w;
        }
    }
};

template<int BATCH, int GROUP, typename ACT>
__global__ void w8a16_gemm_kernel(
        const int8_t* __restrict__ W,
        const ACT* __restrict__ X,
        const float* __restrict__ wscales,
        float* __restrict__ Y,
        int N, int kpad, int wscale_stride) {
    static_assert(GROUP == 0 || (GROUP % 16 == 0 && GROUP <= 512), "bad GROUP");
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= N) return;

    const int chunks = kpad >> 4;
    const int4* wrow = reinterpret_cast<const int4*>(W + (size_t)row * (size_t)kpad);
    float facc[BATCH];
#pragma unroll
    for (int b = 0; b < BATCH; ++b) facc[b] = 0.0f;

    for (int c = lane; c < chunks; c += 32) {
        Char16 w;
        w.raw = __ldg(wrow + c);
        float wv[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wv[j * 4] = (float)w.c[j].x;
            wv[j * 4 + 1] = (float)w.c[j].y;
            wv[j * 4 + 2] = (float)w.c[j].z;
            wv[j * 4 + 3] = (float)w.c[j].w;
        }
        float ws = 1.0f;
        if constexpr (GROUP != 0) {
            const int g = c / (GROUP / 16);
            const int wg = wscale_stride == 1 ? 0 : g;
            ws = __ldg(wscales + (size_t)row * (size_t)wscale_stride + wg);
        }
#pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            ActVec16<ACT> a;
            a.load(X + (size_t)b * (size_t)kpad, c);
            float part = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) part += wv[i] * a.v[i];
            facc[b] += ws * part;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            facc[b] += __shfl_xor_sync(0xffffffffu, facc[b], off, 32);
        }
    }
    if (lane == 0) {
        float ws = 1.0f;
        if constexpr (GROUP == 0) ws = __ldg(wscales + row);
#pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            Y[(size_t)b * (size_t)N + row] = facc[b] * ws;
        }
    }
}

template<int BATCH, typename ACT>
static void launch_w8a16_batch(
        const int8_t* W, const ACT* X,
        const float* ws, float* Y,
        int N, int kpad, int group, int wstride, cudaStream_t stream) {
    constexpr int THREADS = 256;
    constexpr int WPB = THREADS / 32;
    const int blocks = (N + WPB - 1) / WPB;
    switch (group) {
        case 0:   w8a16_gemm_kernel<BATCH,0,ACT><<<blocks,THREADS,0,stream>>>(W,X,ws,Y,N,kpad,wstride); break;
        case 16:  w8a16_gemm_kernel<BATCH,16,ACT><<<blocks,THREADS,0,stream>>>(W,X,ws,Y,N,kpad,wstride); break;
        case 32:  w8a16_gemm_kernel<BATCH,32,ACT><<<blocks,THREADS,0,stream>>>(W,X,ws,Y,N,kpad,wstride); break;
        case 64:  w8a16_gemm_kernel<BATCH,64,ACT><<<blocks,THREADS,0,stream>>>(W,X,ws,Y,N,kpad,wstride); break;
        case 128: w8a16_gemm_kernel<BATCH,128,ACT><<<blocks,THREADS,0,stream>>>(W,X,ws,Y,N,kpad,wstride); break;
        case 256: w8a16_gemm_kernel<BATCH,256,ACT><<<blocks,THREADS,0,stream>>>(W,X,ws,Y,N,kpad,wstride); break;
        case 512: w8a16_gemm_kernel<BATCH,512,ACT><<<blocks,THREADS,0,stream>>>(W,X,ws,Y,N,kpad,wstride); break;
        default:
            std::fprintf(stderr, "unsupported group %d\n", group);
            std::exit(2);
    }
}

// Activation rows are padded to kpad like the weights, so the inner loop has
// no tail guard. ACT selects the activation storage type (half or float).
template<typename ACT>
static void launch_w8a16(
        const int8_t* W, const ACT* X,
        const float* ws, float* Y,
        int N, int kpad, int batch, int group, int wstride,
        cudaStream_t stream = 0) {
    switch (batch) {
        case 1: launch_w8a16_batch<1,ACT>(W,X,ws,Y,N,kpad,group,wstride,stream); break;
        case 2: launch_w8a16_batch<2,ACT>(W,X,ws,Y,N,kpad,group,wstride,stream); break;
        case 4: launch_w8a16_batch<4,ACT>(W,X,ws,Y,N,kpad,group,wstride,stream); break;
        case 8: launch_w8a16_batch<8,ACT>(W,X,ws,Y,N,kpad,group,wstride,stream); break;
        default:
            std::fprintf(stderr, "unsupported batch %d (compiled batches: 1,2,4,8)\n", batch);
            std::exit(2);
    }
}

// ---------------- benchmark utility kernels ----------------

__device__ inline unsigned hash32(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__global__ void fill_i8_kernel(int8_t* p, size_t n, unsigned seed) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t j = i; j < n; j += stride) {
        p[j] = (int8_t)(hash32((unsigned)j ^ seed) & 0xffu);
    }
}

__global__ void fill_f32_kernel(float* p, size_t n, unsigned seed) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t j = i; j < n; j += stride) {
        const unsigned h = hash32((unsigned)j ^ seed);
        p[j] = ((float)(h & 0xffffu) / 32768.0f) - 1.0f;
    }
}

__global__ void fill_f16_kernel(__half* p, size_t n, unsigned seed) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t j = i; j < n; j += stride) {
        const unsigned h = hash32((unsigned)j ^ seed);
        p[j] = __float2half(((float)(h & 0xffffu) / 32768.0f) - 1.0f);
    }
}

__global__ void bw_read_kernel(const int4* __restrict__ p, size_t nvec, int* out) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    int acc = 0;
    for (size_t j = i; j < nvec; j += stride) {
        const int4 v = __ldg(p + j);
        acc ^= v.x + v.y + v.z + v.w;
    }
    if (acc == 0x12345678) out[0] = acc;
}

static void fill_i8(int8_t* p, size_t n, unsigned seed) {
    const int blocks = (int)std::min<size_t>(1024, (n + 255) / 256);
    fill_i8_kernel<<<blocks,256>>>(p,n,seed);
}

static void fill_f32(float* p, size_t n, unsigned seed) {
    const int blocks = (int)std::min<size_t>(1024, (n + 255) / 256);
    fill_f32_kernel<<<blocks,256>>>(p,n,seed);
}

static void fill_f16(__half* p, size_t n, unsigned seed) {
    const int blocks = (int)std::min<size_t>(1024, (n + 255) / 256);
    fill_f16_kernel<<<blocks,256>>>(p,n,seed);
}

template<typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    DevBuf() = default;
    explicit DevBuf(size_t n_) { alloc(n_); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { if (p) cudaFree(p); }
    void alloc(size_t n_) {
        if (p) cudaFree(p);
        n = n_;
        if (n) CUDA_CHECK(cudaMalloc((void**)&p, n * sizeof(T)));
    }
    size_t bytes() const { return n * sizeof(T); }
    void copy_in(const std::vector<T>& v) {
        if (n != v.size()) { std::fprintf(stderr, "copy_in size mismatch\n"); std::exit(2); }
        CUDA_CHECK(cudaMemcpy(p, v.data(), bytes(), cudaMemcpyHostToDevice));
    }
    void copy_out(std::vector<T>& v) const {
        v.resize(n);
        CUDA_CHECK(cudaMemcpy(v.data(), p, bytes(), cudaMemcpyDeviceToHost));
    }
};

template<typename F>
static float time_op(F&& op, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) op();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) op();
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaGetLastError());
    return ms / (float)iters;
}

// ---------------- host data generation and metrics ----------------

static void fill_normal_parallel(std::vector<float>& v, uint64_t seed, float mean = 0.0f, float sigma = 1.0f) {
#pragma omp parallel
    {
        int tid = 0, nt = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nt = omp_get_num_threads();
#endif
        const size_t begin = v.size() * (size_t)tid / (size_t)nt;
        const size_t end = v.size() * (size_t)(tid + 1) / (size_t)nt;
        std::mt19937 rng((unsigned)(seed + 0x9e3779b9u * (uint64_t)(tid + 1)));
        std::normal_distribution<float> dist(mean, sigma);
        for (size_t i = begin; i < end; ++i) v[i] = dist(rng);
    }
}

static std::vector<int> choose_columns(int K, int count, uint64_t seed) {
    count = std::max(1, std::min(K, count));
    std::vector<int> idx(K);
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng((unsigned)seed);
    std::shuffle(idx.begin(), idx.end(), rng);
    idx.resize(count);
    return idx;
}

static void make_activations(std::vector<float>& x, int B, int K, const std::string& kind, uint64_t seed) {
    fill_normal_parallel(x, seed);
    std::mt19937 rng((unsigned)(seed ^ 0xabc123u));
    if (kind == "normal") return;
    if (kind == "fixed_outlier") {
        const int nout = std::max(1, K / 512);  // about 0.2 percent
        std::vector<int> cols = choose_columns(K, nout, seed + 1);
        for (int col : cols) {
            for (int b = 0; b < B; ++b) x[(size_t)b * K + col] *= 50.0f;
        }
        return;
    }
    if (kind == "sparse_spike") {
        const int nout = std::max(1, K / 512);
        std::uniform_real_distribution<float> signpick(0.0f, 1.0f);
        for (int b = 0; b < B; ++b) {
            std::vector<int> cols = choose_columns(K, nout, seed + 11 + b);
            for (int col : cols) {
                const float sign = signpick(rng) < 0.5f ? -1.0f : 1.0f;
                x[(size_t)b * K + col] += sign * 50.0f;
            }
        }
        return;
    }
    if (kind == "lognorm") {
        std::vector<float> cscale(K);
        fill_normal_parallel(cscale, seed + 17);
        for (int col = 0; col < K; ++col) {
            const float s = std::exp(1.2f * cscale[col]);
            for (int b = 0; b < B; ++b) x[(size_t)b * K + col] *= s;
        }
        return;
    }
    std::fprintf(stderr, "unknown activation distribution %s\n", kind.c_str());
    std::exit(2);
}

static void make_weights(std::vector<float>& w, int N, int K, const std::string& kind, uint64_t seed) {
    fill_normal_parallel(w, seed);
    if (kind == "iid") return;
    if (kind == "colout") {
        const int nout = std::max(1, K / 512);
        std::vector<int> cols = choose_columns(K, nout, seed + 101);
        for (int col : cols) {
#pragma omp parallel for schedule(static)
            for (int row = 0; row < N; ++row) w[(size_t)row * K + col] *= 30.0f;
        }
        return;
    }
    if (kind == "heavy") {
        std::vector<float> z(K);
        fill_normal_parallel(z, seed + 103);
        std::vector<float> cscale(K);
        for (int col = 0; col < K; ++col) cscale[col] = std::exp(0.8f * z[col]);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < w.size(); ++i) {
            const int col = (int)(i % (size_t)K);
            w[i] *= cscale[col];
        }
        return;
    }
    std::fprintf(stderr, "unknown weight distribution %s\n", kind.c_str());
    std::exit(2);
}

static void matmul_ref_cpu(const std::vector<float>& W, const std::vector<float>& X,
                           std::vector<float>& Y, int N, int K, int B) {
    Y.assign((size_t)B * N, 0.0f);
#pragma omp parallel for schedule(static)
    for (int row = 0; row < N; ++row) {
        float acc[8];
        for (int b = 0; b < B; ++b) acc[b] = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float wv = W[(size_t)row * K + k];
            for (int b = 0; b < B; ++b) acc[b] += wv * X[(size_t)b * K + k];
        }
        for (int b = 0; b < B; ++b) Y[(size_t)b * N + row] = acc[b];
    }
}

struct Metrics {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double max_rel_sig = 0.0;
    double rms_rel_pct = 0.0;
    double cosine = 0.0;
    double rms_ref = 0.0;
};

static Metrics compute_metrics(const std::vector<float>& ref, const std::vector<float>& out) {
    Metrics m;
    double se = 0.0, sr = 0.0, dot = 0.0, so = 0.0;
    double maxref = 0.0;
    for (float v : ref) maxref = std::max(maxref, (double)std::fabs(v));
    const double sig_threshold = std::max(1e-30, 0.01 * maxref);
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double o = out[i];
        const double e = std::fabs(o - r);
        m.max_abs = std::max(m.max_abs, e);
        const double den = std::max(1e-30, std::fabs(r));
        m.max_rel = std::max(m.max_rel, e / den);
        if (std::fabs(r) >= sig_threshold) m.max_rel_sig = std::max(m.max_rel_sig, e / den);
        se += (o - r) * (o - r);
        sr += r * r;
        so += o * o;
        dot += r * o;
    }
    m.rms_rel_pct = 100.0 * std::sqrt(se / std::max(1e-30, sr));
    m.cosine = dot / std::sqrt(std::max(1e-30, sr) * std::max(1e-30, so));
    m.rms_ref = std::sqrt(sr / std::max<size_t>(1, ref.size()));
    return m;
}

// ---------------- correctness ----------------

static void ref_quantized_cpu(const std::vector<int8_t>& qW, const std::vector<int8_t>& qX,
                              const std::vector<float>& ws, const std::vector<float>& xs,
                              std::vector<float>& Y, int N, int kpad, int B,
                              const Scheme& s) {
    const int gnum = scale_partitions(s, kpad);
    const int wstride = weight_scale_count(s, kpad);
    const int xstride = act_scale_count(s, kpad);
    Y.assign((size_t)B * N, 0.0f);
    for (int row = 0; row < N; ++row) {
        for (int b = 0; b < B; ++b) {
            float out = 0.0f;
            if (s.group == 0) {
                int sum = 0, sumr = 0;
                for (int k = 0; k < kpad; ++k) {
                    const int wv = (int)qW[(size_t)row * kpad + k];
                    sum += wv * (int)qX[(size_t)b * kpad + k];
                    if (s.residual_act) sumr += wv * (int)qX[(size_t)B * kpad + (size_t)b * kpad + k];
                }
                float dotf = (float)sum;
                if (s.residual_act) dotf += (float)sumr * (1.0f / 256.0f);
                out = dotf * ws[row] * xs[b];
            } else {
                for (int g = 0; g < gnum; ++g) {
                    int sum = 0, sumr = 0;
                    const int col0 = g * s.group;
                    for (int i = 0; i < s.group; ++i) {
                        const int k = col0 + i;
                        const int wv = (int)qW[(size_t)row * kpad + k];
                        sum += wv * (int)qX[(size_t)b * kpad + k];
                        if (s.residual_act) sumr += wv * (int)qX[(size_t)B * kpad + (size_t)b * kpad + k];
                    }
                    const int wg = wstride == 1 ? 0 : g;
                    const int xg = xstride == 1 ? 0 : g;
                    float dotf = (float)sum;
                    if (s.residual_act) dotf += (float)sumr * (1.0f / 256.0f);
                    out += dotf * ws[(size_t)row * wstride + wg] * xs[(size_t)b * xstride + xg];
                }
            }
            Y[(size_t)b * N + row] = out;
        }
    }
}

static bool test_int_case(int N, int K, int B, const Scheme& s, unsigned seed, cublasHandle_t) {
    if (!valid_scheme(s)) {
        std::printf("CORRECTNESS FAIL invalid scheme %s\n", s.name);
        return false;
    }
    const int kpad = (int)roundup_size((size_t)K, 512);
    const int gnum = scale_partitions(s, kpad);
    const int wstride = weight_scale_count(s, kpad);
    const int xstride = act_scale_count(s, kpad);

    std::vector<int8_t> qW((size_t)N * kpad, 0), qX((size_t)B * kpad * (s.residual_act ? 2 : 1), 0);
    std::vector<float> ws((size_t)N * wstride), xs((size_t)B * xstride);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qdist(-127,127);
    std::uniform_real_distribution<float> sdist(0.0002f, 0.002f);
    for (int row = 0; row < N; ++row) {
        for (int k = 0; k < K; ++k) qW[(size_t)row * kpad + k] = (int8_t)qdist(rng);
    }
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < K; ++k) {
            qX[(size_t)b * kpad + k] = (int8_t)qdist(rng);
            if (s.residual_act) qX[(size_t)B * kpad + (size_t)b * kpad + k] = (int8_t)qdist(rng);
        }
    }
    for (float& v : ws) v = sdist(rng);
    for (float& v : xs) v = sdist(rng);

    DevBuf<int8_t> dW(qW.size()), dX(qX.size());
    DevBuf<float> dws(ws.size()), dxs(xs.size()), dY((size_t)B * N);
    dW.copy_in(qW); dX.copy_in(qX); dws.copy_in(ws); dxs.copy_in(xs);
    launch_w8a8(dW.p,dX.p,dws.p,dxs.p,dY.p,N,kpad,B,s.group,wstride,xstride,s.residual_act);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got;
    dY.copy_out(got);

    std::vector<float> ref;
    ref_quantized_cpu(qW,qX,ws,xs,ref,N,kpad,B,s);

    double maxabs = 0.0, maxrel = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = std::fabs((double)got[i] - ref[i]);
        maxabs = std::max(maxabs, e);
        maxrel = std::max(maxrel, e / std::max(1e-12, (double)std::fabs(ref[i])));
    }
    const bool ok = maxrel < 2e-4 || maxabs < 2e-5;
    std::printf("correctness_int N=%d K=%d B=%d scheme=%s maxabs=%.3g maxrel=%.3g %s\n",
                N,K,B,s.name,maxabs,maxrel,ok?"PASS":"FAIL");
    (void)gnum;
    return ok;
}

static float act_to_float(__half v) { return __half2float(v); }
static float act_to_float(float v) { return v; }

// Host reference for W8A16: dequantize the int8 weights with their scales and
// multiply by the (already rounded) activation values in fp32.
template<typename ACT>
static void ref_w8a16_cpu(const std::vector<int8_t>& qW, const std::vector<ACT>& X,
                          const std::vector<float>& ws, std::vector<float>& Y,
                          int N, int kpad, int B, int group, int wstride) {
    Y.assign((size_t)B * N, 0.0f);
    for (int row = 0; row < N; ++row) {
        for (int k = 0; k < kpad; ++k) {
            const int g = group == 0 ? 0 : k / group;
            const int wg = wstride == 1 ? 0 : g;
            const float wv = (float)qW[(size_t)row * kpad + k] * ws[(size_t)row * wstride + wg];
            for (int b = 0; b < B; ++b) {
                const float xv = act_to_float(X[(size_t)b * kpad + k]);
                Y[(size_t)b * N + row] += wv * xv;
            }
        }
    }
}

static bool test_w8a16_case(int N, int K, int B, int group, unsigned seed) {
    const int kpad = (int)roundup_size((size_t)K, 512);
    const int wstride = group == 0 ? 1 : kpad / group;
    std::vector<int8_t> qW((size_t)N * kpad, 0);
    std::vector<float> ws((size_t)N * wstride);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qdist(-127,127);
    std::uniform_real_distribution<float> sdist(0.0002f, 0.002f);
    for (int row = 0; row < N; ++row) {
        for (int k = 0; k < K; ++k) qW[(size_t)row * kpad + k] = (int8_t)qdist(rng);
    }
    for (float& v : ws) v = sdist(rng);

    std::vector<float> Xf((size_t)B * kpad, 0.0f);
    fill_normal_parallel(Xf, seed + 3);
    bool ok = true;
    for (int act = 0; act < 2; ++act) {
        std::vector<float> ref;
        std::vector<float> got;
        DevBuf<int8_t> dW(qW.size());
        DevBuf<float> dws(ws.size()), dY((size_t)B * N);
        dW.copy_in(qW); dws.copy_in(ws);
        if (act == 0) {
            std::vector<__half> Xh(Xf.size());
            for (size_t i = 0; i < Xf.size(); ++i) Xh[i] = __float2half(Xf[i]);
            DevBuf<__half> dX(Xh.size());
            dX.copy_in(Xh);
            launch_w8a16<__half>(dW.p,dX.p,dws.p,dY.p,N,kpad,B,group,wstride);
            ref_w8a16_cpu<__half>(qW,Xh,ws,ref,N,kpad,B,group,wstride);
        } else {
            DevBuf<float> dX(Xf.size());
            dX.copy_in(Xf);
            launch_w8a16<float>(dW.p,dX.p,dws.p,dY.p,N,kpad,B,group,wstride);
            ref_w8a16_cpu<float>(qW,Xf,ws,ref,N,kpad,B,group,wstride);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        dY.copy_out(got);
        Metrics m = compute_metrics(ref,got);
        const bool pass = m.rms_rel_pct < 0.01;
        ok = ok && pass;
        std::printf("correctness_w8a16 N=%d K=%d B=%d group=%d act=%s rmsrel=%.5g%% maxabs=%.3g %s\n",
                    N,K,B,group,act==0?"fp16":"fp32",m.rms_rel_pct,m.max_abs,pass?"PASS":"FAIL");
    }
    return ok;
}

static bool test_quant_device(unsigned seed) {
    const int rows = 9, K = 177;
    const int kpad = (int)roundup_size((size_t)K, 512);
    std::vector<float> x((size_t)rows * K);
    fill_normal_parallel(x, seed);
    bool ok = true;
    for (int group : {16,64,128}) {
        for (bool grouped : {false,true}) {
            for (bool residual : {false,true}) {
                std::vector<int8_t> qh;
                std::vector<float> sh;
                quantize_rows_cpu(x,rows,K,kpad,group,grouped,qh,sh,nullptr,residual);
                DevBuf<float> dx(x.size()), ds(sh.size());
                DevBuf<int8_t> dq(qh.size());
                dx.copy_in(x);
                launch_quant_rows(dx.p,dq.p,ds.p,rows,K,kpad,group,grouped,residual);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<int8_t> qgot;
                std::vector<float> sgot;
                dq.copy_out(qgot); ds.copy_out(sgot);
                int qbad = 0, sbad = 0;
                for (size_t i = 0; i < qh.size(); ++i) {
                    const size_t plane = (size_t)rows * (size_t)kpad;
                    const bool is_res = residual && i >= plane;
                    const int qdiff = std::abs((int)qh[i] - (int)qgot[i]);
                    if ((!is_res && qdiff != 0) || (is_res && qdiff > 1)) ++qbad;
                }
                for (size_t i = 0; i < sh.size(); ++i) {
                    const float den = std::max(1e-30f, std::fabs(sh[i]));
                    if (std::fabs(sh[i] - sgot[i]) / den > 1e-6f) ++sbad;
                }
                const bool pass = qbad == 0 && sbad == 0;
                ok = ok && pass;
                std::printf("correctness_quant group=%d grouped=%d residual=%d qbad=%d sbad=%d %s\n",
                            group,(int)grouped,(int)residual,qbad,sbad,pass?"PASS":"FAIL");
            }
        }
    }
    return ok;
}

static void cublas_fp32_rowmajor(cublasHandle_t handle,
                                 const float* W, const float* X, float* Y,
                                 int N, int K, int B) {
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major Y[B,N] is column-major Y^T[N,B]. W row-major is W^T in column-major storage.
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                             N, B, K, &alpha,
                             W, K, X, K, &beta, Y, N));
}

static void cublas_fp16_rowmajor(cublasHandle_t handle,
                                 const __half* W, const __half* X, __half* Y,
                                 int N, int K, int B) {
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                              N, B, K, &alpha,
                              W, CUDA_R_16F, K,
                              X, CUDA_R_16F, K,
                              &beta,
                              Y, CUDA_R_16F, N,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

static bool test_fp16_and_cublas(cublasHandle_t handle, unsigned seed) {
    const int N = 37, K = 64, B = 4;
    std::vector<float> W((size_t)N*K), X((size_t)B*K);
    fill_normal_parallel(W, seed);
    fill_normal_parallel(X, seed + 1);
    std::vector<float> ref;
    matmul_ref_cpu(W,X,ref,N,K,B);

    DevBuf<float> dW(W.size()), dX(X.size()), dY((size_t)B*N);
    dW.copy_in(W); dX.copy_in(X);
    cublas_fp32_rowmajor(handle,dW.p,dX.p,dY.p,N,K,B);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got;
    dY.copy_out(got);
    Metrics mf = compute_metrics(ref,got);
    const bool okf = mf.rms_rel_pct < 0.01;
    std::printf("correctness_cublas_fp32 rmsrel=%.5g%% maxabs=%.3g %s\n",mf.rms_rel_pct,mf.max_abs,okf?"PASS":"FAIL");

    std::vector<__half> Wh(W.size()), Xh(X.size());
    std::vector<float> Whf(W.size()), Xhf(X.size());
    for (size_t i = 0; i < W.size(); ++i) { Wh[i] = __float2half(W[i]); Whf[i] = __half2float(Wh[i]); }
    for (size_t i = 0; i < X.size(); ++i) { Xh[i] = __float2half(X[i]); Xhf[i] = __half2float(Xh[i]); }
    std::vector<float> href;
    matmul_ref_cpu(Whf,Xhf,href,N,K,B);
    DevBuf<__half> dWh(Wh.size()), dXh(Xh.size());
    DevBuf<float> dYh((size_t)B*N);
    dWh.copy_in(Wh); dXh.copy_in(Xh);
    launch_fp16(dWh.p,dXh.p,dYh.p,N,K,B);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> gotfh;
    dYh.copy_out(gotfh);
    Metrics mh = compute_metrics(href,gotfh);
    const bool okh = mh.rms_rel_pct < 0.01;
    std::printf("correctness_fp16_kernel rmsrel=%.5g%% maxabs=%.3g %s\n",mh.rms_rel_pct,mh.max_abs,okh?"PASS":"FAIL");

    DevBuf<__half> dYhh((size_t)B*N);
    cublas_fp16_rowmajor(handle,dWh.p,dXh.p,dYhh.p,N,K,B);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__half> gotch;
    dYhh.copy_out(gotch);
    std::vector<float> gotcf(gotch.size());
    for (size_t i = 0; i < gotch.size(); ++i) gotcf[i] = __half2float(gotch[i]);
    Metrics mc = compute_metrics(href,gotcf);
    const bool okc = mc.rms_rel_pct < 0.05;
    std::printf("correctness_cublas_fp16 rmsrel=%.5g%% maxabs=%.3g %s\n",mc.rms_rel_pct,mc.max_abs,okc?"PASS":"FAIL");
    return okf && okh && okc;
}

static int run_correctness(int device) {
    CUDA_CHECK(cudaSetDevice(device));
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    bool ok = true;

    const Scheme rowtoken{0,false,false,"rowtoken"};
    const Scheme g16{16,true,true,"g16_both"};
    const Scheme g64{64,true,true,"g64_both"};
    const Scheme g128{128,true,true,"g128_both"};
    const Scheme roww_xg64{64,false,true,"roww_xg64"};
    const Scheme wg128_xtoken{128,true,false,"wg128_xtoken"};
    const Scheme rowtoken_res{0,false,false,"rowtoken_resq",true};
    const Scheme wg128_xtoken_res{128,true,false,"wg128_xtoken_resq",true};
    const Scheme g64_res{64,true,true,"g64_both_resq",true};

    ok &= test_int_case(1,16,1,g16,11,handle);
    ok &= test_int_case(7,64,1,g64,12,handle);
    ok &= test_int_case(33,80,4,g64,13,handle);
    ok &= test_int_case(65,512,8,g128,14,handle);
    ok &= test_int_case(19,4096,8,g64,15,handle);
    ok &= test_int_case(23,4096,1,rowtoken,16,handle);
    ok &= test_int_case(23,4096,8,rowtoken,17,handle);
    ok &= test_int_case(29,1024,4,roww_xg64,18,handle);
    ok &= test_int_case(29,1024,4,wg128_xtoken,19,handle);
    ok &= test_int_case(5,14336,4,g128,20,handle);
    ok &= test_int_case(23,4096,1,rowtoken_res,21,handle);
    ok &= test_int_case(29,1024,4,wg128_xtoken_res,22,handle);
    ok &= test_int_case(33,1024,8,g64_res,23,handle);
    ok &= test_quant_device(23);
    ok &= test_fp16_and_cublas(handle,31);
    ok &= test_w8a16_case(1,16,1,16,41);
    ok &= test_w8a16_case(7,64,1,64,42);
    ok &= test_w8a16_case(33,80,4,64,43);
    ok &= test_w8a16_case(65,512,8,128,44);
    ok &= test_w8a16_case(19,4096,8,64,45);
    ok &= test_w8a16_case(23,4096,1,0,46);
    ok &= test_w8a16_case(23,4096,8,0,47);
    ok &= test_w8a16_case(5,14336,4,128,48);
    ok &= test_w8a16_case(29,1024,4,16,49);

    CUBLAS_CHECK(cublasDestroy(handle));
    std::printf("correctness_summary %s\n", ok?"PASS":"FAIL");
    return ok ? 0 : 1;
}

// ---------------- accuracy ----------------

struct AccuracyCase {
    int N, K, B;
    const char* wdist;
    const char* xdist;
};

static void print_acc_line(const AccuracyCase& c, const char* scheme, const Metrics& m) {
    std::printf("ACC,N=%d,K=%d,B=%d,wd=%s,xd=%s,scheme=%s,max_abs=%.6g,max_rel=%.6g,max_rel_sig=%.6g,rms_rel_pct=%.6g,cosine=%.9g,rms_ref=%.6g\n",
                c.N,c.K,c.B,c.wdist,c.xdist,scheme,m.max_abs,m.max_rel,m.max_rel_sig,m.rms_rel_pct,m.cosine,m.rms_ref);
}

// Weight files contain native little-endian uint32 N,K followed by row-major fp32.
static bool read_weights(const std::string& path, int& N, int& K, std::vector<float>& W) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::perror("weights file"); return false; }
    uint32_t dims[2] = {};
    bool ok = std::fread(dims, sizeof(uint32_t), 2, f) == 2;
    // Bound host allocation and keep the fp16 device baseline below 128 MiB.
    ok = ok && dims[0] > 0 && dims[0] <= 65536 && dims[1] > 0 && dims[1] <= 65536
            && (uint64_t)dims[0] * dims[1] <= 64u * 1024u * 1024u;
    if (ok) {
        N = (int)dims[0]; K = (int)dims[1];
        W.resize((size_t)N * K);
        ok = std::fread(W.data(), sizeof(float), W.size(), f) == W.size()
             && std::fgetc(f) == EOF && !std::ferror(f);
        for (float v : W) ok = ok && std::isfinite(v);
    }
    std::fclose(f);
    if (!ok) std::fprintf(stderr, "invalid weights file: expected bounded N,K and finite fp32 payload\n");
    return ok;
}

static int run_accuracy(int device, int part, const std::string& weights_file = "",
                        const std::string& xdist = "normal") {
    int real_N = 0, real_K = 0;
    std::vector<float> real_W;
    if (!weights_file.empty() && !read_weights(weights_file, real_N, real_K, real_W)) return 2;
    CUDA_CHECK(cudaSetDevice(device));

    std::vector<Scheme> schemes = {
        Scheme{0,false,false,"row_token"},
        Scheme{128,false,true,"roww_xg128"},
        Scheme{128,true,false,"wg128_xtoken"},
        Scheme{128,true,true,"g128_both"},
        Scheme{64,true,true,"g64_both"},
        Scheme{32,true,true,"g32_both"},
        Scheme{16,true,true,"g16_both"},
        Scheme{0,false,false,"row_token_resq",true},
        Scheme{128,true,false,"wg128_xtoken_resq",true},
        Scheme{64,true,false,"wg64_xtoken_resq",true},
        Scheme{32,true,false,"wg32_xtoken_resq",true},
        Scheme{16,true,false,"wg16_xtoken_resq",true},
    };

    std::vector<AccuracyCase> cases;
    for (const char* xd : {"normal","fixed_outlier","sparse_spike","lognorm"}) {
        cases.push_back({4096,4096,1,"iid",xd});
    }
    for (const char* wd : {"colout","heavy"}) {
        cases.push_back({4096,4096,1,wd,"fixed_outlier"});
        cases.push_back({4096,4096,1,wd,"lognorm"});
    }
    cases.push_back({4096,4096,8,"iid","fixed_outlier"});
    cases.push_back({4096,4096,8,"iid","lognorm"});
    cases.push_back({4096,14336,1,"colout","fixed_outlier"});
    cases.push_back({4096,14336,1,"colout","lognorm"});
    cases.push_back({14336,4096,1,"colout","fixed_outlier"});
    cases.push_back({4096,14336,8,"colout","fixed_outlier"});

    if (!weights_file.empty()) {
        cases = {{real_N,real_K,8,"real",xdist.c_str()}};
        schemes = {Scheme{64,true,true,"g64_both"},
                   Scheme{16,true,false,"wg16_xtoken_resq",true}};
    }
    uint64_t seedbase = 1000;
    for (const AccuracyCase& c : cases) {
        const bool is_large = !(c.N == 4096 && c.K == 4096);
        if ((part == 1 && is_large) || (part == 2 && !is_large)) continue;
        const int kpad = (int)roundup_size((size_t)c.K, 512);
        std::vector<float> W((size_t)c.N * c.K);
        std::vector<float> X((size_t)c.B * c.K);
        const uint64_t seed = seedbase + (uint64_t)c.N * 131u + (uint64_t)c.K * 17u + (uint64_t)c.B;
        if (weights_file.empty()) make_weights(W,c.N,c.K,c.wdist,seed);
        else W = real_W;
        make_activations(X,c.B,c.K,c.xdist,seed + 5);
        double xse = 0.0, xmax = 0.0;
        for (float v : X) {
            xse += (double)v * v;
            xmax = std::max(xmax, (double)std::fabs(v));
        }
        const double xrms = std::sqrt(xse / std::max<size_t>(1, X.size()));
        std::printf("XSTATS,N=%d,K=%d,B=%d,xd=%s,xmax=%.6g,xrms=%.6g,xmax_over_rms=%.6g\n",
                    c.N,c.K,c.B,c.xdist,xmax,xrms,xmax / std::max(1e-30, xrms));
        std::vector<float> ref;
        matmul_ref_cpu(W,X,ref,c.N,c.K,c.B);

        // fp16 realistic baseline: fp16 weights/activations, fp32 accumulation in the custom kernel.
        std::vector<__half> Wh(W.size()), Xh(X.size());
        for (size_t i = 0; i < W.size(); ++i) Wh[i] = __float2half(W[i]);
        for (size_t i = 0; i < X.size(); ++i) Xh[i] = __float2half(X[i]);
        {
            DevBuf<__half> dWh(Wh.size()), dXh(Xh.size());
            DevBuf<float> dYh(ref.size());
            dWh.copy_in(Wh); dXh.copy_in(Xh);
            launch_fp16(dWh.p,dXh.p,dYh.p,c.N,c.K,c.B);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> out;
            dYh.copy_out(out);
            print_acc_line(c,"fp16_fp32acc",compute_metrics(ref,out));
        }

        // Activation input is fp32 here to isolate W8A8 dynamic quantization. Static weight
        // quantization is done on CPU so peak device memory stays far below the fp32 matrix size.
        DevBuf<float> dXf(X.size());
        dXf.copy_in(X);

        // Several schemes intentionally share the same static weight quantization.
        // Cache those CPU copies; each scheme still copies only its own tensors to the GPU.
        struct WeightQuantCache {
            int group;
            bool grouped;
            std::vector<int8_t> qW;
            std::vector<float> wsc;
        };
        std::vector<WeightQuantCache> wcache;
        for (const Scheme& s : schemes) {
            const int wg = s.group_weights ? s.group : 0;
            bool present = false;
            for (const auto& q : wcache) present = present || (q.group == wg && q.grouped == s.group_weights);
            if (!present) {
                WeightQuantCache q;
                q.group = wg;
                q.grouped = s.group_weights;
                quantize_rows_cpu(W,c.N,c.K,kpad,s.group,s.group_weights,q.qW,q.wsc);
                wcache.push_back(std::move(q));
            }
        }

        for (const Scheme& s : schemes) {
            const int cache_group = s.group_weights ? s.group : 0;
            const WeightQuantCache* qwptr = nullptr;
            for (const auto& q : wcache) {
                if (q.group == cache_group && q.grouped == s.group_weights) qwptr = &q;
            }
            if (!qwptr) {
                std::fprintf(stderr, "internal weight quantization cache miss\n");
                return 2;
            }
            const std::vector<int8_t>& qW = qwptr->qW;
            const std::vector<float>& wsc = qwptr->wsc;

            const int gnum = scale_partitions(s,kpad);
            const int wstride = weight_scale_count(s,kpad);
            const int xstride = act_scale_count(s,kpad);
            DevBuf<int8_t> dqW(qW.size()), dqX((size_t)c.B * kpad * (s.residual_act ? 2 : 1));
            DevBuf<float> dwsc(wsc.size()), dxsc((size_t)c.B * xstride), dY(ref.size());
            dqW.copy_in(qW);
            dwsc.copy_in(wsc);
            launch_quant_rows(dXf.p,dqX.p,dxsc.p,c.B,c.K,kpad,s.group,s.group_acts,s.residual_act);
            CUDA_CHECK(cudaGetLastError());
            launch_w8a8(dqW.p,dqX.p,dwsc.p,dxsc.p,dY.p,c.N,kpad,c.B,s.group,wstride,xstride,s.residual_act);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> out;
            dY.copy_out(out);
            print_acc_line(c,s.name,compute_metrics(ref,out));
            (void)gnum;
        }

        // W8A16 variants: the same static weight quantizations, but fp16/fp32
        // activations and in-kernel dequantization. There is no activation
        // quantization step, so the only added error is fp16 input rounding.
        {
            std::vector<__half> Xhp((size_t)c.B * kpad, __float2half(0.0f));
            std::vector<float> Xfp((size_t)c.B * kpad, 0.0f);
            for (int b = 0; b < c.B; ++b) {
                for (int k = 0; k < c.K; ++k) {
                    Xhp[(size_t)b * kpad + k] = __float2half(X[(size_t)b * c.K + k]);
                    Xfp[(size_t)b * kpad + k] = X[(size_t)b * c.K + k];
                }
            }
            DevBuf<__half> dXhp(Xhp.size());
            DevBuf<float> dXfp(Xfp.size()), dY16(ref.size());
            dXhp.copy_in(Xhp);
            dXfp.copy_in(Xfp);
            for (int wg16 : {0, 64, 16}) {
                if (!weights_file.empty() && wg16 == 0) continue;
                const WeightQuantCache* qwptr = nullptr;
                for (const auto& q : wcache) {
                    if (q.group == wg16 && q.grouped == (wg16 != 0)) qwptr = &q;
                }
                if (!qwptr) {
                    std::fprintf(stderr, "internal weight quantization cache miss (w8a16)\n");
                    return 2;
                }
                const int wstride = wg16 == 0 ? 1 : kpad / wg16;
                DevBuf<int8_t> dqW(qwptr->qW.size());
                DevBuf<float> dwsc(qwptr->wsc.size());
                dqW.copy_in(qwptr->qW);
                dwsc.copy_in(qwptr->wsc);
                char name[32];
                std::snprintf(name, sizeof(name), "w8a16_%s", wg16 == 0 ? "wrow" : (wg16 == 64 ? "wg64" : "wg16"));
                launch_w8a16<__half>(dqW.p,dXhp.p,dwsc.p,dY16.p,c.N,kpad,c.B,wg16,wstride);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> out;
                dY16.copy_out(out);
                print_acc_line(c,name,compute_metrics(ref,out));
                std::snprintf(name, sizeof(name), "w8a16f_%s", wg16 == 0 ? "wrow" : (wg16 == 64 ? "wg64" : "wg16"));
                launch_w8a16<float>(dqW.p,dXfp.p,dwsc.p,dY16.p,c.N,kpad,c.B,wg16,wstride);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());
                dY16.copy_out(out);
                print_acc_line(c,name,compute_metrics(ref,out));
            }
        }

        // Calibrated-outlier hybrid experiment. This is an accuracy model of the proposed
        // fallback, not a fused production kernel: the top 1 percent of input channels by
        // mean absolute activation in this batch are removed from the int8 bulk and their
        // fp16 correction is added on CPU. Production selection would use calibration data,
        // so this is best read as an upper-bound mechanism test rather than a completed recipe.
        if (weights_file.empty() && std::string(c.xdist) != "normal") {
            const int nout = std::max(1, c.K / 100);
            std::vector<double> score(c.K, 0.0);
            for (int b = 0; b < c.B; ++b) {
                for (int col = 0; col < c.K; ++col) {
                    score[col] += std::fabs(X[(size_t)b * c.K + col]);
                }
            }
            std::vector<int> ord(c.K);
            std::iota(ord.begin(), ord.end(), 0);
            std::nth_element(ord.begin(), ord.begin() + nout, ord.end(),
                             [&](int a, int b) { return score[a] > score[b]; });
            ord.resize(nout);
            std::vector<uint8_t> mask(c.K, 0);
            for (int col : ord) mask[col] = 1;

            std::vector<float> Xbulk = X;
            for (int col : ord) {
                for (int b = 0; b < c.B; ++b) Xbulk[(size_t)b * c.K + col] = 0.0f;
            }

            const Scheme hs{64,true,true,"hybrid_g64_fp16out1pct"};
            std::vector<int8_t> qW;
            std::vector<float> wsc;
            quantize_rows_cpu(W,c.N,c.K,kpad,hs.group,hs.group_weights,qW,wsc,&mask);
            const int wstride = weight_scale_count(hs,kpad);
            const int xstride = act_scale_count(hs,kpad);
            DevBuf<float> dXbulk(Xbulk.size());
            DevBuf<int8_t> dqW(qW.size()), dqX((size_t)c.B * kpad);
            DevBuf<float> dwsc(wsc.size()), dxsc((size_t)c.B * xstride), dY(ref.size());
            dXbulk.copy_in(Xbulk);
            dqW.copy_in(qW);
            dwsc.copy_in(wsc);
            launch_quant_rows(dXbulk.p,dqX.p,dxsc.p,c.B,c.K,kpad,hs.group,hs.group_acts);
            CUDA_CHECK(cudaGetLastError());
            launch_w8a8(dqW.p,dqX.p,dwsc.p,dxsc.p,dY.p,c.N,kpad,c.B,hs.group,wstride,xstride,false);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> out;
            dY.copy_out(out);

#pragma omp parallel for schedule(static)
            for (int row = 0; row < c.N; ++row) {
                for (int b = 0; b < c.B; ++b) {
                    float corr = 0.0f;
                    for (int col : ord) {
                        const float wh = __half2float(__float2half(W[(size_t)row * c.K + col]));
                        const float xh = __half2float(__float2half(X[(size_t)b * c.K + col]));
                        corr += wh * xh;
                    }
                    out[(size_t)b * c.N + row] += corr;
                }
            }
            print_acc_line(c,hs.name,compute_metrics(ref,out));
        }
    }
    return 0;
}

// ---------------- benchmarks ----------------

struct Shape {
    int N, K;
};

static double int8_logical_bytes(int N,int Kpad,int B,const Scheme&s) {
    const int gnum = scale_partitions(s,Kpad);
    const double wbytes = (double)N * Kpad;
    const double wsbytes = (double)N * weight_scale_count(s,Kpad) * 4.0;
    const double xbytes = (double)B * Kpad * (s.residual_act ? 2.0 : 1.0);
    const double xsbytes = (double)B * act_scale_count(s,Kpad) * 4.0;
    const double ybytes = (double)B * N * 4.0;
    (void)gnum;
    return wbytes + wsbytes + xbytes + xsbytes + ybytes;
}

static int run_bench(int device) {
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop,device));
    std::printf("device,index=%d,name=%s,cc=%d.%d,sm=%d,memclock_khz=%d,buswidth=%d,shared_per_block=%zu,shared_per_sm=%zu,regs_per_sm=%d\n",
                device,prop.name,prop.major,prop.minor,prop.multiProcessorCount,prop.memoryClockRate,prop.memoryBusWidth,
                prop.sharedMemPerBlock,prop.sharedMemPerMultiprocessor,prop.regsPerMultiprocessor);

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    const std::vector<Shape> shapes = {
        {2048,2048},
        {4096,4096},
        {8192,8192},
        {14336,4096},
        {4096,14336},
    };
    const std::vector<Scheme> schemes = {
        Scheme{0,false,false,"row_token"},
        Scheme{128,true,true,"g128_both"},
        Scheme{64,true,true,"g64_both"},
        Scheme{32,true,true,"g32_both"},
        Scheme{16,true,true,"g16_both"},
        Scheme{0,false,false,"row_token_resq",true},
        Scheme{128,true,false,"wg128_xtoken_resq",true},
        Scheme{64,true,false,"wg64_xtoken_resq",true},
        Scheme{32,true,false,"wg32_xtoken_resq",true},
        Scheme{16,true,false,"wg16_xtoken_resq",true},
    };
    const std::vector<int> batches = {1,4,8};
    constexpr double MiB = 1024.0 * 1024.0;

    for (const Shape& sh : shapes) {
        const int kpad = (int)roundup_size((size_t)sh.K,512);
        if (kpad != sh.K) {
            std::fprintf(stderr, "internal benchmark shape K must already be 512-aligned\n");
            return 2;
        }
        const size_t nw = (size_t)sh.N * kpad;
        const int maxB = 8;
        int maxgroups = 1;
        for (const Scheme& s : schemes) maxgroups = std::max(maxgroups, scale_partitions(s,kpad));

        {
            DevBuf<int8_t> dqW(nw), dqX((size_t)maxB * kpad * 2);
            DevBuf<float> dwsc((size_t)sh.N * maxgroups), dxsc((size_t)maxB * maxgroups);
            DevBuf<float> dY((size_t)maxB * sh.N), dXf((size_t)maxB * sh.K);
            DevBuf<int> dummy(1);
            fill_i8(dqW.p,dqW.n,77);
            fill_i8(dqX.p,dqX.n,78);
            fill_f32(dXf.p,dXf.n,79);
            {
                std::vector<float> onesw(dwsc.n, 0.01f), onesx(dxsc.n, 0.01f);
                dwsc.copy_in(onesw); dxsc.copy_in(onesx);
            }

            const double bwbytes = (double)nw;
            const size_t nvec = nw / 16;
            const int bwblocks = (int)std::min<size_t>(1024, std::max<size_t>(1,(nvec + 255) / 256));
            float bwms = time_op([&]{ bw_read_kernel<<<bwblocks,256>>>(reinterpret_cast<const int4*>(dqW.p),nvec,dummy.p); },5,50);
            std::printf("BENCH,N=%d,K=%d,B=0,impl=read_only_bw,group=0,ms=%.6f,gbps=%.2f,speedup_vs_custom_fp16=1.000\n",
                        sh.N,sh.K,bwms,bwbytes/(bwms*1e6));

            DevBuf<__half> dWh((size_t)sh.N * sh.K), dXh((size_t)maxB * sh.K), dYh((size_t)maxB * sh.N);
            fill_f16(dWh.p,dWh.n,81);
            fill_f16(dXh.p,dXh.n,82);

            for (int B : batches) {
                const float qms64 = time_op([&]{ launch_quant_rows(dXf.p,dqX.p,dxsc.p,B,sh.K,kpad,64,true,false); },5,100);
                std::printf("BENCH,N=%d,K=%d,B=%d,impl=act_quant_g64,group=64,ms=%.6f,gbps=%.2f,speedup_vs_custom_fp16=1.000\n",
                            sh.N,sh.K,B,qms64,((double)B*sh.K*5.0)/(qms64*1e6));
                const float qms64r = time_op([&]{ launch_quant_rows(dXf.p,dqX.p,dxsc.p,B,sh.K,kpad,64,true,true); },5,100);
                std::printf("BENCH,N=%d,K=%d,B=%d,impl=act_quant_g64_resq,group=64,ms=%.6f,gbps=%.2f,speedup_vs_custom_fp16=1.000\n",
                            sh.N,sh.K,B,qms64r,((double)B*sh.K*6.0)/(qms64r*1e6));
                const float qmstokenr = time_op([&]{ launch_quant_rows(dXf.p,dqX.p,dxsc.p,B,sh.K,kpad,64,false,true); },5,100);
                std::printf("BENCH,N=%d,K=%d,B=%d,impl=act_quant_token_resq,group=0,ms=%.6f,gbps=%.2f,speedup_vs_custom_fp16=1.000\n",
                            sh.N,sh.K,B,qmstokenr,((double)B*sh.K*6.0)/(qmstokenr*1e6));

                const float fp16ms_custom = time_op([&]{ launch_fp16(dWh.p,dXh.p,dY.p,sh.N,sh.K,B); },5,100);
                const double hbytes_custom = (double)sh.N*sh.K*2.0 + (double)B*sh.K*2.0 + (double)B*sh.N*4.0;
                std::printf("BENCH,N=%d,K=%d,B=%d,impl=custom_fp16_fp32acc,group=0,ms=%.6f,gbps=%.2f,speedup_vs_custom_fp16=1.000\n",
                            sh.N,sh.K,B,fp16ms_custom,hbytes_custom/(fp16ms_custom*1e6));

                const float hms = time_op([&]{ cublas_fp16_rowmajor(handle,dWh.p,dXh.p,dYh.p,sh.N,sh.K,B); },5,100);
                const double hbytes = (double)sh.N*sh.K*2.0 + (double)B*sh.K*2.0 + (double)B*sh.N*2.0;
                std::printf("BENCH,N=%d,K=%d,B=%d,impl=cublas_fp16_compute32,group=0,ms=%.6f,gbps=%.2f,speedup_vs_custom_fp16=%.3f\n",
                            sh.N,sh.K,B,hms,hbytes/(hms*1e6),fp16ms_custom/hms);

                for (const Scheme& s : schemes) {
                    const int wstride = weight_scale_count(s,kpad);
                    const int xstride = act_scale_count(s,kpad);
                    const float ms = time_op([&]{
                        launch_w8a8(dqW.p,dqX.p,dwsc.p,dxsc.p,dY.p,sh.N,kpad,B,s.group,wstride,xstride,s.residual_act);
                    },5,100);
                    const double bytes = int8_logical_bytes(sh.N,kpad,B,s);
                    std::printf("BENCH,N=%d,K=%d,B=%d,impl=w8a8_dp4a_%s,group=%d,ms=%.6f,gbps=%.2f,speedup_vs_custom_fp16=%.3f\n",
                                sh.N,sh.K,B,s.name,s.group,ms,bytes/(ms*1e6),fp16ms_custom/ms);
                }

                // W8A16: int8 weights dequantized in-kernel, fp16 activations.
                // dXh rows are K == kpad elements, which matches the padded layout.
                for (int wg16 : {0, 64, 16}) {
                    const int wstride = wg16 == 0 ? 1 : kpad / wg16;
                    const float ms = time_op([&]{
                        launch_w8a16<__half>(dqW.p,dXh.p,dwsc.p,dY.p,sh.N,kpad,B,wg16,wstride);
                    },5,100);
                    const double bytes = (double)nw + (double)sh.N * wstride * 4.0
                                       + (double)B * kpad * 2.0 + (double)B * sh.N * 4.0;
                    std::printf("BENCH,N=%d,K=%d,B=%d,impl=w8a16_%s,group=%d,ms=%.6f,gbps=%.2f,speedup_vs_custom_fp16=%.3f\n",
                                sh.N,sh.K,B,wg16==0?"wrow":(wg16==64?"wg64":"wg16"),wg16,ms,bytes/(ms*1e6),fp16ms_custom/ms);
                }
            }
        }

        // cuBLAS fp32 in a separate allocation phase. The 8192x8192 fp32 matrix alone is
        // exactly 256 MiB, so it is intentionally skipped to keep this harness small.
        if ((double)sh.N * sh.K * 4.0 < 256.0 * MiB) {
            const int maxB = 8;
            DevBuf<float> dWf((size_t)sh.N * sh.K), dXf2((size_t)maxB * sh.K), dYf((size_t)maxB * sh.N);
            fill_f32(dWf.p,dWf.n,83);
            fill_f32(dXf2.p,dXf2.n,84);
            for (int B : batches) {
                float ms = time_op([&]{ cublas_fp32_rowmajor(handle,dWf.p,dXf2.p,dYf.p,sh.N,sh.K,B); },5,50);
                const double bytes = (double)sh.N*sh.K*4.0 + (double)B*sh.K*4.0 + (double)B*sh.N*4.0;
                std::printf("BENCH,N=%d,K=%d,B=%d,impl=cublas_fp32,group=0,ms=%.6f,gbps=%.2f,speedup_vs_custom_fp16=NA\n",
                            sh.N,sh.K,B,ms,bytes/(ms*1e6));
            }
        } else {
            std::printf("BENCH,N=%d,K=%d,B=0,impl=cublas_fp32,group=0,ms=nan,gbps=nan,speedup_vs_custom_fp16=SKIPPED_256MIB_CAP\n",sh.N,sh.K);
        }
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    return 0;
}

// ---------------- main ----------------

static void usage(const char* argv0) {
    std::fprintf(stderr,
        "usage: %s --mode correctness|accuracy|accuracy-core|accuracy-large|bench [--device N]\n"
        "  correctness: integer-exact kernel, quantizer, fp16, and cuBLAS layout tests\n"
        "  accuracy: synthetic normal/outlier activation distributions vs fp32 reference\n"
        "  accuracy-core / accuracy-large: split accuracy runs for short validation jobs\n"
        "  bench: streaming bandwidth, dp4a, fp16, and cuBLAS timings\n"
        "  accuracy --weights-file FILE: full real matrix, B=8, four int8 variants + fp16 baseline\n"
        "    FILE: little-endian uint32 N,K then N*K finite fp32 row-major values (max 64M)\n"
        "    --activation-dist normal|fixed_outlier|sparse_spike|lognorm (default normal)\n", argv0);
}

int main(int argc, char** argv) {
    std::string mode, weights_file, xdist = "normal";
    int device = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--device" && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (a == "--weights-file" && i + 1 < argc) weights_file = argv[++i];
        else if (a == "--activation-dist" && i + 1 < argc) xdist = argv[++i];
        else if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "unknown/incomplete argument %s\n", a.c_str()); usage(argv[0]); return 2; }
    }
    if (mode.empty()) { usage(argv[0]); return 2; }

    if ((!weights_file.empty() || xdist != "normal") && mode != "accuracy") {
        std::fprintf(stderr, "file/distribution options require --mode accuracy\n"); return 2;
    }
    if (xdist != "normal" && xdist != "fixed_outlier" && xdist != "sparse_spike" && xdist != "lognorm") {
        std::fprintf(stderr, "unknown activation distribution\n"); return 2;
    }
    if (weights_file.empty() && xdist != "normal") {
        std::fprintf(stderr, "--activation-dist requires --weights-file\n"); return 2;
    }
    if (mode == "correctness") return run_correctness(device);
    if (mode == "accuracy") return run_accuracy(device,0,weights_file,xdist);
    if (mode == "accuracy-core") return run_accuracy(device,1);
    if (mode == "accuracy-large") return run_accuracy(device,2);
    if (mode == "bench") return run_bench(device);
    usage(argv[0]);
    return 2;
}
