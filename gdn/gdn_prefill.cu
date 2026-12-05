#include "gdn_kernel.h"

#include <cublas_v2.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int GDN_DIM = 128;
constexpr int PREP_THREADS = 256;
constexpr int STATE_THREADS = 256;
constexpr int STATE_VTILE = 16;
constexpr int STATE_LD = STATE_VTILE + 1;

struct alignas(8) prefill_half4 {
    __half x;
    __half y;
    __half z;
    __half w;
};

__device__ __forceinline__ float4 load_prefill_half4(const __half* p) {
    const prefill_half4 h = *reinterpret_cast<const prefill_half4*>(p);
    return make_float4(__half2float(h.x), __half2float(h.y), __half2float(h.z), __half2float(h.w));
}

__device__ __forceinline__ void store_float4(float* p, float4 x) {
    *reinterpret_cast<float4*>(p) = x;
}

template <int WIDTH>
__device__ __forceinline__ float prefill_reduce_sum(float x) {
#pragma unroll
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    }
    return x;
}

__device__ __forceinline__ float prefill_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ int prefill_key_head_for(int hv, int hk, int hv_count, gdn_kv_map map) {
    if (map == GDN_KV_MODULO) {
        return hv % hk;
    }
    return hv / (hv_count / hk);
}

struct prefill_layout {
    int nchunks;
    int batches;
    std::size_t qn;
    std::size_t kn;
    std::size_t kbeta;
    std::size_t vbeta;
    std::size_t w;
    std::size_t z;
    std::size_t ainv;
    std::size_t hstart;
    std::size_t beta;
    std::size_t g;
    std::size_t total_floats;
};

prefill_layout make_prefill_layout(const gdn_shape& shape, int steps, int chunk_size) {
    prefill_layout l{};
    l.nchunks = (steps + chunk_size - 1) / chunk_size;
    l.batches = shape.value_heads * l.nchunks;
    const std::size_t batches = (std::size_t) l.batches;
    const std::size_t c = (std::size_t) chunk_size;
    const std::size_t kdim = (std::size_t) shape.head_k_dim;
    const std::size_t vdim = (std::size_t) shape.head_v_dim;
    std::size_t off = 0;
    l.qn = off;
    off += batches * c * kdim;
    l.kn = off;
    off += batches * c * kdim;
    l.kbeta = off;
    off += batches * c * kdim;
    l.vbeta = off;
    off += batches * c * vdim;
    l.w = off;
    off += batches * c * kdim;
    l.z = off;
    off += batches * c * vdim;
    l.ainv = off;
    off += batches * c * c;
    l.hstart = off;
    off += batches * vdim * kdim;
    l.beta = off;
    off += batches * c;
    l.g = off;
    off += batches * c;
    l.total_floats = off;
    return l;
}

bool prefill_chunk_supported(int chunk_size) {
    return chunk_size == 64 || chunk_size == 128 || chunk_size == 256;
}

// Normalize q/k, compute scalar gates, apply the row scalings needed by the WY
// matrices, and pad partial chunks with zero rows. The scratch layout is
// [value_head][chunk][row][dim], which makes every batch dense and contiguous.
__global__ void prefill_prepare_kernel(const __half* __restrict__ q,
                                       const __half* __restrict__ k,
                                       const __half* __restrict__ v,
                                       const __half* __restrict__ a,
                                       const __half* __restrict__ b,
                                       const float* __restrict__ A_log,
                                       const float* __restrict__ dt_bias,
                                       float* __restrict__ qn,
                                       float* __restrict__ kn,
                                       float* __restrict__ kbeta,
                                       float* __restrict__ vbeta,
                                       float* __restrict__ beta_out,
                                       float* __restrict__ g_out,
                                       int key_heads,
                                       int value_heads,
                                       int steps,
                                       int chunk_size,
                                       int nchunks,
                                       gdn_kv_map kv_map) {
    constexpr int K = GDN_DIM;
    constexpr int V = GDN_DIM;
    __shared__ float sh_g[256];
    __shared__ float sh_beta[256];

    const int chunk = blockIdx.x;
    const int hv = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = blockDim.x >> 5;
    const int kh = prefill_key_head_for(hv, key_heads, value_heads, kv_map);
    const std::size_t batch = (std::size_t) hv * nchunks + chunk;

    if (tid < chunk_size) {
        const int pos = tid;
        const int t = chunk * chunk_size + pos;
        float beta = 0.0f;
        float gate = 0.0f;
        if (t < steps) {
            const float a_raw = __half2float(a[(std::size_t) t * value_heads + hv]);
            const float b_raw = __half2float(b[(std::size_t) t * value_heads + hv]);
            const float x = a_raw + dt_bias[hv];
            gate = -expf(A_log[hv]) * prefill_softplus(x);
            beta = 1.0f / (1.0f + expf(-b_raw));
        }
        sh_g[pos] = gate;
        sh_beta[pos] = beta;
    }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int pos = 0; pos < chunk_size; ++pos) {
            sum += sh_g[pos];
            sh_g[pos] = sum;
        }
    }
    __syncthreads();
    if (tid < chunk_size) {
        const std::size_t gate_base = batch * chunk_size;
        beta_out[gate_base + tid] = sh_beta[tid];
        g_out[gate_base + tid] = sh_g[tid];
    }

    const float qdim_scale = 1.0f / sqrtf((float) K);
    for (int pos = warp; pos < chunk_size; pos += warps) {
        const int t = chunk * chunk_size + pos;
        const bool valid = t < steps;
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 kv = qv;
        float4 vv = qv;
        float qss = 0.0f;
        float kss = 0.0f;
        if (valid) {
            const __half* qsrc = q + ((std::size_t) t * key_heads + kh) * K + lane * 4;
            const __half* ksrc = k + ((std::size_t) t * key_heads + kh) * K + lane * 4;
            const __half* vsrc = v + ((std::size_t) t * value_heads + hv) * V + lane * 4;
            qv = load_prefill_half4(qsrc);
            kv = load_prefill_half4(ksrc);
            vv = load_prefill_half4(vsrc);
            qss = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
            kss = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
        }
        qss = prefill_reduce_sum<32>(qss);
        kss = prefill_reduce_sum<32>(kss);
        const float qscale = valid ? (1.0f / sqrtf(qss + 1.0e-6f)) * qdim_scale : 0.0f;
        const float kscale = valid ? 1.0f / sqrtf(kss + 1.0e-6f) : 0.0f;
        qv.x *= qscale;
        qv.y *= qscale;
        qv.z *= qscale;
        qv.w *= qscale;
        kv.x *= kscale;
        kv.y *= kscale;
        kv.z *= kscale;
        kv.w *= kscale;

        const float beta = sh_beta[pos];
        const float eg = expf(sh_g[pos]);
        float4 kb = kv;
        kb.x *= beta * eg;
        kb.y *= beta * eg;
        kb.z *= beta * eg;
        kb.w *= beta * eg;
        vv.x *= beta;
        vv.y *= beta;
        vv.z *= beta;
        vv.w *= beta;
        if (!valid) {
            qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            kv = qv;
            kb = qv;
            vv = qv;
        }

        const std::size_t row = (batch * chunk_size + pos) * K;
        store_float4(qn + row + lane * 4, qv);
        store_float4(kn + row + lane * 4, kv);
        store_float4(kbeta + row + lane * 4, kb);
        store_float4(vbeta + row + lane * 4, vv);
    }
}

// In-place inversion of I + scale(strictly_lower(K K^T)). The input batch in A
// is the raw gram matrix. Each row is scaled when it is consumed, then replaced
// by the corresponding inverse row.
__global__ void prefill_invert_tril_kernel(float* __restrict__ A,
                                           const float* __restrict__ beta,
                                           const float* __restrict__ g,
                                           int chunk_size) {
    __shared__ float row[256];
    const std::size_t batch = blockIdx.x;
    float* Ab = A + batch * (std::size_t) chunk_size * chunk_size;
    const float* betab = beta + batch * chunk_size;
    const float* gb = g + batch * chunk_size;
    const int j = threadIdx.x;

    for (int i = 0; i < chunk_size; ++i) {
        if (j < chunk_size) {
            float x = 0.0f;
            if (j < i) {
                x = Ab[(std::size_t) i * chunk_size + j] * betab[i] * expf(gb[i] - gb[j]);
            }
            row[j] = x;
        }
        __syncthreads();
        if (j < i) {
            float sum = row[j];
            for (int m = j + 1; m < i; ++m) {
                sum += row[m] * Ab[(std::size_t) m * chunk_size + j];
            }
            Ab[(std::size_t) i * chunk_size + j] = -sum;
        } else if (j == i) {
            Ab[(std::size_t) i * chunk_size + j] = 1.0f;
        } else if (j < chunk_size) {
            Ab[(std::size_t) i * chunk_size + j] = 0.0f;
        }
        __syncthreads();
    }
}

__global__ void prefill_mask_output_scores_kernel(float* __restrict__ score,
                                                  const float* __restrict__ g,
                                                  int chunk_size,
                                                  std::size_t matrices) {
    const std::size_t matrix_elems = (std::size_t) chunk_size * chunk_size;
    const std::size_t idx = (std::size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= matrices * matrix_elems) {
        return;
    }
    const std::size_t batch = idx / matrix_elems;
    const int pos = (int) (idx - batch * matrix_elems);
    const int i = pos / chunk_size;
    const int j = pos - i * chunk_size;
    float x = score[idx];
    if (i >= j) {
        const float* gb = g + batch * chunk_size;
        x *= expf(gb[i] - gb[j]);
    } else {
        x = 0.0f;
    }
    score[idx] = x;
}

template <typename StateT>
__device__ __forceinline__ float prefill_load_state(const StateT* p) {
    if constexpr (sizeof(StateT) == sizeof(float)) {
        return *reinterpret_cast<const float*>(p);
    } else {
        return __half2float(*reinterpret_cast<const __half*>(p));
    }
}

template <typename StateT>
__device__ __forceinline__ void prefill_store_state(StateT* p, float x) {
    if constexpr (sizeof(StateT) == sizeof(float)) {
        *reinterpret_cast<float*>(p) = x;
    } else {
        *reinterpret_cast<__half*>(p) = __float2half(x);
    }
}

// Sequential scan over chunks for one value head and one 16-row state tile.
// z enters as u and leaves as the unscaled correction values needed by the
// output kernel. hstart receives the fp32 state at the start of every chunk.
template <typename StateT>
__global__ void prefill_state_scan_kernel(const float* __restrict__ kn,
                                          const float* __restrict__ g,
                                          float* __restrict__ w,
                                          float* __restrict__ z,
                                          float* __restrict__ hstart,
                                          StateT* __restrict__ state,
                                          int steps,
                                          int chunk_size,
                                          int nchunks,
                                          int value_heads) {
    constexpr int K = GDN_DIM;
    constexpr int V = GDN_DIM;
    constexpr int VT = STATE_VTILE;
    extern __shared__ float smem[];
    float* hs = smem;
    float* zs = hs + K * STATE_LD;
    float* scales = zs + (std::size_t) chunk_size * STATE_LD;

    const int vtile = blockIdx.x;
    const int hv = blockIdx.y;
    const int tid = threadIdx.x;

    StateT* state_head = state + (std::size_t) hv * V * K;
    for (int idx = tid; idx < K * VT; idx += blockDim.x) {
        const int kk = idx / VT;
        const int vl = idx - kk * VT;
        const int row = vtile * VT + vl;
        hs[kk * STATE_LD + vl] = prefill_load_state(state_head + (std::size_t) row * K + kk);
    }
    __syncthreads();

    for (int chunk = 0; chunk < nchunks; ++chunk) {
        const std::size_t batch = (std::size_t) hv * nchunks + chunk;
        float* hout = hstart + batch * (std::size_t) V * K;
        for (int idx = tid; idx < VT * K; idx += blockDim.x) {
            const int vl = idx / K;
            const int kk = idx - vl * K;
            const int row = vtile * VT + vl;
            hout[(std::size_t) row * K + kk] = hs[kk * STATE_LD + vl];
        }

        const int first = chunk * chunk_size;
        const int valid = min(chunk_size, steps - first);
        const float* wb = w + batch * (std::size_t) chunk_size * K;
        float* zb = z + batch * (std::size_t) chunk_size * V;
        constexpr int VPER = 4;
        constexpr int COLGROUPS = VT / VPER;
        constexpr int ROWS_PER_PASS = STATE_THREADS / COLGROUPS;
        const int col0 = (tid % COLGROUPS) * VPER;
        const int row_in_pass = tid / COLGROUPS;
        for (int ibase = 0; ibase < chunk_size; ibase += ROWS_PER_PASS) {
            const int i = ibase + row_in_pass;
            if (i < chunk_size) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                float acc2 = 0.0f;
                float acc3 = 0.0f;
                for (int kk = 0; kk < K; ++kk) {
                    const float xw = wb[(std::size_t) i * K + kk];
                    const float* hsrow = hs + kk * STATE_LD + col0;
                    acc0 += xw * hsrow[0];
                    acc1 += xw * hsrow[1];
                    acc2 += xw * hsrow[2];
                    acc3 += xw * hsrow[3];
                }
                const int row = vtile * VT + col0;
                float4 x = *reinterpret_cast<float4*>(zb + (std::size_t) i * V + row);
                x.x -= acc0;
                x.y -= acc1;
                x.z -= acc2;
                x.w -= acc3;
                if (i >= valid) {
                    x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                *reinterpret_cast<float4*>(zb + (std::size_t) i * V + row) = x;
                float* zsp = zs + i * STATE_LD + col0;
                zsp[0] = x.x;
                zsp[1] = x.y;
                zsp[2] = x.z;
                zsp[3] = x.w;
            }
        }
        __syncthreads();

        const float* gb = g + batch * chunk_size;
        const float glast = gb[valid - 1];
        if (tid < chunk_size) {
            scales[tid] = tid < valid ? expf(glast - gb[tid]) : 0.0f;
        }
        __syncthreads();
        for (int idx = tid; idx < chunk_size * VT; idx += blockDim.x) {
            const int i = idx / VT;
            const int vl = idx - i * VT;
            zs[i * STATE_LD + vl] *= scales[i];
        }
        __syncthreads();

        const float* kb = kn + batch * (std::size_t) chunk_size * K;
        const float decay = expf(glast);
        for (int kbase = 0; kbase < K; kbase += ROWS_PER_PASS) {
            const int kk = kbase + row_in_pass;
            if (kk < K) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                float acc2 = 0.0f;
                float acc3 = 0.0f;
                for (int i = 0; i < valid; ++i) {
                    const float xk = kb[(std::size_t) i * K + kk];
                    const float* zsrow = zs + i * STATE_LD + col0;
                    acc0 += zsrow[0] * xk;
                    acc1 += zsrow[1] * xk;
                    acc2 += zsrow[2] * xk;
                    acc3 += zsrow[3] * xk;
                }
                float* hsp = hs + kk * STATE_LD + col0;
                hsp[0] = decay * hsp[0] + acc0;
                hsp[1] = decay * hsp[1] + acc1;
                hsp[2] = decay * hsp[2] + acc2;
                hsp[3] = decay * hsp[3] + acc3;
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < VT * K; idx += blockDim.x) {
        const int vl = idx / K;
        const int kk = idx - vl * K;
        const int row = vtile * VT + vl;
        prefill_store_state(state_head + (std::size_t) row * K + kk, hs[kk * STATE_LD + vl]);
    }
}

__global__ void prefill_scale_state_output_kernel(float* __restrict__ out,
                                                  const float* __restrict__ g,
                                                  int steps,
                                                  int chunk_size,
                                                  int nchunks,
                                                  int value_heads) {
    constexpr int V = GDN_DIM;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const std::size_t row_count = (std::size_t) steps * value_heads;
    const std::size_t row = ((std::size_t) blockIdx.x * warps_per_block + warp);
    if (row >= row_count) {
        return;
    }
    const int t = (int) (row / value_heads);
    const int hv = (int) (row - (std::size_t) t * value_heads);
    const int chunk = t / chunk_size;
    const int pos = t - chunk * chunk_size;
    const std::size_t batch = (std::size_t) hv * nchunks + chunk;
    const float scale = expf(g[batch * chunk_size + pos]);
    float* out_row = out + row * V;
    for (int x = lane * 4; x < V; x += 32 * 4) {
        float4 y = *reinterpret_cast<float4*>(out_row + x);
        y.x *= scale;
        y.y *= scale;
        y.z *= scale;
        y.w *= scale;
        *reinterpret_cast<float4*>(out_row + x) = y;
    }
}

void prefill_cuda_error(const char* what, cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(err));
        std::exit(2);
    }
}

void prefill_cublas_error(const char* what, cublasStatus_t st) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLAS error in %s: %d\n", what, (int) st);
        std::exit(2);
    }
}

cublasHandle_t prefill_cublas_handle(cudaStream_t stream) {
    static cublasHandle_t handle = nullptr;
    if (handle == nullptr) {
        prefill_cublas_error("cublasCreate", cublasCreate(&handle));
    }
    prefill_cublas_error("cublasSetStream", cublasSetStream(handle, stream));
    return handle;
}

// Row-major strided-batched SGEMM. cuBLAS is column-major, so operands are
// swapped and the transposition flags retain their row-major meaning.
void sgemm_strided_rowmajor(cublasHandle_t handle,
                            cublasOperation_t transa,
                            cublasOperation_t transb,
                            int m,
                            int n,
                            int kdim,
                            float alpha,
                            const float* A,
                            int lda,
                            long long stride_a,
                            const float* B,
                            int ldb,
                            long long stride_b,
                            float beta,
                            float* C,
                            int ldc,
                            long long stride_c,
                            int batch_count) {
    prefill_cublas_error("cublasSgemmStridedBatched",
                         cublasSgemmStridedBatched(handle,
                                                   transb,
                                                   transa,
                                                   n,
                                                   m,
                                                   kdim,
                                                   &alpha,
                                                   B,
                                                   ldb,
                                                   stride_b,
                                                   A,
                                                   lda,
                                                   stride_a,
                                                   &beta,
                                                   C,
                                                   ldc,
                                                   stride_c,
                                                   batch_count));
}

template <typename StateT>
void prefill_launch_state_scan(const float* kn,
                               const float* g,
                               float* w,
                               float* z,
                               float* hstart,
                               void* state_void,
                               int steps,
                               int chunk_size,
                               int nchunks,
                               int value_heads,
                               cudaStream_t stream) {
    StateT* state = reinterpret_cast<StateT*>(state_void);
    const dim3 grid(GDN_DIM / STATE_VTILE, value_heads);
    const std::size_t shared_bytes =
        ((std::size_t) GDN_DIM * STATE_LD + (std::size_t) chunk_size * STATE_LD + chunk_size) * sizeof(float);
    prefill_state_scan_kernel<StateT><<<grid, STATE_THREADS, shared_bytes, stream>>>(
        kn, g, w, z, hstart, state, steps, chunk_size, nchunks, value_heads);
}

} // namespace

std::size_t gdn_prefill_workspace_bytes(const gdn_shape& shape,
                                        int steps,
                                        int chunk_size) {
    if (!gdn_shape_supported(shape) || steps <= 0 || !prefill_chunk_supported(chunk_size)) {
        return 0;
    }
    return make_prefill_layout(shape, steps, chunk_size).total_floats * sizeof(float);
}

void gdn_prefill_chunked(const __half* q,
                         const __half* k,
                         const __half* v,
                         const __half* a,
                         const __half* b,
                         const float* A_log,
                         const float* dt_bias,
                         void* state,
                         float* out,
                         const gdn_shape& shape,
                         int steps,
                         int chunk_size,
                         gdn_state_dtype state_dtype,
                         gdn_kv_map kv_map,
                         void* workspace,
                         std::size_t workspace_bytes,
                         cudaStream_t stream) {
    if (!gdn_shape_supported(shape) || steps <= 0 || !prefill_chunk_supported(chunk_size)) {
        std::fprintf(stderr, "unsupported prefill shape, length, or chunk size\n");
        std::exit(2);
    }
    const prefill_layout layout = make_prefill_layout(shape, steps, chunk_size);
    const std::size_t needed = layout.total_floats * sizeof(float);
    if (workspace == nullptr || workspace_bytes < needed) {
        std::fprintf(stderr, "insufficient prefill workspace: have %zu need %zu\n", workspace_bytes, needed);
        std::exit(2);
    }

    float* base = reinterpret_cast<float*>(workspace);
    float* qn = base + layout.qn;
    float* kn = base + layout.kn;
    float* kbeta = base + layout.kbeta;
    float* vbeta = base + layout.vbeta;
    float* w = base + layout.w;
    float* z = base + layout.z;
    float* ainv = base + layout.ainv;
    float* hstart = base + layout.hstart;
    float* beta = base + layout.beta;
    float* g = base + layout.g;

    const int C = chunk_size;
    const int K = shape.head_k_dim;
    const int V = shape.head_v_dim;
    const int nchunks = layout.nchunks;
    const int batches = layout.batches;

    const dim3 prep_grid(nchunks, shape.value_heads);
    prefill_prepare_kernel<<<prep_grid, PREP_THREADS, 0, stream>>>(
        q, k, v, a, b, A_log, dt_bias, qn, kn, kbeta, vbeta, beta, g,
        shape.key_heads, shape.value_heads, steps, C, nchunks, kv_map);
    prefill_cuda_error("prefill_prepare_kernel", cudaGetLastError());

    cublasHandle_t handle = prefill_cublas_handle(stream);
    const long long ck_stride = (long long) C * K;
    const long long cv_stride = (long long) C * V;
    const long long cc_stride = (long long) C * C;
    const long long vk_stride = (long long) V * K;

    // Raw gram matrices K K^T, then in-place lower-triangular inverse.
    sgemm_strided_rowmajor(handle,
                           CUBLAS_OP_N,
                           CUBLAS_OP_T,
                           C,
                           C,
                           K,
                           1.0f,
                           kn,
                           K,
                           ck_stride,
                           kn,
                           K,
                           ck_stride,
                           0.0f,
                           ainv,
                           C,
                           cc_stride,
                           batches);
    prefill_cuda_error("gram gemm", cudaGetLastError());
    prefill_invert_tril_kernel<<<batches, C, 0, stream>>>(ainv, beta, g, C);
    prefill_cuda_error("prefill_invert_tril_kernel", cudaGetLastError());

    // WY operands: w = inv(I + A) diag(beta exp(g)) K and
    // z = inv(I + A) diag(beta) V. z is overwritten by the scan with the
    // unscaled correction values that the output stage needs.
    sgemm_strided_rowmajor(handle,
                           CUBLAS_OP_N,
                           CUBLAS_OP_N,
                           C,
                           K,
                           C,
                           1.0f,
                           ainv,
                           C,
                           cc_stride,
                           kbeta,
                           K,
                           ck_stride,
                           0.0f,
                           w,
                           K,
                           ck_stride,
                           batches);
    sgemm_strided_rowmajor(handle,
                           CUBLAS_OP_N,
                           CUBLAS_OP_N,
                           C,
                           V,
                           C,
                           1.0f,
                           ainv,
                           C,
                           cc_stride,
                           vbeta,
                           V,
                           cv_stride,
                           0.0f,
                           z,
                           V,
                           cv_stride,
                           batches);
    prefill_cuda_error("WY gemms", cudaGetLastError());

    if (state_dtype == GDN_STATE_F32) {
        prefill_launch_state_scan<float>(kn, g, w, z, hstart, state, steps, C, nchunks,
                                         shape.value_heads, stream);
    } else {
        prefill_launch_state_scan<__half>(kn, g, w, z, hstart, state, steps, C, nchunks,
                                          shape.value_heads, stream);
    }
    prefill_cuda_error("prefill_state_scan_kernel", cudaGetLastError());

    // Decayed causal intra-chunk scores Q K^T. The inverse is no longer needed,
    // so the same matrix storage is reused.
    sgemm_strided_rowmajor(handle,
                           CUBLAS_OP_N,
                           CUBLAS_OP_T,
                           C,
                           C,
                           K,
                           1.0f,
                           qn,
                           K,
                           ck_stride,
                           kn,
                           K,
                           ck_stride,
                           0.0f,
                           ainv,
                           C,
                           cc_stride,
                           batches);
    prefill_cuda_error("output score gemm", cudaGetLastError());
    const std::size_t score_elems = (std::size_t) batches * C * C;
    const int score_threads = 256;
    const std::size_t score_blocks = (score_elems + score_threads - 1) / score_threads;
    prefill_mask_output_scores_kernel<<<(unsigned int) score_blocks, score_threads, 0, stream>>>(
        ainv, g, C, (std::size_t) batches);
    prefill_cuda_error("prefill_mask_output_scores_kernel", cudaGetLastError());

    // Contribution of the state entering each chunk. The output rows live in
    // the public token-major layout, so one strided-batch launch per head is
    // used. Afterward rows are multiplied by exp(g_cumsum).
    const int full_chunks = steps / C;
    const int tail_rows = steps - full_chunks * C;
    for (int hv = 0; hv < shape.value_heads; ++hv) {
        const std::size_t batch0 = (std::size_t) hv * nchunks;
        const int out_stride = shape.value_heads * V;
        if (full_chunks > 0) {
            sgemm_strided_rowmajor(handle,
                                   CUBLAS_OP_N,
                                   CUBLAS_OP_T,
                                   C,
                                   V,
                                   K,
                                   1.0f,
                                   qn + batch0 * ck_stride,
                                   K,
                                   ck_stride,
                                   hstart + batch0 * vk_stride,
                                   K,
                                   vk_stride,
                                   0.0f,
                                   out + (std::size_t) hv * V,
                                   out_stride,
                                   (long long) C * out_stride,
                                   full_chunks);
        }
        if (tail_rows > 0) {
            const std::size_t tail_batch = batch0 + full_chunks;
            float* tail_out = out + (std::size_t) full_chunks * C * out_stride + (std::size_t) hv * V;
            sgemm_strided_rowmajor(handle,
                                   CUBLAS_OP_N,
                                   CUBLAS_OP_T,
                                   tail_rows,
                                   V,
                                   K,
                                   1.0f,
                                   qn + tail_batch * ck_stride,
                                   K,
                                   ck_stride,
                                   hstart + tail_batch * vk_stride,
                                   K,
                                   vk_stride,
                                   0.0f,
                                   tail_out,
                                   out_stride,
                                   (long long) C * out_stride,
                                   1);
        }
    }
    prefill_cuda_error("state output gemms", cudaGetLastError());
    const std::size_t rows = (std::size_t) steps * shape.value_heads;
    const int scale_threads = 256;
    const int warps_per_block = scale_threads / 32;
    const unsigned int scale_blocks = (unsigned int) ((rows + warps_per_block - 1) / warps_per_block);
    prefill_scale_state_output_kernel<<<scale_blocks, scale_threads, 0, stream>>>(
        out, g, steps, C, nchunks, shape.value_heads);
    prefill_cuda_error("prefill_scale_state_output_kernel", cudaGetLastError());

    // Intra-chunk correction contribution, accumulated into the same rows.
    for (int hv = 0; hv < shape.value_heads; ++hv) {
        const std::size_t batch0 = (std::size_t) hv * nchunks;
        const int out_stride = shape.value_heads * V;
        if (full_chunks > 0) {
            sgemm_strided_rowmajor(handle,
                                   CUBLAS_OP_N,
                                   CUBLAS_OP_N,
                                   C,
                                   V,
                                   C,
                                   1.0f,
                                   ainv + batch0 * cc_stride,
                                   C,
                                   cc_stride,
                                   z + batch0 * cv_stride,
                                   V,
                                   cv_stride,
                                   1.0f,
                                   out + (std::size_t) hv * V,
                                   out_stride,
                                   (long long) C * out_stride,
                                   full_chunks);
        }
        if (tail_rows > 0) {
            const std::size_t tail_batch = batch0 + full_chunks;
            float* tail_out = out + (std::size_t) full_chunks * C * out_stride + (std::size_t) hv * V;
            sgemm_strided_rowmajor(handle,
                                   CUBLAS_OP_N,
                                   CUBLAS_OP_N,
                                   tail_rows,
                                   V,
                                   C,
                                   1.0f,
                                   ainv + tail_batch * cc_stride,
                                   C,
                                   cc_stride,
                                   z + tail_batch * cv_stride,
                                   V,
                                   cv_stride,
                                   1.0f,
                                   tail_out,
                                   out_stride,
                                   (long long) C * out_stride,
                                   1);
        }
    }
    prefill_cuda_error("correction output gemms", cudaGetLastError());
}
