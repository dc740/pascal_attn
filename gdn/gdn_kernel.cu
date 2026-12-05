#include "gdn_kernel.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int GDN_DIM = 128;
constexpr int OPT_BLOCK_THREADS = 64;
constexpr int NAIVE_BLOCK_THREADS = 128;

struct alignas(8) half4 {
    __half x;
    __half y;
    __half z;
    __half w;
};
static_assert(sizeof(half4) == 8, "half4 must stay one 64-bit lane load");

__device__ __forceinline__ float4 load_input4(const __half* p) {
    const half4 h = *reinterpret_cast<const half4*>(p);
    return make_float4(__half2float(h.x), __half2float(h.y), __half2float(h.z), __half2float(h.w));
}

template <typename T>
struct state_access;

template <>
struct state_access<float> {
    static __device__ __forceinline__ float4 load4(const float* p) {
        return *reinterpret_cast<const float4*>(p);
    }
    static __device__ __forceinline__ void store4(float* p, float4 x) {
        *reinterpret_cast<float4*>(p) = x;
    }
    static __device__ __forceinline__ float load1(const float* p) {
        return *p;
    }
    static __device__ __forceinline__ void store1(float* p, float x) {
        *p = x;
    }
};

template <>
struct state_access<__half> {
    static __device__ __forceinline__ float4 load4(const __half* p) {
        const half4 h = *reinterpret_cast<const half4*>(p);
        return make_float4(__half2float(h.x), __half2float(h.y), __half2float(h.z), __half2float(h.w));
    }
    static __device__ __forceinline__ void store4(__half* p, float4 x) {
        half4 h;
        h.x = __float2half(x.x);
        h.y = __float2half(x.y);
        h.z = __float2half(x.z);
        h.w = __float2half(x.w);
        *reinterpret_cast<half4*>(p) = h;
    }
    static __device__ __forceinline__ float load1(const __half* p) {
        return __half2float(*p);
    }
    static __device__ __forceinline__ void store1(__half* p, float x) {
        *p = __float2half(x);
    }
};

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float4 scale4(float4 a, float s) {
    a.x *= s;
    a.y *= s;
    a.z *= s;
    a.w *= s;
    return a;
}

__device__ __forceinline__ float4 add_scaled4(float4 a, float4 b, float s) {
    a.x += b.x * s;
    a.y += b.y * s;
    a.z += b.z * s;
    a.w += b.w * s;
    return a;
}

template <int WIDTH>
__device__ __forceinline__ float reduce_sum(float x) {
#pragma unroll
    for (int offset = WIDTH / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    }
    return x;
}

__device__ __forceinline__ float qwen_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ void qwen_gates(float a_raw,
                                           float b_raw,
                                           float A_log,
                                           float dt_bias,
                                           float& alpha,
                                           float& beta) {
    const float x = a_raw + dt_bias;
    const float g = -expf(A_log) * qwen_softplus(x);
    alpha = expf(g);
    beta = 1.0f / (1.0f + expf(-b_raw));
}

__device__ __forceinline__ int key_head_for(int hv, int hk, int hv_count, gdn_kv_map map) {
    if (map == GDN_KV_MODULO) {
        return hv % hk;
    }
    return hv / (hv_count / hk);
}

template <int ROWS_PER_WARP, typename StateT>
__global__ void gdn_decode_opt_kernel(const __half* __restrict__ q,
                                      const __half* __restrict__ k,
                                      const __half* __restrict__ v,
                                      const __half* __restrict__ a,
                                      const __half* __restrict__ b,
                                      const float* __restrict__ A_log,
                                      const float* __restrict__ dt_bias,
                                      StateT* __restrict__ state,
                                      float* __restrict__ out,
                                      int key_heads,
                                      int value_heads,
                                      gdn_kv_map kv_map) {
    constexpr int K = GDN_DIM;
    constexpr int V = GDN_DIM;
    constexpr int LANES_PER_ROW = 32 / ROWS_PER_WARP;
    static_assert(K == V, "this kernel is for square Qwen4 GDN heads");
    static_assert(ROWS_PER_WARP == 1 || ROWS_PER_WARP == 2 || ROWS_PER_WARP == 4,
                  "supported row tiles");
    static_assert(K % (4 * LANES_PER_ROW) == 0, "bad vector lane map");

    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int warps_per_head = V / ROWS_PER_WARP;
    const int total_warps = value_heads * warps_per_head;
    const int wid = blockIdx.x * warps_per_block + warp_in_block;
    if (wid >= total_warps) {
        return;
    }

    const int hv = wid / warps_per_head;
    const int row_tile = wid - hv * warps_per_head;
    const int row_in_warp = lane / LANES_PER_ROW;
    const int lane_in_row = lane - row_in_warp * LANES_PER_ROW;
    const int row = row_tile * ROWS_PER_WARP + row_in_warp;
    const int kh = key_head_for(hv, key_heads, value_heads, kv_map);

    float4 kreg[ROWS_PER_WARP];
    float qss = 0.0f;
    float kss = 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int pos = r * 4 * LANES_PER_ROW + lane_in_row * 4;
        const float4 qtmp = load_input4(q + kh * K + pos);
        kreg[r] = load_input4(k + kh * K + pos);
        qss += dot4(qtmp, qtmp);
        kss += dot4(kreg[r], kreg[r]);
    }
    qss = reduce_sum<LANES_PER_ROW>(qss);
    kss = reduce_sum<LANES_PER_ROW>(kss);
    const float qscale = (1.0f / sqrtf(qss + 1.0e-6f)) * (1.0f / sqrtf((float) K));
    const float kscale = 1.0f / sqrtf(kss + 1.0e-6f);
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        kreg[r] = scale4(kreg[r], kscale);
    }

    float alpha;
    float beta;
    qwen_gates(__half2float(a[hv]), __half2float(b[hv]), A_log[hv], dt_bias[hv], alpha, beta);

    StateT* state_row = state + ((std::size_t) hv * V + row) * K;
    float4 sreg[ROWS_PER_WARP];
    float kv_part = 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int pos = r * 4 * LANES_PER_ROW + lane_in_row * 4;
        float4 s = state_access<StateT>::load4(state_row + pos);
        s = scale4(s, alpha);
        sreg[r] = s;
        kv_part += dot4(s, kreg[r]);
    }
    const float kv = reduce_sum<LANES_PER_ROW>(kv_part);

    const float value = __half2float(v[hv * V + row]);
    const float delta = (value - kv) * beta;

    float out_part = 0.0f;
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int pos = r * 4 * LANES_PER_ROW + lane_in_row * 4;
        sreg[r] = add_scaled4(sreg[r], kreg[r], delta);
        state_access<StateT>::store4(state_row + pos, sreg[r]);
        float4 qv = load_input4(q + kh * K + pos);
        qv = scale4(qv, qscale);
        out_part += dot4(sreg[r], qv);
    }
    const float output = reduce_sum<LANES_PER_ROW>(out_part);
    if (lane_in_row == 0) {
        out[hv * V + row] = output;
    }
}

template <typename StateT>
__global__ void gdn_decode_naive_kernel(const __half* __restrict__ q,
                                        const __half* __restrict__ k,
                                        const __half* __restrict__ v,
                                        const __half* __restrict__ a,
                                        const __half* __restrict__ b,
                                        const float* __restrict__ A_log,
                                        const float* __restrict__ dt_bias,
                                        StateT* __restrict__ state,
                                        float* __restrict__ out,
                                        int key_heads,
                                        int value_heads,
                                        gdn_kv_map kv_map) {
    constexpr int K = GDN_DIM;
    constexpr int V = GDN_DIM;
    const int row_global = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_global >= value_heads * V) {
        return;
    }
    const int hv = row_global / V;
    const int row = row_global - hv * V;
    const int kh = key_head_for(hv, key_heads, value_heads, kv_map);

    const __half* qh = q + kh * K;
    const __half* kh_ptr = k + kh * K;
    float qss = 0.0f;
    float kss = 0.0f;
    for (int i = 0; i < K; ++i) {
        const float qx = __half2float(qh[i]);
        const float kx = __half2float(kh_ptr[i]);
        qss += qx * qx;
        kss += kx * kx;
    }
    const float qscale = (1.0f / sqrtf(qss + 1.0e-6f)) * (1.0f / sqrtf((float) K));
    const float kscale = 1.0f / sqrtf(kss + 1.0e-6f);

    float alpha;
    float beta;
    qwen_gates(__half2float(a[hv]), __half2float(b[hv]), A_log[hv], dt_bias[hv], alpha, beta);

    StateT* state_row = state + ((std::size_t) hv * V + row) * K;
    float kv = 0.0f;
#pragma unroll 4
    for (int i = 0; i < K; ++i) {
        const float kx = __half2float(kh_ptr[i]) * kscale;
        const float s = alpha * state_access<StateT>::load1(state_row + i);
        kv += s * kx;
    }

    const float value = __half2float(v[hv * V + row]);
    const float delta = (value - kv) * beta;
    float output = 0.0f;
#pragma unroll 4
    for (int i = 0; i < K; ++i) {
        const float kx = __half2float(kh_ptr[i]) * kscale;
        const float qx = __half2float(qh[i]) * qscale;
        const float s = alpha * state_access<StateT>::load1(state_row + i) + kx * delta;
        state_access<StateT>::store1(state_row + i, s);
        output += s * qx;
    }
    out[hv * V + row] = output;
}

void check_shape(const gdn_shape& shape) {
    if (!gdn_shape_supported(shape)) {
        std::fprintf(stderr,
                     "unsupported GDN shape: key_heads=%d value_heads=%d K=%d V=%d\n",
                     shape.key_heads, shape.value_heads, shape.head_k_dim, shape.head_v_dim);
        std::exit(2);
    }
}

template <typename StateT>
void launch_typed(const __half* q,
                  const __half* k,
                  const __half* v,
                  const __half* a,
                  const __half* b,
                  const float* A_log,
                  const float* dt_bias,
                  void* state_void,
                  float* out,
                  const gdn_shape& shape,
                  gdn_kv_map kv_map,
                  gdn_impl impl,
                  cudaStream_t stream) {
    StateT* state = reinterpret_cast<StateT*>(state_void);
    if (impl == GDN_IMPL_NAIVE) {
        const int rows = shape.value_heads * shape.head_v_dim;
        const int blocks = (rows + NAIVE_BLOCK_THREADS - 1) / NAIVE_BLOCK_THREADS;
        gdn_decode_naive_kernel<StateT><<<blocks, NAIVE_BLOCK_THREADS, 0, stream>>>(
            q, k, v, a, b, A_log, dt_bias, state, out, shape.key_heads, shape.value_heads, kv_map);
        return;
    }

    const int rows_per_warp = impl == GDN_IMPL_OPT_R1 ? 1 : impl == GDN_IMPL_OPT_R2 ? 2 : 4;
    const int warps_per_head = shape.head_v_dim / rows_per_warp;
    const int total_warps = shape.value_heads * warps_per_head;
    const int warps_per_block = OPT_BLOCK_THREADS / 32;
    const int blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    if (rows_per_warp == 1) {
        gdn_decode_opt_kernel<1, StateT><<<blocks, OPT_BLOCK_THREADS, 0, stream>>>(
            q, k, v, a, b, A_log, dt_bias, state, out, shape.key_heads, shape.value_heads, kv_map);
    } else if (rows_per_warp == 2) {
        gdn_decode_opt_kernel<2, StateT><<<blocks, OPT_BLOCK_THREADS, 0, stream>>>(
            q, k, v, a, b, A_log, dt_bias, state, out, shape.key_heads, shape.value_heads, kv_map);
    } else {
        gdn_decode_opt_kernel<4, StateT><<<blocks, OPT_BLOCK_THREADS, 0, stream>>>(
            q, k, v, a, b, A_log, dt_bias, state, out, shape.key_heads, shape.value_heads, kv_map);
    }
}

} // namespace

bool gdn_shape_supported(const gdn_shape& shape) {
    return shape.key_heads > 0 && shape.value_heads > 0 && shape.head_k_dim == GDN_DIM &&
           shape.head_v_dim == GDN_DIM && shape.value_heads % shape.key_heads == 0 &&
           (shape.head_v_dim % 4) == 0;
}

std::size_t gdn_state_elements(const gdn_shape& shape) {
    return (std::size_t) shape.value_heads * shape.head_v_dim * shape.head_k_dim;
}

std::size_t gdn_state_bytes(const gdn_shape& shape, gdn_state_dtype dtype) {
    return gdn_state_elements(shape) * (dtype == GDN_STATE_F16 ? sizeof(__half) : sizeof(float));
}

std::size_t gdn_output_elements(const gdn_shape& shape) {
    return (std::size_t) shape.value_heads * shape.head_v_dim;
}

std::size_t gdn_qk_elements(const gdn_shape& shape) {
    return (std::size_t) shape.key_heads * shape.head_k_dim;
}

std::size_t gdn_gate_elements(const gdn_shape& shape) {
    return (std::size_t) shape.value_heads;
}

const char* gdn_impl_name(gdn_impl impl) {
    switch (impl) {
        case GDN_IMPL_NAIVE: return "naive";
        case GDN_IMPL_OPT_R1: return "opt_r1";
        case GDN_IMPL_OPT_R2: return "opt_r2";
        case GDN_IMPL_OPT_R4: return "opt_r4";
    }
    return "unknown";
}

const char* gdn_state_dtype_name(gdn_state_dtype dtype) {
    switch (dtype) {
        case GDN_STATE_F32: return "fp32_state";
        case GDN_STATE_F16: return "fp16_state";
    }
    return "unknown";
}

const char* gdn_kv_map_name(gdn_kv_map map) {
    switch (map) {
        case GDN_KV_CONSECUTIVE: return "consecutive";
        case GDN_KV_MODULO: return "modulo";
    }
    return "unknown";
}

void gdn_decode_step(const __half* q,
                     const __half* k,
                     const __half* v,
                     const __half* a,
                     const __half* b,
                     const float* A_log,
                     const float* dt_bias,
                     void* state,
                     float* out,
                     const gdn_shape& shape,
                     gdn_state_dtype state_dtype,
                     gdn_kv_map kv_map,
                     gdn_impl impl,
                     cudaStream_t stream) {
    check_shape(shape);
    if (state_dtype == GDN_STATE_F32) {
        launch_typed<float>(q, k, v, a, b, A_log, dt_bias, state, out, shape, kv_map, impl, stream);
    } else {
        launch_typed<__half>(q, k, v, a, b, A_log, dt_bias, state, out, shape, kv_map, impl, stream);
    }
}

void gdn_decode_sequence(const __half* q,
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
                         gdn_state_dtype state_dtype,
                         gdn_kv_map kv_map,
                         gdn_impl impl,
                         cudaStream_t stream) {
    const std::size_t qk_stride = gdn_qk_elements(shape);
    const std::size_t v_stride = gdn_output_elements(shape);
    const std::size_t gate_stride = gdn_gate_elements(shape);
    for (int t = 0; t < steps; ++t) {
        gdn_decode_step(q + t * qk_stride,
                        k + t * qk_stride,
                        v + t * v_stride,
                        a + t * gate_stride,
                        b + t * gate_stride,
                        A_log,
                        dt_bias,
                        state,
                        out + t * v_stride,
                        shape,
                        state_dtype,
                        kv_map,
                        impl,
                        stream);
    }
}
