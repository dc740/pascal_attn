#include "pascal_attn.h"

#include <algorithm>
#include <cfloat>
#include <cstdio>

#define PA_FULL_MASK 0xffffffffu
#define PA_WARPS_PER_BLOCK 4

namespace {

constexpr float PA_NEG_INF = -3.0e38f;

__device__ __forceinline__ float pa_exp(float x) {
#ifdef PA_FAST_EXP
    return __expf(x);
#else
    return expf(x);
#endif
}

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        x += __shfl_xor_sync(PA_FULL_MASK, x, stride);
    }
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(PA_FULL_MASK, x, stride));
    }
    return x;
}

template <int WIDTH>
__device__ __forceinline__ void subgroup_sum(float& x) {
    #pragma unroll
    for (int stride = WIDTH / 2; stride > 0; stride >>= 1) {
        x += __shfl_xor_sync(PA_FULL_MASK, x, stride);
    }
}

template <int WIDTH>
__device__ __forceinline__ void subgroup_sum(int& x) {
    #pragma unroll
    for (int stride = WIDTH / 2; stride > 0; stride >>= 1) {
        x += __shfl_xor_sync(PA_FULL_MASK, x, stride);
    }
}

template <int WIDTH>
__device__ __forceinline__ float token_group_sum(float x) {
    #pragma unroll
    for (int stride = WIDTH; stride < 32; stride <<= 1) {
        x += __shfl_xor_sync(PA_FULL_MASK, x, stride);
    }
    return x;
}

template <int WIDTH>
__device__ __forceinline__ float token_group_max(float x) {
    #pragma unroll
    for (int stride = WIDTH; stride < 32; stride <<= 1) {
        x = fmaxf(x, __shfl_xor_sync(PA_FULL_MASK, x, stride));
    }
    return x;
}

union half_vec8 {
    int4 words;
    __half2 h[4];
};

union byte_vec16 {
    int4 words;
    int8_t b[16];
};

__device__ __forceinline__ void unpack_half8(int4 raw, float* out) {
    half_vec8 u;
    u.words = raw;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 x = __half22float2(u.h[i]);
        out[2 * i] = x.x;
        out[2 * i + 1] = x.y;
    }
}

__device__ __forceinline__ void unpack_s8_16(int4 raw, float* out) {
    byte_vec16 u;
    u.words = raw;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        out[i] = (float) u.b[i];
    }
}

template <int D, bool FP16KV>
struct stream_traits {
    static constexpr int elem_bytes = FP16KV ? 2 : 1;
    static constexpr int row_bytes = D * elem_bytes;
    static constexpr int token_lanes = row_bytes / 16;
    static constexpr int tokens_per_pass = 32 / token_lanes;
    static constexpr int dims_per_lane = 16 / elem_bytes;
    static_assert(row_bytes % 16 == 0, "row must be a multiple of 16 bytes");
    static_assert(row_bytes <= 512, "one row must fit in one warp-wide vector load");
    static_assert((32 % token_lanes) == 0, "token lane groups must tile the warp");
};

template <int N>
__device__ __forceinline__ void rescale_state(
    float (&acc)[N],
    float corr) {
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        acc[i] *= corr;
    }
}

// One warp owns one contiguous token chunk for QT adjacent query heads.
// The vector-load lane map follows the contiguous KV byte stream. For a
// 512-byte warp pass, lanes whose 16-byte slices fall in the same row form
// one token group. Output dimensions stay fixed to lane columns, so the
// end-of-warp reduction is only across token groups, not within a row.
template <int D, int QT>
__global__ void fp16_partial_kernel(
    const __half* __restrict q,
    const __half* __restrict k,
    const __half* __restrict v,
    float* __restrict partials,
    int q_heads,
    int kv_heads,
    int seq_len,
    int chunk_tokens,
    int chunks_per_head,
    float softmax_scale) {
    using tr = stream_traits<D, true>;
    constexpr int TL = tr::token_lanes;
    constexpr int TPP = tr::tokens_per_pass;
    constexpr int DPL = tr::dims_per_lane;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int chunk = blockIdx.x * PA_WARPS_PER_BLOCK + warp;
    if (chunk >= chunks_per_head) {
        return;
    }

    const int batch = blockIdx.z;
    const int qh0 = blockIdx.y * QT;
    const int group_size = q_heads / kv_heads;
    const int kvh = qh0 / group_size;
    const int col = lane & (TL - 1);
    const int group = lane / TL;
    const int dim0 = col * DPL;

    const int begin = chunk * chunk_tokens;
    const int end = min(seq_len, begin + chunk_tokens);
    if (begin >= end) {
        return;
    }

    float qreg[QT][DPL];
    #pragma unroll
    for (int qt = 0; qt < QT; ++qt) {
        const size_t qoff = ((size_t) batch * q_heads + qh0 + qt) * D + dim0;
        int4 raw = __ldg(reinterpret_cast<const int4*>(q + qoff));
        unpack_half8(raw, qreg[qt]);
    }

    float acc[QT][DPL];
    float m[QT];
    float l[QT];
    #pragma unroll
    for (int qt = 0; qt < QT; ++qt) {
        m[qt] = PA_NEG_INF;
        l[qt] = 0.0f;
        #pragma unroll
        for (int i = 0; i < DPL; ++i) {
            acc[qt][i] = 0.0f;
        }
    }

    const size_t kv_head = (size_t) batch * kv_heads + kvh;
    const char* kb = reinterpret_cast<const char*>(k + kv_head * (size_t) seq_len * D);
    const char* vb = reinterpret_cast<const char*>(v + kv_head * (size_t) seq_len * D);
    const int leader = (lane / TL) * TL;

    for (int base = begin; base < end; base += TPP) {
        const int token = base + group;
        const bool valid = token < end;
        const size_t stream_off = (size_t) base * tr::row_bytes + lane * 16;

        int4 kraw = make_int4(0, 0, 0, 0);
        int4 vraw = make_int4(0, 0, 0, 0);
        if (valid) {
            kraw = __ldg(reinterpret_cast<const int4*>(kb + stream_off));
            vraw = __ldg(reinterpret_cast<const int4*>(vb + stream_off));
        }
        float kval[DPL];
        unpack_half8(kraw, kval);

        float dot[QT];
        #pragma unroll
        for (int qt = 0; qt < QT; ++qt) {
            dot[qt] = 0.0f;
            #pragma unroll
            for (int i = 0; i < DPL; ++i) {
                dot[qt] = fmaf(qreg[qt][i], kval[i], dot[qt]);
            }
            subgroup_sum<TL>(dot[qt]);
        }

        float w[QT];
        #pragma unroll
        for (int qt = 0; qt < QT; ++qt) {
            float score = valid ? dot[qt] * softmax_scale : PA_NEG_INF;
            const float pass_max = token_group_max<TL>(score);
            if (pass_max > m[qt]) {
                const float corr = pa_exp(m[qt] - pass_max);
                l[qt] *= corr;
                rescale_state<DPL>(acc[qt], corr);
                m[qt] = pass_max;
            }
            float leader_w = 0.0f;
            if (col == 0 && valid) {
                leader_w = pa_exp(score - m[qt]);
            }
            w[qt] = __shfl_sync(PA_FULL_MASK, leader_w, leader);
            const float ladd = (col == 0) ? w[qt] : 0.0f;
            l[qt] += token_group_sum<TL>(ladd);
        }

        float vval[DPL];
        unpack_half8(vraw, vval);
        #pragma unroll
        for (int i = 0; i < DPL; ++i) {
            #pragma unroll
            for (int qt = 0; qt < QT; ++qt) {
                acc[qt][i] = fmaf(w[qt], vval[i], acc[qt][i]);
            }
        }
    }

    // Token groups partition the token stream. Columns with the same low
    // lane bits own the same output dimensions; reduce those groups.
    #pragma unroll
    for (int stride = TL; stride < 32; stride <<= 1) {
        #pragma unroll
        for (int qt = 0; qt < QT; ++qt) {
            #pragma unroll
            for (int i = 0; i < DPL; ++i) {
                acc[qt][i] += __shfl_xor_sync(PA_FULL_MASK, acc[qt][i], stride);
            }
        }
    }

    if (lane < TL) {
        #pragma unroll
        for (int qt = 0; qt < QT; ++qt) {
            const int qh = qh0 + qt;
            const size_t row = (((size_t) batch * q_heads + qh) * chunks_per_head + chunk) * (D + 2);
            #pragma unroll
            for (int i = 0; i < DPL; ++i) {
                partials[row + dim0 + i] = acc[qt][i];
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int qt = 0; qt < QT; ++qt) {
            const int qh = qh0 + qt;
            const size_t row = (((size_t) batch * q_heads + qh) * chunks_per_head + chunk) * (D + 2);
            partials[row + D] = m[qt];
            partials[row + D + 1] = l[qt];
        }
    }
}

template <int D, int QT, pa_qmode MODE>
__global__ void int8_partial_kernel(
    const float* __restrict q,
    const int8_t* __restrict k,
    const int8_t* __restrict v,
    const float* __restrict k_scale,
    const float* __restrict v_scale,
    const int8_t* __restrict q0,
    const int8_t* __restrict q1,
    const float* __restrict q_scale0,
    const float* __restrict q_scale1,
    float* __restrict partials,
    int q_heads,
    int kv_heads,
    int seq_len,
    int chunk_tokens,
    int chunks_per_head,
    float softmax_scale) {
    using tr = stream_traits<D, false>;
    constexpr int TL = tr::token_lanes;
    constexpr int TPP = tr::tokens_per_pass;
    constexpr int DPL = tr::dims_per_lane;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int chunk = blockIdx.x * PA_WARPS_PER_BLOCK + warp;
    if (chunk >= chunks_per_head) {
        return;
    }

    const int batch = blockIdx.z;
    const int qh0 = blockIdx.y * QT;
    const int group_size = q_heads / kv_heads;
    const int kvh = qh0 / group_size;
    const int col = lane & (TL - 1);
    const int group = lane / TL;
    const int dim0 = col * DPL;

    const int begin = chunk * chunk_tokens;
    const int end = min(seq_len, begin + chunk_tokens);
    if (begin >= end) {
        return;
    }

    float qf[QT][DPL];
    int qw0[QT][4];
    int qw1[QT][4];
    float qs0[QT];
    float qs1[QT];

    #pragma unroll
    for (int qt = 0; qt < QT; ++qt) {
        const int qh = qh0 + qt;
        qs0[qt] = 1.0f;
        qs1[qt] = 0.0f;
        if (MODE == PA_Q_FP32) {
            const size_t qoff = ((size_t) batch * q_heads + qh) * D + dim0;
            #pragma unroll
            for (int i = 0; i < DPL; ++i) {
                qf[qt][i] = __ldg(q + qoff + i);
            }
        } else {
            const size_t qoff = ((size_t) batch * q_heads + qh) * D + dim0;
            int4 qr0 = __ldg(reinterpret_cast<const int4*>(q0 + qoff));
            qw0[qt][0] = qr0.x;
            qw0[qt][1] = qr0.y;
            qw0[qt][2] = qr0.z;
            qw0[qt][3] = qr0.w;
            qs0[qt] = __ldg(q_scale0 + (size_t) batch * q_heads + qh);
            if (MODE == PA_Q8_RESIDUAL) {
                int4 qr1 = __ldg(reinterpret_cast<const int4*>(q1 + qoff));
                qw1[qt][0] = qr1.x;
                qw1[qt][1] = qr1.y;
                qw1[qt][2] = qr1.z;
                qw1[qt][3] = qr1.w;
                qs1[qt] = __ldg(q_scale1 + (size_t) batch * q_heads + qh);
            }
        }
    }

    float acc[QT][DPL];
    float m[QT];
    float l[QT];
    #pragma unroll
    for (int qt = 0; qt < QT; ++qt) {
        m[qt] = PA_NEG_INF;
        l[qt] = 0.0f;
        #pragma unroll
        for (int i = 0; i < DPL; ++i) {
            acc[qt][i] = 0.0f;
        }
    }

    const size_t kv_head = (size_t) batch * kv_heads + kvh;
    const char* kb = reinterpret_cast<const char*>(k + kv_head * (size_t) seq_len * D);
    const char* vb = reinterpret_cast<const char*>(v + kv_head * (size_t) seq_len * D);
    const float* ks_head = k_scale + kv_head * (size_t) seq_len;
    const float* vs_head = v_scale + kv_head * (size_t) seq_len;
    const int leader = (lane / TL) * TL;

    for (int base = begin; base < end; base += TPP) {
        const int token = base + group;
        const bool valid = token < end;
        const size_t stream_off = (size_t) base * tr::row_bytes + lane * 16;

        int4 kraw = make_int4(0, 0, 0, 0);
        int4 vraw = make_int4(0, 0, 0, 0);
        float ks = 0.0f;
        float vs = 0.0f;
        if (valid) {
            kraw = __ldg(reinterpret_cast<const int4*>(kb + stream_off));
            vraw = __ldg(reinterpret_cast<const int4*>(vb + stream_off));
            ks = __ldg(ks_head + token);
            vs = __ldg(vs_head + token);
        }

        float score[QT];
        if (MODE == PA_Q_FP32) {
            float kval[DPL];
            unpack_s8_16(kraw, kval);
            float dot[QT];
            #pragma unroll
            for (int qt = 0; qt < QT; ++qt) {
                dot[qt] = 0.0f;
                #pragma unroll
                for (int i = 0; i < DPL; ++i) {
                    dot[qt] = fmaf(qf[qt][i], kval[i], dot[qt]);
                }
                subgroup_sum<TL>(dot[qt]);
            }
            #pragma unroll
            for (int qt = 0; qt < QT; ++qt) {
                score[qt] = valid ? dot[qt] * ks * softmax_scale : PA_NEG_INF;
            }
        } else {
            int dot0[QT];
            int dot1[QT];
            #pragma unroll
            for (int qt = 0; qt < QT; ++qt) {
                dot0[qt] = 0;
                dot1[qt] = 0;
                dot0[qt] = __dp4a(qw0[qt][0], kraw.x, dot0[qt]);
                dot0[qt] = __dp4a(qw0[qt][1], kraw.y, dot0[qt]);
                dot0[qt] = __dp4a(qw0[qt][2], kraw.z, dot0[qt]);
                dot0[qt] = __dp4a(qw0[qt][3], kraw.w, dot0[qt]);
                if (MODE == PA_Q8_RESIDUAL) {
                    dot1[qt] = __dp4a(qw1[qt][0], kraw.x, dot1[qt]);
                    dot1[qt] = __dp4a(qw1[qt][1], kraw.y, dot1[qt]);
                    dot1[qt] = __dp4a(qw1[qt][2], kraw.z, dot1[qt]);
                    dot1[qt] = __dp4a(qw1[qt][3], kraw.w, dot1[qt]);
                }
                if (MODE == PA_Q8_RESIDUAL) {
                    dot0[qt] = dot0[qt] * 256 + dot1[qt];
                }
                subgroup_sum<TL>(dot0[qt]);
            }
            #pragma unroll
            for (int qt = 0; qt < QT; ++qt) {
                float fixed_dot = (float) dot0[qt] * (MODE == PA_Q8_RESIDUAL ? qs1[qt] : qs0[qt]);
                score[qt] = valid ? fixed_dot * ks * softmax_scale : PA_NEG_INF;
            }
        }

        float w[QT];
        #pragma unroll
        for (int qt = 0; qt < QT; ++qt) {
            const float pass_max = token_group_max<TL>(score[qt]);
            if (pass_max > m[qt]) {
                const float corr = pa_exp(m[qt] - pass_max);
                l[qt] *= corr;
                rescale_state<DPL>(acc[qt], corr);
                m[qt] = pass_max;
            }
            float leader_w = 0.0f;
            if (col == 0 && valid) {
                leader_w = pa_exp(score[qt] - m[qt]);
            }
            w[qt] = __shfl_sync(PA_FULL_MASK, leader_w, leader);
            const float ladd = (col == 0) ? w[qt] : 0.0f;
            l[qt] += token_group_sum<TL>(ladd);
        }

        float vval[DPL];
        unpack_s8_16(vraw, vval);
        #pragma unroll
        for (int i = 0; i < DPL; ++i) {
            const float vv = vval[i] * vs;
            #pragma unroll
            for (int qt = 0; qt < QT; ++qt) {
                acc[qt][i] = fmaf(w[qt], vv, acc[qt][i]);
            }
        }
    }

    #pragma unroll
    for (int stride = TL; stride < 32; stride <<= 1) {
        #pragma unroll
        for (int qt = 0; qt < QT; ++qt) {
            #pragma unroll
            for (int i = 0; i < DPL; ++i) {
                acc[qt][i] += __shfl_xor_sync(PA_FULL_MASK, acc[qt][i], stride);
            }
        }
    }

    if (lane < TL) {
        #pragma unroll
        for (int qt = 0; qt < QT; ++qt) {
            const int qh = qh0 + qt;
            const size_t row = (((size_t) batch * q_heads + qh) * chunks_per_head + chunk) * (D + 2);
            #pragma unroll
            for (int i = 0; i < DPL; ++i) {
                partials[row + dim0 + i] = acc[qt][i];
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int qt = 0; qt < QT; ++qt) {
            const int qh = qh0 + qt;
            const size_t row = (((size_t) batch * q_heads + qh) * chunks_per_head + chunk) * (D + 2);
            partials[row + D] = m[qt];
            partials[row + D + 1] = l[qt];
        }
    }
}

template <int D, bool RESIDUAL>
__global__ void quantize_query_kernel(
    const float* __restrict q,
    int8_t* __restrict q0,
    int8_t* __restrict q1,
    float* __restrict scale0,
    float* __restrict scale1) {
    const int lane = threadIdx.x & 31;
    const size_t head = blockIdx.x;
    const float* qrow = q + head * D;

    float amax = 0.0f;
    #pragma unroll
    for (int i = lane; i < D; i += 32) {
        amax = fmaxf(amax, fabsf(__ldg(qrow + i)));
    }
    amax = warp_max(amax);

    const float s0 = amax * (1.0f / 127.0f);
    const float inv0 = s0 > 0.0f ? 1.0f / s0 : 0.0f;
    const float s1 = s0 * 0.00390625f;
    const float inv1 = s1 > 0.0f ? 1.0f / s1 : 0.0f;

    #pragma unroll
    for (int i = lane; i < D; i += 32) {
        const float x = __ldg(qrow + i);
        int r0 = __float2int_rn(x * inv0);
        r0 = min(127, max(-127, r0));
        q0[head * D + i] = (int8_t) r0;
        if (RESIDUAL) {
            const float res = x - (float) r0 * s0;
            int r1 = __float2int_rn(res * inv1);
            r1 = min(127, max(-127, r1));
            q1[head * D + i] = (int8_t) r1;
        }
    }
    if (lane == 0) {
        scale0[head] = s0;
        if (RESIDUAL) {
            scale1[head] = s1;
        }
    }
}

template <int D>
__global__ void reduce_partials_kernel(
    const float* __restrict partials,
    float* __restrict out,
    int chunks_per_head) {
    extern __shared__ float smem[];
    float* weights = smem;
    float* red = smem + chunks_per_head;
    float* scalar = red + 32;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    const size_t bh = blockIdx.x;
    const size_t base = bh * (size_t) chunks_per_head * (D + 2);

    float local_max = PA_NEG_INF;
    for (int c = tid; c < chunks_per_head; c += blockDim.x) {
        local_max = fmaxf(local_max, partials[base + (size_t) c * (D + 2) + D]);
    }
    local_max = warp_max(local_max);
    if (lane == 0) {
        red[wid] = local_max;
    }
    __syncthreads();
    if (wid == 0) {
        float x = lane < nwarps ? red[lane] : PA_NEG_INF;
        x = warp_max(x);
        if (lane == 0) {
            scalar[0] = x;
        }
    }
    __syncthreads();
    const float max_m = scalar[0];
    __syncthreads();

    for (int c = tid; c < chunks_per_head; c += blockDim.x) {
        const float mc = partials[base + (size_t) c * (D + 2) + D];
        weights[c] = expf(mc - max_m);
    }
    __syncthreads();

    float local_l = 0.0f;
    for (int c = tid; c < chunks_per_head; c += blockDim.x) {
        const float lc = partials[base + (size_t) c * (D + 2) + D + 1];
        local_l += lc * weights[c];
    }
    local_l = warp_sum(local_l);
    if (lane == 0) {
        red[wid] = local_l;
    }
    __syncthreads();
    if (wid == 0) {
        float x = lane < nwarps ? red[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) {
            scalar[0] = x;
        }
    }
    __syncthreads();
    const float total_l = scalar[0];

    for (int d = tid; d < D; d += blockDim.x) {
        float num = 0.0f;
        for (int c = 0; c < chunks_per_head; ++c) {
            num += partials[base + (size_t) c * (D + 2) + d] * weights[c];
        }
        out[bh * D + d] = total_l > 0.0f ? num / total_l : 0.0f;
    }
}

int round_up_multiple(int x, int m) {
    return ((x + m - 1) / m) * m;
}

int sanitize_q_tile(const pa_shape& shape, int q_tile) {
    if (shape.q_heads % shape.kv_heads != 0) {
        return 1;
    }
    const int group_size = shape.q_heads / shape.kv_heads;
    if ((q_tile == 2 || q_tile == 4) && group_size % q_tile == 0 && shape.q_heads % q_tile == 0) {
        return q_tile;
    }
    return 1;
}

template <int D, int QT>
void launch_fp16_dq(
    const __half* q,
    const __half* k,
    const __half* v,
    float* partials,
    float* out,
    const pa_shape& shape,
    float softmax_scale,
    int chunk_tokens,
    int chunks_per_head,
    cudaStream_t stream) {
    dim3 block(32 * PA_WARPS_PER_BLOCK);
    dim3 grid((chunks_per_head + PA_WARPS_PER_BLOCK - 1) / PA_WARPS_PER_BLOCK,
              shape.q_heads / QT,
              shape.batch);
    fp16_partial_kernel<D, QT><<<grid, block, 0, stream>>>(
        q, k, v, partials, shape.q_heads, shape.kv_heads, shape.seq_len,
        chunk_tokens, chunks_per_head, softmax_scale);
    const size_t reduce_smem = (size_t) (chunks_per_head + 33) * sizeof(float);
    reduce_partials_kernel<D><<<shape.batch * shape.q_heads, 128, reduce_smem, stream>>>(
        partials, out, chunks_per_head);
}

template <int D, int QT, pa_qmode MODE>
void launch_int8_dq(
    const float* q,
    const int8_t* k,
    const int8_t* v,
    const float* k_scale,
    const float* v_scale,
    const int8_t* q0,
    const int8_t* q1,
    const float* q_scale0,
    const float* q_scale1,
    float* partials,
    float* out,
    const pa_shape& shape,
    float softmax_scale,
    int chunk_tokens,
    int chunks_per_head,
    cudaStream_t stream) {
    dim3 block(32 * PA_WARPS_PER_BLOCK);
    dim3 grid((chunks_per_head + PA_WARPS_PER_BLOCK - 1) / PA_WARPS_PER_BLOCK,
              shape.q_heads / QT,
              shape.batch);
    int8_partial_kernel<D, QT, MODE><<<grid, block, 0, stream>>>(
        q, k, v, k_scale, v_scale, q0, q1, q_scale0, q_scale1, partials,
        shape.q_heads, shape.kv_heads, shape.seq_len, chunk_tokens,
        chunks_per_head, softmax_scale);
    const size_t reduce_smem = (size_t) (chunks_per_head + 33) * sizeof(float);
    reduce_partials_kernel<D><<<shape.batch * shape.q_heads, 128, reduce_smem, stream>>>(
        partials, out, chunks_per_head);
}

template <pa_qmode MODE>
void launch_int8_mode(
    const float* q,
    const int8_t* k,
    const int8_t* v,
    const float* k_scale,
    const float* v_scale,
    const int8_t* q0,
    const int8_t* q1,
    const float* q_scale0,
    const float* q_scale1,
    float* partials,
    float* out,
    const pa_shape& shape,
    float softmax_scale,
    int chunk_tokens,
    int chunks_per_head,
    int q_tile,
    cudaStream_t stream) {
    if (shape.head_dim == 64) {
        if (q_tile == 4) {
            launch_int8_dq<64, 4, MODE>(q, k, v, k_scale, v_scale, q0, q1, q_scale0, q_scale1, partials, out, shape, softmax_scale, chunk_tokens, chunks_per_head, stream);
        } else if (q_tile == 2) {
            launch_int8_dq<64, 2, MODE>(q, k, v, k_scale, v_scale, q0, q1, q_scale0, q_scale1, partials, out, shape, softmax_scale, chunk_tokens, chunks_per_head, stream);
        } else {
            launch_int8_dq<64, 1, MODE>(q, k, v, k_scale, v_scale, q0, q1, q_scale0, q_scale1, partials, out, shape, softmax_scale, chunk_tokens, chunks_per_head, stream);
        }
    } else {
        if (q_tile == 4) {
            launch_int8_dq<128, 4, MODE>(q, k, v, k_scale, v_scale, q0, q1, q_scale0, q_scale1, partials, out, shape, softmax_scale, chunk_tokens, chunks_per_head, stream);
        } else if (q_tile == 2) {
            launch_int8_dq<128, 2, MODE>(q, k, v, k_scale, v_scale, q0, q1, q_scale0, q_scale1, partials, out, shape, softmax_scale, chunk_tokens, chunks_per_head, stream);
        } else {
            launch_int8_dq<128, 1, MODE>(q, k, v, k_scale, v_scale, q0, q1, q_scale0, q_scale1, partials, out, shape, softmax_scale, chunk_tokens, chunks_per_head, stream);
        }
    }
}

void launch_fp16_dim(
    const __half* q,
    const __half* k,
    const __half* v,
    float* partials,
    float* out,
    const pa_shape& shape,
    float softmax_scale,
    int chunk_tokens,
    int chunks_per_head,
    int q_tile,
    cudaStream_t stream) {
    if (shape.head_dim == 64) {
        if (q_tile == 4) {
            launch_fp16_dq<64, 4>(q, k, v, partials, out, shape, softmax_scale, chunk_tokens, chunks_per_head, stream);
        } else if (q_tile == 2) {
            launch_fp16_dq<64, 2>(q, k, v, partials, out, shape, softmax_scale, chunk_tokens, chunks_per_head, stream);
        } else {
            launch_fp16_dq<64, 1>(q, k, v, partials, out, shape, softmax_scale, chunk_tokens, chunks_per_head, stream);
        }
    } else {
        if (q_tile == 4) {
            launch_fp16_dq<128, 4>(q, k, v, partials, out, shape, softmax_scale, chunk_tokens, chunks_per_head, stream);
        } else if (q_tile == 2) {
            launch_fp16_dq<128, 2>(q, k, v, partials, out, shape, softmax_scale, chunk_tokens, chunks_per_head, stream);
        } else {
            launch_fp16_dq<128, 1>(q, k, v, partials, out, shape, softmax_scale, chunk_tokens, chunks_per_head, stream);
        }
    }
}

}  // namespace

int pa_choose_chunk_tokens(int seq_len, int q_heads, int head_dim, int device) {
    (void) head_dim;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        return 256;
    }
    const int target_warps = std::max(64, prop.multiProcessorCount * 16);
    const int target_chunks = std::max(1, (target_warps + q_heads - 1) / q_heads);
    int chunk = (seq_len + target_chunks - 1) / target_chunks;
    chunk = round_up_multiple(chunk, 8);
    chunk = std::max(64, chunk);
    if (chunk > round_up_multiple(seq_len, 8)) {
        chunk = round_up_multiple(seq_len, 8);
    }
    return chunk;
}

int pa_chunks_per_head(int seq_len, int chunk_tokens) {
    return (seq_len + chunk_tokens - 1) / chunk_tokens;
}

size_t pa_partial_floats(const pa_shape& shape, int chunks_per_head) {
    return (size_t) shape.batch * shape.q_heads * chunks_per_head * (shape.head_dim + 2);
}

void pa_quantize_query(
    const float* q,
    int8_t* q0,
    int8_t* q1,
    float* scale0,
    float* scale1,
    int batch,
    int q_heads,
    int head_dim,
    bool residual,
    cudaStream_t stream) {
    const int total_heads = batch * q_heads;
    if (head_dim == 64) {
        if (residual) {
            quantize_query_kernel<64, true><<<total_heads, 32, 0, stream>>>(q, q0, q1, scale0, scale1);
        } else {
            quantize_query_kernel<64, false><<<total_heads, 32, 0, stream>>>(q, q0, q1, scale0, scale1);
        }
    } else {
        if (residual) {
            quantize_query_kernel<128, true><<<total_heads, 32, 0, stream>>>(q, q0, q1, scale0, scale1);
        } else {
            quantize_query_kernel<128, false><<<total_heads, 32, 0, stream>>>(q, q0, q1, scale0, scale1);
        }
    }
}

void pa_attention_int8(
    const float* q,
    const int8_t* k,
    const int8_t* v,
    const float* k_scale,
    const float* v_scale,
    int8_t* q0,
    int8_t* q1,
    float* q_scale0,
    float* q_scale1,
    float* partials,
    float* out,
    const pa_shape& shape,
    float softmax_scale,
    pa_qmode qmode,
    int chunk_tokens,
    int q_tile,
    cudaStream_t stream) {
    const int chunks_per_head = pa_chunks_per_head(shape.seq_len, chunk_tokens);
    const int qt = sanitize_q_tile(shape, q_tile);

    if (qmode != PA_Q_FP32) {
        pa_quantize_query(q, q0, q1, q_scale0, q_scale1,
                          shape.batch, shape.q_heads, shape.head_dim,
                          qmode == PA_Q8_RESIDUAL, stream);
    }

    if (qmode == PA_Q_FP32) {
        launch_int8_mode<PA_Q_FP32>(q, k, v, k_scale, v_scale, q0, q1, q_scale0, q_scale1,
                                    partials, out, shape, softmax_scale, chunk_tokens,
                                    chunks_per_head, qt, stream);
    } else if (qmode == PA_Q8) {
        launch_int8_mode<PA_Q8>(q, k, v, k_scale, v_scale, q0, q1, q_scale0, q_scale1,
                                partials, out, shape, softmax_scale, chunk_tokens,
                                chunks_per_head, qt, stream);
    } else {
        launch_int8_mode<PA_Q8_RESIDUAL>(q, k, v, k_scale, v_scale, q0, q1, q_scale0, q_scale1,
                                         partials, out, shape, softmax_scale, chunk_tokens,
                                         chunks_per_head, qt, stream);
    }
}

void pa_attention_fp16(
    const __half* q,
    const __half* k,
    const __half* v,
    float* partials,
    float* out,
    const pa_shape& shape,
    float softmax_scale,
    int chunk_tokens,
    int q_tile,
    cudaStream_t stream) {
    const int chunks_per_head = pa_chunks_per_head(shape.seq_len, chunk_tokens);
    const int qt = sanitize_q_tile(shape, q_tile);
    launch_fp16_dim(q, k, v, partials, out, shape, softmax_scale,
                    chunk_tokens, chunks_per_head, qt, stream);
}
