#include "pascal_qsa.h"

#include <algorithm>
#include <cfloat>
#include <cstdio>

#define QSA_FULL_MASK 0xffffffffu
#define QSA_WARPS_PER_BLOCK 4
#define QSA_MAIN_DIM 256
#define QSA_INDEX_DIM 128
#define QSA_INDEX_HEADS 4

namespace {

constexpr float QSA_NEG_INF = -3.0e38f;

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        x += __shfl_xor_sync(QSA_FULL_MASK, x, stride);
    }
    return x;
}


__device__ __forceinline__ unsigned warp_inclusive_sum(int lane, unsigned x) {
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const unsigned y = __shfl_up_sync(QSA_FULL_MASK, x, stride);
        if (lane >= stride) {
            x += y;
        }
    }
    return x;
}


__device__ __forceinline__ void select_radix256_byte(
    const unsigned* hist,
    int remaining0,
    unsigned rank,
    int shift,
    unsigned& prefix,
    unsigned& rank_io,
    unsigned* scan_warp_sum,
    unsigned* scan_warp_before,
    unsigned* scan_total,
    unsigned* match_bin,
    unsigned* match_above,
    unsigned* shared_prefix,
    unsigned* shared_rank) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (tid == 0) {
        *match_bin = 0;
        *match_above = 0;
    }
    const unsigned cnt = tid < 256 ? hist[tid] : 0u;
    const unsigned warp_inc = warp_inclusive_sum(lane, cnt);
    if (lane == 31) {
        scan_warp_sum[wid] = warp_inc;
    }
    __syncthreads();
    if (tid < 32) {
        const unsigned x = scan_warp_sum[tid];
        const unsigned inc = warp_inclusive_sum(tid, x);
        scan_warp_before[tid] = inc - x;
        if (tid == 31) {
            *scan_total = inc;
        }
    }
    __syncthreads();
    const unsigned total = *scan_total;
    const unsigned before = scan_warp_before[wid] + warp_inc - cnt;
    const unsigned suffix = total - (before + cnt);
    if (tid < 256 && (int) (rank + suffix) < remaining0 &&
        (int) (rank + suffix + cnt) >= remaining0) {
        *match_bin = (unsigned) tid;
        *match_above = rank + suffix;
    }
    __syncthreads();
    if (tid == 0) {
        rank_io = *match_above;
        prefix |= *match_bin << shift;
        *shared_prefix = prefix;
        *shared_rank = rank_io;
    }
    __syncthreads();
    prefix = *shared_prefix;
    rank_io = *shared_rank;
}

__device__ __forceinline__ float warp_max(float x) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(QSA_FULL_MASK, x, stride));
    }
    return x;
}

template <int WIDTH>
__device__ __forceinline__ void subgroup_sum(float& x) {
    #pragma unroll
    for (int stride = WIDTH / 2; stride > 0; stride >>= 1) {
        x += __shfl_xor_sync(QSA_FULL_MASK, x, stride);
    }
}

union half_vec8 {
    int4 words;
    __half2 h[4];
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

// One warp owns one contiguous item chunk for QT adjacent query heads.
// head_dim 256 is special on Pascal: one fp16 K row is exactly one 512-byte
// warp-wide vector load, so every lane permanently owns eight output columns.
template <int QT, bool SPARSE>
__global__ void qsa_fp16_partial_kernel(
    const __half* __restrict q,
    const __half* __restrict k,
    const __half* __restrict v,
    const int* __restrict indices,
    float* __restrict partials,
    int q_heads,
    int kv_heads,
    int seq_len,
    int cache_rows,
    int items,
    int chunk_items,
    int chunks,
    float softmax_scale) {
    constexpr int D = QSA_MAIN_DIM;
    constexpr int DPL = 8;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int chunk = blockIdx.x * QSA_WARPS_PER_BLOCK + warp;
    if (chunk >= chunks) {
        return;
    }
    const int qh0 = blockIdx.y * QT;
    const int group_size = q_heads / kv_heads;
    const int kvh = qh0 / group_size;
    const int dim0 = lane * DPL;
    const int cache_mask = cache_rows - 1;

    float qreg[QT][DPL];
    #pragma unroll
    for (int qt = 0; qt < QT; ++qt) {
        const size_t qoff = (size_t) (qh0 + qt) * D + dim0;
        const int4 raw = __ldg(reinterpret_cast<const int4*>(q + qoff));
        unpack_half8(raw, qreg[qt]);
    }

    float acc[QT][DPL];
    float m[QT];
    float l[QT];
    #pragma unroll
    for (int qt = 0; qt < QT; ++qt) {
        m[qt] = QSA_NEG_INF;
        l[qt] = 0.0f;
        #pragma unroll
        for (int i = 0; i < DPL; ++i) {
            acc[qt][i] = 0.0f;
        }
    }

    const int begin = chunk * chunk_items;
    const int end = min(items, begin + chunk_items);
    const half* khead = k + (size_t) kvh * cache_rows * D;
    const half* vhead = v + (size_t) kvh * cache_rows * D;

    for (int item = begin; item < end; ++item) {
        int logical = item;
        if (SPARSE) {
            logical = __ldg(indices + item);
        }
        if (logical < 0 || logical >= seq_len) {
            continue;
        }
        const int row = logical & cache_mask;
        const size_t off = (size_t) row * D + dim0;
        const int4 kraw = __ldg(reinterpret_cast<const int4*>(khead + off));
        const int4 vraw = __ldg(reinterpret_cast<const int4*>(vhead + off));
        float kval[DPL];
        float vval[DPL];
        unpack_half8(kraw, kval);
        unpack_half8(vraw, vval);

        #pragma unroll
        for (int qt = 0; qt < QT; ++qt) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < DPL; ++i) {
                dot = fmaf(qreg[qt][i], kval[i], dot);
            }
            dot = warp_sum(dot);
            const float score = dot * softmax_scale;
            if (score > m[qt]) {
                const float corr = expf(m[qt] - score);
                l[qt] *= corr;
                #pragma unroll
                for (int i = 0; i < DPL; ++i) {
                    acc[qt][i] *= corr;
                }
                m[qt] = score;
            }
            const float p = expf(score - m[qt]);
            l[qt] += p;
            #pragma unroll
            for (int i = 0; i < DPL; ++i) {
                acc[qt][i] = fmaf(p, vval[i], acc[qt][i]);
            }
        }
    }

    #pragma unroll
    for (int qt = 0; qt < QT; ++qt) {
        const int qh = qh0 + qt;
        const size_t dst = ((size_t) qh * chunks + chunk) * (D + 2);
        #pragma unroll
        for (int i = 0; i < DPL; ++i) {
            partials[dst + dim0 + i] = acc[qt][i];
        }
        if (lane == 0) {
            partials[dst + D] = m[qt];
            partials[dst + D + 1] = l[qt];
        }
    }
}

template <int D>
__global__ void qsa_reduce_partials_kernel(
    const float* __restrict partials,
    const __half* __restrict gate,
    float* __restrict out,
    int chunks) {
    extern __shared__ float smem[];
    float* weights = smem;
    float* red = smem + chunks;
    float* scalar = red + 32;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    const int qh = blockIdx.x;
    const size_t base = (size_t) qh * chunks * (D + 2);

    float local_max = QSA_NEG_INF;
    for (int c = tid; c < chunks; c += blockDim.x) {
        local_max = fmaxf(local_max, partials[base + (size_t) c * (D + 2) + D]);
    }
    local_max = warp_max(local_max);
    if (lane == 0) {
        red[wid] = local_max;
    }
    __syncthreads();
    if (wid == 0) {
        float x = lane < nwarps ? red[lane] : QSA_NEG_INF;
        x = warp_max(x);
        if (lane == 0) {
            scalar[0] = x;
        }
    }
    __syncthreads();
    const float max_m = scalar[0];
    __syncthreads();

    for (int c = tid; c < chunks; c += blockDim.x) {
        const float mc = partials[base + (size_t) c * (D + 2) + D];
        weights[c] = expf(mc - max_m);
    }
    __syncthreads();

    float local_l = 0.0f;
    for (int c = tid; c < chunks; c += blockDim.x) {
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
        for (int c = 0; c < chunks; ++c) {
            num += partials[base + (size_t) c * (D + 2) + d] * weights[c];
        }
        float o = total_l > 0.0f ? num / total_l : 0.0f;
        if (gate) {
            const float g = __half2float(gate[(size_t) qh * D + d]);
            o *= 1.0f / (1.0f + expf(-g));
        }
        out[(size_t) qh * D + d] = o;
    }
}

int sanitize_q_tile(int q_heads, int kv_heads, int q_tile) {
    if (q_heads % kv_heads != 0) {
        return 1;
    }
    const int group = q_heads / kv_heads;
    if ((q_tile == 2 || q_tile == 4 || q_tile == 8) &&
        group % q_tile == 0 && q_heads % q_tile == 0) {
        return q_tile;
    }
    return 1;
}

template <int QT>
void launch_attention_qt(
    const __half* q,
    const __half* k,
    const __half* v,
    const __half* gate,
    const int* indices,
    float* partials,
    float* out,
    const qsa_attention_shape& shape,
    float softmax_scale,
    bool sparse,
    cudaStream_t stream) {
    const dim3 block(QSA_WARPS_PER_BLOCK * 32);
    const dim3 grid((shape.chunks + QSA_WARPS_PER_BLOCK - 1) / QSA_WARPS_PER_BLOCK,
                    shape.q_heads / QT);
    if (sparse) {
        qsa_fp16_partial_kernel<QT, true><<<grid, block, 0, stream>>>(
            q, k, v, indices, partials, shape.q_heads, shape.kv_heads,
            shape.seq_len, shape.cache_rows, shape.items, shape.chunk_items,
            shape.chunks, softmax_scale);
    } else {
        qsa_fp16_partial_kernel<QT, false><<<grid, block, 0, stream>>>(
            q, k, v, indices, partials, shape.q_heads, shape.kv_heads,
            shape.seq_len, shape.cache_rows, shape.items, shape.chunk_items,
            shape.chunks, softmax_scale);
    }
    const int reduce_threads = 256;
    const size_t smem = ((size_t) shape.chunks + 32 + 2) * sizeof(float);
    qsa_reduce_partials_kernel<QSA_MAIN_DIM><<<shape.q_heads, reduce_threads, smem, stream>>>(
        partials, gate, out, shape.chunks);
}

__global__ void indexer_project_kernel(
    const __half* __restrict hidden,
    const __half* __restrict weight,
    float* __restrict projection,
    int hidden_size,
    int output_width) {
    extern __shared__ __half shidden[];
    const int tid = threadIdx.x;
    const int4* hsrc = reinterpret_cast<const int4*>(hidden);
    int4* hdst = reinterpret_cast<int4*>(shidden);
    for (int i = tid; i < hidden_size / 8; i += blockDim.x) {
        hdst[i] = hsrc[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= output_width) {
        return;
    }
    const __half* wrow = weight + (size_t) row * hidden_size;
    float dot = 0.0f;
    for (int base = 0; base < hidden_size; base += 32 * 8) {
        const int off = base + lane * 8;
        const int4 wr = __ldg(reinterpret_cast<const int4*>(wrow + off));
        const int4 xr = *(reinterpret_cast<const int4*>(shidden + off));
        float wv[8];
        float xv[8];
        unpack_half8(wr, wv);
        unpack_half8(xr, xv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(wv[i], xv[i], dot);
        }
    }
    dot = warp_sum(dot);
    if (lane == 0) {
        projection[row] = dot;
    }
}

__global__ void indexer_prepare_kernel(
    const float* __restrict projection_qk,
    const float* __restrict raw_group,
    const float* __restrict q_norm_weight,
    const float* __restrict k_norm_weight,
    __half* __restrict q_out,
    __half* __restrict compressed_key,
    int position,
    int write_compressed,
    int indexer_heads,
    int dim,
    int rotary_dim,
    int compress_ratio,
    float rope_base,
    float eps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int half_rot = rotary_dim / 2;

    if (warp < indexer_heads) {
        const float* x = projection_qk + warp * dim;
        float ss = 0.0f;
        for (int i = lane; i < dim; i += 32) {
            ss = fmaf(x[i], x[i], ss);
        }
        ss = warp_sum(ss);
        const float inv = rsqrtf(ss / dim + eps);
        if (lane < half_rot) {
            const int i = lane;
            const float w0 = 1.0f + q_norm_weight[i];
            const float w1 = 1.0f + q_norm_weight[i + half_rot];
            const float x0 = x[i] * inv * w0;
            const float x1 = x[i + half_rot] * inv * w1;
            const float freq = powf(rope_base, -2.0f * i / rotary_dim);
            const float angle = (float) position * freq;
            const float c = cosf(angle);
            const float s = sinf(angle);
            __half* dst = q_out + warp * dim;
            dst[i] = __float2half(x0 * c - x1 * s);
            dst[i + half_rot] = __float2half(x1 * c + x0 * s);
        }
        for (int i = rotary_dim + lane; i < dim; i += 32) {
            const float y = x[i] * inv * (1.0f + q_norm_weight[i]);
            q_out[warp * dim + i] = __float2half(y);
        }
        return;
    }

    if (warp == indexer_heads && write_compressed) {
        float meanv[4];
        float ss = 0.0f;
        int slot = 0;
        for (int i = lane; i < dim; i += 32, ++slot) {
            float sum = 0.0f;
            for (int r = 0; r < compress_ratio; ++r) {
                sum += raw_group[(size_t) r * dim + i];
            }
            meanv[slot] = sum / compress_ratio;
            ss = fmaf(meanv[slot], meanv[slot], ss);
        }
        ss = warp_sum(ss);
        const float inv = rsqrtf(ss / dim + eps);
        const int first_position = position - compress_ratio + 1;
        if (lane < half_rot) {
            const int i = lane;
            const float x0 = meanv[0] * inv * (1.0f + k_norm_weight[i]);
            const float x1 = meanv[1] * inv * (1.0f + k_norm_weight[i + half_rot]);
            const float freq = powf(rope_base, -2.0f * i / rotary_dim);
            const float angle = (float) first_position * freq;
            const float c = cosf(angle);
            const float s = sinf(angle);
            compressed_key[i] = __float2half(x0 * c - x1 * s);
            compressed_key[i + half_rot] = __float2half(x1 * c + x0 * s);
        }
        for (int j = 2; j < 4; ++j) {
            const int i = rotary_dim + lane + (j - 2) * 32;
            if (i < dim) {
                const float y = meanv[j] * inv * (1.0f + k_norm_weight[i]);
                compressed_key[i] = __float2half(y);
            }
        }
    }
}

__global__ void indexer_score_kernel(
    const __half* __restrict q,
    const __half* __restrict keys,
    float* __restrict logits,
    int blocks,
    int rows_per_warp) {
    constexpr int D = QSA_INDEX_DIM;
    constexpr int HEADS = QSA_INDEX_HEADS;
    constexpr int TOKEN_LANES = 16;
    constexpr int DPL = 8;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warp_id = blockIdx.x * (blockDim.x >> 5) + warp;
    const int begin = warp_id * rows_per_warp;
    if (begin >= blocks) {
        return;
    }
    const int end = min(blocks, begin + rows_per_warp);
    const int col = lane & (TOKEN_LANES - 1);
    const int group = lane / TOKEN_LANES;
    const int dim0 = col * DPL;

    float qreg[HEADS][DPL];
    #pragma unroll
    for (int h = 0; h < HEADS; ++h) {
        const int4 raw = __ldg(reinterpret_cast<const int4*>(q + h * D + dim0));
        unpack_half8(raw, qreg[h]);
    }

    for (int base = begin; base < end; base += 2) {
        const int row = base + group;
        const bool valid = row < end;
        int4 kraw = make_int4(0, 0, 0, 0);
        if (valid) {
            kraw = __ldg(reinterpret_cast<const int4*>(keys + (size_t) row * D + dim0));
        }
        float kval[DPL];
        unpack_half8(kraw, kval);
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < HEADS; ++h) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < DPL; ++i) {
                dot = fmaf(qreg[h][i], kval[i], dot);
            }
            subgroup_sum<TOKEN_LANES>(dot);
            total += fmaxf(dot, 0.0f);
        }
        if (valid && col == 0) {
            logits[row] = total;
        }
    }
}

constexpr int TOPK_THREADS = 1024;
constexpr int TOPK_COARSE_BINS = 4096;
constexpr int TOPK_TIE_CAPACITY = 1024;

__device__ __forceinline__ unsigned topk_coarse_bin(float x) {
    const __half h = __float2half_rn(x);
    const unsigned bits = (unsigned) __half_as_ushort(h);
    const unsigned key = (bits & 0x8000u) ? ~bits : (bits | 0x8000u);
    return (key & 0xffffu) >> 4;
}

// Single-query exact top-k for the non-negative indexer scores. A 12-bit
// FP16 coarse histogram isolates the threshold in one pass. The common path
// refines at most 1024 same-bin candidates in shared memory; the overflow
// path rescans the input and remains exact for mass-tied/adversarial data.
__global__ void indexer_topk_kernel(
    const float* __restrict logits,
    int n,
    int k,
    int* __restrict out) {
    __shared__ unsigned coarse_hist[TOPK_COARSE_BINS];
    __shared__ unsigned hist[256];
    __shared__ int tie_index[TOPK_TIE_CAPACITY];
    __shared__ float tie_score[TOPK_TIE_CAPACITY];
    __shared__ unsigned shared_above;
    __shared__ unsigned shared_bin;
    __shared__ unsigned shared_out_count;
    __shared__ unsigned shared_tie_count;
    __shared__ unsigned shared_prefix;
    __shared__ unsigned shared_rank;
    __shared__ unsigned shared_counter;
    __shared__ unsigned scan_warp_sum[32];
    __shared__ unsigned scan_warp_before[32];
    __shared__ unsigned scan_total;
    __shared__ unsigned match_bin;
    __shared__ unsigned match_above;

    const int tid = threadIdx.x;
    for (int i = tid; i < TOPK_COARSE_BINS; i += TOPK_THREADS) {
        coarse_hist[i] = 0;
    }
    if (tid == 0) {
        shared_out_count = 0;
        shared_tie_count = 0;
    }
    __syncthreads();

    for (int i = tid; i < n; i += TOPK_THREADS) {
        const float x = __ldg(logits + i);
        atomicAdd(&coarse_hist[topk_coarse_bin(x)], 1u);
    }
    __syncthreads();

    constexpr int BINS_PER_THREAD = TOPK_COARSE_BINS / TOPK_THREADS;
    unsigned orig[BINS_PER_THREAD];
    unsigned local_sum = 0;
    #pragma unroll
    for (int i = 0; i < BINS_PER_THREAD; ++i) {
        orig[i] = coarse_hist[tid * BINS_PER_THREAD + i];
        local_sum += orig[i];
    }
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const unsigned warp_inc = warp_inclusive_sum(lane, local_sum);
    if (lane == 31) {
        scan_warp_sum[wid] = warp_inc;
    }
    __syncthreads();
    if (tid < 32) {
        const unsigned x = scan_warp_sum[tid];
        const unsigned inc = warp_inclusive_sum(tid, x);
        scan_warp_before[tid] = inc - x;
        if (tid == 31) {
            scan_total = inc;
        }
    }
    __syncthreads();
    const unsigned total = scan_total;
    unsigned before = scan_warp_before[wid] + warp_inc - local_sum;
    #pragma unroll
    for (int i = 0; i < BINS_PER_THREAD; ++i) {
        const unsigned cnt = orig[i];
        const unsigned suffix_above = total - (before + cnt);
        if ((int) suffix_above < k && (int) (suffix_above + cnt) >= k) {
            shared_above = suffix_above;
            shared_bin = (unsigned) (tid * BINS_PER_THREAD + i);
        }
        before += cnt;
    }
    __syncthreads();
    const unsigned coarse_bin = shared_bin;
    const unsigned num_above = shared_above;

    for (int i = tid; i < n; i += TOPK_THREADS) {
        const float x = __ldg(logits + i);
        const unsigned b = topk_coarse_bin(x);
        if (b > coarse_bin) {
            const unsigned pos = atomicAdd(&shared_out_count, 1u);
            out[pos] = i;
        } else if (b == coarse_bin) {
            const unsigned pos = atomicAdd(&shared_tie_count, 1u);
            if (pos < TOPK_TIE_CAPACITY) {
                tie_index[pos] = i;
                tie_score[pos] = x;
            }
        }
    }
    __syncthreads();

    const unsigned tie_count = shared_tie_count;
    const int remaining0 = k - (int) num_above;
    if (tie_count <= TOPK_TIE_CAPACITY) {
        if ((int) (num_above + tie_count) == k) {
            for (unsigned i = tid; i < tie_count; i += TOPK_THREADS) {
                out[num_above + i] = tie_index[i];
            }
            return;
        }
        unsigned prefix = 0;
        unsigned rank = 0;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            const unsigned mask = pass == 0 ? 0u : (0xffffffffu << (32 - pass * 8));
            if (tid < 256) {
                hist[tid] = 0;
            }
            __syncthreads();
            for (unsigned i = tid; i < tie_count; i += TOPK_THREADS) {
                const unsigned bits = __float_as_uint(tie_score[i]);
                if ((bits & mask) == prefix) {
                    atomicAdd(&hist[(bits >> shift) & 255u], 1u);
                }
            }
            __syncthreads();
            select_radix256_byte(hist, remaining0, rank, shift, prefix, rank,
                                 scan_warp_sum, scan_warp_before, &scan_total,
                                 &match_bin, &match_above, &shared_prefix, &shared_rank);
        }
        if (tid == 0) {
            shared_counter = num_above;
        }
        __syncthreads();
        const unsigned threshold = prefix;
        for (unsigned i = tid; i < tie_count; i += TOPK_THREADS) {
            const unsigned bits = __float_as_uint(tie_score[i]);
            if (bits > threshold) {
                const unsigned pos = atomicAdd(&shared_counter, 1u);
                if ((int) pos < k) {
                    out[pos] = tie_index[i];
                }
            }
        }
        __syncthreads();
        for (unsigned i = tid; i < tie_count; i += TOPK_THREADS) {
            const unsigned bits = __float_as_uint(tie_score[i]);
            if (bits == threshold) {
                const unsigned pos = atomicAdd(&shared_counter, 1u);
                if ((int) pos < k) {
                    out[pos] = tie_index[i];
                }
            }
        }
        return;
    }

    // Rare overflow fallback: exact radix refinement by rescanning the input.
    unsigned prefix = 0;
    unsigned rank = 0;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const unsigned mask = pass == 0 ? 0u : (0xffffffffu << (32 - pass * 8));
        if (tid < 256) {
            hist[tid] = 0;
        }
        __syncthreads();
        for (int i = tid; i < n; i += TOPK_THREADS) {
            const float x = __ldg(logits + i);
            const unsigned bits = __float_as_uint(x);
            if (topk_coarse_bin(x) == coarse_bin && (bits & mask) == prefix) {
                atomicAdd(&hist[(bits >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        select_radix256_byte(hist, remaining0, rank, shift, prefix, rank,
                             scan_warp_sum, scan_warp_before, &scan_total,
                             &match_bin, &match_above, &shared_prefix, &shared_rank);
    }
    if (tid == 0) {
        shared_counter = num_above;
    }
    __syncthreads();
    const unsigned threshold = prefix;
    for (int i = tid; i < n; i += TOPK_THREADS) {
        const float x = __ldg(logits + i);
        const unsigned bits = __float_as_uint(x);
        if (topk_coarse_bin(x) == coarse_bin && bits > threshold) {
            const unsigned pos = atomicAdd(&shared_counter, 1u);
            if ((int) pos < k) {
                out[pos] = i;
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < n; i += TOPK_THREADS) {
        const float x = __ldg(logits + i);
        const unsigned bits = __float_as_uint(x);
        if (topk_coarse_bin(x) == coarse_bin && bits == threshold) {
            const unsigned pos = atomicAdd(&shared_counter, 1u);
            if ((int) pos < k) {
                out[pos] = i;
            }
        }
    }
}

__global__ void copy_all_topk_kernel(int n, int k, int* __restrict out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k) {
        out[i] = i < n ? i : -1;
    }
}

__global__ void expand_selection_kernel(
    const int* __restrict block_indices,
    int visible_blocks,
    int query_position,
    int compress_ratio,
    int token_topk,
    int* __restrict output,
    int* __restrict valid_count) {
    const int block_topk = token_topk / compress_ratio;
    const int output_width = token_topk + compress_ratio - 1;
    const int complete_blocks = min(visible_blocks, block_topk);
    const int expanded_count = complete_blocks * compress_ratio;
    const int visible_tokens = query_position + 1;
    const int tail_start = (visible_tokens / compress_ratio) * compress_ratio;
    const int tail_count = visible_tokens - tail_start;

    for (int c = threadIdx.x; c < output_width; c += blockDim.x) {
        int token = -1;
        if (c < expanded_count) {
            const int rank = c / compress_ratio;
            const int off = c - rank * compress_ratio;
            const int block = block_indices[rank];
            if (block >= 0) {
                token = block * compress_ratio + off;
            }
        } else {
            const int tail_offset = c - expanded_count;
            if (tail_offset < tail_count && tail_offset < compress_ratio - 1) {
                token = tail_start + tail_offset;
            }
        }
        output[c] = token;
    }
    if (threadIdx.x == 0) {
        valid_count[0] = expanded_count + tail_count;
    }
}

}  // namespace

int qsa_choose_chunk_items(int items, int chunks) {
    if (chunks <= 0) {
        return items;
    }
    return std::max(1, (items + chunks - 1) / chunks);
}

size_t qsa_partial_floats(int q_heads, int chunks, int head_dim) {
    return (size_t) q_heads * chunks * (head_dim + 2);
}

int qsa_next_power_of_two(int x) {
    int p = 1;
    while (p < x && p < (1 << 30)) {
        p <<= 1;
    }
    return p;
}

void qsa_attention_fp16(
    const __half* q,
    const __half* k,
    const __half* v,
    const __half* gate,
    const int* indices,
    float* partials,
    float* out,
    const qsa_attention_shape& shape,
    float softmax_scale,
    bool sparse,
    int q_tile,
    cudaStream_t stream) {
    if (shape.head_dim != QSA_MAIN_DIM) {
        return;
    }
    const int qt = sanitize_q_tile(shape.q_heads, shape.kv_heads, q_tile);
    if (qt == 8) {
        launch_attention_qt<8>(q, k, v, gate, indices, partials, out, shape, softmax_scale, sparse, stream);
    } else if (qt == 4) {
        launch_attention_qt<4>(q, k, v, gate, indices, partials, out, shape, softmax_scale, sparse, stream);
    } else if (qt == 2) {
        launch_attention_qt<2>(q, k, v, gate, indices, partials, out, shape, softmax_scale, sparse, stream);
    } else {
        launch_attention_qt<1>(q, k, v, gate, indices, partials, out, shape, softmax_scale, sparse, stream);
    }
}

void qsa_indexer_project_fp16(
    const __half* hidden,
    const __half* weight,
    float* projection,
    int hidden_size,
    int output_width,
    cudaStream_t stream) {
    const int threads = 128;
    const int warps = threads / 32;
    const int blocks = (output_width + warps - 1) / warps;
    const size_t smem = (size_t) hidden_size * sizeof(__half);
    indexer_project_kernel<<<blocks, threads, smem, stream>>>(
        hidden, weight, projection, hidden_size, output_width);
}

void qsa_indexer_prepare(
    const float* projection_qk,
    const float* raw_group,
    const float* q_norm_weight,
    const float* k_norm_weight,
    __half* q_out,
    __half* compressed_key,
    int position,
    bool write_compressed,
    int indexer_heads,
    int dim,
    int rotary_dim,
    int compress_ratio,
    float rope_base,
    float eps,
    cudaStream_t stream) {
    const int threads = (indexer_heads + 1) * 32;
    indexer_prepare_kernel<<<1, threads, 0, stream>>>(
        projection_qk, raw_group, q_norm_weight, k_norm_weight,
        q_out, compressed_key, position, write_compressed ? 1 : 0,
        indexer_heads, dim, rotary_dim, compress_ratio, rope_base, eps);
}

void qsa_indexer_score_fp16(
    const __half* q,
    const __half* compressed_keys,
    float* logits,
    int blocks,
    int indexer_heads,
    int dim,
    int rows_per_warp,
    cudaStream_t stream) {
    if (indexer_heads != QSA_INDEX_HEADS || dim != QSA_INDEX_DIM || blocks <= 0) {
        return;
    }
    rows_per_warp = std::max(2, (rows_per_warp + 1) & ~1);
    const int threads = 128;
    const int warps = threads / 32;
    const int nwarps = (blocks + rows_per_warp - 1) / rows_per_warp;
    const int grid = (nwarps + warps - 1) / warps;
    indexer_score_kernel<<<grid, threads, 0, stream>>>(
        q, compressed_keys, logits, blocks, rows_per_warp);
}

void qsa_topk_radix(
    const float* logits,
    int n,
    int k,
    int* out,
    cudaStream_t stream) {
    if (k <= 0) {
        return;
    }
    if (n <= k) {
        const int threads = 256;
        copy_all_topk_kernel<<<(k + threads - 1) / threads, threads, 0, stream>>>(n, k, out);
        return;
    }
    indexer_topk_kernel<<<1, TOPK_THREADS, 0, stream>>>(logits, n, k, out);
}

void qsa_expand_selection(
    const int* block_indices,
    int visible_blocks,
    int query_position,
    int compress_ratio,
    int token_topk,
    int* output,
    int* valid_count,
    cudaStream_t stream) {
    expand_selection_kernel<<<1, 256, 0, stream>>>(
        block_indices, visible_blocks, query_position, compress_ratio,
        token_topk, output, valid_count);
}
