#include "harness_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t err_ = (x); \
    if (err_ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
        std::exit(2); \
    } \
} while (0)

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

static std::vector<int> make_random_unique_indices(int n, int count, uint32_t seed) {
    count = std::min(n, count);
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    uint32_t state = seed;
    for (int i = n - 1; i > 0; --i) {
        const int j = (int) (next_u32(state) % (uint32_t) (i + 1));
        std::swap(order[i], order[j]);
    }
    order.resize(count);
    return order;
}

struct attention_row {
    const char* mode;
    int seq;
    int count;
    int qtile;
    compare_result impl;
    compare_result acc;
};

static int run_attention_case(
    int seq,
    int sparse_count,
    int qtile,
    int chunks,
    qsa_dist dist,
    uint32_t seed,
    cudaStream_t stream) {
    const int q_heads = 16;
    const int kv_heads = 2;
    const int dim = 256;
    const int rows = qsa_next_power_of_two(seq);
    const size_t qn = (size_t) q_heads * dim;
    const size_t kvn = (size_t) kv_heads * rows * dim;
    const float scale = 1.0f / std::sqrt((float) dim);

    std::vector<float> q(qn), k(kvn), v(kvn), gate(qn);
    fill_random(q, seed, dist);
    fill_random(k, seed + 11, dist);
    fill_random(v, seed + 23, qsa_dist::normal);
    fill_random(gate, seed + 37, qsa_dist::normal);
    if (dist == qsa_dist::adversarial_key) {
        for (int d = 0; d < dim; ++d) {
            k[(size_t) 0 * rows * dim + 3 * dim + d] = q[d] * 1.7f;
        }
    }

    std::vector<int> indices;
    const int* index_ptr = nullptr;
    int count = seq;
    bool sparse = sparse_count > 0;
    if (sparse) {
        indices = make_random_unique_indices(seq, sparse_count, seed + 99);
        count = (int) indices.size();
        index_ptr = indices.data();
    }

    std::vector<__half> qh, kh, vh, gh;
    quantize_half(q, qh);
    quantize_half(k, kh);
    quantize_half(v, vh);
    quantize_half(gate, gh);
    std::vector<float> qr, kr, vr, gr;
    dequantize_half(qh, qr);
    dequantize_half(kh, kr);
    dequantize_half(vh, vr);
    dequantize_half(gh, gr);

    std::vector<float> ref_quant(qn), ref_fp32(qn);
    reference_attention_fp32(qr.data(), kr.data(), vr.data(), gr.data(), index_ptr,
                             count, ref_quant.data(), q_heads, kv_heads, rows, dim, scale);
    reference_attention_fp32(q.data(), k.data(), v.data(), gate.data(), index_ptr,
                             count, ref_fp32.data(), q_heads, kv_heads, rows, dim, scale);

    const int chunk_items = qsa_choose_chunk_items(count, chunks);
    qsa_attention_shape shape{q_heads, kv_heads, dim, seq, rows, count, chunks, chunk_items};
    __half* dq = device_alloc<__half>(qn);
    __half* dk = device_alloc<__half>(kvn);
    __half* dv = device_alloc<__half>(kvn);
    __half* dg = device_alloc<__half>(qn);
    int* didx = device_alloc<int>(std::max(1, count));
    float* dpart = device_alloc<float>(qsa_partial_floats(q_heads, chunks, dim));
    float* dout = device_alloc<float>(qn);
    copy_to_device(dq, qh);
    copy_to_device(dk, kh);
    copy_to_device(dv, vh);
    copy_to_device(dg, gh);
    if (sparse) {
        copy_to_device(didx, indices);
    }

    qsa_attention_fp16(dq, dk, dv, dg, sparse ? didx : nullptr, dpart, dout,
                       shape, scale, sparse, qtile, stream);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> out(qn);
    copy_to_host(out, dout);
    compare_result impl = compare_vectors(out.data(), ref_quant.data(), qn);
    compare_result acc = compare_vectors(out.data(), ref_fp32.data(), qn);
    std::printf("attention,%s,%d,%d,%d,%s,%.6g,%.6g,%.6g,%.6g,%.6g\n",
                sparse ? "sparse" : "dense", seq, count, qtile,
                dist == qsa_dist::normal ? "normal" : dist == qsa_dist::outlier_channels ? "outlier" : "adversarial",
                impl.max_abs, impl.rel_l2, acc.max_abs, acc.rel_l2, acc.max_rel);

    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(dg);
    cudaFree(didx);
    cudaFree(dpart);
    cudaFree(dout);
    return (impl.rel_l2 > 2.0e-3 || impl.max_abs > 2.0e-2) ? 1 : 0;
}

static int test_projection(cudaStream_t stream) {
    const int hidden = 2048;
    const int width = 640;
    std::vector<float> hiddenf(hidden), weightf((size_t) hidden * width);
    fill_random(hiddenf, 101);
    fill_random(weightf, 103);
    for (float& x : hiddenf) x *= 0.07f;
    for (float& x : weightf) x *= 0.04f;
    std::vector<__half> hiddenh, weighth;
    quantize_half(hiddenf, hiddenh);
    quantize_half(weightf, weighth);
    std::vector<float> hd, wd;
    dequantize_half(hiddenh, hd);
    dequantize_half(weighth, wd);
    std::vector<float> ref(width);
    reference_indexer_project(hd.data(), wd.data(), ref.data(), hidden, width);

    __half* dh = device_alloc<__half>(hidden);
    __half* dw = device_alloc<__half>(weightf.size());
    float* dout = device_alloc<float>(width);
    copy_to_device(dh, hiddenh);
    copy_to_device(dw, weighth);
    qsa_indexer_project_fp16(dh, dw, dout, hidden, width, stream);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> out(width);
    copy_to_host(out, dout);
    compare_result cmp = compare_vectors(out.data(), ref.data(), width);
    std::printf("indexer_project,width=%d,hidden=%d,max_abs,%.6g,rel_l2,%.6g\n",
                width, hidden, cmp.max_abs, cmp.rel_l2);
    cudaFree(dh);
    cudaFree(dw);
    cudaFree(dout);
    return cmp.rel_l2 > 1.0e-3 ? 1 : 0;
}

static int test_prepare_one(int position, bool write_compressed, cudaStream_t stream) {
    const int heads = 4;
    const int dim = 128;
    const int rotary = 64;
    const int ratio = 4;
    const int width = (heads + 1) * dim;
    std::vector<float> proj(width), qnorm(dim), knorm(dim), raw((size_t) ratio * dim);
    fill_random(proj, 201 + position);
    fill_random(qnorm, 207);
    fill_random(knorm, 209);
    fill_random(raw, 211 + position);
    for (float& x : proj) x *= 0.4f;
    for (float& x : qnorm) x *= 0.05f;
    for (float& x : knorm) x *= 0.05f;
    for (float& x : raw) x *= 0.4f;
    for (int i = 0; i < dim; ++i) {
        raw[(size_t) (ratio - 1) * dim + i] = proj[heads * dim + i];
    }

    std::vector<int> positions(heads, position);
    std::vector<float> ref_q((size_t) heads * dim);
    reference_gemma_rmsnorm_rope(proj.data(), qnorm.data(), ref_q.data(), heads, dim,
                                 rotary, positions.data(), 10000000.0f, 1.0e-6f);
    std::vector<float> ref_ck(dim, 0.0f);
    if (write_compressed) {
        reference_compress_key(raw.data(), knorm.data(), ref_ck.data(), ratio, dim,
                               rotary, position - ratio + 1, 10000000.0f, 1.0e-6f);
    }
    std::vector<__half> ref_qh, ref_ckh;
    quantize_half(ref_q, ref_qh);
    quantize_half(ref_ck, ref_ckh);
    std::vector<float> ref_qd, ref_ckd;
    dequantize_half(ref_qh, ref_qd);
    dequantize_half(ref_ckh, ref_ckd);

    float* dproj = device_alloc<float>(proj.size());
    float* draw = device_alloc<float>(raw.size());
    float* dqn = device_alloc<float>(qnorm.size());
    float* dkn = device_alloc<float>(knorm.size());
    __half* dqout = device_alloc<__half>(ref_q.size());
    __half* dck = device_alloc<__half>(dim);
    copy_to_device(dproj, proj);
    copy_to_device(draw, raw);
    copy_to_device(dqn, qnorm);
    copy_to_device(dkn, knorm);
    qsa_indexer_prepare(dproj, draw, dqn, dkn, dqout, dck, position, write_compressed,
                        heads, dim, rotary, ratio, 10000000.0f, 1.0e-6f, stream);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__half> qout_h(ref_q.size()), ck_h(dim);
    copy_to_host(qout_h, dqout);
    copy_to_host(ck_h, dck);
    std::vector<float> qout, ck;
    dequantize_half(qout_h, qout);
    dequantize_half(ck_h, ck);
    compare_result cq = compare_vectors(qout.data(), ref_qd.data(), ref_qd.size());
    compare_result cc = write_compressed ? compare_vectors(ck.data(), ref_ckd.data(), dim) : compare_result{0, 0, 0, 0};
    std::printf("indexer_prepare,pos,%d,write,%d,q_max_abs,%.6g,q_rel_l2,%.6g,k_max_abs,%.6g,k_rel_l2,%.6g\n",
                position, (int) write_compressed, cq.max_abs, cq.rel_l2, cc.max_abs, cc.rel_l2);
    cudaFree(dproj);
    cudaFree(draw);
    cudaFree(dqn);
    cudaFree(dkn);
    cudaFree(dqout);
    cudaFree(dck);
    const bool bad = cq.rel_l2 > 2.0e-3 || cq.max_abs > 2.0e-2 ||
                     (write_compressed && (cc.rel_l2 > 2.0e-3 || cc.max_abs > 2.0e-2));
    return bad ? 1 : 0;
}

static int test_scores(int blocks, cudaStream_t stream) {
    const int heads = 4;
    const int dim = 128;
    std::vector<float> qf((size_t) heads * dim), kf((size_t) blocks * dim);
    fill_random(qf, 301 + blocks);
    fill_random(kf, 307 + blocks);
    for (float& x : qf) x *= 0.4f;
    for (float& x : kf) x *= 0.4f;
    std::vector<__half> qh, kh;
    quantize_half(qf, qh);
    quantize_half(kf, kh);
    std::vector<float> qd, kd;
    dequantize_half(qh, qd);
    dequantize_half(kh, kd);
    std::vector<float> ref(blocks);
    reference_indexer_scores(qd.data(), kd.data(), ref.data(), blocks, heads, dim);

    __half* dq = device_alloc<__half>(qh.size());
    __half* dk = device_alloc<__half>(kh.size());
    float* dl = device_alloc<float>(blocks);
    copy_to_device(dq, qh);
    copy_to_device(dk, kh);
    qsa_indexer_score_fp16(dq, dk, dl, blocks, heads, dim, 16, stream);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> out(blocks);
    copy_to_host(out, dl);
    compare_result cmp = compare_vectors(out.data(), ref.data(), blocks);
    std::printf("indexer_score,blocks,%d,max_abs,%.6g,rel_l2,%.6g\n", blocks, cmp.max_abs, cmp.rel_l2);
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dl);
    return cmp.rel_l2 > 2.0e-3 ? 1 : 0;
}

static bool valid_unique_selection(const std::vector<int>& x, int n, int k, const std::vector<float>& logits, double cpu_sum) {
    std::vector<char> seen(n, 0);
    double sum = 0.0;
    int valid = 0;
    for (int i = 0; i < k; ++i) {
        const int id = x[i];
        if (id < 0) {
            continue;
        }
        if (id >= n || seen[id]) {
            return false;
        }
        seen[id] = 1;
        sum += logits[id];
        ++valid;
    }
    const int expect = std::min(n, k);
    return valid == expect && std::abs(sum - cpu_sum) <= 1.0e-5 * std::max(1.0, std::abs(cpu_sum));
}

static int test_topk(int n, int duplicate_case, cudaStream_t stream) {
    const int k = 512;
    std::vector<float> logits(n);
    uint32_t state = 401 + n;
    for (int i = 0; i < n; ++i) {
        logits[i] = duplicate_case == 1 ? (float) (i % 7) :
                    duplicate_case == 2 ? 1.0f : uniform01(state) * 10.0f;
    }
    std::vector<int> ref = reference_topk_indices(logits.data(), n, k);
    double cpu_sum = 0.0;
    for (int id : ref) {
        if (id >= 0) {
            cpu_sum += logits[id];
        }
    }

    float* dl = device_alloc<float>(std::max(1, n));
    int* dout = device_alloc<int>(k);
    copy_to_device(dl, logits);
    qsa_topk_radix(dl, n, k, dout, stream);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int> out(k);
    copy_to_host(out, dout);
    const bool ok = valid_unique_selection(out, n, k, logits, cpu_sum) &&
                    (duplicate_case || same_integer_set(out, ref));
    double gpu_sum = 0.0;
    int gpu_valid = 0;
    for (int id : out) {
        if (id >= 0 && id < n) {
            gpu_sum += logits[id];
            ++gpu_valid;
        }
    }
    std::printf("indexer_topk,n,%d,duplicates,%d,ok,%d,valid,%d,sum,%.9g,cpu_sum,%.9g,first,%d\n",
                n, (int) duplicate_case, (int) ok, gpu_valid, gpu_sum, cpu_sum, out.empty() ? -999 : out[0]);
    cudaFree(dl);
    cudaFree(dout);
    return ok ? 0 : 1;
}

static int test_expand(int position, int visible_blocks, bool reverse, cudaStream_t stream) {
    const int ratio = 4;
    const int token_topk = 2048;
    const int block_topk = token_topk / ratio;
    const int width = qsa_output_width(token_topk, ratio);
    std::vector<int> blocks(block_topk, -1);
    const int valid_blocks = std::min(visible_blocks, block_topk);
    for (int i = 0; i < valid_blocks; ++i) {
        blocks[i] = reverse ? valid_blocks - 1 - i : i;
    }
    std::vector<int> ref(width, -2);
    int ref_count = -1;
    reference_expand_selection(blocks.data(), visible_blocks, position, ratio,
                               token_topk, ref.data(), &ref_count);

    int* db = device_alloc<int>(blocks.size());
    int* dout = device_alloc<int>(width);
    int* dc = device_alloc<int>(1);
    copy_to_device(db, blocks);
    qsa_expand_selection(db, visible_blocks, position, ratio, token_topk, dout, dc, stream);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int> out(width), count(1);
    copy_to_host(out, dout);
    copy_to_host(count, dc);
    const bool ok = out == ref && count[0] == ref_count;
    std::printf("expand,pos,%d,visible,%d,reverse,%d,count,%d,ok,%d\n",
                position, visible_blocks, (int) reverse, count[0], (int) ok);
    cudaFree(db);
    cudaFree(dout);
    cudaFree(dc);
    return ok ? 0 : 1;
}

static int test_end_to_end_selection(int seq, cudaStream_t stream) {
    const int heads = 4;
    const int dim = 128;
    const int ratio = 4;
    const int token_topk = 2048;
    const int block_topk = token_topk / ratio;
    const int width = qsa_output_width(token_topk, ratio);
    const int blocks_visible = seq / ratio;
    const int position = seq - 1;
    std::vector<float> qf((size_t) heads * dim), kf((size_t) blocks_visible * dim);
    fill_random(qf, 501 + seq);
    fill_random(kf, 507 + seq);
    for (float& x : qf) x *= 0.4f;
    for (float& x : kf) x *= 0.4f;
    std::vector<__half> qh, kh;
    quantize_half(qf, qh);
    quantize_half(kf, kh);
    std::vector<float> qd, kd;
    dequantize_half(qh, qd);
    dequantize_half(kh, kd);
    std::vector<float> ref_logits(blocks_visible);
    reference_indexer_scores(qd.data(), kd.data(), ref_logits.data(), blocks_visible, heads, dim);
    std::vector<int> ref_blocks = reference_topk_indices(ref_logits.data(), blocks_visible, block_topk);
    std::vector<int> ref_tokens(width, -1);
    int ref_count = 0;
    reference_expand_selection(ref_blocks.data(), blocks_visible, position, ratio,
                               token_topk, ref_tokens.data(), &ref_count);

    __half* dq = device_alloc<__half>(qh.size());
    __half* dk = device_alloc<__half>(kh.size());
    float* dl = device_alloc<float>(blocks_visible);
    int* db = device_alloc<int>(block_topk);
    int* dt = device_alloc<int>(width);
    int* dc = device_alloc<int>(1);
    copy_to_device(dq, qh);
    copy_to_device(dk, kh);
    qsa_indexer_score_fp16(dq, dk, dl, blocks_visible, heads, dim, 16, stream);
    qsa_topk_radix(dl, blocks_visible, block_topk, db, stream);
    qsa_expand_selection(db, blocks_visible, position, ratio, token_topk, dt, dc, stream);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int> tokens(width), count(1), gpu_blocks(block_topk);
    copy_to_host(tokens, dt);
    copy_to_host(count, dc);
    copy_to_host(gpu_blocks, db);
    const bool tokens_ok = same_integer_set(tokens, ref_tokens) && count[0] == ref_count;
    std::printf("indexer_end_to_end,seq,%d,count,%d,expected,%d,token_set_ok,%d\n",
                seq, count[0], ref_count, (int) tokens_ok);
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dl);
    cudaFree(db);
    cudaFree(dt);
    cudaFree(dc);
    return tokens_ok ? 0 : 1;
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
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::fprintf(stderr, "device=%d name=%s sm=%d l2_bytes=%d clock_khz=%d memory_clock_khz=%d\n",
                 device, prop.name, prop.multiProcessorCount, prop.l2CacheSize,
                 prop.clockRate, prop.memoryClockRate);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    int failures = 0;
    failures += run_attention_case(37, 0, 1, 4, qsa_dist::normal, 17, stream);
    failures += run_attention_case(1031, 733, 2, 16, qsa_dist::normal, 119, stream);
    failures += run_attention_case(1031, 733, 4, 16, qsa_dist::normal, 119, stream);
    failures += run_attention_case(1031, 733, 8, 16, qsa_dist::normal, 119, stream);
    if (!quick) {
        failures += run_attention_case(2048, 0, 4, 16, qsa_dist::outlier_channels, 219, stream);
        failures += run_attention_case(4099, 2051, 4, 32, qsa_dist::normal, 319, stream);
        failures += run_attention_case(4099, 2051, 8, 32, qsa_dist::normal, 319, stream);
        failures += run_attention_case(2053, 2051, 4, 32, qsa_dist::outlier_channels, 419, stream);
    }

    failures += test_projection(stream);
    failures += test_prepare_one(1031, true, stream);
    failures += test_prepare_one(1030, false, stream);
    failures += test_scores(17, stream);
    failures += test_scores(511, stream);
    failures += test_scores(1029, stream);
    if (!quick) {
        failures += test_scores(4096, stream);
    }

    failures += test_topk(17, false, stream);
    failures += test_topk(511, false, stream);
    failures += test_topk(512, false, stream);
    failures += test_topk(513, false, stream);
    failures += test_topk(1029, false, stream);
    failures += test_topk(4096, 1, stream);
    failures += test_topk(4096, 2, stream);

    failures += test_expand(1030, 257, false, stream);
    failures += test_expand(1031, 258, false, stream);
    failures += test_expand(4098, 1024, true, stream);
    failures += test_expand(4099, 1025, true, stream);
    failures += test_end_to_end_selection(1031, stream);
    failures += test_end_to_end_selection(4100, stream);

    std::printf("correctness_failures=%d\n", failures);
    CUDA_CHECK(cudaStreamDestroy(stream));
    return failures ? 1 : 0;
}
