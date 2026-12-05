#include "harness_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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

static void repeat_fill(std::vector<__half>& x, const std::vector<__half>& pattern) {
    size_t pos = 0;
    while (pos < x.size()) {
        const size_t n = std::min(pattern.size(), x.size() - pos);
        std::memcpy(x.data() + pos, pattern.data(), n * sizeof(__half));
        pos += n;
    }
}

static float time_fn(int warmup, int iters, cudaStream_t stream, const std::function<void()>& fn) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t start, stop;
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

static void print_memory_note(size_t bytes) {
    std::fprintf(stderr, "benchmark device allocation estimate %.1f MiB\n", bytes / 1048576.0);
}

int main(int argc, char** argv) {
    int device = 0;
    int iters = 30;
    int chunks = 0;
    int sparse_chunks_arg = 64;
    int fixed_qtile = 0;
    int only_n = 0;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--device") && i + 1 < argc) {
            device = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--chunks") && i + 1 < argc) {
            chunks = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--sparse-chunks") && i + 1 < argc) {
            sparse_chunks_arg = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--qtile") && i + 1 < argc) {
            fixed_qtile = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--n") && i + 1 < argc) {
            only_n = std::atoi(argv[++i]);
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

    std::vector<int> lens = quick ? std::vector<int>{4096, 65536, 262144}
                                  : std::vector<int>{4096, 8192, 16384, 32768, 65536, 131072, 262144};
    if (only_n) {
        lens.erase(std::remove_if(lens.begin(), lens.end(), [only_n](int n) { return n != only_n; }), lens.end());
        if (lens.empty()) {
            lens.push_back(only_n);
        }
    }

    const int q_heads = 16;
    const int kv_heads = 2;
    const int dim = 256;
    const int idx_heads = 4;
    const int idx_dim = 128;
    const int ratio = 4;
    const int token_topk = 2048;
    const int block_topk = token_topk / ratio;
    const int out_width = qsa_output_width(token_topk, ratio);
    const int hidden_size = 2048;
    const int proj_width = 640;
    const float scale = 1.0f / std::sqrt((float) dim);

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    std::printf("section,seq,impl,qtile,ms,logical_GBps,unique_GBps,physical_rows,extra\n");

    for (int seq : lens) {
        const int rows = std::min(qsa_next_power_of_two(seq), 32768);
        int dense_chunks = chunks;
        if (dense_chunks <= 0) {
            if (seq <= 8192) {
                dense_chunks = 64;
            } else if (seq <= 32768) {
                dense_chunks = 256;
            } else if (seq <= 65536) {
                dense_chunks = 512;
            } else {
                dense_chunks = 1024;
            }
        }
        const int nblocks = seq / ratio;
        const int position = seq - 1;
        const size_t qn = (size_t) q_heads * dim;
        const size_t kvn = (size_t) kv_heads * rows * dim;
        const size_t ckn = (size_t) nblocks * idx_dim;
        const size_t projn = (size_t) hidden_size * proj_width;
        const size_t partialn = qsa_partial_floats(q_heads, std::max(dense_chunks, sparse_chunks_arg), dim);
        const size_t device_bytes = qn * sizeof(__half) * 2 + kvn * sizeof(__half) * 2 +
                                    ckn * sizeof(__half) + hidden_size * sizeof(__half) +
                                    projn * sizeof(__half) + proj_width * sizeof(float) +
                                    4 * idx_dim * sizeof(float) + idx_heads * idx_dim * sizeof(__half) +
                                    idx_dim * sizeof(__half) + nblocks * sizeof(float) +
                                    block_topk * sizeof(int) + out_width * sizeof(int) + sizeof(int) +
                                    partialn * sizeof(float) + qn * sizeof(float);
        print_memory_note(device_bytes);

        std::vector<float> qf(qn), gf(qn), hiddenf(hidden_size), wf(projn);
        fill_random(qf, 1000 + seq);
        fill_random(gf, 1100 + seq);
        fill_random(hiddenf, 1200 + seq);
        fill_random(wf, 1300 + seq);
        for (float& x : qf) x *= 0.35f;
        for (float& x : gf) x *= 0.5f;
        for (float& x : hiddenf) x *= 0.07f;
        for (float& x : wf) x *= 0.04f;
        std::vector<__half> qh, gh, hiddenh, wh;
        quantize_half(qf, qh);
        quantize_half(gf, gh);
        quantize_half(hiddenf, hiddenh);
        quantize_half(wf, wh);

        std::vector<__half> pattern(16384);
        uint32_t state = 1400 + seq;
        for (size_t i = 0; i < pattern.size(); ++i) {
            pattern[i] = __float2half((uniform01(state) - 0.5f) * 1.4f);
        }
        std::vector<__half> kh(kvn), vh(kvn);
        repeat_fill(kh, pattern);
        repeat_fill(vh, pattern);

        // Compressed indexer keys need row-to-row variation so top-k selection
        // is scattered rather than an artifact of repeated benchmark data.
        std::vector<__half> ckh(ckn);
        for (size_t i = 0; i < ckn; ++i) {
            const uint32_t x = next_u32(state);
            ckh[i] = __float2half(((float) (x >> 8) * (1.0f / 16777216.0f) - 0.5f) * 0.8f);
        }

        std::vector<float> raw_group(4 * idx_dim), qnorm(idx_dim), knorm(idx_dim);
        fill_random(raw_group, 1500 + seq);
        fill_random(qnorm, 1600 + seq);
        fill_random(knorm, 1700 + seq);
        for (float& x : raw_group) x *= 0.4f;
        for (float& x : qnorm) x *= 0.04f;
        for (float& x : knorm) x *= 0.04f;

        __half* dq = device_alloc<__half>(qn);
        __half* dg = device_alloc<__half>(qn);
        __half* dk = device_alloc<__half>(kvn);
        __half* dv = device_alloc<__half>(kvn);
        __half* dck = device_alloc<__half>(ckn);
        __half* dhidden = device_alloc<__half>(hidden_size);
        __half* dw = device_alloc<__half>(projn);
        float* dproj = device_alloc<float>(proj_width);
        float* draw = device_alloc<float>(raw_group.size());
        float* dqn = device_alloc<float>(qnorm.size());
        float* dkn = device_alloc<float>(knorm.size());
        __half* dqidx = device_alloc<__half>(idx_heads * idx_dim);
        __half* dnewck = device_alloc<__half>(idx_dim);
        float* dlogits = device_alloc<float>(nblocks);
        int* dblocks = device_alloc<int>(block_topk);
        int* dtokens = device_alloc<int>(out_width);
        constexpr int sparse_windows = 8;
        int* dsyn = device_alloc<int>((size_t) sparse_windows * out_width);
        int* dcount = device_alloc<int>(1);
        float* dpart = device_alloc<float>(partialn);
        float* dout = device_alloc<float>(qn);

        copy_to_device(dq, qh);
        copy_to_device(dg, gh);
        copy_to_device(dk, kh);
        copy_to_device(dv, vh);
        copy_to_device(dck, ckh);
        copy_to_device(dhidden, hiddenh);
        copy_to_device(dw, wh);
        copy_to_device(draw, raw_group);
        copy_to_device(dqn, qnorm);
        copy_to_device(dkn, knorm);
        {
            const int physical_blocks = rows / ratio;
            std::vector<int> perm(physical_blocks);
            for (int i = 0; i < physical_blocks; ++i) perm[i] = i;
            uint32_t shuffle_state = 1900 + seq;
            for (int i = physical_blocks - 1; i > 0; --i) {
                const int j = (int) (next_u32(shuffle_state) % (unsigned) (i + 1));
                std::swap(perm[i], perm[j]);
            }
            std::vector<int> synthetic((size_t) sparse_windows * out_width, -1);
            for (int w = 0; w < sparse_windows; ++w) {
                for (int r = 0; r < block_topk; ++r) {
                    const int block = perm[(w * block_topk + r) % physical_blocks];
                    for (int off = 0; off < ratio; ++off) {
                        synthetic[(size_t) w * out_width + r * ratio + off] = block * ratio + off;
                    }
                }
            }
            copy_to_device(dsyn, synthetic);
        }

        const bool write_compressed = true;
        qsa_indexer_project_fp16(dhidden, dw, dproj, hidden_size, proj_width, stream);
        qsa_indexer_prepare(dproj, draw, dqn, dkn, dqidx, dnewck, position,
                            write_compressed, idx_heads, idx_dim, 64, ratio,
                            10000000.0f, 1.0e-6f, stream);
        const int score_rows_per_warp = std::max(2, ((nblocks + 1023) / 1024 + 1) & ~1);
        qsa_indexer_score_fp16(dqidx, dck, dlogits, nblocks, idx_heads, idx_dim,
                               score_rows_per_warp, stream);
        qsa_topk_radix(dlogits, nblocks, block_topk, dblocks, stream);
        qsa_expand_selection(dblocks, nblocks, position, ratio, token_topk,
                             dtokens, dcount, stream);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        int valid_count = 0;
        CUDA_CHECK(cudaMemcpy(&valid_count, dcount, sizeof(int), cudaMemcpyDeviceToHost));
        if (valid_count != token_topk) {
            std::fprintf(stderr, "seq=%d unexpected sparse valid count %d\n", seq, valid_count);
        }

        // Release the large host copies before the timed section.
        qf.clear(); gf.clear(); hiddenf.clear(); wf.clear();
        qh.clear(); gh.clear(); hiddenh.clear(); wh.clear();
        kh.clear(); vh.clear(); ckh.clear(); pattern.clear();
        qf.shrink_to_fit(); gf.shrink_to_fit(); hiddenf.shrink_to_fit(); wf.shrink_to_fit();
        qh.shrink_to_fit(); gh.shrink_to_fit(); hiddenh.shrink_to_fit(); wh.shrink_to_fit();
        kh.shrink_to_fit(); vh.shrink_to_fit(); ckh.shrink_to_fit(); pattern.shrink_to_fit();

        std::vector<int> qtiles = fixed_qtile ? std::vector<int>{fixed_qtile}
                                              : quick ? std::vector<int>{4, 8}
                                                      : std::vector<int>{1, 2, 4, 8};
        float best_dense_ms = 1.0e30f;
        float best_sparse_ms = 1.0e30f;
        int best_dense_qt = 1;
        int best_sparse_qt = 1;
        for (int qtile : qtiles) {
            const int dense_items = seq;
            const int dense_chunk_items = qsa_choose_chunk_items(dense_items, dense_chunks);
            qsa_attention_shape dense_shape{q_heads, kv_heads, dim, seq, rows,
                                            dense_items, dense_chunks, dense_chunk_items};
            auto dense_fn = [&]() {
                qsa_attention_fp16(dq, dk, dv, dg, nullptr, dpart, dout, dense_shape,
                                   scale, false, qtile, stream);
            };
            const float dense_ms = time_fn(3, iters, stream, dense_fn);
            const double qtiles_count = (double) q_heads / qtile;
            const double logical_bytes = qtiles_count * dense_items * 2.0 * dim * 2.0;
            const double unique_bytes = (double) kv_heads * dense_items * 2.0 * dim * 2.0;
            std::printf("attention,%d,dense,%d,%.6f,%.2f,%.2f,%d,\n",
                        seq, qtile, dense_ms, logical_bytes / (dense_ms * 1.0e-3) * 1.0e-9,
                        unique_bytes / (dense_ms * 1.0e-3) * 1.0e-9, rows);
            if (dense_ms < best_dense_ms) {
                best_dense_ms = dense_ms;
                best_dense_qt = qtile;
            }

            const int sparse_items = valid_count;
            const int sparse_chunks = std::max(1, std::min(sparse_chunks_arg, sparse_items));
            const int sparse_chunk_items = qsa_choose_chunk_items(sparse_items, sparse_chunks);
            qsa_attention_shape sparse_shape{q_heads, kv_heads, dim, seq, rows,
                                             sparse_items, sparse_chunks, sparse_chunk_items};
            auto sparse_fn = [&]() {
                for (int w = 0; w < sparse_windows; ++w) {
                    qsa_attention_fp16(dq, dk, dv, dg, dsyn + (size_t) w * out_width,
                                       dpart, dout, sparse_shape,
                                       scale, true, qtile, stream);
                }
            };
            const float sparse_ms = time_fn(3, iters, stream, sparse_fn) / sparse_windows;
            const double slogical_bytes = qtiles_count * sparse_items * 2.0 * dim * 2.0;
            const double sunique_bytes = (double) kv_heads * sparse_items * 2.0 * dim * 2.0;
            std::printf("attention,%d,sparse,%d,%.6f,%.2f,%.2f,%d,\n",
                        seq, qtile, sparse_ms, slogical_bytes / (sparse_ms * 1.0e-3) * 1.0e-9,
                        sunique_bytes / (sparse_ms * 1.0e-3) * 1.0e-9, rows);
            if (sparse_ms < best_sparse_ms) {
                best_sparse_ms = sparse_ms;
                best_sparse_qt = qtile;
            }
        }

        auto project_fn = [&]() {
            qsa_indexer_project_fp16(dhidden, dw, dproj, hidden_size, proj_width, stream);
        };
        auto prepare_fn = [&]() {
            qsa_indexer_prepare(dproj, draw, dqn, dkn, dqidx, dnewck, position,
                                write_compressed, idx_heads, idx_dim, 64, ratio,
                                10000000.0f, 1.0e-6f, stream);
        };
        auto score_fn = [&]() {
            qsa_indexer_score_fp16(dqidx, dck, dlogits, nblocks, idx_heads, idx_dim,
                                   score_rows_per_warp, stream);
        };
        auto topk_fn = [&]() {
            qsa_topk_radix(dlogits, nblocks, block_topk, dblocks, stream);
        };
        auto expand_fn = [&]() {
            qsa_expand_selection(dblocks, nblocks, position, ratio, token_topk,
                                 dtokens, dcount, stream);
        };
        const float project_ms = time_fn(3, iters, stream, project_fn);
        const float prepare_ms = time_fn(3, iters, stream, prepare_fn);
        const float score_ms = time_fn(3, iters, stream, score_fn);
        const float topk_ms = time_fn(3, iters, stream, topk_fn);
        const float expand_ms = time_fn(3, iters, stream, expand_fn);

        const int sparse_items = valid_count;
        const int sparse_chunks = std::max(1, std::min(sparse_chunks_arg, sparse_items));
        const int sparse_chunk_items = qsa_choose_chunk_items(sparse_items, sparse_chunks);
        qsa_attention_shape sparse_shape{q_heads, kv_heads, dim, seq, rows,
                                         sparse_items, sparse_chunks, sparse_chunk_items};
        auto sparse_total_fn = [&]() {
            qsa_indexer_project_fp16(dhidden, dw, dproj, hidden_size, proj_width, stream);
            qsa_indexer_prepare(dproj, draw, dqn, dkn, dqidx, dnewck, position,
                                write_compressed, idx_heads, idx_dim, 64, ratio,
                                10000000.0f, 1.0e-6f, stream);
            qsa_indexer_score_fp16(dqidx, dck, dlogits, nblocks, idx_heads, idx_dim,
                                   score_rows_per_warp, stream);
            qsa_topk_radix(dlogits, nblocks, block_topk, dblocks, stream);
            qsa_expand_selection(dblocks, nblocks, position, ratio, token_topk,
                                 dtokens, dcount, stream);
            qsa_attention_fp16(dq, dk, dv, dg, dtokens, dpart, dout, sparse_shape,
                               scale, true, best_sparse_qt, stream);
        };
        const float sparse_total_ms = time_fn(3, iters, stream, sparse_total_fn);
        const double score_bytes = (double) nblocks * idx_dim * 2.0;
        const double topk_bytes = (double) nblocks * 4.0 * 6.0;
        const double proj_bytes = (double) proj_width * hidden_size * 2.0;
        std::printf("indexer,%d,project,0,%.6f,%.2f,%.2f,%d,\n",
                    seq, project_ms, proj_bytes / (project_ms * 1.0e-3) * 1.0e-9,
                    proj_bytes / (project_ms * 1.0e-3) * 1.0e-9, rows);
        std::printf("indexer,%d,prepare,0,%.6f,0.00,0.00,%d,\n", seq, prepare_ms, rows);
        std::printf("indexer,%d,score,0,%.6f,%.2f,%.2f,%d,rows_per_warp=%d\n",
                    seq, score_ms, score_bytes / (score_ms * 1.0e-3) * 1.0e-9,
                    score_bytes / (score_ms * 1.0e-3) * 1.0e-9, rows, score_rows_per_warp);
        std::printf("indexer,%d,topk,0,%.6f,%.2f,%.2f,%d,\n",
                    seq, topk_ms, topk_bytes / (topk_ms * 1.0e-3) * 1.0e-9,
                    topk_bytes / (topk_ms * 1.0e-3) * 1.0e-9, rows);
        std::printf("indexer,%d,expand,0,%.6f,0.00,0.00,%d,\n", seq, expand_ms, rows);
        std::printf("summary,%d,dense_best,%d,%.6f,0.00,0.00,%d,\n",
                    seq, best_dense_qt, best_dense_ms, rows);
        std::printf("summary,%d,sparse_total_best,%d,%.6f,0.00,0.00,%d,sparse_attn=%.6f speedup=%.3f\n",
                    seq, best_sparse_qt, sparse_total_ms, rows, best_sparse_ms,
                    best_dense_ms / sparse_total_ms);

        cudaFree(dq);
        cudaFree(dg);
        cudaFree(dk);
        cudaFree(dv);
        cudaFree(dck);
        cudaFree(dhidden);
        cudaFree(dw);
        cudaFree(dproj);
        cudaFree(draw);
        cudaFree(dqn);
        cudaFree(dkn);
        cudaFree(dqidx);
        cudaFree(dnewck);
        cudaFree(dlogits);
        cudaFree(dblocks);
        cudaFree(dtokens);
        cudaFree(dsyn);
        cudaFree(dcount);
        cudaFree(dpart);
        cudaFree(dout);
        std::fflush(stdout);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
