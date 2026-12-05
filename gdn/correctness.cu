#include "gdn_common.h"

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

template <typename T>
void copy_to_host(std::vector<T>& dst, const T* src) {
    CUDA_CHECK(cudaMemcpy(dst.data(), src, dst.size() * sizeof(T), cudaMemcpyDeviceToHost));
}

struct gpu_run_result {
    std::vector<float> outputs;
    std::vector<float> state;
};

static gpu_run_result run_gpu_prefill(const input_case& input,
                                      gdn_state_dtype dtype,
                                      gdn_kv_map kv_map,
                                      int chunk_size,
                                      cudaStream_t stream) {
    const gdn_shape& shape = input.shape;
    const std::size_t outn = (std::size_t) input.steps * gdn_output_elements(shape);
    __half* dq = device_alloc<__half>(input.q.size());
    __half* dk = device_alloc<__half>(input.k.size());
    __half* dv = device_alloc<__half>(input.v.size());
    __half* da = device_alloc<__half>(input.a.size());
    __half* db = device_alloc<__half>(input.b.size());
    float* dA = device_alloc<float>(input.A_log.size());
    float* ddt = device_alloc<float>(input.dt_bias.size());
    float* dout = device_alloc<float>(outn);
    void* dstate = nullptr;
    CUDA_CHECK(cudaMalloc(&dstate, gdn_state_bytes(shape, dtype)));
    const std::size_t workspace_bytes = gdn_prefill_workspace_bytes(shape, input.steps, chunk_size);
    void* workspace = nullptr;
    CUDA_CHECK(cudaMalloc(&workspace, workspace_bytes));

    copy_to_device(dq, input.q);
    copy_to_device(dk, input.k);
    copy_to_device(dv, input.v);
    copy_to_device(da, input.a);
    copy_to_device(db, input.b);
    copy_to_device(dA, input.A_log);
    copy_to_device(ddt, input.dt_bias);

    if (dtype == GDN_STATE_F32) {
        CUDA_CHECK(cudaMemcpy(dstate, input.initial_state.data(),
                              input.initial_state.size() * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        std::vector<__half> init = float_vector_to_half(input.initial_state);
        CUDA_CHECK(cudaMemcpy(dstate, init.data(), init.size() * sizeof(__half), cudaMemcpyHostToDevice));
    }

    gdn_prefill_chunked(dq, dk, dv, da, db, dA, ddt, dstate, dout, shape, input.steps,
                        chunk_size, dtype, kv_map, workspace, workspace_bytes, stream);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    gpu_run_result result;
    result.outputs.resize(outn);
    copy_to_host(result.outputs, dout);
    result.state.resize(gdn_state_elements(shape));
    if (dtype == GDN_STATE_F32) {
        CUDA_CHECK(cudaMemcpy(result.state.data(), dstate,
                              result.state.size() * sizeof(float), cudaMemcpyDeviceToHost));
    } else {
        std::vector<__half> got(gdn_state_elements(shape));
        CUDA_CHECK(cudaMemcpy(got.data(), dstate, got.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        result.state = half_vector_to_float(got);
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
    cudaFree(dstate);
    return result;
}

static gpu_run_result run_gpu_sequence(const input_case& input,
                                       gdn_state_dtype dtype,
                                       gdn_kv_map kv_map,
                                       gdn_impl impl,
                                       cudaStream_t stream) {
    const gdn_shape& shape = input.shape;
    const std::size_t outn = (std::size_t) input.steps * gdn_output_elements(shape);
    __half* dq = device_alloc<__half>(input.q.size());
    __half* dk = device_alloc<__half>(input.k.size());
    __half* dv = device_alloc<__half>(input.v.size());
    __half* da = device_alloc<__half>(input.a.size());
    __half* db = device_alloc<__half>(input.b.size());
    float* dA = device_alloc<float>(input.A_log.size());
    float* ddt = device_alloc<float>(input.dt_bias.size());
    float* dout = device_alloc<float>(outn);
    void* dstate = nullptr;
    CUDA_CHECK(cudaMalloc(&dstate, gdn_state_bytes(shape, dtype)));

    copy_to_device(dq, input.q);
    copy_to_device(dk, input.k);
    copy_to_device(dv, input.v);
    copy_to_device(da, input.a);
    copy_to_device(db, input.b);
    copy_to_device(dA, input.A_log);
    copy_to_device(ddt, input.dt_bias);

    if (dtype == GDN_STATE_F32) {
        CUDA_CHECK(cudaMemcpy(dstate, input.initial_state.data(),
                              input.initial_state.size() * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        std::vector<__half> init = float_vector_to_half(input.initial_state);
        CUDA_CHECK(cudaMemcpy(dstate, init.data(), init.size() * sizeof(__half), cudaMemcpyHostToDevice));
    }

    gdn_decode_sequence(dq, dk, dv, da, db, dA, ddt, dstate, dout, shape, input.steps,
                        dtype, kv_map, impl, stream);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    gpu_run_result result;
    result.outputs.resize(outn);
    copy_to_host(result.outputs, dout);
    result.state.resize(gdn_state_elements(shape));
    if (dtype == GDN_STATE_F32) {
        CUDA_CHECK(cudaMemcpy(result.state.data(), dstate,
                              result.state.size() * sizeof(float), cudaMemcpyDeviceToHost));
    } else {
        std::vector<__half> got(gdn_state_elements(shape));
        CUDA_CHECK(cudaMemcpy(got.data(), dstate, got.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        result.state = half_vector_to_float(got);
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
    return result;
}

static double rel_l2_at_step(const std::vector<float>& got,
                             const std::vector<float>& ref,
                             int step,
                             std::size_t width) {
    if (step <= 0 || (std::size_t) step * width > got.size()) {
        return 0.0;
    }
    return compare_vectors(got.data() + (step - 1) * width,
                           ref.data() + (step - 1) * width,
                           width).rel_l2;
}

struct one_result {
    const char* test;
    gdn_shape shape;
    input_dist dist;
    gdn_kv_map map;
    int steps;
    gdn_impl impl;
    gdn_state_dtype dtype;
    compare_result out;
    compare_result state;
    compare_result storage_out;
    compare_result storage_state;
    double storage_s1;
    double storage_s10;
    double storage_s100;
    double storage_s1000;
    bool pass;
};

static one_result evaluate_case(const char* test,
                                const input_case& input,
                                gdn_state_dtype dtype,
                                gdn_kv_map kv_map,
                                gdn_impl impl,
                                cudaStream_t stream) {
    std::vector<float> ref_state;
    std::vector<float> ref_out;
    if (dtype == GDN_STATE_F32) {
        reference_sequence_fp32_state(input, kv_map, ref_state, ref_out);
    } else {
        reference_sequence_fp16_state(input, kv_map, ref_state, ref_out);
    }
    gpu_run_result got = run_gpu_sequence(input, dtype, kv_map, impl, stream);

    one_result r{};
    r.test = test;
    r.shape = input.shape;
    r.map = kv_map;
    r.steps = input.steps;
    r.impl = impl;
    r.dtype = dtype;
    r.out = compare_vectors(got.outputs, ref_out);
    r.state = compare_vectors(got.state, ref_state);
    r.storage_out = compare_result{0, 0, 0, 0, 0};
    r.storage_state = compare_result{0, 0, 0, 0, 0};
    r.storage_s1 = r.storage_s10 = r.storage_s100 = r.storage_s1000 = 0.0;

    if (dtype == GDN_STATE_F16) {
        std::vector<float> ref32_state;
        std::vector<float> ref32_out;
        reference_sequence_fp32_state(input, kv_map, ref32_state, ref32_out);
        r.storage_out = compare_vectors(ref_out, ref32_out);
        r.storage_state = compare_vectors(ref_state, ref32_state);
        const std::size_t width = gdn_output_elements(input.shape);
        r.storage_s1 = rel_l2_at_step(ref_out, ref32_out, 1, width);
        r.storage_s10 = rel_l2_at_step(ref_out, ref32_out, 10, width);
        r.storage_s100 = rel_l2_at_step(ref_out, ref32_out, 100, width);
        r.storage_s1000 = rel_l2_at_step(ref_out, ref32_out, 1000, width);
    }

    const double tol = dtype == GDN_STATE_F32 ? 5.0e-5 : 5.0e-3;
    r.pass = r.out.finite_failures == 0 && r.state.finite_failures == 0 &&
             r.out.rel_l2 < tol && r.state.rel_l2 < tol;
    return r;
}

static void reference_prefill_fp16_boundary(const input_case& input,
                                            gdn_kv_map kv_map,
                                            std::vector<float>& ref_state,
                                            std::vector<float>& ref_out) {
    input_case rounded = input;
    rounded.initial_state = half_vector_to_float(float_vector_to_half(input.initial_state));
    reference_sequence_fp32_state(rounded, kv_map, ref_state, ref_out);
    ref_state = half_vector_to_float(float_vector_to_half(ref_state));
}

static one_result evaluate_prefill_case(const char* test,
                                        const input_case& input,
                                        gdn_kv_map kv_map,
                                        int chunk_size,
                                        cudaStream_t stream) {
    std::vector<float> ref_state;
    std::vector<float> ref_out;
    reference_sequence_fp32_state(input, kv_map, ref_state, ref_out);
    gpu_run_result got = run_gpu_prefill(input, GDN_STATE_F32, kv_map, chunk_size, stream);

    one_result r{};
    r.test = test;
    r.shape = input.shape;
    r.map = kv_map;
    r.steps = input.steps;
    r.impl = GDN_IMPL_OPT_R4;
    r.dtype = GDN_STATE_F32;
    r.out = compare_vectors(got.outputs, ref_out);
    r.state = compare_vectors(got.state, ref_state);
    r.storage_out = compare_result{0, 0, 0, 0, 0};
    r.storage_state = compare_result{0, 0, 0, 0, 0};
    r.storage_s1 = r.storage_s10 = r.storage_s100 = r.storage_s1000 = 0.0;

    // The scan is an exact reorganization in real arithmetic, but it does not
    // use the sequential reference's fp32 operation order. Keep the tolerance
    // at fp32 roundoff scale rather than hiding an fp16 intermediate.
    r.pass = r.out.finite_failures == 0 && r.state.finite_failures == 0 &&
             r.out.rel_l2 < 5.0e-5 && r.state.rel_l2 < 5.0e-5;
    if (!r.pass) {
        double worst = 0.0;
        std::size_t worst_idx = 0;
        for (std::size_t i = 0; i < got.state.size(); ++i) {
            const double d = std::abs((double) got.state[i] - ref_state[i]);
            if (d > worst) {
                worst = d;
                worst_idx = i;
            }
        }
        const int K = input.shape.head_k_dim;
        const int V = input.shape.head_v_dim;
        std::fprintf(stderr,
                     "prefill mismatch %s worst_state_idx=%zu hv=%d vrow=%d k=%d got=%.9g ref=%.9g\n",
                     test, worst_idx, (int) (worst_idx / ((std::size_t) V * K)),
                     (int) ((worst_idx / K) % V), (int) (worst_idx % K),
                     got.state[worst_idx], ref_state[worst_idx]);
    }
    return r;
}

static one_result evaluate_prefill_fp16_boundary_case(const char* test,
                                                       const input_case& input,
                                                       gdn_kv_map kv_map,
                                                       int chunk_size,
                                                       cudaStream_t stream) {
    std::vector<float> ref_state;
    std::vector<float> ref_out;
    reference_prefill_fp16_boundary(input, kv_map, ref_state, ref_out);
    gpu_run_result got = run_gpu_prefill(input, GDN_STATE_F16, kv_map, chunk_size, stream);

    one_result r{};
    r.test = test;
    r.shape = input.shape;
    r.map = kv_map;
    r.steps = input.steps;
    r.impl = GDN_IMPL_OPT_R4;
    r.dtype = GDN_STATE_F16;
    r.out = compare_vectors(got.outputs, ref_out);
    r.state = compare_vectors(got.state, ref_state);
    r.storage_out = compare_result{0, 0, 0, 0, 0};
    r.storage_state = compare_result{0, 0, 0, 0, 0};
    r.storage_s1 = r.storage_s10 = r.storage_s100 = r.storage_s1000 = 0.0;
    r.pass = r.out.finite_failures == 0 && r.state.finite_failures == 0 &&
             r.out.rel_l2 < 5.0e-5 && r.state.rel_l2 < 5.0e-5;
    return r;
}

static void print_row(const one_result& r, input_dist dist, const char* impl_label = nullptr) {
    std::printf("%s,h%dk%d,%s,%s,%d,%s,%s,%.8g,%.8g,%.8g,%.8g,%d,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%s\n",
                r.test,
                r.shape.value_heads,
                r.shape.key_heads,
                input_dist_name(dist),
                gdn_kv_map_name(r.map),
                r.steps,
                impl_label ? impl_label : gdn_impl_name(r.impl),
                gdn_state_dtype_name(r.dtype),
                r.out.rel_l2,
                r.out.max_abs,
                r.state.rel_l2,
                r.state.max_abs,
                r.out.finite_failures + r.state.finite_failures,
                r.storage_out.rel_l2,
                r.storage_state.rel_l2,
                r.storage_s1,
                r.storage_s10,
                r.storage_s100,
                r.storage_s1000,
                r.pass ? "pass" : "FAIL");
    std::fflush(stdout);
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

    std::printf("test,shape,dist,map,steps,impl,state,impl_out_rel_l2,impl_out_max_abs,impl_state_rel_l2,impl_state_max_abs,finite_failures,fp16_storage_out_rel_l2,fp16_storage_state_rel_l2,fp16_out_rel_s1,fp16_out_rel_s10,fp16_out_rel_s100,fp16_out_rel_s1000,status\n");
    int failures = 0;

    const gdn_shape single{1, 1, 128, 128};
    const gdn_shape group{1, 2, 128, 128};
    const gdn_shape qwen4{16, 32, 128, 128};

    struct short_case {
        const char* name;
        gdn_shape shape;
        input_dist dist;
        gdn_kv_map map;
        int steps;
    };
    const std::vector<short_case> short_cases = {
        {"one_step_qwen", qwen4, input_dist::random, GDN_KV_CONSECUTIVE, 1},
        {"one_step_qwen_modulo", qwen4, input_dist::random, GDN_KV_MODULO, 1},
        {"one_step_group", group, input_dist::outlier, GDN_KV_CONSECUTIVE, 1},
        {"tiny_qk", single, input_dist::tiny_qk, GDN_KV_CONSECUTIVE, 8},
    };
    const gdn_impl impls[] = {GDN_IMPL_NAIVE, GDN_IMPL_OPT_R1, GDN_IMPL_OPT_R2, GDN_IMPL_OPT_R4};
    for (const short_case& sc : short_cases) {
        input_case input = generate_input_case(sc.shape, sc.steps, sc.dist, 1234 + sc.steps);
        for (gdn_impl impl : impls) {
            for (gdn_state_dtype dtype : {GDN_STATE_F32, GDN_STATE_F16}) {
                one_result r = evaluate_case(sc.name, input, dtype, sc.map, impl, stream);
                print_row(r, sc.dist);
                failures += !r.pass;
            }
        }
    }

    struct drift_case {
        const char* name;
        gdn_shape shape;
        input_dist dist;
        int steps;
    };
    std::vector<drift_case> drift_cases = {
        {"drift1000_random_single", single, input_dist::random, 1000},
        {"drift1000_repeated_single", single, input_dist::repeated_key, 1000},
        {"drift1000_weakdecay_single", single, input_dist::weak_decay, 1000},
    };
    if (!quick) {
        drift_cases.push_back({"drift128_random_qwen", qwen4, input_dist::random, 128});
        drift_cases.push_back({"drift128_outlier_qwen", qwen4, input_dist::outlier, 128});
    }

    uint32_t seed = 991;
    for (const drift_case& dc : drift_cases) {
        input_case input = generate_input_case(dc.shape, dc.steps, dc.dist, seed);
        seed += 37;
        for (gdn_state_dtype dtype : {GDN_STATE_F32, GDN_STATE_F16}) {
            one_result r = evaluate_case(dc.name, input, dtype, GDN_KV_CONSECUTIVE,
                                         GDN_IMPL_OPT_R4, stream);
            print_row(r, dc.dist);
            failures += !r.pass;
        }
    }

    struct prefill_case {
        const char* name;
        gdn_shape shape;
        input_dist dist;
        gdn_kv_map map;
        int steps;
        int chunk;
    };
    std::vector<prefill_case> prefill_cases = {
        {"prefill_c64_one", single, input_dist::random, GDN_KV_CONSECUTIVE, 1, 64},
        {"prefill_c64_under", single, input_dist::random, GDN_KV_CONSECUTIVE, 63, 64},
        {"prefill_c64_exact", single, input_dist::random, GDN_KV_CONSECUTIVE, 64, 64},
        {"prefill_c64_over", single, input_dist::random, GDN_KV_CONSECUTIVE, 65, 64},
        {"prefill_c64_repeat", single, input_dist::repeated_key, GDN_KV_CONSECUTIVE, 130, 64},
        {"prefill_c64_outlier", group, input_dist::outlier, GDN_KV_CONSECUTIVE, 129, 64},
        {"prefill_c64_weak", single, input_dist::weak_decay, GDN_KV_CONSECUTIVE, 130, 64},
        {"prefill_c64_tiny", single, input_dist::tiny_qk, GDN_KV_CONSECUTIVE, 67, 64},
        {"prefill_c128_over", single, input_dist::random, GDN_KV_CONSECUTIVE, 130, 128},
        {"prefill_c256_over", single, input_dist::random, GDN_KV_CONSECUTIVE, 300, 256},
        {"prefill_c64_qwen", qwen4, input_dist::random, GDN_KV_CONSECUTIVE, 130, 64},
        {"prefill_c64_qwen_mod", qwen4, input_dist::random, GDN_KV_MODULO, 67, 64},
    };
    if (!quick) {
        prefill_cases.push_back({"prefill_c128_qwen", qwen4, input_dist::outlier, GDN_KV_CONSECUTIVE, 130, 128});
        prefill_cases.push_back({"prefill_c256_qwen", qwen4, input_dist::weak_decay, GDN_KV_CONSECUTIVE, 300, 256});
    }
    seed = 4417;
    for (const prefill_case& pc : prefill_cases) {
        input_case input = generate_input_case(pc.shape, pc.steps, pc.dist, seed);
        seed += 53;
        one_result r = evaluate_prefill_case(pc.name, input, pc.map, pc.chunk, stream);
        char label[32];
        std::snprintf(label, sizeof(label), "prefill_c%d", pc.chunk);
        print_row(r, pc.dist, label);
        failures += !r.pass;
        if (!std::strcmp(pc.name, "prefill_c64_over") || !std::strcmp(pc.name, "prefill_c64_qwen")) {
            one_result r16 = evaluate_prefill_fp16_boundary_case(pc.name, input, pc.map, pc.chunk, stream);
            print_row(r16, pc.dist, label);
            failures += !r16.pass;
        }
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("correctness_failures=%d\n", failures);
    return failures ? 1 : 0;
}
