NVCC ?= nvcc
ARCH ?= sm_61
CXXSTD ?= c++17
CUTLASS_INCLUDE ?= /opt/cutlass/include

all: gemm_bench

gemm_bench: gemm_bench.cu
	$(NVCC) -O3 -std=$(CXXSTD) -arch=$(ARCH) -lineinfo \
	  -Xcompiler -O3 -Xcompiler -fopenmp \
	  -o $@ $< -cudart static -lcublas_static -lcublasLt_static -lculibos -lgomp -ldl -lpthread -lrt

# Optional prefill tiled-GEMM probe. CUTLASS is header-only; point
# CUTLASS_INCLUDE at a checkout when building this target.
prefill_int8_bench: prefill_int8_bench.cu
	$(NVCC) -O3 -std=$(CXXSTD) -arch=$(ARCH) \
	  -I$(CUTLASS_INCLUDE) -o $@ $< -lcublas

prefill_int8_grouped_bench: prefill_int8_grouped_bench.cu
	$(NVCC) -O3 -std=$(CXXSTD) -arch=$(ARCH) -lineinfo \
	  -o $@ $< -lcublas

clean:
	rm -f gemm_bench prefill_int8_bench prefill_int8_grouped_bench

.PHONY: all clean
