NVCC ?= nvcc
ARCH ?= sm_61
CXXSTD ?= c++17

all: gemm_bench

gemm_bench: gemm_bench.cu
	$(NVCC) -O3 -std=$(CXXSTD) -arch=$(ARCH) -lineinfo \
	  -Xcompiler -O3 -Xcompiler -fopenmp \
	  -o $@ $< -cudart static -lcublas_static -lcublasLt_static -lculibos -lgomp -ldl -lpthread -lrt

clean:
	rm -f gemm_bench

.PHONY: all clean
