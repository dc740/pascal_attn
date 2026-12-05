NVCC ?= nvcc
ARCH ?= sm_61
BUILD ?= build

NVCCFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Wno-deprecated-gpu-targets
LDFLAGS ?= -lcudart_static -lcublas_static -lcublasLt_static -lculibos -ldl -lpthread -lrt

COMMON = $(BUILD)/gdn_kernel.o $(BUILD)/gdn_prefill.o $(BUILD)/gdn_common.o

.PHONY: all clean

all: $(BUILD)/correctness $(BUILD)/bench

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/gdn_kernel.o: gdn_kernel.cu gdn_kernel.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/gdn_prefill.o: gdn_prefill.cu gdn_kernel.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/gdn_common.o: gdn_common.cpp gdn_common.h gdn_kernel.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -x cu -c $< -o $@

$(BUILD)/correctness.o: correctness.cu gdn_common.h gdn_kernel.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/bench.o: bench.cu gdn_common.h gdn_kernel.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/correctness: $(COMMON) $(BUILD)/correctness.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD)/bench: $(COMMON) $(BUILD)/bench.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD)
