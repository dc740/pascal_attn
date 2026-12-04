NVCC ?= nvcc
ARCH ?= sm_61
BUILD ?= build

NVCCFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Iinclude -Wno-deprecated-gpu-targets
LDFLAGS ?= -lcudart_static -ldl -lpthread -lrt

COMMON = $(BUILD)/attn_int8_dp4a.o $(BUILD)/harness_common.o

.PHONY: all clean

all: $(BUILD)/correctness $(BUILD)/bench

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/attn_int8_dp4a.o: src/attn_int8_dp4a.cu include/pascal_attn.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/harness_common.o: src/harness_common.cpp src/harness_common.h include/pascal_attn.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -x cu -c $< -o $@

$(BUILD)/correctness.o: src/correctness.cu src/harness_common.h include/pascal_attn.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/bench.o: src/bench.cu src/harness_common.h include/pascal_attn.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/correctness: $(COMMON) $(BUILD)/correctness.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD)/bench: $(COMMON) $(BUILD)/bench.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD)
