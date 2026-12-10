cmake_minimum_required(VERSION 3.18)
project(t4kernels LANGUAGES CXX CUDA)

# T4 CUDA kernel library — alternative build path to the cargo build
# script in crates/t4-kernels (which invokes nvcc directly). Either works;
# the Rust side links `libt4kernels.a`.
#
# Options:
#   -DCMAKE_CUDA_ARCHITECTURES=75   (default; Colab T4 = sm_75)

if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

add_library(t4kernels STATIC
    common/fill.cu
    common/reduce.cu
    common/elementwise.cu
    common/reduce_axis.cu
    normalization/rmsnorm.cu
    attention/rope.cu
    attention/softmax.cu
    attention/flash_attn.cu
    attention/rope_positions.cu
    matmul/swiglu.cu
    matmul/matmul.cu
    lora/lora_add.cu
    quantization/dequant_nf4.cu
    quantization/dequant_nf4_dq.cu
    optimizers/adamw_f32.cu
    index/gather.cu
    loss/cross_entropy.cu
)

target_include_directories(t4kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(t4kernels PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

install(TARGETS t4kernels ARCHIVE DESTINATION lib)

# Phase 3 kernels delivered: RMSNorm, RoPE, softmax, SwiGLU, tiled
# GEMM; Phase 6 delivered the fused LoRA delta add; Phase 7 delivered
# the NF4 dequantization kernel; Phase 8 delivered the flash-attention
# streaming kernel, the fused AdamW update and the NF4 double-quantized
# dequantization (all validated against the CPU reference by tests/gpu/
# on GPU machines).
