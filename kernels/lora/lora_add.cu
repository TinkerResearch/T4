// T4 LoRA kernels: fused delta application (Phase 6).
//
// out = base + (alpha/r) * delta, elementwise over n elements, where
// `delta` is the B(A x) low-rank product computed by the (tiled) GEMMs.
// Matches the CPU reference (t4-models lora: llama_linear/gpt_linear add
// the scaled delta onto the base linear's output). The fusion Phase 8
// builds on top of this is the fully fused GEMM+GEMM+add pipeline.

#include <cuda_runtime.h>

extern "C" {

__global__ void t4_lora_add_f32_kernel(const float* base, const float* delta, float* out,
                                       float scale, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = base[i] + scale * delta[i];
}

void t4_lora_add_f32(const float* base, const float* delta, float* out, float scale,
                     long long n, cudaStream_t stream) {
    if (n <= 0) return;
    int block = 256;
    long long grid = (n + block - 1) / block;
    t4_lora_add_f32_kernel<<<(unsigned)grid, (unsigned)block, 0, stream>>>(base, delta, out,
                                                                          scale, n);
}

}  // extern "C"
