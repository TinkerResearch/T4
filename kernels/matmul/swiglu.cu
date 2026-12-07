// T4 matmul-family kernels: SwiGLU activation (Phase 3).
//
// Elementwise out = silu(gate) * up over n elements, matching the CPU
// reference (t4-tensor nn::swiglu). Grid-stride elementwise kernel —
// the fusion substrate Phase 8 will build the fused matmul+activation
// kernels on.

#include <cuda_runtime.h>

extern "C" {

__global__ void t4_swiglu_f32_kernel(const float* gate, const float* up, float* out,
                                      long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float sig = 1.0f / (1.0f + expf(-g));
    out[i] = g * sig * up[i];
}

void t4_swiglu_f32(const float* gate, const float* up, float* out, long long n,
                   cudaStream_t stream) {
    if (n <= 0) return;
    int block = 256;
    long long grid = (n + block - 1) / block;
    t4_swiglu_f32_kernel<<<(unsigned)grid, (unsigned)block, 0, stream>>>(gate, up, out, n);
}

}  // extern "C"
