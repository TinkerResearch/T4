// T4 common kernels: grid-stride sum reduction (f32).
//
// Simple, correctness-first reduction: each thread accumulates a strided
// partial sum and atomically adds it into `out` (which must be pre-zeroed
// by the caller). Phase 8 replaces this with a two-stage tree reduction.

#include <cuda_runtime.h>

extern "C" {

__global__ void t4_sum_f32_kernel(const float* x, float* out, long long n) {
    float acc = 0.0f;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        acc += x[i];
    }
    if (acc != 0.0f) {
        atomicAdd(out, acc);
    }
}

void t4_sum_f32(const float* x, float* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    int block = 256;
    long long grid = (n + block - 1) / block;
    if (grid > 65535) grid = 65535;  // 1D grid limit
    t4_sum_f32_kernel<<<(unsigned)grid, (unsigned)block, 0, stream>>>(x, out, n);
}

}  // extern "C"
