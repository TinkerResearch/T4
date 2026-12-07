// T4 common kernels: buffer fill.
//
// Compiled by crates/t4-kernels/build.rs (nvcc) or the standalone CMake
// project (kernels/CMakeLists.txt). Status: Phase 1 build infrastructure
// — runtime behavior is validated by tests/gpu/gpu_smoke.rs on GPU
// machines (see IMPLEMENTATION_STATUS.md for where it has been run).

#include <cuda_runtime.h>

extern "C" {

__global__ void t4_fill_f32_kernel(float* p, float value, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        p[i] = value;
    }
}

void t4_fill_f32(float* p, float value, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    int block = 256;
    long long grid = (n + block - 1) / block;
    t4_fill_f32_kernel<<<(unsigned)grid, (unsigned)block, 0, stream>>>(p, value, n);
}

}  // extern "C"
