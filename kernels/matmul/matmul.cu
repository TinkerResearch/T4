// T4 matmul kernels: tiled FP32 GEMM (Phase 3).
//
// c = a @ b, all row-major: a [m, k], b [k, n], c [m, n]. 32x32 shared-
// memory tiles with bounds guards (tail-safe on any size), f32
// accumulation. This is the first CUDA GEMM in T4's kernel stack — a
// correctness-first baseline; tensor-core (wmma / mma) GEMMs, autotuning
// and split-K are the Phase 8 work, measured against this one and against
// the blocked CPU kernel.

#include <cuda_runtime.h>

#define T4_TILE 32

extern "C" {

__global__ void t4_matmul_f32_kernel(const float* a, const float* b, float* c,
                                     long long m, long long k, long long n) {
    long long row = (long long)blockIdx.y * T4_TILE + threadIdx.y;
    long long col = (long long)blockIdx.x * T4_TILE + threadIdx.x;

    __shared__ float As[T4_TILE][T4_TILE];
    __shared__ float Bs[T4_TILE][T4_TILE];

    float acc = 0.0f;
    for (long long t = 0; t < k; t += T4_TILE) {
        // Guarded loads (zero padding outside the matrix).
        As[threadIdx.y][threadIdx.x] =
            (row < m && t + threadIdx.x < k) ? a[row * k + t + threadIdx.x] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] =
            (t + threadIdx.y < k && col < n) ? b[(t + threadIdx.y) * n + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < T4_TILE; i++) {
            acc += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        c[row * n + col] = acc;
    }
}

void t4_matmul_f32(const float* a, const float* b, float* c,
                   long long m, long long k, long long n, cudaStream_t stream) {
    if (m <= 0 || k <= 0 || n <= 0) return;
    dim3 block(T4_TILE, T4_TILE);
    dim3 grid((unsigned)((n + T4_TILE - 1) / T4_TILE),
              (unsigned)((m + T4_TILE - 1) / T4_TILE));
    t4_matmul_f32_kernel<<<grid, block, 0, stream>>>(a, b, c, m, k, n);
}

}  // extern "C"
