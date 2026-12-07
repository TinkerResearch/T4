// T4 attention kernels: numerically stable row softmax (Phase 3).
//
// One block per row of a [rows, dim] f32 matrix: shared-memory max
// reduction, then the exp-sum, then the division — the same
// max-subtraction algorithm as the CPU reference (t4-tensor
// nn/Tensor::softmax). This is the Phase 8 online-softmax baseline the
// flash-attention kernel will be measured against.

#include <cuda_runtime.h>

#define T4_BLOCK 256

extern "C" {

__global__ void t4_softmax_f32_kernel(const float* x, float* out,
                                       long long rows, long long dim) {
    long long row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + row * dim;
    float* orow = out + row * dim;

    __shared__ float sdata[T4_BLOCK];

    // Pass 1: row max.
    float m = -INFINITY;
    for (long long i = threadIdx.x; i < dim; i += blockDim.x) {
        m = fmaxf(m, xr[i]);
    }
    sdata[threadIdx.x] = m;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        __syncthreads();
    }
    float row_max = sdata[0];

    // Pass 2: sum of exp(x - max).
    float acc = 0.0f;
    for (long long i = threadIdx.x; i < dim; i += blockDim.x) {
        acc += expf(xr[i] - row_max);
    }
    __shared__ float ssum[T4_BLOCK];
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    float sum = ssum[0];

    // Pass 3: divide.
    for (long long i = threadIdx.x; i < dim; i += blockDim.x) {
        orow[i] = expf(xr[i] - row_max) / sum;
    }
}

void t4_softmax_f32(const float* x, float* out, long long rows, long long dim,
                    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return;
    t4_softmax_f32_kernel<<<(unsigned)rows, T4_BLOCK, 0, stream>>>(x, out, rows, dim);
}

}  // extern "C"
