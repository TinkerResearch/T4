// T4 normalization kernels: RMSNorm over the last dim (Phase 3).
//
// One block per row; 256 threads walk the row in strides, block-reduce the
// sum of squares in shared memory (double accumulator — matches the CPU
// reference's f64 math), then write the normalized output. The CPU
// reference (t4-tensor nn::rms_norm) is the numerical oracle; the GPU
// equivalence test lives in tests/gpu/gpu_phase3.rs and runs on GPU
// machines (this dev sandbox has none — see IMPLEMENTATION_STATUS.md).
//
// Layout: x and out are row-major [rows, dim]; w is [dim].

#include <cuda_runtime.h>

#define T4_BLOCK 256

extern "C" {

__global__ void t4_rmsnorm_f32_kernel(const float* x, const float* w, float* out,
                                      long long rows, long long dim, float eps) {
    long long row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + row * dim;
    float* orow = out + row * dim;

    __shared__ double sdata[T4_BLOCK];

    // Pass 1: sum of squares (double accumulation, grid-stride within row).
    double acc = 0.0;
    for (long long i = threadIdx.x; i < dim; i += blockDim.x) {
        double v = (double)xr[i];
        acc += v * v;
    }
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    double ms = sdata[0] / (double)dim;
    double r = rsqrt(ms + (double)eps);

    // Pass 2: normalized write, weight applied per column.
    for (long long i = threadIdx.x; i < dim; i += blockDim.x) {
        orow[i] = (float)((double)xr[i] * r * (double)w[i]);
    }
}

void t4_rmsnorm_f32(const float* x, const float* w, float* out,
                    long long rows, long long dim, float eps, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return;
    t4_rmsnorm_f32_kernel<<<(unsigned)rows, T4_BLOCK, 0, stream>>>(x, w, out, rows, dim, eps);
}

}  // extern "C"
