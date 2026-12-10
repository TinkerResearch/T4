// T4 indexing kernels for the device tensor engine (Phase 23).
//
// The embedding layer and the GQA expansion are pure data movement:
//
//   * `t4_gather_rows_f32`      — embedding forward: out[r, :] = w[ids[r], :]
//   * `t4_scatter_add_rows_f32` — embedding backward: dw[ids[r], :] += g[r, :]
//     (atomic: repeated ids accumulate, exactly like the CPU reference)
//   * `t4_tile_axis_f32`        — repeat each slice of one axis `times`
//     times consecutively (KV-head expansion; inverse of the grouped sum
//     in the tile_axis backward)

#include <cuda_runtime.h>

#define T4_BLOCK 256

extern "C" {

__global__ void t4_gather_rows_kernel(const float* w, const long long* ids, float* out,
                                      long long rows, long long dim) {
    long long n = rows * dim;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        long long r = i / dim;
        long long c = i % dim;
        long long src = ids[r];
        out[i] = w[src * dim + c];
    }
}

__global__ void t4_scatter_add_rows_kernel(float* dw, const long long* ids, const float* g,
                                           long long rows, long long dim) {
    long long n = rows * dim;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        long long r = i / dim;
        long long c = i % dim;
        long long dst = ids[r];
        atomicAdd(dw + dst * dim + c, g[i]);
    }
}

__global__ void t4_tile_axis_kernel(const float* x, float* out, long long outer,
                                    long long dim, long long inner, long long times) {
    long long out_dim = dim * times;
    long long n = outer * out_dim * inner;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        long long in_inner = i % inner;
        long long rest = i / inner;
        long long j = rest % out_dim;
        long long o = rest / out_dim;
        long long src_j = j / times;
        out[i] = x[(o * dim + src_j) * inner + in_inner];
    }
}

void t4_gather_rows_f32(const float* w, const long long* ids, float* out, long long rows,
                        long long dim, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return;
    long long n = rows * dim;
    long long grid = (n + T4_BLOCK - 1) / T4_BLOCK;
    if (grid > 65535) grid = 65535;
    t4_gather_rows_kernel<<<(unsigned)grid, T4_BLOCK, 0, stream>>>(w, ids, out, rows, dim);
}

void t4_scatter_add_rows_f32(float* dw, const long long* ids, const float* g, long long rows,
                             long long dim, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return;
    long long n = rows * dim;
    long long grid = (n + T4_BLOCK - 1) / T4_BLOCK;
    if (grid > 65535) grid = 65535;
    t4_scatter_add_rows_kernel<<<(unsigned)grid, T4_BLOCK, 0, stream>>>(dw, ids, g, rows, dim);
}

void t4_tile_axis_f32(const float* x, float* out, long long outer, long long dim,
                      long long inner, long long times, cudaStream_t stream) {
    if (outer <= 0 || dim <= 0 || inner <= 0 || times <= 0) return;
    long long n = outer * dim * times * inner;
    long long grid = (n + T4_BLOCK - 1) / T4_BLOCK;
    if (grid > 65535) grid = 65535;
    t4_tile_axis_kernel<<<(unsigned)grid, T4_BLOCK, 0, stream>>>(x, out, outer, dim, inner,
                                                                times);
}

}  // extern "C"
