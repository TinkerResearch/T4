// T4 reduction kernels for the device tensor engine (Phase 23).
//
// Two shapes cover every reduction the autograd graph needs:
//
//   * `t4_reduce_axis_f32` — reduce one axis of a contiguous
//     `[outer, mid, inner]` view (sum/mean/max/min), one thread per
//     output element. Every `sum_axis`/`mean_axis`/`max_axis` in the
//     training graph lands here;
//   * `t4_reduce_all_f32` — reduce the whole buffer (sum/mean/max/min)
//     with a grid-stride block reduction; this is the gradient-norm and
//     loss-mean path, so it must scale with the parameter count.
//
// Sums accumulate in double per thread (the CPU reference accumulates f64)
// and are combined with float atomics; max/min use the standard
// int-bit-pattern CAS atomics.

#include <cuda_runtime.h>

#define T4_BLOCK 256

#define T4_R_SUM 0
#define T4_R_MEAN 1
#define T4_R_MAX 2
#define T4_R_MIN 3

__device__ __forceinline__ void t4_atomic_max_float(float* addr, float val) {
    int* ia = reinterpret_cast<int*>(addr);
    int old = *ia;
    int assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(ia, assumed, __float_as_int(val));
    } while (assumed != old);
}

__device__ __forceinline__ void t4_atomic_min_float(float* addr, float val) {
    int* ia = reinterpret_cast<int*>(addr);
    int old = *ia;
    int assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) <= val) break;
        old = atomicCAS(ia, assumed, __float_as_int(val));
    } while (assumed != old);
}

extern "C" {

__global__ void t4_reduce_axis_kernel(const float* x, float* out, long long outer,
                                      long long mid, long long inner, int op) {
    long long total = outer * inner;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += stride) {
        long long o = t / inner;
        long long i = t % inner;
        const float* base = x + o * mid * inner + i;
        if (op == T4_R_MAX || op == T4_R_MIN) {
            float acc = base[0];
            for (long long j = 1; j < mid; ++j) {
                float v = base[j * inner];
                acc = (op == T4_R_MAX) ? fmaxf(acc, v) : fminf(acc, v);
            }
            out[t] = acc;
        } else {
            double acc = 0.0;
            for (long long j = 0; j < mid; ++j) {
                acc += (double)base[j * inner];
            }
            if (op == T4_R_MEAN) acc /= (double)mid;
            out[t] = (float)acc;
        }
    }
}

__global__ void t4_reduce_all_kernel(const float* x, float* out, long long n, int op) {
    __shared__ double ssum[T4_BLOCK];
    __shared__ float sval[T4_BLOCK];

    double acc = 0.0;
    float best = (op == T4_R_MAX) ? -INFINITY : INFINITY;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float v = x[i];
        if (op == T4_R_MAX) {
            best = fmaxf(best, v);
        } else if (op == T4_R_MIN) {
            best = fminf(best, v);
        } else {
            acc += (double)v;
        }
    }

    if (op == T4_R_MAX || op == T4_R_MIN) {
        sval[threadIdx.x] = best;
        __syncthreads();
        for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                sval[threadIdx.x] = (op == T4_R_MAX)
                    ? fmaxf(sval[threadIdx.x], sval[threadIdx.x + s])
                    : fminf(sval[threadIdx.x], sval[threadIdx.x + s]);
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            if (op == T4_R_MAX) {
                t4_atomic_max_float(out, sval[0]);
            } else {
                t4_atomic_min_float(out, sval[0]);
            }
        }
    } else {
        ssum[threadIdx.x] = acc;
        __syncthreads();
        for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0 && ssum[0] != 0.0) {
            atomicAdd(out, (float)ssum[0]);
        }
    }
}

void t4_reduce_axis_f32(const float* x, float* out, long long outer, long long mid,
                        long long inner, int op, cudaStream_t stream) {
    if (outer <= 0 || mid <= 0 || inner <= 0) return;
    long long total = outer * inner;
    long long grid = (total + T4_BLOCK - 1) / T4_BLOCK;
    if (grid > 65535) grid = 65535;
    t4_reduce_axis_kernel<<<(unsigned)grid, T4_BLOCK, 0, stream>>>(x, out, outer, mid, inner, op);
}

// `out` must be pre-filled: 0 for sum/mean, -inf for max, +inf for min.
void t4_reduce_all_f32(const float* x, float* out, long long n, int op,
                       cudaStream_t stream) {
    if (n <= 0) return;
    long long grid = (n + T4_BLOCK - 1) / T4_BLOCK;
    if (grid > 65535) grid = 65535;
    t4_reduce_all_kernel<<<(unsigned)grid, T4_BLOCK, 0, stream>>>(x, out, n, op);
}

}  // extern "C"
