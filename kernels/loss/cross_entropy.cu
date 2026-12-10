// T4 cross-entropy kernels (Phase 23).
//
// The causal-LM objective is `mean over positions of
// (logsumexp(logits[row]) - logits[row][target])`, optionally skipping
// positions labelled with the ignore index (assistant-only fine-tuning).
// Both the value and the gradient (`softmax - onehot`, scaled) are fused
// per row so the loss never leaves the device: one block per row, shared
// double accumulators for the log-sum-exp (the CPU reference accumulates
// f64), and a single write of the per-row loss.
//
// `ignore` handling: `has_ignore == 0` means every row counts. Ignored rows
// contribute an exact 0 to the loss and an all-zero gradient row.

#include <cuda_runtime.h>

#define T4_BLOCK 256

extern "C" {

__global__ void t4_cross_entropy_fwd_kernel(const float* logits, const long long* targets,
                                            float* out, long long rows, long long vocab,
                                            int has_ignore, long long ignore) {
    long long row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = logits + row * vocab;
    long long t = targets[row];
    if (has_ignore && t == ignore) {
        if (threadIdx.x == 0) out[row] = 0.0f;
        return;
    }

    __shared__ float smax[T4_BLOCK];
    __shared__ double ssum[T4_BLOCK];

    float m = -INFINITY;
    for (long long i = threadIdx.x; i < vocab; i += blockDim.x) {
        m = fmaxf(m, xr[i]);
    }
    smax[threadIdx.x] = m;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + s]);
        __syncthreads();
    }
    float row_max = smax[0];

    double acc = 0.0;
    for (long long i = threadIdx.x; i < vocab; i += blockDim.x) {
        acc += exp((double)(xr[i] - row_max));
    }
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double z = ssum[0];
        out[row] = (float)((double)row_max + log(z) - (double)xr[t]);
    }
}

__global__ void t4_cross_entropy_bwd_kernel(const float* logits, const long long* targets,
                                            float* dlogits, long long rows, long long vocab,
                                            int has_ignore, long long ignore, float scale) {
    long long row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = logits + row * vocab;
    float* dr = dlogits + row * vocab;
    long long t = targets[row];
    if (has_ignore && t == ignore) {
        for (long long i = threadIdx.x; i < vocab; i += blockDim.x) dr[i] = 0.0f;
        return;
    }

    __shared__ float smax[T4_BLOCK];
    __shared__ double ssum[T4_BLOCK];

    float m = -INFINITY;
    for (long long i = threadIdx.x; i < vocab; i += blockDim.x) {
        m = fmaxf(m, xr[i]);
    }
    smax[threadIdx.x] = m;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + s]);
        __syncthreads();
    }
    float row_max = smax[0];

    double acc = 0.0;
    for (long long i = threadIdx.x; i < vocab; i += blockDim.x) {
        acc += exp((double)(xr[i] - row_max));
    }
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    double inv_z = 1.0 / ssum[0];

    for (long long i = threadIdx.x; i < vocab; i += blockDim.x) {
        float p = (float)(exp((double)(xr[i] - row_max)) * inv_z);
        float g = p;
        if (i == t) g -= 1.0f;
        dr[i] = scale * g;
    }
}

// Per-row loss for `rows` rows of `vocab` logits; `targets` is a device i64
// buffer of `rows` entries.
void t4_cross_entropy_f32(const float* logits, const long long* targets, float* out,
                          long long rows, long long vocab, int has_ignore, long long ignore,
                          cudaStream_t stream) {
    if (rows <= 0 || vocab <= 0) return;
    t4_cross_entropy_fwd_kernel<<<(unsigned)rows, T4_BLOCK, 0, stream>>>(
        logits, targets, out, rows, vocab, has_ignore, ignore);
}

void t4_cross_entropy_bwd_f32(const float* logits, const long long* targets, float* dlogits,
                              long long rows, long long vocab, int has_ignore,
                              long long ignore, float scale, cudaStream_t stream) {
    if (rows <= 0 || vocab <= 0) return;
    t4_cross_entropy_bwd_kernel<<<(unsigned)rows, T4_BLOCK, 0, stream>>>(
        logits, targets, dlogits, rows, vocab, has_ignore, ignore, scale);
}

}  // extern "C"
