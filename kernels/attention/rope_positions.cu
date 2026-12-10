// T4 RoPE with explicit positions (Phase 23).
//
// `t4_rope_f32` (Phase 3) applies positions 0..seq-1. The autograd path
// needs arbitrary positions: per-batch position ids for packed sequences,
// and **negative** positions for the backward pass (a rotation is
// orthogonal, so d/dx of RoPE is the same transform with -position).
//
// Layout: `[batch, heads, seq, dim]`, rotate-half pairing, one thread per
// (b, h, s, j < dim/2). Angles are computed in double (the CPU reference
// uses f64) and the rotation in float.

#include <cuda_runtime.h>

#define T4_BLOCK 256

extern "C" {

__global__ void t4_rope_pos_kernel(const float* x, float* out, const long long* pos,
                                   long long batch, long long heads, long long seq,
                                   long long dim, float theta) {
    long long half = dim / 2;
    long long n = batch * heads * seq * half;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        long long j = i % half;
        long long rest = i / half;
        long long s = rest % seq;
        long long bh = rest / seq;
        long long b = bh / heads;

        // inv_freq_j = theta^(-2j/dim), the same f64 formula as the CPU.
        double inv_freq = pow((double)theta, -(2.0 * (double)j) / (double)dim);
        double angle = (double)pos[b * seq + s] * inv_freq;
        float c = (float)cos(angle);
        float sn = (float)sin(angle);

        long long base = (bh * seq + s) * dim;
        float x1 = x[base + j];
        float x2 = x[base + half + j];
        out[base + j] = x1 * c - x2 * sn;
        out[base + half + j] = x2 * c + x1 * sn;
    }
}

void t4_rope_pos_f32(const float* x, float* out, const long long* pos, long long batch,
                     long long heads, long long seq, long long dim, float theta,
                     cudaStream_t stream) {
    if (batch <= 0 || heads <= 0 || seq <= 0 || dim <= 0) return;
    long long half = dim / 2;
    long long n = batch * heads * seq * half;
    long long grid = (n + T4_BLOCK - 1) / T4_BLOCK;
    if (grid > 65535) grid = 65535;
    t4_rope_pos_kernel<<<(unsigned)grid, T4_BLOCK, 0, stream>>>(x, out, pos, batch, heads,
                                                               seq, dim, theta);
}

}  // extern "C"
