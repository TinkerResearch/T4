// T4 attention kernels: rotary position embedding (Phase 3).
//
// Layout matches the CPU reference (t4-tensor nn::rope): x is
// [batch, heads, seq, dim] contiguous, rotate-half pairing (dim i < D/2
// pairs with i + D/2), positions 0..seq, inv_freq_j = theta^(-2j/D).
//
// One thread per (b, h, s, j) pair computes both rotated outputs. Angles
// are computed in double to match the CPU oracle, trig in f32.

#include <cuda_runtime.h>

extern "C" {

__global__ void t4_rope_f32_kernel(const float* x, float* out,
                                   long long batch, long long heads, long long seq,
                                   long long dim, float theta) {
    long long half = dim / 2;
    long long total = batch * heads * seq * half;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;

    // i enumerates pairs: row = (b*heads + h)*seq + s, j = pair index.
    long long row = i / half;
    long long j = i % half;
    long long s = row % seq;

    long long base = row * dim;
    double inv_freq = pow((double)theta, -(2.0 * (double)j) / (double)dim);
    double angle = (double)s * inv_freq;
    float c = cosf((float)angle);
    float sn = sinf((float)angle);

    float x1 = x[base + j];
    float x2 = x[base + half + j];
    out[base + j] = x1 * c - x2 * sn;
    out[base + half + j] = x2 * c + x1 * sn;
}

void t4_rope_f32(const float* x, float* out,
                 long long batch, long long heads, long long seq, long long dim,
                 float theta, cudaStream_t stream) {
    if (batch <= 0 || heads <= 0 || seq <= 0 || dim <= 0) return;
    long long total = batch * heads * seq * (dim / 2);
    int block = 256;
    long long grid = (total + block - 1) / block;
    t4_rope_f32_kernel<<<(unsigned)grid, (unsigned)block, 0, stream>>>(
        x, out, batch, heads, seq, dim, theta);
}

}  // extern "C"
