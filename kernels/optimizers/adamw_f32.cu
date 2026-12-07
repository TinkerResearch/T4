// T4 optimizer kernels: fused AdamW update (Phase 8).
//
// One CUDA thread per parameter element: the parameter, gradient and both
// Adam moments are read and written in a single fused pass (one global
// read of p/g, one read-modify-write of m/v, one write of p — the
// element-wise chain the CPU optimizer runs in its single f64 loop, here
// as one memory-bound kernel launch per parameter tensor).
//
// The math is the reference AdamW update (bias-corrected, decoupled
// weight decay):
//   m  <- b1*m + (1-b1)*g
//   v  <- b2*v + (1-b2)*g*g
//   m_hat = m / (1 - b1^t);  v_hat = v / (1 - b2^t)
//   p  <- p*(1 - lr*wd) - lr * m_hat / (sqrt(v_hat) + eps)
// with f32 arithmetic (the device variant; the CPU optimizer's f64-widened
// moments are the numerical oracle tests/gpu/gpu_phase8.rs compares within
// f32 tolerance).

#include <cuda_runtime.h>

extern "C" {

__global__ void t4_adamw_f32_kernel(float* p, const float* g, float* m, float* v,
                                    float lr, float b1, float b2, float eps,
                                    float wd, float bc1, float bc2,
                                    long long n) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float gi = g[idx];
    float mi = b1 * m[idx] + (1.0f - b1) * gi;
    float vi = b2 * v[idx] + (1.0f - b2) * gi * gi;
    m[idx] = mi;
    v[idx] = vi;
    float m_hat = mi / bc1;
    float v_hat = vi / bc2;
    p[idx] = p[idx] * (1.0f - lr * wd) - lr * m_hat / (sqrtf(v_hat) + eps);
}

void t4_adamw_f32(float* p, const float* g, float* m, float* v, float lr, float b1,
                  float b2, float eps, float wd, long long t, long long n,
                  cudaStream_t stream) {
    if (n <= 0 || t <= 0) return;
    // Bias corrections computed once on the host (t is the step count).
    float bc1 = 1.0f - powf(b1, (float)t);
    float bc2 = 1.0f - powf(b2, (float)t);
    int block = 256;
    long long grid = (n + block - 1) / block;
    t4_adamw_f32_kernel<<<(unsigned)grid, (unsigned)block, 0, stream>>>(
        p, g, m, v, lr, b1, b2, eps, wd, bc1, bc2, n);
}

}  // extern "C"
