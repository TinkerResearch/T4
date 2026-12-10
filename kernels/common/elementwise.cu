// T4 elementwise kernels for the device tensor engine (Phase 23).
//
// The device tensor path composes every differentiable op out of these two
// primitives:
//
//   * `t4_ew_binary_f32`  — add/sub/mul/div with NumPy broadcasting, which
//     is encoded entirely in the per-operand strides (0 = broadcast dim);
//   * `t4_ew_unary_f32`   — the unary/scalar forms (neg, exp, log, sqrt,
//     tanh, sigmoid, SiLU, GELU-new, scalar add/sub/mul/div, clamp,
//     log-sigmoid);
//
// plus a strided copy (transpose/slice/broadcast materialization) and the
// deterministic inverted-dropout mask. Index math is int64 so the same
// kernel serves the tiny demo model and a real checkpoint.

#include <cuda_runtime.h>

#define T4_MAX_RANK 8
#define T4_BLOCK 256

// Elementwise op codes (kept in sync with `t4_tensor::BinaryOp`).
#define T4_OP_ADD 0
#define T4_OP_SUB 1
#define T4_OP_MUL 2
#define T4_OP_DIV 3

// Unary op codes (kept in sync with `t4_tensor::UnaryOp`).
#define T4_U_NEG 0
#define T4_U_ABS 1
#define T4_U_EXP 2
#define T4_U_LOG 3
#define T4_U_SQRT 4
#define T4_U_TANH 5
#define T4_U_SIGMOID 6
#define T4_U_SILU 7
#define T4_U_GELU_NEW 8
#define T4_U_ADD_S 9
#define T4_U_SUB_S 10
#define T4_U_RSUB_S 11
#define T4_U_MUL_S 12
#define T4_U_DIV_S 13
#define T4_U_CLAMP 14
#define T4_U_LOG_SIGMOID 15

typedef struct {
    int ndim;
    long long shape[T4_MAX_RANK];
    long long a_stride[T4_MAX_RANK];
    long long b_stride[T4_MAX_RANK];
    long long a_offset;  // element offset of the operand's view origin
    long long b_offset;
} T4Broadcast;

__device__ __forceinline__ long long t4_flat_offset(const T4Broadcast& ix,
                                                    long long idx,
                                                    const long long* stride) {
    long long off = 0;
    for (int d = ix.ndim - 1; d >= 0; --d) {
        long long dim = ix.shape[d];
        long long i = idx % dim;
        idx /= dim;
        off += i * stride[d];
    }
    return off;
}

extern "C" {

__global__ void t4_ew_binary_kernel(const float* a, const float* b, float* out,
                                    long long n, T4Broadcast ix, int op) {
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float x = a[ix.a_offset + t4_flat_offset(ix, i, ix.a_stride)];
        float y = b[ix.b_offset + t4_flat_offset(ix, i, ix.b_stride)];
        float v;
        switch (op) {
            case T4_OP_SUB: v = x - y; break;
            case T4_OP_MUL: v = x * y; break;
            case T4_OP_DIV: v = x / y; break;
            default:        v = x + y; break;
        }
        out[i] = v;
    }
}

__device__ __forceinline__ float t4_unary_apply(int op, float x, float s, float lo, float hi) {
    switch (op) {
        case T4_U_NEG:   return -x;
        case T4_U_ABS:   return fabsf(x);
        case T4_U_EXP:   return expf(x);
        case T4_U_LOG:   return logf(x);
        case T4_U_SQRT:  return sqrtf(x);
        case T4_U_TANH:  return tanhf(x);
        case T4_U_SIGMOID: return 1.0f / (1.0f + expf(-x));
        case T4_U_SILU:  return x / (1.0f + expf(-x));
        case T4_U_GELU_NEW: {
            // 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))).
            const float c = 0.7978845608028654f;
            float t = c * (x + 0.044715f * x * x * x);
            return 0.5f * x * (1.0f + tanhf(t));
        }
        case T4_U_ADD_S:  return x + s;
        case T4_U_SUB_S:  return x - s;
        case T4_U_RSUB_S: return s - x;
        case T4_U_MUL_S:  return x * s;
        case T4_U_DIV_S:  return x / s;
        case T4_U_CLAMP:  return fminf(fmaxf(x, lo), hi);
        case T4_U_LOG_SIGMOID:
            // Stable two-branch form, same as the CPU reference.
            return x >= 0.0f ? -logf(1.0f + expf(-x)) : x - logf(1.0f + expf(x));
        default:          return x;
    }
}

__global__ void t4_ew_unary_kernel(const float* x, float* out, long long n,
                                   T4Broadcast ix, int op, float s, float lo, float hi) {
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float v = x[ix.a_offset + t4_flat_offset(ix, i, ix.a_stride)];
        out[i] = t4_unary_apply(op, v, s, lo, hi);
    }
}

// Strided copy: `out` is row-major contiguous over `ix.shape`, `x` is read
// through `ix.a_stride` (which may contain zeros — broadcast repeat — or a
// transposed order).
__global__ void t4_copy_strided_kernel(const float* x, float* out, long long n,
                                       T4Broadcast ix) {
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        out[i] = x[ix.a_offset + t4_flat_offset(ix, i, ix.a_stride)];
    }
}

// Deterministic inverted dropout: element i uses splitmix64 state
// `seed + (i + 1) * 0x9E3779B97F4A7C15`, exactly the CPU stream, so the
// mask is bit-identical to the reference path.
__device__ __forceinline__ float t4_dropout_mask(unsigned long long seed, long long i, float p) {
    const unsigned long long golden = 0x9E3779B97F4A7C15ULL;
    unsigned long long state = seed + (unsigned long long)(i + 1) * golden;
    unsigned long long z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    double u = (double)(z >> 11) / 9007199254740992.0;  // 2^53
    return (u >= (double)p) ? (float)(1.0 / (1.0 - (double)p)) : 0.0f;
}

__global__ void t4_dropout_mask_kernel(float* out, long long n, unsigned long long seed, float p) {
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        out[i] = t4_dropout_mask(seed, i, p);
    }
}

void t4_ew_binary_f32(const float* a, const float* b, float* out, long long n,
                      T4Broadcast ix, int op, cudaStream_t stream) {
    if (n <= 0) return;
    long long grid = (n + T4_BLOCK - 1) / T4_BLOCK;
    if (grid > 65535) grid = 65535;
    t4_ew_binary_kernel<<<(unsigned)grid, T4_BLOCK, 0, stream>>>(a, b, out, n, ix, op);
}

void t4_ew_unary_f32(const float* x, float* out, long long n, T4Broadcast ix,
                     int op, float s, float lo, float hi, cudaStream_t stream) {
    if (n <= 0) return;
    long long grid = (n + T4_BLOCK - 1) / T4_BLOCK;
    if (grid > 65535) grid = 65535;
    t4_ew_unary_kernel<<<(unsigned)grid, T4_BLOCK, 0, stream>>>(x, out, n, ix, op, s, lo, hi);
}

void t4_copy_strided_f32(const float* x, float* out, long long n, T4Broadcast ix,
                         cudaStream_t stream) {
    if (n <= 0) return;
    long long grid = (n + T4_BLOCK - 1) / T4_BLOCK;
    if (grid > 65535) grid = 65535;
    t4_copy_strided_kernel<<<(unsigned)grid, T4_BLOCK, 0, stream>>>(x, out, n, ix);
}

void t4_dropout_f32(float* out, long long n, unsigned long long seed, float p,
                    cudaStream_t stream) {
    if (n <= 0) return;
    long long grid = (n + T4_BLOCK - 1) / T4_BLOCK;
    if (grid > 65535) grid = 65535;
    t4_dropout_mask_kernel<<<(unsigned)grid, T4_BLOCK, 0, stream>>>(out, n, seed, p);
}

}  // extern "C"
