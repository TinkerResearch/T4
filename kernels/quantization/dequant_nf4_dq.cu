// T4 quantization kernels: NF4 dequantization with double-quantized scales
// (Phase 8).
//
// Same nibble layout as kernels/quantization/dequant_nf4.cu, but the
// per-group scales arrive double-quantized: an INT8 code per group plus
// one shared "scale of scales" — the effective group scale is
// `sos * code` (the QLoRA paper's DQ scheme), decoded inline so neither
// the F32 scale tensor nor the dequantized weight is materialized. The CPU
// reference (t4-quant::dequantize_4bit_dq) is the oracle
// tests/gpu/gpu_phase8.rs checks against.

#include <cuda_runtime.h>

__constant__ float nf4_table[16] = {
    -1.0f,
    -0.70756877f,
    -0.5422091f,
    -0.41681885f,
    -0.31090474f,
    -0.21594631f,
    -0.12734098f,
    -0.042095384f,
    0.042095384f,
    0.12734098f,
    0.21594631f,
    0.31090474f,
    0.41681885f,
    0.5422091f,
    0.70756877f,
    1.0f,
};

extern "C" {

__global__ void t4_dequant_nf4_dq_f32_kernel(const unsigned char* payload,
                                              const signed char* dq_codes,
                                              float scale_of_scales, float* out,
                                              long long rows, long long cols,
                                              long long group_size) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = rows * cols;
    if (idx >= n) return;
    long long r = idx / cols;
    long long c = idx % cols;
    long long row_bytes = (cols + 1) / 2;
    unsigned char byte = payload[r * row_bytes + c / 2];
    unsigned char nibble = (c % 2 == 0) ? (byte & 0x0f) : (byte >> 4);
    long long groups_per_row = (cols + group_size - 1) / group_size;
    long long g = c / group_size;
    if (g >= groups_per_row) g = groups_per_row - 1;
    float scale = scale_of_scales * (float)dq_codes[r * groups_per_row + g];
    out[idx] = nf4_table[nibble] * scale;
}

void t4_dequant_nf4_dq_f32(const unsigned char* payload, const signed char* dq_codes,
                           float scale_of_scales, float* out, long long rows,
                           long long cols, long long group_size,
                           cudaStream_t stream) {
    long long n = rows * cols;
    if (n <= 0) return;
    int block = 256;
    long long grid = (n + block - 1) / block;
    t4_dequant_nf4_dq_f32_kernel<<<(unsigned)grid, (unsigned)block, 0, stream>>>(
        payload, dq_codes, scale_of_scales, out, rows, cols, group_size);
}

}  // extern "C"
