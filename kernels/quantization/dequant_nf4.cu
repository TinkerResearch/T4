// T4 quantization kernels: NF4 dequantization (Phase 7).
//
// Decodes the packed nibbles + per-group scales into the full-precision
// (f32) weight that the CPU reference (t4-quant::dequantize_4bit)
// computes. The table is T4's symmetric NF4 grid — the 16 normalized
// N(0,1) quantile midpoints (see the Rust NF4_CODES documentation);
// values here are the f32 roundings of those f64 codes.
//
// Layout contract (t4-quant::Quantized4):
//   payload[r, b] holds element 2b of row r in the low nibble and element
//   2b+1 in the high nibble; scales[r, g] is the absmax of row r's group g
//   (groups tile the cols axis, group_size elements each, trailing partial
//   group included).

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

__global__ void t4_dequant_nf4_f32_kernel(const unsigned char* payload, const float* scales,
                                           float* out, long long rows, long long cols,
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
    float scale = scales[r * groups_per_row + g];
    out[idx] = nf4_table[nibble] * scale;
}

void t4_dequant_nf4_f32(const unsigned char* payload, const float* scales, float* out,
                        long long rows, long long cols, long long group_size,
                        cudaStream_t stream) {
    long long n = rows * cols;
    if (n <= 0) return;
    int block = 256;
    long long grid = (n + block - 1) / block;
    t4_dequant_nf4_f32_kernel<<<(unsigned)grid, (unsigned)block, 0, stream>>>(
        payload, scales, out, rows, cols, group_size);
}

}  // extern "C"
