// T4 attention kernels: Flash-Attention style streaming attention (Phase 8).
//
// One CUDA thread computes one full query row of one (batch, q-head):
// the online-softmax state (running max m, running normalizer l, running
// weighted value sum acc[Dh]) lives in the thread's registers/local memory,
// so the [S, S] score matrix is never materialized — the flash property.
// This is T4's *reference-quality* flash kernel (correctness first, the
// crate doctrine): warp-tiled cooperative GEMM scheduling (the
// FlashAttention-2 tensor-core layout) is future optimization work on top
// of the validated algorithm this kernel shares with the CPU
// implementation (t4-tensor::nn::flash_attention — the numerical oracle
// tests/gpu/gpu_phase8.rs checks it against).
//
// Layout contract (matching the CPU reference):
//   q [B, Hq, S, Dh], k/v [B, Hkv, S, Dh] (row-major f32; GQA: query head
//   h reads kv head h / (Hq / Hkv)); out [B, Hq, S, Dh].
//   causal: key j is visible to query i iff j <= i.
//   Dh <= T4_FLASH_MAX_DH (128) — the per-thread accumulator bound (the
//   wrapper checks and errors honestly beyond it).

#include <cuda_runtime.h>

#define T4_FLASH_MAX_DH 128

extern "C" {

__global__ void t4_flash_attn_f32_kernel(
    const float* q, const float* k, const float* v, float* out,
    long long batch, long long hq, long long hkv, long long seq, long long dh,
    int causal) {
    // One thread per query row: grid (B*Hq blocks, S threads).
    long long rows_per_head = seq;
    long long bh = blockIdx.x;          // batch * Hq + h
    long long i = threadIdx.x + (long long)blockIdx.y * blockDim.x;
    if (bh >= batch * hq || i >= seq) return;

    long long b = bh / hq;
    long long h = bh % hq;
    long long group = hq / hkv;          // GQA group size (>= 1)
    long long kv = h / group;

    const float* q_row = q + (bh * seq + i) * dh;
    const float* k_head = k + ((b * hkv + kv) * seq) * dh;
    const float* v_head = v + ((b * hkv + kv) * seq) * dh;

    float m = -INFINITY;                 // running row max
    float l = 0.0f;                      // running normalizer
    float acc[T4_FLASH_MAX_DH];         // running weighted value sum
    for (int d = 0; d < dh; ++d) acc[d] = 0.0f;

    float scale = 1.0f / sqrtf((float)dh);
    // Causal: query i sees keys 0..i (and all of them when !causal).
    long long kv_end = causal ? (i + 1) : seq;

    for (long long j = 0; j < kv_end; ++j) {
        const float* k_row = k_head + j * dh;
        float s = 0.0f;
        for (int d = 0; d < dh; ++d) s += q_row[d] * k_row[d];
        s *= scale;

        // Online softmax rescale (FlashAttention's streaming update).
        float m_new = fmaxf(m, s);
        float p = expf(s - m_new);
        float corr = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float* v_row = v_head + j * dh;
        l = l * corr + p;
        for (int d = 0; d < dh; ++d) acc[d] = acc[d] * corr + p * v_row[d];
        m = m_new;
    }

    float* out_row = out + (bh * seq + i) * dh;
    float inv_l = 1.0f / l;
    for (int d = 0; d < dh; ++d) out_row[d] = acc[d] * inv_l;
}

void t4_flash_attn_f32(const float* q, const float* k, const float* v, float* out,
                       long long batch, long long hq, long long hkv, long long seq,
                       long long dh, int causal, cudaStream_t stream) {
    if (batch <= 0 || hq <= 0 || seq <= 0 || dh <= 0) return;
    if (dh > T4_FLASH_MAX_DH) return;  // the wrapper guards this loudly
    long long total_heads = batch * hq;
    if (total_heads <= 0) return;
    dim3 grid((unsigned)total_heads, (unsigned)((seq + 255) / 256));
    dim3 block(256);
    t4_flash_attn_f32_kernel<<<grid, block, 0, stream>>>(q, k, v, out, batch, hq, hkv,
                                                          seq, dh, causal);
}

}  // extern "C"
