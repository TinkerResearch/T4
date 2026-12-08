# Benchmark record

Measured numbers only. This is the repository-level record; the book
mirrors it at `docs/src/benchmarks.md`.

Rules:

1. Identical hardware/driver/weights/dataset/precision/sequence-length/
   hyperparameters across frameworks.
2. Warm-up + median of >= 5 runs, min/max reported.
3. Metrics: training tokens/s, peak VRAM, GPU utilization, kernel time,
   loss curves, numerical accuracy vs f64 reference, stability, startup
   + load time.
4. CPU numbers are reproducible via `cargo run -p t4-bench --release`.
5. **No performance claim without a runnable benchmark.** Unsloth and
   HF+PEFT comparisons start when T4 runs on a training-capable GPU
   machine (the GPU-side kernels now exist; the machine does not).

Currently measured (dev sandbox CPU, Xeon 2 vCPU, rustc 1.100.1 — see
BENCHMARKS.md for the full table):

- blocked matmul 128²: **18.5 GFLOP/s** (naive reference: 2.25 — 8.2×)
- elementwise add: **1.24 G elem/s**
- autograd MLP fwd+bwd (64×16→64→8): **1547 steps/s**
- end-to-end SGD training step: **1466 steps/s**

Phase 8 fused-kernel rows (same machine, vs the recorded baseline of the
composites):

- flash attention (GQA 2×8×256×64, causal): **1.73×** vs the reference —
  and the `[S,S]` score matrix never materialized
- SwiGLU fused (1M elements): **2.33×**
- residual RMSNorm fused (256×1024): **6.61×**
- LoRA linear fused (256×512×512, rank 8): **1.11×**
- AdamW step (1M params): **82.9 M param/s**
- activation checkpointing (10-op chain): 1.24× wall-clock cost for a
  **10× tape reduction** — the measured compute-for-memory trade

## v1.0.2 — GPU readiness and memory accounting

No NVIDIA GPU was available for this release, so **no CUDA, FP16, VRAM or
kernel-equivalence benchmark is reported**. What was added:

- `tests/gpu/cuda_validation.rs` — hardware-gated per-kernel equivalence,
  edge dimensions, invalid inputs, allocation-leak and event-timing
  probes. Run it on a T4 with the `cuda-kernels` feature; ignored tests
  are never reported as passed.
- `TrainingRun::metrics` — real tokens, tokens/s, steps/s, elapsed time,
  gradient norm and process peak RSS, printed by `t4 train` and returned
  by the Python `Trainer`.
- Payload-only QLoRA storage: the resident base weight bytes drop from
  `rows × cols × dtype_size` to the packed payload + scales; the exact
  numbers depend on the checkpoint and are printed by
  `from_pretrained(..., quantization=...)`/`quantize_base` reports.
- `t4 bench` remains the CPU reference harness. A GPU comparison matrix
  (CPU vs CUDA, FP32 vs FP16, full vs QLoRA peak VRAM, flash vs composite)
  is populated only by running the new suite on hardware.

The compatibility matrix distinguishes **implemented**, **CPU validated**,
**CUDA compiled**, **CUDA runtime validated** and **end-to-end training
validated**; v1.0.2 sits at "CUDA compiled / CPU validated" for the GPU
rows.

