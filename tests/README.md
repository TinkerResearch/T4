# T4 test suites

Layout (matches the structure requested by the project brief, adapted to
Cargo's conventions):

- `unit/` — unit tests live inside each crate as `#[cfg(test)]` modules
  (`crates/*/src/**.rs`). This is where the numerical-correctness tests
  (F16/BF16 golden vectors, matmul vs naive, gradient checks, pool stats,
  quantization bounds...) are.
- `integration/` — cross-crate behavior, run by this package
  (`t4-testsuite`):
  - `tensor_engine.rs` — end-to-end engine use (views, broadcast, matmul
    vs reference, softmax, dtype round-trips, int8 bounds).
  - `autograd.rs` — two-layer-network gradient checks, accumulation,
    clipping, mixed precision.
  - `transformer_block.rs` — **the Phase 3 acceptance test**: gradient
    checks of the GQA block plus a distillation training loop through
    the real SGD optimizer (loss 0.026 → 0.0025)
  - `train_mlp.rs` — **the Phase 2 acceptance test**: a real training
    loop on `y=sin(x)` (MSE 0.514 → 0.003) plus bit-reproducibility.
  - `finetune.rs` — **the Phase 5 acceptance test**: a loaded Qwen2
    checkpoint fine-tuned with strictly decreasing epoch loss; bit
    reproducibility; crash → auto-recovery → bit-identical.
  - `lora.rs` — **the Phase 6 acceptance test**: LoRA injection
    (forward no-op), adapter-only training on a loaded model with
    strictly decreasing loss and a bit-untouched base, adapter
    save/reload bit-identical, merge with weight-equivalence checks,
    bit-identical adapter-checkpoint recovery, the GPT-2 family, and
    the honest error surface.
  - `qlora.rs` — **the Phase 7 acceptance test**: QLoRA over a loaded
    model (NF4 base + adapters, fused-kernel agreement, strictly
    decreasing adapter-training loss, bit-unchanged base, bit-identical
    adapter round-trip and crash recovery, the GPT-2 family, the honest
    error surface).
  - `phase8.rs` — **the Phase 8 acceptance test**: flash attention
    (forward + gradients vs the composite oracle, a training loop
    through the flash op), activation checkpointing (gradient equality,
    tape collapse, training), the fused kernels (forwards + gradient
    checks), and double-quantized QLoRA end to end (fused-kernel
    agreement, strictly decreasing adapter-training loss over the DQ
    base, bit-unchanged base, bit-identical adapter round-trip).
  - `distributed.rs` — **the Phase 9 acceptance test**: multi-process
    data-parallel training between real OS processes (self-spawning
    over TCP): ring all-reduce bit-identity, the mean-of-means gradient
    identity vs the single-process run, sharded checkpoint reassembly,
    per-rank auto-recovery, LoRA DDP, honest error surfaces.
  - `rl.rs` — **the Phase 10 acceptance test (RL)**: reward modeling,
    DPO, GRPO and PPO on a **loaded** synthetic Qwen2 checkpoint (frozen
    reference bit-unchanged, margins/rewards rising), plus the
    preference-JSONL pipeline feeding DPO.
  - `vlm.rs` — **the Phase 10 acceptance test (VLM)**: the vision tower
    and the fused VLM forward against an independent f64 reference,
    multimodal training with falling loss, image-conditioned generation
    and the guards; since Phase 11 also the VLM checkpoint round trip
    (`Vlm::from_pretrained_dir` reloads `save_vision_checkpoint` output
    bit-identically).
  - `export.rs` — **the Phase 11 acceptance test (export/hub)**: the GGUF
    round trip on a loaded model (F32 bit-identical logits, F16 bounded
    noise), the HF-directory round trip through the loader, hub-cache
    resolution feeding `from_pretrained` (real on-disk layout), the
    GPT-2 GGUF refusal, and trained-LoRA → merge → GGUF → reload
    bit-identically.
  - `python_rl_api.rs` — **the Phase 12 acceptance test (Python RL/VLM
    API)**: runs `tests/python_rl_api.py` in a real `python3` subprocess
    over the built extension — 42 checks: reward modeling (accuracy 1.0,
    falling loss), DPO (margins rise, explicit-reference path, the
    prompt_len guards), GRPO with a Python reward callable (reward
    improves, wrong-length rewards refused), PPO (reward improves,
    finite KLs, in-range clip fractions), VLM (forward shape, loss,
    training loss falls, deterministic image-conditioned generation,
    checkpoint round trip bit-identical, the guard matrix).
  - `python_api.rs` — **the Phase 11 acceptance test (Python API)**:
    builds a synthetic checkpoint, then runs `tests/python_model_api.py`
    in a real `python3` subprocess against the built extension
    (from_pretrained, forward/generate, LoRA training through `Trainer`,
    adapter round-trip, `save_pretrained`, `to_gguf`, honest errors).
- `gpu/` — GPU tests that run on GPU machines and print an explicit SKIP
  (with the driver message) everywhere else:
  - `gpu_smoke.rs` — the Phase 1 CUDA roundtrip (alloc/fill/readback).
  - `gpu_phase3.rs` — **the Phase 3 kernel-equivalence test**: each CUDA
    kernel (rmsnorm, rope, softmax, swiglu, matmul) is compared against
    the CPU reference within tolerance; skips unless the `cuda-kernels`
    feature is compiled in and a driver is present.
  - `gpu_phase6.rs` — **the Phase 6 LoRA kernel-equivalence test**
    (`lora_add_f32`: `out = base + (alpha/r)*delta`); same skip rules.
  - `gpu_phase7.rs` — **the Phase 7 NF4-dequant kernel-equivalence test**
    (`dequant_nf4_f32`); same skip rules.
  - `gpu_phase8.rs` — **the Phase 8 kernel-equivalence tests**: the
    flash-attention streaming kernel (vs the CPU flash reference), the
    fused AdamW (vs the CPU optimizer, f32 tolerance) and the DQ
    dequantization (vs `dequantize_4bit_dq`); same skip rules.
- `python_smoke.py` — Python-side end-to-end (tensors, autograd,
  training, honest stubs). Requires the built extension.
- `python_model_api.py` — the Phase 11 model/trainer/tokenizer surface
  (spawned by `integration/python_api.rs` with a fixture checkpoint).

Run everything:

```bash
cargo test --workspace
PYTHONPATH=python python3 tests/python_smoke.py   # after building t4_native
```
