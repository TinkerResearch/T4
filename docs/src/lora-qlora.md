# LoRA & QLoRA

**LoRA (Phase 6) is delivered and validated** — from Rust. **QLoRA is
Phase 7** and says so honestly. This page is the guide.

## LoRA: what ships today

LoRA (Hu et al. 2021) fine-tunes a frozen base model through low-rank
adapters: for every targeted linear layer,

```text
y = x·Wᵀ + (α/r)·(x·Aᵀ)·Bᵀ (+ bias)      [Llama-family [out,in] weights]
y = x·W  + (α/r)·(x·Aᵀ)·Bᵀ (+ bias)        [GPT-2 Conv1D [in,out] weights]
```

with `A [r, in]` uniform-initialized, `B [out, r]` **zero-initialized**
(injection never changes the forward), and scale `α/r`. Only `A` and
`B` train; everything else is frozen.

The Rust path, end to end:

```rust
use t4_models::{from_pretrained, CausalLM};
use t4_models::lora::{enable_lora, LoraConfig};

let mut model: CausalLM = from_pretrained("path/to/local/model/dir")?;
let cfg = LoraConfig {
    rank: 8,
    alpha: 16.0,
    target_modules: vec![],   // empty = all linear projections
    seed: 7,
};
let injection = enable_lora(&mut model, &cfg)?;
println!("{} adapters, {} trainable elements", 
          injection.adapters, injection.adapter_parameters);
```

- `target_modules` holds block-local names — Llama family:
  `self_attn.q_proj / k_proj / v_proj / o_proj`, `mlp.gate_proj /
  up_proj / down_proj`; GPT-2: `attn.c_attn` (the fused QKV), 
  `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj`. Unknown names error with
  the valid list.
- Injection **freezes the entire base** (norms, embeddings, the tied
  head, biases) through `Var::set_requires_grad(false)` — frozen nodes
  cannot accumulate gradients at all, so "adapter-only training" is a
  property of the graph, not a convention.
- Injection is deterministic per `(seed, layer, target)`; `B = 0` makes
  it a forward no-op (bit-identical logits — asserted in tests).

Then train through the same engine as full fine-tuning:

```rust
let mut tcfg = TrainerConfig::default();
tcfg.mode = TrainingMode::Lora;         // adapter-only
tcfg.epochs = 3;
// ... batch_size, learning_rate, schedule as usual
let run = Trainer::new(tcfg).train(&model, &batches, Some("out_dir"))?;
```

`mode = Lora` trains exactly the adapters (`lora_parameters()`), writes
**adapter checkpoints** (`adapter_model.safetensors` + adapter-keyed
AdamW moments + `trainer_state.json`) and keeps the Phase 5
auto-recovery guarantee: a resumed run is bit-identical to an
uninterrupted one. Full-parameter modes refuse over an injected model
(use `mode = Lora`, or merge first).

Serialization and merging:

```rust
// ship only the trainable tensors (PEFT-style directory layout)
save_lora_adapter(&model, "my_adapter")?;        // adapter_model.safetensors + adapter_config.json

// ... on another machine, from the same base checkpoint:
let mut fresh = from_pretrained("path/to/model/dir")?;
load_lora_adapter(&mut fresh, "my_adapter")?;    // strict: names, shapes, coverage

// or fold the deltas back in and get a plain full-parameter model:
let report = merge_lora(&mut model)?;             // W <- W + (alpha/r) * B @ A, bit-exact
```

The acceptance suite (`tests/integration/lora.rs`) proves, on a loaded
Qwen2-shaped checkpoint: strictly decreasing epoch loss under
adapter-only training, base weights **bit-unchanged** after training,
bit-reproducible reruns, bit-identical save/reload, **merge
weight-equivalence** (the merged weight equals `W + (α/r)·B·A` exactly;
logits match within the compute dtype's rounding), and bit-identical
crash/auto-recovery. The same battery runs on the GPT-2 family
(Conv1D orientation). Run the whole story live:

```bash
cargo run -p t4-examples --bin lora_finetune
```

A fused CUDA kernel for the delta application (`kernels/lora/lora_add.cu`)
ships in source form and is validated by `tests/gpu/gpu_phase6.rs` **on
GPU machines** (honest skip elsewhere; GPU-side training integration
waits on a GPU machine). Phase 8 added the fused **CPU** LoRA linear
(`t4_autograd::nn::lora_linear_fused`: `x@Wᵀ + scale·(x@Aᵀ)@Bᵀ` in one
output write, the delta tensor never materialized, hand-derived backward
for all four parents) — gradient-checked, measured in BENCHMARKS.md.

## QLoRA (Phase 7 — done)

QLoRA quantizes the *frozen base* to 4-bit and trains the LoRA adapters
over it:

```rust
use t4_models::qlora::{enable_qlora, QloraConfig, merge_qlora};
use t4_quant::FourBitScheme;

let cfg = QloraConfig {
    scheme: FourBitScheme::Nf4,        // or Int4
    group_size: 64,                     // QLoRA's blockwise default
    double_quant: true,                 // Phase 8: quantize the F32 scales too
    lora: lora_config,                  // the Phase 6 config
};
let injection = enable_qlora(&mut model, &cfg)?;   // report: bytes + max error
// ... trainer mode = Qlora ...
let report = merge_qlora(&mut model)?;            // W <- W_deq + (alpha/r)BA
```

What `enable_qlora` does per targeted weight: quantize (deterministic),
**swap the weight Var's data for the payload's dequantization**
(bit-exact, in the Var's dtype — the reference the forwards compute
with), store the packed payload on the block, freeze the whole base,
and inject the Phase 6 adapters over the quantized base. The forwards
run through the dequantized Var (the CPU reference engine's f64-widened
graph); the packed payload is the storage representation the fused
kernels read — `t4_quant::linear_4bit` is validated against exactly
that dequantized matmul, and the NF4 dequant CUDA kernel
(`kernels/quantization/dequant_nf4.cu`, `tests/gpu/gpu_phase7.rs`)
validates the device side.

**Double quantization (Phase 8)**: with `double_quant: true` the
per-group F32 scales are themselves quantized (per-tensor symmetric
INT8 + one scale-of-scales — the QLoRA paper's DQ), and the weight
Var's data becomes the **DQ** dequantization (what the forwards compute
with). The payload + `DqScales` ride on the block
(`CausalLM::quantized_weights_dq()` is the fused-kernel surface),
`quant_config.json` gains `"double_quant"` (old files read as `false`),
the adapter directories round-trip bit-identically, and the fused
`linear_4bit_dq` kernel matches the dequantized matmul — with
`kernels/quantization/dequant_nf4_dq.cu` + `tests/gpu/gpu_phase8.rs`
covering the device side.

The trainer (`mode = Qlora`) trains adapters only over the quantized
base; QLoRA checkpoints carry the adapter + adapter-keyed moments +
`quant_config.json` (scheme + group size) so a resumed run re-quantizes
the base deterministically and continues **bit-exactly** — including
through the 8-bit AdamW optimizer (`TrainerConfig.optimizer =
"adamw8bit"`).

Serialization: `save_qlora_adapter` / `load_qlora_adapter` — the Phase 6
PEFT layout plus `quant_config.json`; a fresh copy of the *original
full-precision* base re-quantizes identically and the adapter fills in
to **bit-identical logits**.

The Python surface `T4Model.enable_lora(...)` and `T4Model.quantize(...)`
raises `NotImplementedError` naming the Rust paths: both LoRA (Phase 6)
and QLoRA (Phase 7) run and are validated from Rust; the PyO3 bindings
are the Phase 11 API work.

The prerequisite chain, in order: transformer blocks (Phase 3) → model
loading (Phase 4) → training engine (Phase 5) → LoRA (Phase 6, done) →
QLoRA (Phase 7, done). Check ROADMAP.md acceptance criteria for each.
