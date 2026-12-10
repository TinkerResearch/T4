# Training Engine

Phase 5 delivered T4's training engine, end to end in Rust: datasets,
loss, AdamW, LR schedules, gradient accumulation and clipping,
checkpointing, and crash recovery. This page is the user guide; the
per-crate truth lives in `IMPLEMENTATION_STATUS.md`.

## The pipeline

```text
dataset.jsonl ──read_jsonl──▶ records ──tokenize_records──▶ token seqs
              ──pack_blocks──▶ fixed-length blocks ──make_batches──▶ [B, S] I64 batches
```

* `t4_data::read_jsonl` — one JSON object per line, errors carrying
  file + line number.
* `t4_data::tokenize_records` — encodes every record's `"text"` with
  the model's real tokenizer (Phase 4 interop).
* `t4_data::pack_blocks` — nanoGPT-style packing: sequences are
  concatenated into blocks of exactly `block_len` ids with a separator
  boundary token between documents, so **every position is a training
  position** — no padding, no loss masking. The tail that cannot fill a
  block is dropped and reported (`tokens_dropped`).
* `t4_data::make_batches` — a seeded Fisher–Yates shuffle (compose
  epochs with `seed + epoch`) and drop-last grouping into `[batch, seq]`
  I64 tensors: exactly the shape `CausalLM::forward` expects.

## The trainer

```rust
use t4_trainer::{Trainer, TrainerConfig, TrainingMode, LrSchedule};

let mut cfg = TrainerConfig::default();       // mirrors the Python Trainer(...) fields
cfg.mode = TrainingMode::FullFinetuning;      // Pretraining / ContinuedPretraining also run
cfg.epochs = 7;
cfg.batch_size = 2;
cfg.gradient_accumulation = 2;
cfg.learning_rate = 1e-2;
cfg.schedule = LrSchedule::LinearWarmup;      // or Constant / Cosine
cfg.warmup_steps = 2;
cfg.max_grad_norm = Some(1.0);
cfg.checkpoint_every_steps = Some(16);
cfg.auto_recovery = true;

let model = t4_models::from_pretrained("./model_dir")?;   // Phase 4 door
let run = Trainer::new(cfg).train(&model, &batches, Some("./output"))?;
```

What the loop does per micro-batch: forward → `causal_lm_loss`
(next-token cross-entropy over every position, gradient-checked in
`t4-autograd`) → `loss / gradient_accumulation` → `backward()`. Every
`gradient_accumulation` micro-batches (and at each epoch end for a
partial window): clip the global grad norm at `max_grad_norm`, set the
LR from the schedule, `AdamW::step`, zero grads.

Semantics worth knowing:

* **Accumulated gradients are the mean gradient** (loss scaled by
  1/accum), matching the reference Trainer — not a sum.
* **Parameters are deduplicated** exactly like
  `parameters(remove_duplicate=True)`: a tied embedding/LM-head is one
  optimizer entry, and its gradients merge.
* **AdamW moments live in F64** regardless of the parameter dtype
  (F32 weights stay F32); state is exported/imported keyed by
  *parameter name* so checkpoints restore across processes.
* **Schedules** are pure functions of the update counter (constant /
  linear-warmup+linear-decay / cosine). T4 ramps warmup from
  `lr/w` on update 1 — the reference's first warmup update runs at lr 0;
  the divergence is deliberate, documented, and tested.

## Checkpoints and recovery

A checkpoint directory `output/checkpoint-<step>/` holds:

| File | Contents |
| --- | --- |
| `model.safetensors` | weights, HF names (a tied head under both names) |
| `optimizer.safetensors` | AdamW m/v/t per parameter, keyed by name |
| `trainer_state.json` | step + micro counters, LR, the full loss curve, config |

With `auto_recovery = true`, `Trainer::train` first restores the
highest-numbered checkpoint in `out_dir` — weights, optimizer state,
counters, loss history — and continues from the exact batch position.
A checkpoint must describe the same function as the model it is restored
into: rank, alpha and target modules (`adapter_config.json`) and the
quantization scheme, group size and double-quant flag
(`quant_config.json`) are compared, and a mismatch is refused with an
error naming the two configs instead of silently resuming a different
model. Checkpoints written before `adapter_config.json` existed still get
the strict name/shape checks.
The data engine owns shuffling; the trainer walks `batches` in order,
so **a resumed run is bit-identical to an uninterrupted one**: the
same loss curve, the same final weights. This is asserted in
`tests/integration/finetune.rs` (a simulated crash resumes from
`checkpoint-32` into a bit-identical final state).

## What is measured

The acceptance suite fine-tunes a loaded Qwen2-shaped model (GQA, q/k/v
biases, tied embeddings) for 7 epochs: epoch-mean loss falls strictly
4.4882 → 2.2644 (49.5%); reruns are bit-reproducible. Run it live:

```bash
cargo run -p t4-examples --bin finetune   # dataset → train → crash → resume, live
```

## Honest boundaries

* `TrainingMode::Lora` **trains adapters only** (Phase 6 — see
  [LoRA & QLoRA](./lora-qlora.md)); `TrainingMode::Qlora` does the same
  **over a group-wise 4-bit quantized base** (Phase 7 —
  `t4_models::qlora::enable_qlora` first; checkpoints carry
  `quant_config.json` and recovery is bit-exact through deterministic
  re-quantization). `TrainerConfig.optimizer` picks AdamW (default, F64
  moments) or the 8-bit AdamW (`AdamW8Bit` — block-wise INT8 moment
  state). Full-parameter modes refuse over a model with injected
  adapters — merge or reload first.
* Training runs on the CPU engine by default (f64-widened compute). With
  the `cuda-kernels` feature and `CausalLM::to_device`, the Phase 23 device
  path keeps parameters, gradients and AdamW moments resident on the GPU;
  see [phase23-gpu-training.md](../phase23-gpu-training.md).
* Datasets are local JSONL files; remote fetch is Phase 11.
* The Python `t4.Trainer` drives this same engine (it is not a stub): see
  [Python API](./python-api.md) for its config keys and `train(...,
  out_dir=...)`.

## v1.0.2 — Conversational supervised fine-tuning

The supervised path replaces "every token is a target" with per-position
labels. A batch carries:

```text
input_ids      [B, S]   token ids
labels         [B, S]   next-token target, or -100 to ignore
attention_mask [B, S]   1 = real token, 0 = padding
position_ids   [B, S]   positions restarting at each packed boundary
segment_ids    [B, S]   which packed conversation a position belongs to
```

With `assistant_only_loss = true`, `t4_data::tokenize_conversations`
renders each conversation through the checkpoint's chat template and labels
every non-assistant token `-100`. Padding is always `-100`; the trainer
computes the mean cross-entropy over kept positions only. The additive
mask built from `attention_mask` and `segment_ids` is block-diagonal and
causal, so one packed conversation never attends to another.

```rust,ignore
let samples = t4_data::tokenize_conversations(&convs, &tokenizer, 2048, true, true)?;
let batches = t4_data::make_supervised_batches(&samples, 1, 42, pad_id)?;
let batches: Vec<TrainingBatch> = batches.iter().map(TrainingBatch::from_supervised).collect();
let run = Trainer::new(cfg).train_supervised(&mut model, &batches, Some("./out"))?;
```

Gradient checkpointing (`gradient_checkpointing = true`) recomputes each
block sublayer in backward. `checkpoint_always` keeps LoRA adapters
trainable even when the block input is a frozen embedding. LoRA dropout
uses a deterministic per-micro-batch seed, so a checkpointed recompute and
a resumed run see the same mask.

Metrics: `TrainingRun::metrics` reports tokens processed, tokens/s,
steps/s, elapsed time, gradient norm, eval losses and process peak RSS.

