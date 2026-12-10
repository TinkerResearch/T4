# The Python API

Everything here is **implemented and smoke-tested** unless marked
otherwise. Run `tests/python_smoke.py` to verify on your machine.

## Tensor

```python
t4.Tensor(data, dtype=None)          # nested lists / numbers
t4.Tensor.zeros(shape, dtype=None)
t4.Tensor.ones(shape, dtype=None)
t4.Tensor.arange(start, end, step=1.0, dtype=None)
t4.Tensor.eye(n, dtype=None)
t4.Tensor.rand(shape, dtype=None, seed=0)   # deterministic!

t.shape / t.dtype / t.numel / repr(t)
t + t2, 1.0 + t, t - t2, t * 2.0, t / t2, -t, t1 @ t2
t.sum(), t.mean(), t.max(), t.min(), t.softmax(), t.tanh(), t.exp()
t.reshape(dims), t.t(), t.transpose(d0, d1), t.to_dtype("bf16"|"f16"|...)
t.allclose(other, rtol, atol), t.item(), t.tolist()
```

Dtypes: `"f64" "f32" "f16" "bf16" "i64" "i32" "i8" "u8"`.
Precision note: elementwise math widens to double and rounds back —
correctness first (see the Rust docs).

## Var (autograd)

```python
v = t4.Var(data, requires_grad=True)   # or t4.Var(tensor)
v.data, v.grad, v.shape, v.dtype, v.requires_grad
v.backward()
v.zero_grad()
v.detach()
v + w, v * w, v - w, v / w, v @ w      # Var or scalar operands
```

Module-level ops (accept Var, Tensor or Python numbers; non-Var operands
participate without gradients):

```python
t4.matmul(a, b)   t4.add(a, b)   t4.sub(a, b)   t4.mul(a, b)   t4.div(a, b)
t4.sum(v)   t4.mean(v)   t4.tanh(v)   t4.exp(v)   t4.softmax(v)   t4.neg(v)
t4.reshape(v, dims)
```

Optimizer and utilities:

```python
t4.sgd_step([w1, w2, ...], lr=0.05)      # p <- p - lr * g, in place
t4.clip_grad_norm([w1, w2], max_norm=1.0)
```

Gradient semantics match PyTorch: leaf gradients accumulate across
`backward()` calls until `zero_grad()`.

## Environment probes

```python
t4.cuda_available()    # bool — only True with a driver + device
t4.device_count()      # number of visible GPUs
t4.device_info()       # version + per-GPU capability matrix or honest absence
t4.version()
```

## Not implemented yet (explicit errors)

The remaining target API raises `NotImplementedError` naming its reason
(each at its own door — never a silent no-op):

- ONNX export, Adafactor, JPEG/PNG image-file decoding, NCCL/GPU
  transports. (`RLTrainer` and `VLM` left this list in v1.0.0 — they
  are real native classes now, see below.)

There is deliberately no code path where these pretend to succeed.

## T4Model (Phase 11)

```python
model = t4.T4Model.from_pretrained("./model-dir")   # local dir, or "org/name"
                                                    # resolving against the
                                                    # local HF hub cache

model.num_parameters          # int
model.config()                # dict: hidden_size, num_hidden_layers, ...
model.tokenizer()             # Tokenizer (from the dir's tokenizer.json)

logits   = model.forward([[1, 2, 3]])              # [batch, seq, vocab] nested lists
last     = model.forward_last([[1, 2, 3]])          # [batch, vocab]
cont     = model.generate([1, 2, 3], max_new_tokens=16)

# LoRA (Phase 6 through Python since Phase 11)
n = model.enable_lora(rank=8, alpha=16.0, targets=None, seed=7)   # returns adapter count
model.save_lora_adapter("./my-adapter")    # adapter_model.safetensors + adapter_config.json
model.load_lora_adapter("./my-adapter")
model.merge_lora()                          # W <- W + (alpha/r) B A; returns targets merged

# QLoRA (Phase 7 through Python since Phase 11)
n = model.enable_qlora(rank=8, alpha=16.0, group_size=64, nf4=True,
                       double_quant=False, targets=None, seed=7, dropout=0.0)
model.save_qlora_adapter("./my-qlora")     # + quant_config.json
model.load_qlora_adapter("./my-qlora")
model.merge_qlora()

# Export (Phase 11)
rep = model.save_pretrained("./exported")  # HF dir; from_pretrained reloads it
rep = model.to_gguf("model.gguf", name="my-model", f16=False)
# rep = {"format", "path", "tensors", "tensor_bytes", "parameters", "metadata_entries"}
```

Export refuses a model that still carries adapters (merge first) — the
same honest guard the Rust door has. GGUF export covers the Llama family;
GPT-2 raises the documented error (use `save_pretrained`).

## Tokenizer

```python
tok = t4.Tokenizer.from_file("tokenizer.json")   # or model.tokenizer()
ids  = tok.encode("low lo w")                     # -> [i64]
text = tok.decode(ids, skip_special=True)        # -> "low lo w"
tok.token_to_id("lo")                             # -> int | None
tok.vocab_size
```

## Trainer (Phase 11)

The full training engine over a JSONL dataset — the same loop the Rust
suites and the `t4` CLI drive:

```python
model = t4.T4Model.from_pretrained("./model-dir")
model.enable_lora(rank=8, alpha=16.0, seed=7)     # mode="lora" needs adapters

trainer = t4.Trainer(
    model,
    mode="lora",            # full | lora | qlora | pretraining | continued
    epochs=3,
    batch_size=2,
    gradient_accumulation=4,
    learning_rate=2e-4,
    schedule="linear",      # constant | linear | cosine
    warmup_steps=10,
    max_grad_norm=1.0,
    optimizer="adamw",      # adamw | adamw8bit
    seed=42,
    seq_len=64,             # the token-block length the dataset packs to
)
run = trainer.train("data.jsonl", out_dir="./runs/exp1")
# run = {"steps_done", "global_step", "epoch_losses", "last_loss",
#        "num_micro_batches", "checkpoints", "resumed_from"}
```

The constructor takes a config dict, keyword arguments, or both
(keywords win). `out_dir` is an argument of `train()`, **not** a config
key: `trainer.train("data.jsonl", out_dir="./runs/exp1")`. It receives the
checkpoints (auto-recovery resumes bit-exactly, like the Rust engine); the
model's directory must carry the `tokenizer.json` the data pipeline reads.

Accepted config keys (values are type-checked and raise `ValueError` when
wrong; unrecognised keys are ignored, Hugging Face style, so a copied
`TrainingArguments`-shaped dict does not fail):

| Key | Aliases | Default |
| --- | --- | --- |
| `mode` | — | `lora` (or `qlora` when the model is already quantized) |
| `epochs` | `num_train_epochs` | 3 |
| `batch_size` | `per_device_train_batch_size` | 2 |
| `gradient_accumulation` | `gradient_accumulation_steps` | 4 |
| `learning_rate` | — | 2e-4 |
| `schedule` | `lr_scheduler_type` | `linear` |
| `warmup_steps`, `max_grad_norm`, `seed` | — | 10, 1.0, 42 |
| `weight_decay`, `adam_beta1`, `adam_beta2`, `adam_eps` | — | 0.01, 0.9, 0.999, 1e-8 |
| `seq_len` | `max_seq_length`, `max_seq_len` | 64 |
| `max_steps`, `checkpoint_every_steps`, `save_total_limit` | — | unset |
| `eval_every_steps` | `eval_steps` | unset |
| `early_stopping_patience` | — | unset |
| `optimizer` | — | `adamw` (`adamw` \| `adamw8bit`) |
| `assistant_only_loss`, `gradient_checkpointing`, `packing` | — | `false`, `false`, `false` |
| `train_on_eos`, `auto_recovery` | — | `true`, `true` |
| `ignore_index` | — | -100 |

Because unknown keys are ignored, a misspelled key never errors — check
`trainer.config()` to see what the trainer actually parsed.


## RLTrainer (Phases 10+12)

The RL engine over a `T4Model` — reward modeling, DPO, GRPO and PPO,
the same validated Rust loops (`t4-rl`) driven from Python. Training
mutates the wrapped model in place (the Rust engine's own semantics).

```python
model = t4.T4Model.from_pretrained("./model-dir")
rl = t4.RLTrainer(model)

# ---- reward modeling (Bradley-Terry over preference pairs) ----
# pairs: list of (chosen_ids, rejected_ids); every sequence one shared
# length — T4 trains rectangular batches (no padding).
run = rl.train_reward_model(
    pairs, batch_size=4,
    epochs=6, learning_rate=5e-3, max_grad_norm=1.0, seed=42,
)
# run = {"epoch_losses": [...], "epoch_accuracy": [...]}

# ---- DPO (frozen reference; None = an automatic deep copy of the
# policy — the reference can never alias the policy's weights) ----
run = rl.train_dpo(
    pairs, prompt_len=4,          # each sequence = prompt + completion
    reference=None,               # or a t4.T4Model (frozen for you)
    epochs=5, learning_rate=2e-3, beta=0.1, seed=42,
)
# run = {"epoch_losses", "epoch_accuracy", "epoch_margins"}

# ---- GRPO (Python reward callable) ----
def reward_high_ids(seqs):        # [[token ids per row]] -> [float per row]
    return [sum(1 for t in seq[4:] if t >= 50) / len(seq[4:]) for seq in seqs]

run = rl.train_grpo(
    [prompt_ids_1, prompt_ids_2], reward_high_ids,
    iterations=5, group_size=4, completion_len=5,
    temperature=1.2, beta=0.01, learning_rate=4e-3, seed=7,
)
# run = {"mean_rewards", "mean_kl", "losses"}

# ---- PPO (actor-critic: rollouts, GAE, clipped surrogate, two optimizers;
# critic=None = an auto-built deep copy + a fresh value head) ----
run = rl.train_ppo(
    [prompt_row_1, prompt_row_2], reward_high_ids,   # one rectangular batch
    critic=None,
    iterations=5, ppo_epochs=2, completion_len=5,
    clip_eps=0.2, vf_coef=0.5, gamma=1.0, lam=0.95, seed=11,
)
# run = {"mean_rewards", "approx_kls", "clip_fractions"}
```

Guards: ragged pairs, `prompt_len` outside `1..total-1`, wrong-length
reward vectors and empty inputs raise `ValueError` naming the exact
constraint. Config dicts and keyword arguments are both accepted
(keywords win), mirroring `Trainer`.

## VLM (Phases 10+12)

The vision-language model: a ViT-style tower + projector fused into a
causal LM as an image-token prefix. `VLM(config, model)` deep-copies
the wrapped `T4Model` (VLM training never touches your model object).

```python
model = t4.T4Model.from_pretrained("./model-dir")
vlm = t4.VLM(
    {   # the vision tower's layout
        "image_size": 4, "patch_size": 2, "channels": 3,
        "vision_dim": 8, "num_layers": 1, "num_heads": 2,
        "intermediate": 16,
    },
    model, seed=51,
)
vlm.num_image_tokens        # (image_size / patch_size)^2

logits = vlm.forward(pixels, text_ids)   # [B,C,H,W] + [B,S] -> [B, P+S, V]
loss = vlm.loss(pixels, text_ids)        # the multimodal training loss
cont = vlm.generate(pixels, prompt_ids, max_new_tokens=4)

run = vlm.train(                          # AdamW over tower+projector+LM
    [(pixels_1, text_1), (pixels_2, text_2)],
    epochs=3, learning_rate=3e-3, max_grad_norm=1.0,
)
# run = {"step_losses", "epoch_losses", "first_loss", "last_loss"}

vlm.save_pretrained("./vlm-dir")          # LM + vision files, reloads via
vlm2 = t4.VLM.from_pretrained("./vlm-dir")  # from_pretrained (bit-identical)
```

`pixels` are `[B, C, H, W]` nested lists (floats) — image-file decoding
is deliberately out of scope (a loud error names the boundary). See
[Vision-Language Models](./vlm.md) for the architecture.

## v1.0.2 — Target workflow

```python
import t4

model = t4.T4Model.from_pretrained(
    "org/model",                  # local dir or HF cache id
    quantization="nf4",           # or "int4"; omit for fp32
    compute_dtype="float16",      # or "float32"
)
model.enable_lora(rank=16, alpha=32.0, dropout=0.05)

trainer = t4.Trainer(
    model=model,
    train_dataset=[{"messages": [{"role": "user", "content": "hi"},
                                 {"role": "assistant", "content": "hello"}]}],
    eval_dataset=None,
    max_seq_length=2048,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=1e-4,
    num_train_epochs=2,
    gradient_checkpointing=True,
    assistant_only_loss=True,
    eval_steps=50,
)
run = trainer.train()
print(run["epoch_losses"], run["tokens_per_sec"], run["eval_losses"])
trainer.save_model("./finetuned")          # adapter dir for LoRA/QLoRA
trainer.resume_from_checkpoint("./out/checkpoint-100")
```

`resume_from_checkpoint(dir)` validates the directory and arms the next
`train()`. The trainer always resumes the **newest** valid
`checkpoint-<step>` under the run directory, so passing an older one raises
`ValueError` naming the directory that would be used. The checkpoint must
describe the same function as the freshly injected adapters: rank, alpha
and target modules (`adapter_config.json`) and the quantization scheme,
group size and double-quant flag (`quant_config.json`) are compared, and a
mismatch is refused instead of silently training a different model.

The older API (`Trainer(model, mode="lora", ...).train("data.jsonl")`)
still works for text-only JSONL. `T4Model.load_adapter(dir)` picks the
PEFT or QLoRA loader from the directory contents.

