# T4 Examples

Runnable now (CPU):
- `src/bin/tensor_basics.rs` — `cargo run -p t4-examples --bin tensor_basics`
- `src/bin/autograd_mlp.rs` — trains a tiny MLP on y=sin(x) live
- `src/bin/cuda_probe.rs` — honest GPU probing (works with and without driver)
- `src/bin/transformer_block.rs` — Phase 3: builds a GQA transformer
  block, gradient-spot-checks it, then distills it toward a noisy
  teacher with SGD (loss falls ~7x live)
- `src/bin/model_loading.rs` — Phase 4: writes a tiny synthetic HF
  checkpoint (config.json + model.safetensors + tokenizer.json) to disk,
  loads it through `from_pretrained`, encodes a prompt, runs a forward
  pass and greedy generation, decodes the output, and prints the honest
  error surface (remote repo ids, Gemma)
- `src/bin/finetune.rs` — Phase 5: writes a synthetic Qwen2 checkpoint
  + a JSONL corpus, then runs the full stack live — dataset →
  tokenizer → packed batches → AdamW + schedule → checkpoints → a
  simulated crash → a bit-identical auto-recovery resume — and prints
  the honest error surface (LoRA/QLoRA/Adafactor)

- `src/bin/lora_finetune.rs` — Phase 6: injects LoRA into a synthetic
  Qwen2 checkpoint, trains adapters only (the base is proven
  bit-untouched), saves/reloads the adapter directory, merges it back
  with weight-equivalence checks, survives a simulated crash with
  bit-identical auto-recovery, and prints the honest error surface

- `src/bin/qlora_finetune.rs` — Phase 7: quantizes the same synthetic
  checkpoint's base to group-wise NF4, trains adapters only over the
  quantized frozen base, round-trips the adapter directory (PEFT files +
  quant_config.json) with bit-identical logits, merges with weight
  equivalence, survives a simulated crash with bit-identical
  auto-recovery through the 8-bit AdamW optimizer, and prints the honest
  error surface

Planned directories (filled as the phases land — see ROADMAP.md):
- `lora/` — delivered by `src/bin/lora_finetune.rs` above
- `qlora/` — delivered by `src/bin/qlora_finetune.rs` above
- `pretraining/`, `full_finetuning/` — delivered by `src/bin/finetune.rs`
  (the same engine drives both; only the data differs)
- `colab/` — T4_Getting_Started.ipynb (builds from source; auto-detects GPU)
