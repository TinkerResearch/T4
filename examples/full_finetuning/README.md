# full_finetuning examples

Delivered in Phase 5. Run the live example:

```bash
cargo run -p t4-examples --bin finetune
```

`src/bin/finetune.rs` covers the full fine-tuning path end to end:
a synthetic Qwen2 checkpoint is written to disk and loaded through
`from_pretrained`; a JSONL corpus is tokenized, packed and batched
(`t4-data`); the `Trainer` fine-tunes every parameter with AdamW under
an LR schedule (`t4-trainer` / `t4-optim`), checkpoints the run,
simulates a crash, and auto-recovers into a bit-identical final state.
See `docs/src/training.md` for the engine guide.
