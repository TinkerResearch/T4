# pretraining examples

The training engine that pretraining needs shipped in Phase 5; the
runnable example is `cargo run -p t4-examples --bin finetune`
(`src/bin/finetune.rs`): dataset → tokenizer → packed batches →
AdamW + schedule → checkpoints → crash → bit-identical resume.

Pretraining and fine-tuning use the same engine
(`t4-trainer::Trainer` with `TrainingMode::Pretraining` /
`ContinuedPretraining` / `FullFinetuning`); only the data differs —
a large raw corpus JSONL instead of a curated set. A standalone
pretraining recipe lands with Phase 11's ecosystem work.
