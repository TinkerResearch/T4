# QLoRA example

`cargo run -p t4-examples --bin qlora_finetune` — the Phase 7 story live:
group-wise **NF4** quantization of a synthetic Qwen2 checkpoint's base
(`enable_qlora`), adapter-only training over the quantized frozen base
(`mode = Qlora`), the adapter directory round-trip
(`save_qlora_adapter` / `load_qlora_adapter`, PEFT files +
`quant_config.json`, bit-identical logits), merging with weight
equivalence (`merge_qlora`), crash/auto-recovery through the 8-bit AdamW
optimizer, and the honest error surface.
