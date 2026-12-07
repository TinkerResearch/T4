# lora examples

Phase 6 shipped as a single end-to-end binary:

```
cargo run -p t4-examples --bin lora_finetune
```

inject → adapter-only training (base frozen and bit-untouched) →
adapter save/reload → merge with weight-equivalence → crash recovery →
honest errors. See `docs/src/lora-qlora.md` for the API guide and
`ROADMAP.md` for the acceptance criteria.
