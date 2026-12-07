# T4

T4 is an open-source LLM training framework built from scratch in Rust**, with Python bindings included. No PyTorch. No Unsloth. Its own tensor engine, its own autograd, its own CUDA layer, all the way down.

---

## Get started

**Rust:**
```bash
cargo build          # CPU-only, no CUDA required
cargo test           # 486 tests
cargo run -p t4-examples --bin finetune       # train a loaded model end-to-end
cargo run -p t4-examples --bin lora_finetune  # LoRA
cargo run -p t4-examples --bin qlora_finetune # QLoRA
```

**CLI:**
```bash
cargo build -p t4-cli
./target/debug/t4 info
./target/debug/t4 generate --model ./model-dir --text "The capital of France is"
./target/debug/t4 train --model ./model-dir --data data.jsonl --mode lora --epochs 3
./target/debug/t4 export --model ./model-dir --adapter t4-output/adapter --out model.gguf
```

**Python:**
```bash
pip install t4-1.0.0-cp38-abi3-manylinux_2_34_x86_64.whl
# or: pip install maturin && maturin develop --release
```

```python
import t4

model = t4.T4Model.from_pretrained("./model-dir")
model.enable_lora(rank=8, alpha=16.0)

run = t4.Trainer(model, mode="lora", epochs=3).train("data.jsonl")
print(run["epoch_losses"])

model.to_gguf("model.gguf")  # llama.cpp-compatible export
```

---

## Docs

- [ARCHITECTURE.md](ARCHITECTURE.md): how the crates fit together
- [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md): the honest per-feature truth
- [BENCHMARKS.md](BENCHMARKS.md): only numbers we actually measured
- [CHANGELOG.md](CHANGELOG.md)

MIT licensed, see [LICENSE](LICENSE) for more information.
