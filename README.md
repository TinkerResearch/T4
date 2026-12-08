# T4

T4 is an open-source LLM training framework built from scratch in Rust, with
Python bindings included. Its own tensor engine, its own autograd, its own CUDA
layer, all the way down — and a native desktop app for people who would rather
not live in a terminal.

**v1.0.1** adds T4 Studio (Windows, macOS, Linux), a zero-download demo
checkpoint, and cross-platform installers. See [CHANGELOG.md](CHANGELOG.md).

---

## Install

```bash
# Linux / macOS
./scripts/install.sh                 # CLI + Studio into ~/.local
./scripts/install.sh --no-studio     # CLI only

# Windows (PowerShell)
.\scripts\install.ps1               # CLI + Studio into %LOCALAPPDATA%\T4
```

Both scripts build release binaries, install them, and wire up a desktop entry
or Start Menu shortcut. They need Rust 1.85+ from <https://rustup.rs>; CUDA is
optional.

## Get started

**Desktop app:**
```bash
cargo run -p t4-studio
```

Press **Create demo workspace** on the Overview page to get a real, tiny
checkpoint and dataset with no download. Then pick LoRA, press Start, and watch
the loss curve. See [docs/src/studio.md](docs/src/studio.md).

**Rust:**
```bash
cargo build          # CPU-only, no CUDA required
cargo test           # the full workspace suite
cargo run -p t4-examples --bin finetune       # train a loaded model end-to-end
cargo run -p t4-examples --bin lora_finetune  # LoRA
cargo run -p t4-examples --bin qlora_finetune # QLoRA
```

**CLI:**
```bash
cargo build -p t4-cli
./target/debug/t4 demo --out t4-demo          # tiny trainable checkpoint + data
./target/debug/t4 info
./target/debug/t4 generate --model ./model-dir --text "The capital of France is"
./target/debug/t4 train --model ./model-dir --data data.jsonl --mode lora --epochs 3
./target/debug/t4 export --model ./model-dir --adapter t4-output/adapter --out model.gguf
```

**Python:**
```bash
pip install maturin
cd python && maturin build --release -i python3
pip install ../target/wheels/t4-*.whl
# for an editable install: maturin develop --release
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

## Platforms

| Component | Linux | macOS | Windows |
| --- | --- | --- | --- |
| CLI (`t4`) | yes | yes | yes |
| Studio (`t4-studio`) | yes | yes | yes |
| Python wheel | manylinux | arm64 / x86_64 | win_amd64 |
| CUDA backend | runtime-loaded* | runtime-loaded* | runtime-loaded* |

The CPU engine is the reference path on all three. The CUDA layer loads
`libcuda.so.1`, `libcuda.dylib` or `nvcuda.dll` at runtime and degrades to CPU
with a clear message when no driver is present.

\* The loader, device enumeration and capability gating are tested, but the
CUDA kernels were not executed on NVIDIA hardware in this release. See
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

## Docs

- [docs/src/studio.md](docs/src/studio.md): the desktop app and its workflow
- [docs/src/installation.md](docs/src/installation.md): installers and build options
- [docs/src/architecture.md](docs/src/architecture.md): how the crates fit together
- [docs/src/roadmap.md](docs/src/roadmap.md): phase status and what is next
- [docs/src/benchmarks.md](docs/src/benchmarks.md): only numbers we actually measured
- [CHANGELOG.md](CHANGELOG.md): release notes

MIT licensed, see [LICENSE](LICENSE) for more information.
