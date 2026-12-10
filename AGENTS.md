# AGENTS.md — working on T4

T4 is a Rust workspace: its own tensor engine, autograd, CUDA layer,
trainers, exporters, Python bindings, CLI, and a native desktop app.
There are no PyTorch or Unsloth dependencies.

## Build and test

```bash
cargo build --workspace
cargo test --workspace          # real engines; no mocks
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
```

- MSRV: Rust **1.94** (`rust-version` in the root `Cargo.toml`; Tauri 2.13 requires it).
- Workspace version lives in `[workspace.package]`; all crates inherit it.
  Bump it there and in `python/pyproject.toml` + `python/t4/__init__.py`.
- The CPU engine is the reference path. CUDA is optional and must always
  degrade to a clear error, never a panic or a fake device.
- `cargo test --workspace` links `t4-studio`, which needs GTK 3 / WebKitGTK
  dev packages on Linux (`libgtk-3-dev libwebkit2gtk-4.1-dev`). Without
  them use `cargo test --workspace --exclude t4-studio`;
  `scripts/v104_colab_validation.sh` detects this and notes the exclusion.

## Desktop app (`crates/t4-studio`)

Tauri 2 shell + a Leptos 0.6 WebAssembly frontend. The frontend is Rust
(`crates/t4-studio-ui`), styled with CSS; there is no handwritten
JavaScript or TypeScript and no JavaScript UI framework. Trunk emits the
wasm-bindgen loader. Shared command/event types live in
`crates/t4-studio-api`.

```bash
cd crates/t4-studio-ui && trunk build --release --dist ../t4-studio/dist
cargo run -p t4-studio                 # window
cargo run -p t4-studio -- --selftest   # headless demo fine-tune + GGUF
cargo test -p t4-studio                # backend command/unit tests
```

- `cargo build` creates a minimal fallback `dist/index.html` when the
  Leptos bundle is missing, so a clean checkout still compiles. Run
  `trunk build` before launching to get the real UI.
- Tauri commands live in `src/commands/`; live updates are emitted as
  `t4://training-progress`, `t4://training-status`, `t4://log` and
  `t4://*-changed` events. Keep training on the worker thread and never
  block the UI thread on training or file dialogs.
- The frontend shell is `t4-studio-ui/src/layouts/mod.rs`; pages are in
  `pages/`, reusable widgets in `components/`, and typed invoke/listen
  wrappers in `services.rs`. Add a page to `Page` in `state.rs` and to
  the sidebar in the shell.
- All visual decisions live in `t4-studio-ui/styles.css` as tokens; pages
  compose the shared panel/table/field/button classes. Do not invent
  per-page colors, spacing or one-off controls.
- Persisted settings are JSON in the platform config directory. The
  backend owns the schema; the frontend mirrors it through `AppSettings`.
- The app must never fake backend data. Unsupported hardware metrics are
  labelled unavailable, not shown as zero.

## Demo workspace

`t4 demo --out DIR` writes a real Qwen2-shaped checkpoint
(`t4_models::demo`) and JSONL data (`t4_data::demo`). It is the shared
fixture for the CLI, Studio and tests; keep it small (2 layers, hidden
16, vocab 97) and keep the tokenizer real.

## Portability rules

- Build paths with `std::path::Path::join`, never `format!("{dir}/file")`.
- CUDA loading goes through `libloading`; library names are
  `nvcuda.dll`, `libcuda.dylib`, `libcuda.so.1`/`libcuda.so`.
- Do not read `/proc` outside Linux; see `examples/src/bin/leak_probe.rs`
  for the `ps` fallback.
- CI-relevant cross-checks:
  `cargo check --target x86_64-pc-windows-gnu -p t4-cli -p t4-studio`
  and
  `cargo check --target aarch64-apple-darwin -p t4-cli -p t4-studio`.

## Installers

- `scripts/install.sh` — Linux/macOS; prefix install, desktop entry/SVG
  icon or `.app` bundle, `--uninstall`, `--purge`, `--python`.
- `scripts/install.ps1` — Windows; `%LOCALAPPDATA%\T4`, Start Menu
  shortcut, user PATH, `-Uninstall`, `-Purge`, `-Python`.
- Test the Unix installer into a temporary prefix before shipping:
  `XDG_DATA_HOME=/tmp/t4/share ./scripts/install.sh --prefix /tmp/t4`.

## Gotchas

- `t4-memory` tests share global pool stats; they take a mutex guard.
- Checkpoints and exports are host boundaries: `safetensors::le_bytes_of`
  calls `Tensor::to_cpu()` once per tensor and then encodes the tensor's own
  dtype (F16/BF16 raw bits, integers via `to_i64s`), so nothing is widened
  through f64. `Tensor::to_dtype` refuses device storage, so export paths
  (`t4_models::export`, `Vlm::save_vision_checkpoint`) must `to_cpu()` first.
  Training and AdamW stay device-resident; only save/load crosses the bus.
- CUDA kernel launch wrappers return a **flat** f32 buffer, while the CPU
  references keep the logical shape. GPU tests compare the two with
  `t4_testsuite::gpu::assert_flat_matches`, which asserts the flat output
  contract and equal element counts before reshaping; do not hand-roll
  shape-checks or compare the tensors directly with `allclose`.
- `CudaBuffer::from_tensor` accepts F32 tensors and the **raw bytes** of
  I8/U8 tensors (packed NF4 payloads, INT8 double-quant scale codes). Never
  widen packed codes through f32/f64 to upload them.
- `Trainer::train_with_callback` reports per micro-batch progress and
  honors `TrainControl::Stop`; the final checkpoint is still written.
- Safetensors exports copy the tokenizer via
  `t4_models::export::copy_tokenizer`; do not hand-roll the file list.
- `t4-studio` is a binary crate backed by `t4-studio-api`; its tests live
  in the module files. `t4-studio-ui` is a `cdylib` built by Trunk for
  `wasm32-unknown-unknown`.
- `crates/t4-kernels/build.rs` emits `cargo:rustc-link-lib=dylib=stdc++`
  for Linux CUDA builds. nvcc compiles the host side of every kernel with
  the C++ compiler, so the archive needs the C++ runtime
  (`__cxa_guard_*`, `__gxx_personality_v0`) at the final link of every
  downstream test/binary. Do not drop it; Windows and macOS need nothing
  extra (MSVC runtime / system libc++).
