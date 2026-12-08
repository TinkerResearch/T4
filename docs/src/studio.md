# T4 Studio (desktop app)

T4 Studio is the native desktop front-end for the T4 engine: one window
for choosing a checkpoint, pointing at a dataset, running LoRA, QLoRA or
full fine-tuning, watching the loss curve, and exporting a GGUF or a
Hugging Face directory. It is built with `eframe`/`egui` and OpenGL — no
Electron, no webview, no local HTTP server, and no telemetry.

It runs on Windows 10/11, macOS 11+, and Linux.

```bash
cargo run -p t4-studio                 # open the window
cargo run -p t4-studio -- --selftest   # headless end-to-end check
```

After `./scripts/install.sh` or `.\scripts\install.ps1`, launch it as
`t4-studio` (Linux/macOS) or from the Start Menu (Windows).

## First run: the demo workspace

You do not need to download a model to try the app. On **Overview**,
press **Create demo workspace**. T4 writes into its per-user data
directory:

- Linux: `$XDG_DATA_HOME/t4-studio` (default `~/.local/share/t4-studio`)
- macOS: `~/Library/Application Support/T4/t4-studio`
- Windows: `%LOCALAPPDATA%\t4-studio`

```
<data dir>/demo/
├── model/                 # a real Qwen2-shaped HF directory
│   ├── config.json
│   ├── model.safetensors
│   └── tokenizer.json
└── dataset.jsonl          # 120 {"text": ...} records
```

The demo checkpoint has two layers and a hidden size of 16 — enough to
train in seconds and to exercise every code path (tokenizer, packing,
LoRA injection, checkpoints, export) without a GPU.

## Training a real model

T4 loads local Hugging Face checkpoints and never downloads at runtime.
Fetch one with the Hub client (or `git clone`), then point the Studio at
the directory:

```bash
pip install huggingface_hub
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct \
    --local-dir models/qwen2.5-0.5b-instruct
```

The directory must contain `config.json`, `model.safetensors` (or the
sharded index layout) and `tokenizer.json`. Supported families include
GPT-2, Llama, Mistral and Qwen2; see the
[Model Compatibility Matrix](model-matrix.md). A 0.5B model in f32 needs
roughly 2 GB of RAM before activations, so start with LoRA and a short
sequence length on a laptop, then raise the batch size.

## The four pages

### Overview

A summary of the current checkpoint (architecture, layers, heads, vocab,
context, parameter estimate, on-disk size), the dataset (records and
size), the last run, the environment (OS, architecture, cores, CUDA
devices) and a three-step quick start.

### Fine-tune

The left column configures the run:

- **Data** — checkpoint directory, JSONL dataset, output directory.
  Every path has a **Browse** button that opens the in-app file browser
  (there is no native file dialog dependency).
- **Method** — LoRA, QLoRA or Full. LoRA exposes rank and alpha; QLoRA
  adds group size and double quantization; Full trains every weight and
  refuses a checkpoint that already carries adapters.
- **Schedule** — epochs, batch size, gradient accumulation, learning
  rate, sequence length, optimizer (`AdamW` or `AdamW 8-bit`).
- **Advanced** — seed, gradient-norm clip, checkpoint interval, resume
  from the latest checkpoint, and an optional post-training export.

The right column is the live run: a status pill, progress bar, loss,
optimizer step, epoch, elapsed time, ETA, throughput, a smoothed loss
chart with a hover read-out, and a colour-coded log. **Start fine-tune**
runs the job on a worker thread, so the window stays responsive;
**Stop** finishes the current batch and still saves the trained weights.

### Export

Pick a checkpoint and, optionally, an adapter directory. The adapter is
merged into the base first. Choose **GGUF** (a single file for
llama.cpp) or **Safetensors** (a Hugging Face directory with
`config.json` and the tokenizer copied over), then export.

### Settings

Default output/export directories, seed, gradient clip, the settings
file location, and build information. Settings are saved as JSON:

- Linux: `$XDG_CONFIG_HOME/t4-studio/settings.json` (usually `~/.config`)
- macOS: `~/Library/Application Support/t4-studio/settings.json`
- Windows: `%APPDATA%\t4-studio\settings.json`

## Dataset format

One JSON object per line, with a string `text` field:

```json
{"text": "The capital of France is Paris."}
{"text": "Rust's ownership model prevents data races."}
```

`t4-data` tokenizes the records with the checkpoint's `tokenizer.json`,
packs them into fixed-length blocks, and batches them. Trailing tokens
that do not fill a block are reported in the log instead of being
silently dropped.

## What a run produces

The default output directory is `<data dir>/runs`; every path is
editable on the Fine-tune page.

```
<data dir>/runs/
├── checkpoint-000010/     # resumable training state (full mode)
├── adapter/               # LoRA / QLoRA adapter (adapter_model.safetensors,
│                          # adapter_config.json, optimizer state)
├── model/                 # full fine-tune: HF safetensors + tokenizer
└── model.gguf             # when "Export after" is set
```

Adapters are small and merge cleanly; the base checkpoint is never
modified in adapter modes.

## Headless self-test

CI and headless machines can exercise exactly the same pipeline the UI
uses:

```bash
cargo run -p t4-studio -- --selftest
```

It writes a temporary demo workspace, runs a LoRA fine-tune, checks the
loss is finite, exports GGUF, and prints a report. The crate's tests
also render every page into an offscreen `egui::Context`, so layout
regressions fail `cargo test`.

## Platform notes

- **Linux** — the app uses the X11/Wayland backends through `winit`.
  On a minimal distribution install the usual desktop libraries
  (`libxkbcommon`, `libwayland-client`, `libGL`, and an X11 or Wayland
  session). Headless servers should use `--selftest`, not the window.
- **macOS** — the installer creates `T4 Studio.app`; the binary is not
  code-signed, so the first launch may require
  Control-click → Open (or `xattr -d com.apple.quarantine`).
- **Windows** — the MSVC Rust toolchain is recommended. The app is a
  normal windowed executable; SmartScreen may warn until the release is
  signed.
- **CUDA** — optional everywhere. The app shows the detected devices on
  Overview and falls back to the CPU engine when no driver is present.

## Design constraints

- No generated placeholder charts: the loss chart is drawn from the
  actual per-batch losses, and the file list is the real directory.
- No hidden state: the log prints the library's own messages and errors,
  and the app never reports a run as successful when the engine failed.
- No network calls. Checkpoints, datasets, adapters and exports stay on
  the machine.
