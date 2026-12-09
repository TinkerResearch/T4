# T4 Studio (desktop app)

T4 Studio is the native desktop front-end for the T4 engine: one window
for managing models, datasets and checkpoints, running LoRA, QLoRA or
full fine-tuning, watching live metrics, evaluating a checkpoint, and
exporting a GGUF or a Hugging Face directory.

The application is a Tauri 2 shell with a Leptos 0.6 frontend compiled
to WebAssembly. All application logic and UI code is Rust and CSS; there
is no handwritten JavaScript or TypeScript, no JavaScript UI framework,
no Node.js, no Electron, and no local HTTP server. Trunk emits only the
small wasm-bindgen loader needed to start the module. The Tauri backend
calls the same `t4-*` crates the CLI and library use.

It runs on Windows 10/11, macOS 11+, and Linux.

## Build and run

The Leptos bundle is built with [Trunk](https://trunkrs.dev/). Install
it once, then build the frontend before starting the app:

```bash
rustup target add wasm32-unknown-unknown
cargo install trunk --locked --version 0.22.2

cd crates/t4-studio-ui
trunk build --release --dist ../t4-studio/dist
cd ../..

cargo run -p t4-studio                 # open the window
cargo run -p t4-studio -- --selftest   # headless end-to-end check
```

`cargo build` creates a small fallback page when `dist/index.html` is
missing, so a clean checkout always compiles. That page only explains
how to build the real frontend; run `trunk build` before launching.

After `./scripts/install.sh` or `.\scripts\install.ps1`, launch it as
`t4-studio` (Linux/macOS) or from the Start Menu (Windows).

### Workspace layout

```
crates/t4-studio        Tauri shell, commands, events, worker thread
crates/t4-studio-api    Shared command/event data structures (Serde)
crates/t4-studio-ui     Leptos frontend, CSS, pages and components
```

Tauri commands live in `crates/t4-studio/src/commands/`. Live updates
are emitted as Tauri events:

- `t4://training-progress` — loss, step, learning rate, throughput
- `t4://training-status` — running / paused / finished / failed
- `t4://log` — streamed backend log lines
- `t4://models-changed`, `t4://datasets-changed`,
  `t4://experiments-changed`, `t4://checkpoints-changed`,
  `t4://evaluations-changed`, `t4://settings-changed`

Training runs on a worker thread. The UI thread only sends commands and
drains events, so the window stays responsive during a run.

## First run: the demo workspace

You do not need to download a model to try the app. Open **Training** and
press **Create demo workspace** (or run `t4 demo --out DIR`). T4 writes
into its per-user data directory:

- Linux: `$XDG_DATA_HOME/t4-studio` (default `~/.local/share/t4-studio`)
- macOS: `~/Library/Application Support/T4/t4-studio`
- Windows: `%LOCALAPPDATA%\t4-studio`

```
<data dir>/models/t4-demo/
├── config.json
├── model.safetensors
└── tokenizer.json
<data dir>/datasets/t4-demo.jsonl    # 120 {"text": ...} records
```

The demo checkpoint has two layers and a hidden size of 16 — enough to
train in seconds and exercise every code path (tokenizer, packing, LoRA
injection, checkpoints, evaluation, export) without a GPU.

## Pages

### Dashboard

Counts for models, datasets, experiments, checkpoints and evaluations,
GPU availability, live training status, recent experiments and
checkpoints, CPU/RAM/process information, and the current data directory.
Every value is read from the backend; unsupported hardware metrics are
shown as unavailable rather than zero.

### Models

Browse model directories, inspect architecture, parameter count, size,
precision and tokenizer metadata, import a directory, create the demo
model, search, sort, and delete a model. Deletion asks for confirmation
when that setting is enabled.

### Datasets

Browse JSONL datasets, inspect record and token counts, size, format and
validation state, preview records, validate a file, import a dataset, and
delete one. Token counts come from the model tokenizer, not an estimate.

### Training

Choose a model and dataset, then configure the run: method (LoRA, QLoRA,
full), optimizer, epochs, batch size, gradient accumulation, learning
rate, sequence length, validation split, gradient clipping, seed, output
directory, and precision. CUDA device selection appears when the backend
reports devices.

Controls start, pause, resume, and stop a run. The live panel shows loss,
validation loss, learning rate, step, epoch, tokens per second, elapsed
time, ETA, GPU utilisation and VRAM. Charts are fed by real
`t4://training-progress` events, not a simulation. **Stop** finishes the
current batch and still writes the final checkpoint.

### Experiments

Every recorded run with status, method, model, step count, final loss,
start and end timestamps, configuration, loss series and associated
checkpoints. Runs can be compared side by side.

### Checkpoints

Browse checkpoints saved by real runs, with step, mode, size, timestamp
and validation state. Validate, load, export and delete a checkpoint.
Export supports a merged adapter or a GGUF file when the backend supports
that format.

### Evaluation

Select a model, dataset, optional adapter, sequence length, batch size
and max batches, then run a held-out evaluation. Results show loss,
perplexity, token count, batch count and duration. History keeps past
evaluations and a perplexity comparison. Only metrics the backend
actually computes are shown.

### Devices

CUDA availability and driver error, visible devices, per-device name,
VRAM total/allocated/reserved, utilisation and temperature when NVML
provides them, plus CPU model, threads, system RAM, available RAM,
process RSS, OS, architecture and data directory. Fields that the
platform or driver does not support are explicitly labelled unavailable.

### Logs

Streamed backend logs with timestamp, severity (INFO, DEBUG, WARN,
ERROR), module and message. Filter by text and minimum severity, toggle
auto-scroll, copy the visible log, and clear the view. Errors are
highlighted.

### Settings

Theme, sidebar width and collapse state, confirmation behaviour,
directory defaults (models, datasets, checkpoints, run output, exports),
default device and precision, logging level, optional log file mirroring,
keyboard shortcuts, and build information. Settings persist as JSON:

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
editable on the Training page.

```
<data dir>/runs/
├── checkpoint-36/          # resumable training state
├── adapter/                # LoRA / QLoRA adapter and optimizer state
├── model/                  # full fine-tune: HF safetensors + tokenizer
└── model.gguf              # when export is requested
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
loss is finite, validates the checkpoint, exports GGUF, and prints a
report. The crate's tests cover the backend commands and checkpoint
integrity; the frontend is compiled by Trunk in CI.

## Platform notes

- **Linux** — Tauri uses WebKitGTK. On a minimal distribution install
  `libwebkit2gtk-4.1-dev`, `libgtk-3-dev`, `librsvg2-dev`, the X11 or
  Wayland client libraries, and an X11 or Wayland session. Headless
  servers should use `--selftest`, not the window.
- **macOS** — the installer creates `T4 Studio.app`; the binary is not
  code-signed, so the first launch may require
  Control-click → Open (or `xattr -d com.apple.quarantine`).
- **Windows** — the MSVC Rust toolchain is recommended. The app is a
  normal windowed executable; SmartScreen may warn until the release is
  signed. WebView2 is required and is present on current Windows 10/11.
- **CUDA** — optional everywhere. The app shows detected devices on
  Dashboard and Devices, and falls back to the CPU engine when no driver
  is present.

## Design constraints

- No generated placeholder charts: the loss chart is drawn from the
  actual per-batch losses, and file lists are real directory contents.
- No hidden state: logs print the library's own messages and errors, and
  the app never reports a run as successful when the engine failed.
- No fake capabilities: a metric or action the backend does not support
  is marked unavailable instead of being simulated.
- No network calls. Checkpoints, datasets, adapters and exports stay on
  the machine.
