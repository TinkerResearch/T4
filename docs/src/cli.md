# The `t4` Command Line

The Phase 11 ecosystem front door: a zero-dependency binary (`crates/t4-cli`)
that drives the same engines the Rust suites and the Python bindings use —
model loading, generation, fine-tuning, and export, one command each. Every
failure prints the library's own honest error and exits non-zero.

## `t4 info`

```console
$ t4 info
t4 1.0.4 (rust engine, CPU reference backend)
CUDA: not available on this machine (CPU backend active)
supported architectures (validated end to end): gpt, llama, mistral, qwen
python: native extension t4_native (Tensor, Var, T4Model, Trainer) — `import t4` after `maturin develop`
export: GGUF (llama family) + HF safetensors — `t4 export --help`
```

The GPU lines are the same probes `t4.cuda_available()` makes — a driver
and device enumeration, never a fabricated "CUDA: yes".

## `t4 demo`

Writes a tiny but real Qwen2-shaped checkpoint plus a JSONL dataset, so
every other command can be tried with no download and no account:

```console
$ t4 demo --out t4-demo --records 120
wrote demo checkpoint: t4-demo/model (2 layers, hidden 16, vocab 97)
wrote demo dataset:    t4-demo/dataset.jsonl (120 records)

next:
  t4 train --model t4-demo/model --data t4-demo/dataset.jsonl --mode lora --epochs 3 --seq-len 16
  t4 generate --model t4-demo/model --text "low" --max-new-tokens 4
```

The checkpoint has a real `tokenizer.json`, so `--text` works and the
same directory can be opened in T4 Studio.

## `t4 generate`

```console
$ t4 generate --model /path/to/model --text "The capital of France is" --max-new-tokens 24
loaded /path/to/model (1234567 parameters, 26 layers, hidden 896)
continuation tokens: [...]
continuation text:    " Paris, and it has been so for centuries..."
```

`--ids 1,2,3` bypasses the tokenizer when the model directory has no
`tokenizer.json` (the continuation is then printed as token ids).

## `t4 train`

```console
$ t4 train --model ./model --data data.jsonl --mode lora \
           --epochs 3 --batch-size 2 --grad-accum 4 --lr 2e-4 --seq-len 64 \
           --out runs/exp1 --export gguf
loaded ./model: 1234567 parameters, 26 layers, hidden 896
mode: LoRA (rank 8, alpha 16) — 364 adapters, 720896 adapter elements, base frozen
dataset: 1200 records -> 118 blocks of 64 -> 59 batches of [2, 64]
epoch mean losses: 2.8134 -> 2.5402 -> 2.4617 (42 optimizer steps, 118 micro-batches)
adapter directory: runs/exp1/adapter
merged 364 adapters for export
exported runs/exp1/model.gguf: 190 tensors, 1234567 parameters, ... tensor bytes
```

What the flags do (all of them funnel into the same `TrainerConfig` the
Rust engine takes):

| Flag | Default | Meaning |
| --- | --- | --- |
| `--mode` | `lora` | `full` \| `lora` \| `qlora` |
| `--epochs`, `--batch-size`, `--grad-accum` | 3 / 2 / 4 | the loop shape |
| `--lr`, `--optimizer` | 2e-4 / `adamw` | AdamW or `adamw8bit` |
| `--seq-len` | 64 | the token-block length the dataset packs to |
| `--lora-rank`, `--lora-alpha`, `--lora-seed` | 8 / 16 / 7 | the adapter recipe |
| `--qlora-group`, `--qlora-scheme`, `--qlora-dq` | 64 / `nf4` / off | the 4-bit base |
| `--out` | `t4-output` | checkpoints, the adapter directory, and exports |
| `--export` | off | after training, merge adapters and export `gguf` \| `safetensors` |

Full mode writes the trained model itself (`{out}/model`, a HF directory
reloading through `t4_models::from_pretrained`); LoRA/QLoRA modes write
the adapter directory (`{out}/adapter`) — merge-on-export is what `--export`
does. `--mode full` refuses a checkpoint that still carries adapters, and
`--mode lora`/`qlora` inject them at load time exactly like the Rust
suites.

## `t4 export`

```console
$ t4 export --model ./model --adapter ./trained-adapter --out model.gguf --format gguf --name my-model
loaded ./model: 1234567 parameters
merged 364 adapters from ./trained-adapter
exported model.gguf: 190 tensors, 1234567 parameters, ... tensor bytes, 14 metadata entries
```

* `--adapter DIR` merges a trained adapter first (LoRA or QLoRA — the
  presence of `quant_config.json` selects which).
* `--format safetensors` writes a HF directory (`config.json` +
  `model.safetensors`) that `from_pretrained` — Rust or Python — reloads.
* `--f16` halves the GGUF payload (see [Export](export.md)).

## Strict flags (v1.0.4)

Every subcommand declares the exact flags it accepts. Anything else is an
error that names the flag — a typo can never turn into a silent default:

```console
$ t4 train --model ./model --data data.jsonl --assistant-only --epochs 1
t4: error: invalid argument: unknown flag --assistant-only for `t4 train` (see `t4 train --help`)

$ t4 train --model ./model --data data.jsonl --epochs
t4: error: invalid argument: flag --epochs needs a value (see `t4 train --help`)

$ t4 train --model ./model data.jsonl
t4: error: invalid argument: unexpected positional argument 'data.jsonl' for `t4 train` — every input is a flag (see `t4 train --help`)
```

Before v1.0.4 an unknown flag was parsed as a value flag, so
`--assistant-only` (the real name is `--assistant-only-loss`) consumed
`--epochs` as its value and the run continued with the defaults. Boolean
flags take no value (`--packing`, not `--packing=true`), and
`t4 <command> --help` prints the usage and exits 0.

## `t4 bench`

Quick CPU matmul timings at chosen sizes (`--sizes 256,512`); the full
methodology and kernel-level tables are [benchmarks](benchmarks.md)
and `cargo run -p t4-bench`.

## Where the binary comes from

`cargo build -p t4-cli` (workspace builds it with everything else). The
integration tests in `crates/t4-cli/tests/cli.rs` run the real binary as a
subprocess over a synthetic checkpoint — the same testing doctrine as the
distributed suite's self-spawning processes.

## v1.0.2 — Conversational QLoRA from the CLI

```bash
t4 train \
  --model ./CELL-3-base \
  --data train.jsonl \
  --mode qlora \
  --quantization nf4 \
  --precision fp16 \
  --assistant-only-loss \
  --gradient-checkpointing \
  --packing \
  --max-seq-length 2048 \
  --batch-size 1 --grad-accum 8 \
  --lr 1e-4 --epochs 2 \
  --eval-data eval.jsonl --eval-steps 50 \
  --out ./CELL-3-output
```

Conversational JSONL takes the supervised path (chat template, `-100`
labels); plain `{"text": ...}` JSONL keeps the original text path. To merge
the trained adapter back into a standalone checkpoint:

```bash
t4 export --model ./CELL-3-base --adapter ./CELL-3-output/adapter \
          --format safetensors --out ./CELL-3-merged
```

`--format` accepts `gguf` and `safetensors` only; `--adapter` needs a model
directory (`--model`/`--input`) to merge into, because an adapter directory
holds no `config.json` of its own.

