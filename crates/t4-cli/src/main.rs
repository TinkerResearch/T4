//! `t4` — the command line (Phase 11's ecosystem front door).
//!
//! ```text
//! t4 info                                     — version, GPU probes, supported architectures
//! t4 demo --out DIR                           — tiny trainable checkpoint + dataset
//! t4 generate --model DIR --text "..."        — greedy generation through a local checkpoint
//! t4 train --model DIR --data data.jsonl       — full / LoRA / QLoRA fine-tuning
//! t4 export --model DIR --out model.gguf       — GGUF / HF-safetensors export
//! t4 bench                                    — quick CPU matmul timings
//! ```
//!
//! Zero external dependencies, like everything in T4: flags are parsed
//! by hand, JSON comes through the workspace's serde. Every failure
//! prints the honest error (the same text the library surfaces) and
//! exits non-zero — never a silent partial run.

mod cmd_bench;
mod cmd_demo;
mod cmd_export;
mod cmd_generate;
mod cmd_info;
mod cmd_train;
mod flags;

use std::process::ExitCode;

use t4_core::Result;

const USAGE: &str = concat!(
    "t4 — Train Smarter. Train Faster. (v",
    env!("CARGO_PKG_VERSION"),
    ")\n",
    "
USAGE:
    t4 <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
    info        Environment report: version, GPU probes, supported architectures.
    demo        Write a tiny trainable checkpoint + dataset (no downloads).
    generate    Greedy generation through a local checkpoint.
    train       Fine-tune a checkpoint (full / LoRA / QLoRA) on a JSONL dataset.
    export      Export a checkpoint to GGUF or a HF safetensors directory.
    bench       Quick CPU engine timings (matmul).

    --version   Print the version.
    --help      This text.

COMMON FLAGS (subcommand-specific ones below):
    --model DIR        Local model directory (config.json + model.safetensors).
                       An \"org/name\" id resolves against the local HF cache.

demo:
    --out DIR           Output directory (default ./t4-demo).
    --records N         Dataset records to write (default 120).

generate:
    --text \"...\"       The prompt (needs the model's tokenizer.json).
    --ids \"1,2,3\"     Raw token ids, when there is no tokenizer.
    --max-new-tokens N  (default 16)

train:
    --data FILE.jsonl   Dataset: {\"text\": ...} or {\"messages\": [...]} (required).
    --mode MODE         full | lora | qlora            (default lora)
    --epochs N          (default 3)
    --batch-size N      (default 2)
    --grad-accum N      (default 4)
    --lr F              (default 2e-4)
    --schedule NAME     constant | linear | cosine    (default linear)
    --seed N            Data-order seed               (default 42)
    --seq-len N         Token blocks packed per sequence (default 64).
    --max-seq-length N  Conversation truncation length (default: --seq-len)
    --optimizer NAME    adamw | adamw8bit              (default adamw)
    --lora-rank N       (default 8)   --lora-alpha F   (default 16.0)
    --lora-seed N       (default 7)
    --qlora-scheme nf4|int4 (default nf4)  --qlora-group N (default 64)
    --qlora-dq          Double-quantize the scales (QLoRA DQ).
    --quantization nf4|int4  Quantize the base first (checkpoints use QLoRA mode).
    --precision DTYPE   f32 | f16 | bf16 | f64 (host-side, before any CUDA move).
    --assistant-only-loss  Train only on assistant turns of conversations.
    --packing           Pack conversations into full --max-seq-length blocks.
    --gradient-checkpointing  Recompute sublayers in backward (lower memory).
    --eval-data FILE    Held-out JSONL for eval loss.
    --eval-steps N      Evaluate every N optimizer steps.
    --save-total-limit N  Keep only the N newest checkpoints.
    --out DIR           Checkpoints + adapter directory (default ./t4-output)
    --export FORMAT     After training, merge and export: gguf | safetensors.

export:
    --adapter DIR       Optional LoRA/QLoRA adapter directory to merge first.
    --out PATH          The GGUF file, or the HF directory for safetensors.
    --format FORMAT     gguf | safetensors            (default gguf)
    --name NAME         Model name written into GGUF metadata (default \"t4-model\").
    --f16               Write F16 tensors (halves the GGUF payload).

bench:
    --sizes A,B,C      Matmul sizes to time (default 256,512).
"
);

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print!("{USAGE}");
        return ExitCode::from(0);
    }
    let first = args[0].as_str();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{USAGE}");
        return ExitCode::from(0);
    }
    let result: Result<()> = match first {
        "help" => {
            print!("{USAGE}");
            return ExitCode::from(0);
        }
        "--version" | "-V" => {
            println!("t4 {}", t4_core::VERSION);
            return ExitCode::from(0);
        }
        "info" => cmd_info::run(&args[1..]),
        "demo" => cmd_demo::run(&args[1..]),
        "generate" => cmd_generate::run(&args[1..]),
        "train" => cmd_train::run(&args[1..]),
        "export" => cmd_export::run(&args[1..]),
        "bench" => cmd_bench::run(&args[1..]),
        other => {
            eprintln!("t4: unknown subcommand '{other}'\n");
            eprint!("{USAGE}");
            std::process::exit(2);
        }
    };
    match result {
        Ok(()) => ExitCode::from(0),
        Err(e) => {
            // The honest error surface: exactly what the library says.
            eprintln!("t4: error: {e}");
            ExitCode::from(1)
        }
    }
}
