//! CLI integration tests: the real `t4` binary, run as a subprocess, over a
//! synthetic Hugging Face checkpoint built here (the same Qwen2-shaped toy
//! the Phase 6-7 suites use: GQA, q/k/v biases, tied embeddings).
//!
//! `CARGO_BIN_EXE_t4` is the binary cargo just built for this package's
//! tests — the honest way to test a CLI (real process, real exit codes,
//! real stdout/stderr).

use std::path::{Path, PathBuf};
use std::process::Command;

use t4_core::{DType, Result, Shape};
use t4_tensor::Tensor;
use t4_trainer::TrainingRun;

fn t4() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_t4"));
    c.env("T4_TEST", "1");
    c
}

fn run(c: &mut Command) -> (String, String, Option<i32>) {
    let out = c.output().expect("spawn t4");
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        out.status.code(),
    )
}

// ---------------------------------------------------------------------------
// The synthetic checkpoint (config + weights + tokenizer + dataset)
// ---------------------------------------------------------------------------

const CFG_JSON: &str = r#"{
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "hidden_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 32,
    "vocab_size": 97,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0,
    "tie_word_embeddings": true
}"#;

fn scaled_rand(dims: Vec<usize>, seed: u64, fan_in: usize) -> Result<Tensor> {
    Tensor::rand(Shape::new(dims)?, DType::F32, seed)?.mul_scalar(1.0 / (fan_in as f64).sqrt())
}

fn tiny_rand(n: usize, seed: u64) -> Result<Tensor> {
    Tensor::rand(Shape::new(vec![n])?, DType::F32, seed)?.mul_scalar(0.05)
}

fn byte_char(b: u8) -> String {
    let printable: Vec<u8> = (33..=126).chain(161..=172).chain(174..=191).collect();
    if printable.contains(&b) {
        (b as char).to_string()
    } else {
        char::from_u32(256 + b as u32).unwrap().to_string()
    }
}

fn write_checkpoint(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|e| t4_core::Error::Io(format!("{e}")))?;
    std::fs::write(dir.join("config.json"), CFG_JSON)
        .map_err(|e| t4_core::Error::Io(format!("{e}")))?;
    let mut seed = 0u64;
    let mut w: Vec<(String, Tensor)> = Vec::new();
    let put_scaled = |w: &mut Vec<(String, Tensor)>,
                      name: String,
                      dims: Vec<usize>,
                      fan_in: usize,
                      seed: &mut u64|
     -> Result<()> {
        *seed += 1;
        w.push((name, scaled_rand(dims, 40_100 + *seed, fan_in)?));
        Ok(())
    };
    let put_tiny =
        |w: &mut Vec<(String, Tensor)>, name: String, n: usize, seed: &mut u64| -> Result<()> {
            *seed += 1;
            w.push((name, tiny_rand(n, 40_100 + *seed)?));
            Ok(())
        };
    put_scaled(
        &mut w,
        "model.embed_tokens.weight".into(),
        vec![97, 16],
        16,
        &mut seed,
    )?;
    for i in 0..2 {
        let p = format!("model.layers.{i}.");
        put_scaled(
            &mut w,
            format!("{p}self_attn.q_proj.weight"),
            vec![16, 16],
            16,
            &mut seed,
        )?;
        put_scaled(
            &mut w,
            format!("{p}self_attn.k_proj.weight"),
            vec![8, 16],
            16,
            &mut seed,
        )?;
        put_scaled(
            &mut w,
            format!("{p}self_attn.v_proj.weight"),
            vec![8, 16],
            16,
            &mut seed,
        )?;
        put_scaled(
            &mut w,
            format!("{p}self_attn.o_proj.weight"),
            vec![16, 16],
            16,
            &mut seed,
        )?;
        put_tiny(&mut w, format!("{p}self_attn.q_proj.bias"), 16, &mut seed)?;
        put_tiny(&mut w, format!("{p}self_attn.k_proj.bias"), 8, &mut seed)?;
        put_tiny(&mut w, format!("{p}self_attn.v_proj.bias"), 8, &mut seed)?;
        put_scaled(
            &mut w,
            format!("{p}mlp.gate_proj.weight"),
            vec![32, 16],
            16,
            &mut seed,
        )?;
        put_scaled(
            &mut w,
            format!("{p}mlp.up_proj.weight"),
            vec![32, 16],
            16,
            &mut seed,
        )?;
        put_scaled(
            &mut w,
            format!("{p}mlp.down_proj.weight"),
            vec![16, 32],
            32,
            &mut seed,
        )?;
        let ones = Tensor::ones(Shape::new(vec![16])?, DType::F32)?;
        w.push((format!("{p}input_layernorm.weight"), ones.clone()));
        w.push((format!("{p}post_attention_layernorm.weight"), ones));
    }
    let ones = Tensor::ones(Shape::new(vec![16])?, DType::F32)?;
    w.push(("model.norm.weight".into(), ones));
    t4_export::safetensors::write_file(dir.join("model.safetensors").to_str().unwrap(), &w, None)?;

    // ByteLevel-BPE tokenizer over printable ASCII + two merges.
    let mut vocab: Vec<String> = (b' '..b'~' + 1).map(byte_char).collect();
    vocab.push("lo".into());
    vocab.push("low".into());
    let vocab_json: String = vocab
        .iter()
        .enumerate()
        .map(|(i, t)| format!("{}: {}", serde_json::json!(t), i))
        .collect::<Vec<_>>()
        .join(", ");
    std::fs::write(
        dir.join("tokenizer.json"),
        format!(
            r#"{{
  "version": "1.0",
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
  "decoder": {{"type": "ByteLevel"}},
  "model": {{
    "type": "BPE",
    "vocab": {{ {vocab_json} }},
    "merges": ["l o", "lo w"]
  }}
}}"#
        ),
    )
    .map_err(|e| t4_core::Error::Io(format!("{e}")))?;
    Ok(())
}

fn write_dataset(dir: &Path) -> Result<PathBuf> {
    let texts = ["low lo w", "lo w", "low w", "lo lo w", "w lo w"];
    let mut body = String::new();
    for _ in 0..16 {
        for t in texts {
            body.push_str(&format!("{{\"text\": \"{t}\"}}\n"));
        }
    }
    let p = dir.join("dataset.jsonl");
    std::fs::write(&p, body).map_err(|e| t4_core::Error::Io(format!("{e}")))?;
    Ok(p)
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("t4-cli-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn parse_losses(stdout: &str) -> Vec<f64> {
    // "epoch mean losses: 4.1 -> 3.9 -> ..."
    let line = stdout
        .lines()
        .find(|l| l.starts_with("epoch mean losses"))
        .expect("the loss line");
    let curve = line
        .trim_start_matches("epoch mean losses:")
        .split('(')
        .next()
        .unwrap_or("")
        .split("->")
        .map(|s| s.trim().parse::<f64>().unwrap())
        .collect();
    curve
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn version_and_info_report() {
    let (o, _, code) = run(t4().arg("--version"));
    assert_eq!(code, Some(0));
    assert_eq!(o.trim(), format!("t4 {}", t4_core::VERSION));

    let (o, e, code) = run(t4().arg("info"));
    assert_eq!(code, Some(0), "{e}");
    assert!(o.contains("supported architectures"));
    assert!(o.contains("qwen"), "{o}");
    assert!(o.contains("CPU"), "{o}");
}

#[test]
fn unknown_subcommand_exits_nonzero() {
    let (_, e, code) = run(t4().arg("definitely-not-a-subcommand"));
    assert_eq!(code, Some(2));
    assert!(e.contains("unknown subcommand"), "{e}");
}

#[test]
fn generate_is_deterministic_and_reports_tokens() {
    let root = scratch("gen");
    write_checkpoint(&root).unwrap();
    let out1 = {
        let (o, e, code) = run(t4()
            .arg("generate")
            .arg("--model")
            .arg(root.to_str().unwrap())
            .arg("--text")
            .arg("low")
            .arg("--max-new-tokens")
            .arg("3"));
        assert_eq!(code, Some(0), "{e}");
        assert!(o.contains("continuation tokens"), "{o}");
        o
    };
    let (o2, _, code) = run(t4()
        .arg("generate")
        .arg("--model")
        .arg(root.to_str().unwrap())
        .arg("--text")
        .arg("low")
        .arg("--max-new-tokens")
        .arg("3"));
    assert_eq!(code, Some(0));
    assert_eq!(o2, out1, "greedy generation is deterministic");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn lora_train_falls_and_saves_the_adapter() {
    let root = scratch("train");
    write_checkpoint(&root).unwrap();
    let data = write_dataset(&root).unwrap();
    let out_dir = root.join("out");

    let (o, e, code) = run(t4()
        .arg("train")
        .arg("--model")
        .arg(root.to_str().unwrap())
        .arg("--data")
        .arg(data.to_str().unwrap())
        .arg("--mode")
        .arg("lora")
        .arg("--epochs")
        .arg("3")
        .arg("--batch-size")
        .arg("2")
        .arg("--grad-accum")
        .arg("2")
        .arg("--lr")
        .arg("1e-2")
        .arg("--seq-len")
        .arg("16")
        .arg("--out")
        .arg(out_dir.to_str().unwrap()));
    assert_eq!(code, Some(0), "{e}");
    let losses = parse_losses(&o);
    assert!(losses.len() == 3, "three epochs in {o}");
    assert!(
        losses[2] < losses[0],
        "loss must fall across epochs: {losses:?}"
    );
    let adapter = out_dir.join("adapter");
    assert!(adapter.join("adapter_model.safetensors").is_file(), "{o}");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn train_then_export_gguf_and_safetensors() {
    let root = scratch("train-export");
    write_checkpoint(&root).unwrap();
    let data = write_dataset(&root).unwrap();
    let out_dir = root.join("out");

    let (o, e, code) = run(t4()
        .arg("train")
        .arg("--model")
        .arg(root.to_str().unwrap())
        .arg("--data")
        .arg(data.to_str().unwrap())
        .arg("--mode")
        .arg("lora")
        .arg("--epochs")
        .arg("1")
        .arg("--batch-size")
        .arg("2")
        .arg("--grad-accum")
        .arg("2")
        .arg("--lr")
        .arg("1e-2")
        .arg("--seq-len")
        .arg("16")
        .arg("--out")
        .arg(out_dir.to_str().unwrap())
        .arg("--export")
        .arg("gguf"));
    assert_eq!(code, Some(0), "{e}");
    assert!(out_dir.join("model.gguf").is_file(), "{o}");
    // The GGUF is valid: the export module's reader parses it back.
    let f = t4_export::gguf::read_file(out_dir.join("model.gguf").to_str().unwrap()).unwrap();
    assert!(f.tensors.len() >= 21);
    assert_eq!(
        f.metadata.get("general.architecture"),
        Some(&t4_export::gguf::GgufValue::Str("llama".into()))
    );

    // safetensors export of the untouched base (separate invocation).
    let hf_dir = root.join("hf");
    let (o, e, code) = run(t4()
        .arg("export")
        .arg("--model")
        .arg(root.to_str().unwrap())
        .arg("--format")
        .arg("safetensors")
        .arg("--out")
        .arg(hf_dir.to_str().unwrap()));
    assert_eq!(code, Some(0), "{e}");
    assert!(hf_dir.join("config.json").is_file(), "{o}");
    assert!(hf_dir.join("model.safetensors").is_file(), "{o}");
    // And the exported directory reloads through the library door.
    let m = t4_models::from_pretrained(hf_dir.to_str().unwrap()).unwrap();
    assert!(m.num_parameters() > 0);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn export_with_adapter_merge_reports_and_errors_honestly() {
    // --adapter on a directory that is not an adapter: loud error.
    let root = scratch("exp-err");
    write_checkpoint(&root).unwrap();
    let (o, e, code) = run(t4()
        .arg("export")
        .arg("--model")
        .arg(root.to_str().unwrap())
        .arg("--adapter")
        .arg(root.to_str().unwrap())
        .arg("--out")
        .arg(root.join("x.gguf").to_str().unwrap()));
    assert_ne!(code, Some(0), "expected failure, got {o}");
    assert!(e.contains("t4: error"), "{e}");

    // missing --model is a usage error
    let (_, e, code) = run(t4().arg("export").arg("--out").arg("x"));
    assert_ne!(code, Some(0));
    assert!(e.contains("--model"), "{e}");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn train_missing_dataset_is_a_loud_error() {
    let root = scratch("train-err");
    write_checkpoint(&root).unwrap();
    let (_, e, code) = run(t4()
        .arg("train")
        .arg("--model")
        .arg(root.to_str().unwrap())
        .arg("--data")
        .arg(root.join("nope.jsonl").to_str().unwrap()));
    assert_ne!(code, Some(0));
    assert!(e.contains("nope.jsonl"), "{e}");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn unknown_flag_is_refused_instead_of_silently_ignored() {
    let root = scratch("train-unknown-flag");
    write_checkpoint(&root).unwrap();
    let data = write_dataset(&root).unwrap();
    // `--assistant-only` is not a flag (the real one is
    // `--assistant-only-loss`). It used to be parsed as a value flag,
    // swallowing `--epochs` and training with defaults.
    let (_, e, code) = run(t4()
        .arg("train")
        .arg("--model")
        .arg(root.to_str().unwrap())
        .arg("--data")
        .arg(data.to_str().unwrap())
        .arg("--assistant-only")
        .arg("--epochs")
        .arg("1")
        .arg("--out")
        .arg(root.join("out").to_str().unwrap()));
    assert_ne!(code, Some(0));
    assert!(e.contains("unknown flag --assistant-only"), "{e}");
    assert!(!root.join("out").exists(), "a refused run must not train");
    let _ = std::fs::remove_dir_all(&root);
}

// The trainer API is linked here so the test binary exercises the same
// surface the CLI drives (compile-time guarantee the versions line up).
#[allow(dead_code)]
fn _typecheck(run: &TrainingRun) -> usize {
    run.epoch_losses.len()
}
