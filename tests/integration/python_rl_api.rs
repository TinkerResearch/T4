//! Phase 10/12 Python RL+VLM integration: builds a synthetic HF
//! checkpoint (the same fixture shape `python_api.rs` uses), then runs
//! `tests/python_rl_api.py` against the built native extension in a
//! real `python3` subprocess — exercising `RLTrainer` (reward modeling,
//! DPO, GRPO with a Python reward callable, PPO with an auto-built
//! critic) and `VLM` (build over a T4Model, forward/loss/generate,
//! multimodal training, checkpoint round trip) through the public
//! Python doors only.
//!
//! When the extension is not built the test **skips with the exact
//! command to build it** — the same honest pattern the GPU suites use
//! for a missing driver.

use std::path::{Path, PathBuf};
use std::process::Command;

use t4_core::{DType, Result, Shape};
use t4_tensor::Tensor;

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

fn build_fixture(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|e| t4_core::Error::Io(format!("{e}")))?;
    std::fs::write(dir.join("config.json"), CFG_JSON)
        .map_err(|e| t4_core::Error::Io(format!("{e}")))?;
    let mut seed = 0u64;
    let mut w: Vec<(String, Tensor)> = Vec::new();
    seed += 1;
    w.push((
        "model.embed_tokens.weight".into(),
        scaled_rand(vec![97, 16], 40_100 + seed, 16)?,
    ));
    for i in 0..2 {
        let p = format!("model.layers.{i}.");
        let mut s = |n: u64| -> u64 {
            seed += 1;
            40_100 + seed + n
        };
        w.push((
            format!("{p}self_attn.q_proj.weight"),
            scaled_rand(vec![16, 16], s(0), 16)?,
        ));
        w.push((
            format!("{p}self_attn.k_proj.weight"),
            scaled_rand(vec![8, 16], s(1), 16)?,
        ));
        w.push((
            format!("{p}self_attn.v_proj.weight"),
            scaled_rand(vec![8, 16], s(2), 16)?,
        ));
        w.push((
            format!("{p}self_attn.o_proj.weight"),
            scaled_rand(vec![16, 16], s(3), 16)?,
        ));
        w.push((format!("{p}self_attn.q_proj.bias"), tiny_rand(16, s(4))?));
        w.push((format!("{p}self_attn.k_proj.bias"), tiny_rand(8, s(5))?));
        w.push((format!("{p}self_attn.v_proj.bias"), tiny_rand(8, s(6))?));
        w.push((
            format!("{p}mlp.gate_proj.weight"),
            scaled_rand(vec![32, 16], s(7), 16)?,
        ));
        w.push((
            format!("{p}mlp.up_proj.weight"),
            scaled_rand(vec![32, 16], s(8), 16)?,
        ));
        w.push((
            format!("{p}mlp.down_proj.weight"),
            scaled_rand(vec![16, 32], s(9), 32)?,
        ));
        let ones = Tensor::ones(Shape::new(vec![16])?, DType::F32)?;
        w.push((format!("{p}input_layernorm.weight"), ones.clone()));
        w.push((format!("{p}post_attention_layernorm.weight"), ones));
    }
    let ones = Tensor::ones(Shape::new(vec![16])?, DType::F32)?;
    w.push(("model.norm.weight".into(), ones));
    t4_export::safetensors::write_file(dir.join("model.safetensors").to_str().unwrap(), &w, None)?;
    Ok(())
}

#[test]
fn python_rl_vlm_api_over_the_built_extension() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let script = root.join("tests").join("python_rl_api.py");
    let ext = root.join("python").join("t4").join("t4_native.abi3.so");
    if !ext.is_file() {
        eprintln!(
            "SKIP: the native extension {} is not built — build it with\n  \
             cargo build -p t4-python --release\n  \
             cp target/release/libt4_native.so python/t4/t4_native.abi3.so\n\
             then rerun (or `maturin develop --release`)",
            ext.display()
        );
        return Ok(());
    }
    let fixture = std::env::temp_dir().join(format!("t4-pyrl-fixture-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&fixture);
    build_fixture(&fixture)?;

    let out = Command::new("python3")
        .arg(script.to_str().unwrap())
        .arg(fixture.to_str().unwrap())
        .current_dir(&root)
        .env("PYTHONPATH", root.join("python"))
        .output()
        .map_err(|e| t4_core::Error::Io(format!("spawn python3: {e}")))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    print!("{stdout}");
    if !out.status.success() {
        panic!(
            "python_rl_api.py failed ({}):\n{stdout}\n{stderr}",
            out.status
        );
    }
    assert!(stdout.contains("ALL PYTHON RL/VLM TESTS PASSED"));
    let _ = std::fs::remove_dir_all(&fixture);
    Ok(())
}
