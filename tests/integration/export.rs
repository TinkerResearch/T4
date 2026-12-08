//! Phase 11 export acceptance: the GGUF and safetensors exporters over a
//! **loaded** synthetic Qwen2 checkpoint (GQA, q/k/v biases, tied
//! embeddings — the fixture every fine-tuning suite uses), the hub-cache
//! resolution feeding `from_pretrained`, and the honest refusals.

use std::collections::BTreeMap;
use std::path::PathBuf;

use t4_core::{DType, Result, Shape};
use t4_export::gguf::{read_file as gguf_read_file, GgufValue};
use t4_models::export::{from_gguf, to_gguf, to_safetensors};
use t4_models::{from_pretrained, Architecture, CausalLM, ModelConfig};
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

fn fixture(tag: &str) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("t4-exp-suite-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| t4_core::Error::Io(format!("{e}")))?;
    std::fs::write(dir.join("config.json"), CFG_JSON)
        .map_err(|e| t4_core::Error::Io(format!("{e}")))?;
    let mut w: Vec<(String, Tensor)> = Vec::new();
    w.push((
        "model.embed_tokens.weight".into(),
        scaled_rand(vec![97, 16], 1, 16)?,
    ));
    for i in 0..2 {
        let p = format!("model.layers.{i}.");
        w.push((
            format!("{p}self_attn.q_proj.weight"),
            scaled_rand(vec![16, 16], 10 + i * 10, 16)?,
        ));
        w.push((
            format!("{p}self_attn.k_proj.weight"),
            scaled_rand(vec![8, 16], 11 + i * 10, 16)?,
        ));
        w.push((
            format!("{p}self_attn.v_proj.weight"),
            scaled_rand(vec![8, 16], 12 + i * 10, 16)?,
        ));
        w.push((
            format!("{p}self_attn.o_proj.weight"),
            scaled_rand(vec![16, 16], 13 + i * 10, 16)?,
        ));
        w.push((
            format!("{p}self_attn.q_proj.bias"),
            tiny_rand(16, 14 + i * 10)?,
        ));
        w.push((
            format!("{p}self_attn.k_proj.bias"),
            tiny_rand(8, 15 + i * 10)?,
        ));
        w.push((
            format!("{p}self_attn.v_proj.bias"),
            tiny_rand(8, 16 + i * 10)?,
        ));
        w.push((
            format!("{p}mlp.gate_proj.weight"),
            scaled_rand(vec![32, 16], 17 + i * 10, 16)?,
        ));
        w.push((
            format!("{p}mlp.up_proj.weight"),
            scaled_rand(vec![32, 16], 18 + i * 10, 16)?,
        ));
        w.push((
            format!("{p}mlp.down_proj.weight"),
            scaled_rand(vec![16, 32], 19 + i * 10, 32)?,
        ));
        let ones = Tensor::ones(Shape::new(vec![16])?, DType::F32)?;
        w.push((format!("{p}input_layernorm.weight"), ones.clone()));
        w.push((format!("{p}post_attention_layernorm.weight"), ones));
    }
    let ones = Tensor::ones(Shape::new(vec![16])?, DType::F32)?;
    w.push(("model.norm.weight".into(), ones));
    t4_export::safetensors::write_file(dir.join("model.safetensors").to_str().unwrap(), &w, None)?;
    Ok(dir)
}

fn eval_ids() -> Tensor {
    Tensor::from_f64s(
        vec![5.0, 11.0, 3.0, 42.0, 9.0, 70.0, 21.0, 8.0],
        Shape::new(vec![2, 4]).unwrap(),
        DType::I64,
    )
    .unwrap()
}

fn logits(model: &CausalLM) -> Vec<f64> {
    model.forward(&eval_ids()).unwrap().data().to_f64s()
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

// ---------------------------------------------------------------------------

#[test]
fn gguf_round_trip_is_bit_identical_f32() -> Result<()> {
    let dir = fixture("f32")?;
    let model = from_pretrained(dir.to_str().unwrap())?;
    let orig = logits(&model);

    let out = dir.join("m.gguf");
    let rep = to_gguf(&model, out.to_str().unwrap(), "toy", false)?;
    assert!(rep.tensors >= 21);
    assert_eq!(rep.format, t4_models::export::ExportKind::Gguf);

    // The container on disk: the llama.cpp name scheme + architecture keys.
    let f = gguf_read_file(out.to_str().unwrap())?;
    let names: Vec<&str> = f.tensors.iter().map(|(n, _)| n.as_str()).collect();
    assert!(names.contains(&"token_embd.weight"));
    assert!(names.contains(&"blk.0.attn_q.weight"));
    assert!(names.contains(&"blk.1.ffn_down.weight"));
    assert!(!names.contains(&"output.weight"), "tied: one copy only");
    assert_eq!(
        f.metadata.get("general.architecture"),
        Some(&GgufValue::Str("llama".into()))
    );
    assert_eq!(
        f.metadata.get("llama.block_count"),
        Some(&GgufValue::U32(2))
    );

    // Reload through the reader-side map: logits bit-identical.
    let back = from_gguf(out.to_str().unwrap())?;
    assert_eq!(logits(&back), orig, "F32 GGUF round trip must be exact");
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn gguf_f16_quantizes_payload_and_stays_close() -> Result<()> {
    let dir = fixture("f16")?;
    let model = from_pretrained(dir.to_str().unwrap())?;
    let orig = logits(&model);

    let out = dir.join("m16.gguf");
    let rep = to_gguf(&model, out.to_str().unwrap(), "toy", true)?;
    let f32_size = {
        let out32 = dir.join("m32.gguf");
        to_gguf(&model, out32.to_str().unwrap(), "toy", false)?.tensor_bytes
    };
    assert!(
        rep.tensor_bytes * 2 <= f32_size + 1,
        "f16 halves the payload"
    );

    let back = from_gguf(out.to_str().unwrap())?;
    let d = max_diff(&logits(&back), &orig);
    assert!(d > 0.0, "f16 must actually quantize");
    assert!(d < 0.05, "f16 quantization noise bound, got {d}");
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn safetensors_directory_round_trips_through_the_loader() -> Result<()> {
    let dir = fixture("st")?;
    let model = from_pretrained(dir.to_str().unwrap())?;
    let orig = logits(&model);

    let out = dir.join("hf");
    let rep = to_safetensors(&model, out.to_str().unwrap())?;
    assert!(rep.tensors >= 21);
    let cfg_text = std::fs::read_to_string(out.join("config.json"))?;
    assert!(cfg_text.contains("qwen2"), "{cfg_text}");

    // The exported directory is a checkpoint the Phase 4 loader takes.
    let back = from_pretrained(out.to_str().unwrap())?;
    assert_eq!(logits(&back), orig, "export→reload must be bit-identical");
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn hub_cache_resolution_feeds_from_pretrained() -> Result<()> {
    let dir = fixture("hub")?;

    // Lay out a hub cache the way huggingface-cli does.
    let cache = dir.join("cache");
    let repo = cache.join("models--t4-tests--toy");
    let snap = repo.join("snapshots").join("cafe1234");
    std::fs::create_dir_all(&snap)?;
    std::fs::create_dir_all(repo.join("refs"))?;
    std::fs::write(repo.join("refs").join("main"), "cafe1234\n")?;
    std::fs::copy(dir.join("config.json"), snap.join("config.json"))?;
    std::fs::copy(
        dir.join("model.safetensors"),
        snap.join("model.safetensors"),
    )?;

    // Explicit-root resolution (the env-var-free door).
    let p = t4_models::resolve_repo_in_cache("t4-tests/toy", &cache)?;
    assert_eq!(p, snap);
    let via_cache = from_pretrained(p.to_str().unwrap())?;
    let base = from_pretrained(dir.to_str().unwrap())?;
    assert_eq!(logits(&via_cache), logits(&base));

    // And the from_pretrained hook: HF_HUB_CACHE pointed at the fake root.
    // (This test binary's other tests never read these variables.)
    std::env::set_var("HF_HUB_CACHE", &cache);
    let hooked = from_pretrained("t4-tests/toy")?;
    std::env::remove_var("HF_HUB_CACHE");
    assert_eq!(logits(&hooked), logits(&base));

    // An uncached repo is an actionable error (the command is named).
    std::env::set_var("HF_HUB_CACHE", dir.join("empty-cache"));
    let err = from_pretrained("org/other").unwrap_err().to_string();
    std::env::remove_var("HF_HUB_CACHE");
    assert!(err.contains("huggingface-cli download org/other"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn gpt2_gguf_is_refused_and_safetensors_is_not() -> Result<()> {
    let gpt_cfg = ModelConfig {
        architecture: Architecture::Gpt,
        hidden_size: 16,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: None,
        intermediate_size: 32,
        vocab_size: 48,
        max_position_embeddings: 64,
        rms_norm_eps: 0.0,
        rope_theta: None,
        head_dim_override: None,
        tie_word_embeddings: true,
        sliding_window: None,
        layer_norm_eps: Some(1e-5),
    };
    let model = CausalLM::Gpt(t4_models::GptCausalLM::new(&gpt_cfg, 3, DType::F32)?);
    let dir = fixture("gpt")?;
    // GPT fixture vocab is 48 — ids within range.
    let gpt_logits = |m: &CausalLM| -> Vec<f64> {
        let ids = Tensor::from_f64s(
            vec![3.0, 11.0, 7.0, 41.0, 2.0, 33.0, 19.0, 6.0],
            Shape::new(vec![2, 4]).unwrap(),
            DType::I64,
        )
        .unwrap();
        m.forward(&ids).unwrap().data().to_f64s()
    };
    let orig = gpt_logits(&model);

    let e = to_gguf(&model, dir.join("x.gguf").to_str().unwrap(), "gpt", false)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("safetensors") && e.to_lowercase().contains("gpt"),
        "{e}"
    );

    let out = dir.join("gpt-hf");
    let rep = to_safetensors(&model, out.to_str().unwrap())?;
    assert!(rep.tensors > 0);
    let back = from_pretrained(out.to_str().unwrap())?;
    assert_eq!(gpt_logits(&back), orig);
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn trained_lora_adapter_merges_then_exports_bit_identically() -> Result<()> {
    let dir = fixture("lora")?;
    let eval = eval_ids();

    // 1 epoch of adapter-only training over a tiny packed stream.
    let mut model = from_pretrained(dir.to_str().unwrap())?;
    t4_models::lora::enable_lora(
        &mut model,
        &t4_models::lora::LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: vec![],
            seed: 7,
            dropout: 0.0,
        },
    )?;
    let seqs: Vec<Vec<i64>> = (0..8)
        .map(|i| (0..16).map(|j| (i * 16 + j) % 90 + 1).collect())
        .collect();
    let packed = t4_data::pack_blocks(&seqs, 16, None)?;
    let batches = t4_data::make_batches(&packed, 2, 7)?;
    let cfg = t4_trainer::TrainerConfig {
        mode: t4_trainer::TrainingMode::Lora,
        epochs: 1,
        batch_size: 2,
        gradient_accumulation: 2,
        learning_rate: 1e-2,
        warmup_steps: 1,
        ..Default::default()
    };
    let run = t4_trainer::Trainer::new(cfg).train(&model, &batches, None)?;
    assert!(run.epoch_losses[0].is_finite());

    // Adapter save → fresh base → reload → merge (the deployed flow).
    let adapter_dir = dir.join("adapter");
    t4_models::lora::save_lora_adapter(&model, adapter_dir.to_str().unwrap())?;
    let mut fresh = from_pretrained(dir.to_str().unwrap())?;
    t4_models::lora::load_lora_adapter(&mut fresh, adapter_dir.to_str().unwrap())?;
    t4_models::lora::merge_lora(&mut fresh)?;
    let merged_logits = fresh.forward(&eval)?.data().to_f64s();

    // Export the merged model; the GGUF round trip preserves it exactly.
    let out = dir.join("merged.gguf");
    to_gguf(&fresh, out.to_str().unwrap(), "merged", false)?;
    let back = from_gguf(out.to_str().unwrap())?;
    assert_eq!(
        back.forward(&eval)?.data().to_f64s(),
        merged_logits,
        "trained + merged + exported must round-trip bit-identically"
    );
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn reader_rejects_foreign_gguf_layouts() -> Result<()> {
    let dir = fixture("foreign")?;
    let model = from_pretrained(dir.to_str().unwrap())?;
    let out = dir.join("m.gguf");
    to_gguf(&model, out.to_str().unwrap(), "toy", false)?;

    // A name outside the llama.cpp scheme refuses on reload.
    let f = gguf_read_file(out.to_str().unwrap())?;
    let mut weights: BTreeMap<String, Tensor> = BTreeMap::new();
    for (n, t) in f.tensors {
        if n == "blk.0.attn_q.weight" {
            weights.insert("blk.0.not_a_real_name.weight".into(), t);
        } else {
            weights.insert(n, t);
        }
    }
    // (Rebuild a file with the foreign name through the raw writer.)
    let mut w = t4_export::gguf::GgufWriter::new();
    for (k, v) in &f.metadata {
        // Re-add through the public door: value equality round-trips.
        w.add_metadata(k, v.clone())?;
    }
    for (n, t) in &weights {
        w.add_tensor(n, t)?;
    }
    let bad = dir.join("bad.gguf");
    w.write_file(bad.to_str().unwrap())?;
    let err = from_gguf(bad.to_str().unwrap()).unwrap_err().to_string();
    assert!(
        err.contains("not a real name") || err.contains("name scheme"),
        "{err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
