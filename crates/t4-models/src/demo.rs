//! A tiny, deterministic checkpoint for demos, smoke tests and the Studio
//! quickstart.
//!
//! The checkpoint is a real Qwen2-shaped Hugging Face directory — GQA,
//! q/k/v biases, tied embeddings, a ByteLevel-BPE `tokenizer.json` — small
//! enough to train on a CPU in seconds and complete enough that every
//! code path (`from_pretrained`, LoRA, QLoRA, full fine-tuning, GGUF
//! export) runs against it unchanged.

use std::path::Path;

use t4_core::{DType, Error, Result, Shape};
use t4_export::safetensors::write_file;
use t4_tensor::Tensor;

/// `config.json` of the demo checkpoint (Qwen2 family, 2 layers, hidden 16).
pub const DEMO_CONFIG_JSON: &str = r#"{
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

/// Layer count of the demo checkpoint.
pub const DEMO_LAYERS: usize = 2;
/// Hidden size of the demo checkpoint.
pub const DEMO_HIDDEN: usize = 16;
/// Vocabulary size of the demo checkpoint.
pub const DEMO_VOCAB: usize = 97;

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

/// Write a complete demo checkpoint (`config.json`, `model.safetensors`,
/// `tokenizer.json`) into `dir`, creating the directory when needed.
///
/// The weights are seeded, so two calls produce byte-identical files.
pub fn write_demo_checkpoint(dir: impl AsRef<Path>) -> Result<()> {
    let dir = dir.as_ref();
    std::fs::create_dir_all(dir).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    let cfg_path = dir.join("config.json");
    std::fs::write(&cfg_path, DEMO_CONFIG_JSON)
        .map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;

    let mut seed = 0u64;
    let mut w: Vec<(String, Tensor)> = Vec::new();
    let put_scaled = |w: &mut Vec<(String, Tensor)>,
                      name: String,
                      dims: Vec<usize>,
                      fan_in: usize,
                      seed: &mut u64|
     -> Result<()> {
        *seed += 1;
        w.push((name, scaled_rand(dims, 40_000 + *seed, fan_in)?));
        Ok(())
    };
    let put_tiny =
        |w: &mut Vec<(String, Tensor)>, name: String, n: usize, seed: &mut u64| -> Result<()> {
            *seed += 1;
            w.push((name, tiny_rand(n, 40_000 + *seed)?));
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
    w.push((
        "model.norm.weight".into(),
        Tensor::ones(Shape::new(vec![16])?, DType::F32)?,
    ));
    let weights = dir.join("model.safetensors");
    write_file(
        weights
            .to_str()
            .ok_or_else(|| Error::InvalidArgument("demo checkpoint path is not UTF-8".into()))?,
        &w,
        None,
    )?;

    let mut vocab: Vec<String> = (b' '..b'~' + 1).map(byte_char).collect();
    vocab.push("lo".into());
    vocab.push("low".into());
    let vocab_json: String = vocab
        .iter()
        .enumerate()
        .map(|(i, t)| format!("{}: {}", serde_json::json!(t), i))
        .collect::<Vec<_>>()
        .join(", ");
    let tokenizer = format!(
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
    );
    let tok_path = dir.join("tokenizer.json");
    std::fs::write(&tok_path, tokenizer)
        .map_err(|e| Error::Io(format!("{}: {e}", tok_path.display())))?;
    // v1.0.2: a plain-text chat template that the demo vocabulary can
    // encode (no special tokens needed) so the conversational pipeline and
    // the Python/Studio workflows run against the demo checkpoint.
    let chat_template = "{% for message in messages %}{% if message['role'] == 'user' %}User:                          {% elif message['role'] == 'assistant' %}Assistant: {% else %}System:                          {% endif %}{{ message['content'] + ' ' }}{% endfor %}";
    let cfg = serde_json::json!({ "chat_template": chat_template });
    let cfg_path = dir.join("tokenizer_config.json");
    std::fs::write(&cfg_path, serde_json::to_string_pretty(&cfg).unwrap())
        .map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_checkpoint_loads_and_generates() {
        let dir = std::env::temp_dir().join(format!("t4_demo_ckpt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_demo_checkpoint(&dir).unwrap();
        let model = crate::from_pretrained(dir.to_str().unwrap()).unwrap();
        assert_eq!(model.config().num_hidden_layers, 2);
        let tok =
            crate::Tokenizer::from_file(dir.join("tokenizer.json").to_str().unwrap()).unwrap();
        let ids = tok.encode("low").unwrap();
        let input = Tensor::from_f64s(
            ids.iter().map(|&i| i as f64).collect(),
            Shape::new(vec![1, ids.len()]).unwrap(),
            DType::I64,
        )
        .unwrap();
        let out = model.generate_greedy(&input, 2).unwrap();
        assert_eq!(out.dims()[1], ids.len() + 2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
