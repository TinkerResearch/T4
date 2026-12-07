//! Phase 4 demo: model loading end to end.
//!
//! Builds a tiny synthetic Hugging Face–format checkpoint on disk
//! (`config.json` + `model.safetensors` + `tokenizer.json`, Qwen2-shaped:
//! GQA, q/k/v biases, tied embeddings), loads it through the public door
//! (`t4_models::from_pretrained`), runs a forward pass, decodes greedily,
//! and closes with the honest error surface (a remote repo id, a Gemma
//! config) so the demo shows both what works and what refuses.
//!
//! Run: `cargo run -p t4-examples --bin model_loading`

use t4_core::{DType, Result, Shape};
use t4_export::safetensors::write_file;
use t4_models::{from_pretrained, supported_architectures, Tokenizer};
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

fn main() -> Result<()> {
    println!("== T4 model loading demo (Phase 4) ==");

    // ---- 1. synthesize a tiny Qwen2 checkpoint on disk --------------------
    let dir = std::env::temp_dir().join(format!("t4_model_demo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| t4_core::Error::Io(format!("{e}")))?;
    std::fs::write(dir.join("config.json"), CFG_JSON)
        .map_err(|e| t4_core::Error::Io(format!("{e}")))?;

    let mut seed = 0u64;
    let mut w: Vec<(String, Tensor)> = Vec::new();
    let mut put = |w: &mut Vec<(String, Tensor)>,
                   name: String,
                   dims: Vec<usize>,
                   fan_in: usize|
     -> Result<()> {
        seed += 1;
        w.push((name, scaled_rand(dims, 10_000 + seed, fan_in)?));
        Ok(())
    };
    put(&mut w, "model.embed_tokens.weight".into(), vec![97, 16], 16)?;
    for i in 0..2 {
        let p = format!("model.layers.{i}.");
        put(
            &mut w,
            format!("{p}self_attn.q_proj.weight"),
            vec![16, 16],
            16,
        )?;
        put(
            &mut w,
            format!("{p}self_attn.k_proj.weight"),
            vec![8, 16],
            16,
        )?;
        put(
            &mut w,
            format!("{p}self_attn.v_proj.weight"),
            vec![8, 16],
            16,
        )?;
        put(
            &mut w,
            format!("{p}self_attn.o_proj.weight"),
            vec![16, 16],
            16,
        )?;
        // Qwen ships q/k/v biases; the loader maps them when present.
        put(&mut w, format!("{p}self_attn.q_proj.bias"), vec![16], 16)?;
        put(&mut w, format!("{p}self_attn.k_proj.bias"), vec![8], 16)?;
        put(&mut w, format!("{p}self_attn.v_proj.bias"), vec![8], 16)?;
        put(&mut w, format!("{p}mlp.gate_proj.weight"), vec![32, 16], 16)?;
        put(&mut w, format!("{p}mlp.up_proj.weight"), vec![32, 16], 16)?;
        put(&mut w, format!("{p}mlp.down_proj.weight"), vec![16, 32], 32)?;
        put(&mut w, format!("{p}input_layernorm.weight"), vec![16], 16)?;
        put(
            &mut w,
            format!("{p}post_attention_layernorm.weight"),
            vec![16],
            16,
        )?;
    }
    put(&mut w, "model.norm.weight".into(), vec![16], 16)?;
    write_file(dir.join("model.safetensors").to_str().unwrap(), &w, None)?;
    let n_tensors = w.len();
    drop(w);

    // ---- 2. tokenizer.json (ByteLevel-BPE, GPT-2 family vocabulary) -------
    let byte_char = |b: u8| -> String {
        let printable: Vec<u8> = (33..=126).chain(161..=172).chain(174..=191).collect();
        if printable.contains(&b) {
            char::from_u32(b as u32).unwrap().to_string()
        } else {
            let n = (0..b).filter(|x| !printable.contains(x)).count();
            char::from_u32(256 + n as u32).unwrap().to_string()
        }
    };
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

    // ---- 3. load + forward + generate --------------------------------------
    let model = from_pretrained(dir.to_str().unwrap())?;
    let cfg = model.config();
    println!(
        "loaded Qwen2 checkpoint: {} tensors, {} named params (lm_head tied to the embedding — \
         counted under both names), hidden={} layers={} heads={} kv={}",
        n_tensors,
        model.num_parameters(),
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        cfg.kv_heads()
    );
    println!("supported_architectures(): {:?}", supported_architectures());

    let tok = Tokenizer::from_file(dir.join("tokenizer.json").to_str().unwrap())?;
    let prompt = "lo w";
    let ids = tok.encode(prompt)?;
    println!("tokenizer: '{prompt}' -> {ids:?}");

    let input = Tensor::from_f64s(
        ids.iter().map(|&i| i as f64).collect(),
        Shape::new(vec![1, ids.len()])?,
        DType::I64,
    )?;
    let logits = model.forward(&input)?;
    println!(
        "forward: logits {:?} (finite: {})",
        logits.dims(),
        logits.data().to_f64s().iter().all(|x| x.is_finite())
    );

    let out = model.generate_greedy(&input, 5)?;
    let out_ids: Vec<i64> = out.to_f64s().iter().map(|&x| x as i64).collect();
    let text = tok.decode(&out_ids, true)?;
    println!("greedy +5 tokens: {out_ids:?} -> decoded {text:?}");

    // ---- 4. the honest error surface ----------------------------------------
    let remote = from_pretrained("Qwen/Qwen2.5-1.5B-Instruct").unwrap_err();
    println!("remote repo id -> {remote}");
    let gemma = t4_models::ModelConfig::from_hf_json(
        r#"{"model_type": "gemma", "hidden_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 2, "intermediate_size": 8, "vocab_size": 32,
            "max_position_embeddings": 64}"#,
    )
    .unwrap_err();
    println!("gemma config    -> {gemma}");

    let _ = std::fs::remove_dir_all(&dir);
    println!(
        "\ndemo done: load + forward + generation through the public API, with honest refusals."
    );
    Ok(())
}
