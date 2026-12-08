//! v1.0.2 supervised fine-tuning integration:
//!
//! * a real tokenizer directory (`tokenizer.json` + `tokenizer_config.json`
//!   with a ChatML template and special tokens) renders conversations and
//!   produces **assistant-only labels** (`-100` on the prompt);
//! * `Trainer::train_supervised` trains LoRA adapters with that masking,
//!   the frozen base is bit-untouched, and the loss falls;
//! * gradient checkpointing produces the same finite loss path;
//! * evaluation runs and reports a validation loss;
//! * the checkpoint directory carries an integrity manifest and
//!   `validate_checkpoint` rejects a corrupted file;
//! * payload-only QLoRA storage computes the same logits as the dense
//!   dequantized base and trains adapters.

use std::path::{Path, PathBuf};

use serde_json::json;
use t4_core::{DType, Result, Shape};
use t4_data::{make_supervised_batches, tokenize_conversations, Conversation, SupervisedBatch};
use t4_models::lora::{enable_lora, LoraConfig};
use t4_models::qlora::{compact_quantized_base, quantize_base, uses_compact_quantized_base};
use t4_models::{from_pretrained, CausalLM, ChatMessage, LlamaCausalLM, Tokenizer};
use t4_quant::FourBitScheme;
use t4_tensor::Tensor;
use t4_trainer::{validate_checkpoint, Trainer, TrainerConfig, TrainingBatch, TrainingMode};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    let dir = std::env::temp_dir()
        .join(format!("t4_supervised_{}", std::process::id()))
        .join(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    Scratch(dir)
}

/// A 1-layer Qwen2-shaped model with a 32-token ChatML vocabulary.
fn fixture(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let cfg = t4_models::ModelConfig {
        architecture: t4_models::Architecture::Qwen,
        hidden_size: 8,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: Some(1),
        intermediate_size: 16,
        vocab_size: 32,
        max_position_embeddings: 64,
        rms_norm_eps: 1e-6,
        rope_theta: Some(10_000.0),
        head_dim_override: None,
        tie_word_embeddings: false,
        sliding_window: None,
        layer_norm_eps: None,
    };
    let model = LlamaCausalLM::new(&cfg, 7, DType::F32)?;
    t4_models::export::to_safetensors(&CausalLM::Llama(model), &dir.to_string_lossy())?;

    // tokenizer.json: specials 0..3, letters 4..29, space 30, newline 31.
    let mut vocab = serde_json::Map::new();
    for (i, tok) in ["<|im_start|>", "<|im_end|>", "<|pad|>", "<|eos|>"]
        .iter()
        .enumerate()
    {
        vocab.insert(tok.to_string(), json!(i));
    }
    for (i, c) in (b'a'..=b'z').enumerate() {
        vocab.insert((c as char).to_string(), json!(4 + i));
    }
    // Byte-level BPE maps space/newline to the GPT-2 unicode table.
    vocab.insert("Ġ".into(), json!(30));
    vocab.insert("Ċ".into(), json!(31));
    let tok_json = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<|im_start|>", "special": true},
            {"id": 1, "content": "<|im_end|>", "special": true},
            {"id": 2, "content": "<|pad|>", "special": true},
            {"id": 3, "content": "<|eos|>", "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab, "merges": []}
    });
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_string(&tok_json).map_err(|e| t4_core::Error::Serde(e.to_string()))?,
    )?;
    let template = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + \
                    message['content'] + '<|im_end|>' + '\\n' }}{% endfor %}";
    let cfg_json = json!({
        "bos_token": null,
        "eos_token": "<|eos|>",
        "pad_token": "<|pad|>",
        "chat_template": template
    });
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_string_pretty(&cfg_json)
            .map_err(|e| t4_core::Error::Serde(e.to_string()))?,
    )?;
    Ok(())
}

fn conversations() -> Vec<Conversation> {
    vec![
        Conversation {
            messages: vec![
                ChatMessage::new("user", "hello"),
                ChatMessage::new("assistant", "hi there"),
            ],
        },
        Conversation {
            messages: vec![
                ChatMessage::new("system", "be brief"),
                ChatMessage::new("user", "how are you"),
                ChatMessage::new("assistant", "fine"),
            ],
        },
        Conversation {
            messages: vec![
                ChatMessage::new("user", "tell me something"),
                ChatMessage::new("assistant", "something"),
            ],
        },
        Conversation {
            messages: vec![
                ChatMessage::new("user", "bye"),
                ChatMessage::new("assistant", "goodbye"),
            ],
        },
    ]
}

fn supervised(tok: &Tokenizer, assistant_only: bool) -> Result<Vec<SupervisedBatch>> {
    let convs = conversations();
    let samples = tokenize_conversations(&convs, tok, 64, assistant_only, true)?;
    make_supervised_batches(&samples, 2, 3, tok.pad_token_id().unwrap_or(0))
}

#[test]
fn assistant_only_labels_mask_the_prompt() {
    let s = scratch("labels");
    fixture(&s.0).unwrap();
    let tok = Tokenizer::from_model_dir(&s.0).unwrap();
    let chat = tok
        .encode_chat(
            &[
                ChatMessage::new("user", "hello"),
                ChatMessage::new("assistant", "hi"),
            ],
            64,
            true,
            true,
        )
        .unwrap();
    assert!(chat.labels.contains(&t4_models::IGNORE_INDEX));
    assert!(chat.labels.iter().any(|&l| l != t4_models::IGNORE_INDEX));
    // The trainable positions are exactly the assistant block.
    let first = chat
        .labels
        .iter()
        .position(|&l| l != t4_models::IGNORE_INDEX)
        .unwrap();
    for (i, &l) in chat.labels.iter().enumerate() {
        if i >= first {
            assert_ne!(l, t4_models::IGNORE_INDEX, "assistant position {i} masked");
        }
    }
    // Decoding the trainable suffix yields the assistant text.
    let ids: Vec<i64> = chat.input_ids[first..].to_vec();
    let text = tok.decode(&ids, true).unwrap();
    assert!(
        text.contains("hi"),
        "assistant text not preserved: {text:?}"
    );
}

#[test]
fn supervised_lora_training_falls_and_freezes_base() {
    let s = scratch("train");
    fixture(&s.0).unwrap();
    let tok = Tokenizer::from_model_dir(&s.0).unwrap();
    let batches = supervised(&tok, true).unwrap();
    let mut model = from_pretrained(&s.0.to_string_lossy()).unwrap();
    let base_before: Vec<Tensor> = model
        .named_parameters()
        .iter()
        .map(|(_, v)| v.data().clone())
        .collect();
    enable_lora(
        &mut model,
        &LoraConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: Vec::new(),
            seed: 3,
            dropout: 0.0,
        },
    )
    .unwrap();
    let cfg = TrainerConfig {
        mode: TrainingMode::Lora,
        epochs: 3,
        batch_size: 2,
        gradient_accumulation: 1,
        learning_rate: 5e-2,
        schedule: t4_trainer::LrSchedule::LinearWarmup,
        warmup_steps: 1,
        max_grad_norm: Some(1.0),
        assistant_only_loss: true,
        max_seq_length: Some(64),
        ..Default::default()
    };
    let train_batches: Vec<TrainingBatch> =
        batches.iter().map(TrainingBatch::from_supervised).collect();
    let run = Trainer::new(cfg)
        .train_supervised(
            &mut model,
            &train_batches,
            Some(&s.0.join("out").to_string_lossy()),
        )
        .unwrap();
    assert!(run.epoch_losses.len() == 3);
    assert!(
        run.epoch_losses[2] < run.epoch_losses[0],
        "loss did not fall: {:?}",
        run.epoch_losses
    );
    assert!(run.metrics.tokens_processed > 0);
    // Frozen base is bit-identical.
    for (before, (_, after)) in base_before.iter().zip(model.named_parameters()) {
        assert!(
            before.allclose(&after.data(), 0.0, 0.0).unwrap(),
            "base parameter changed"
        );
    }
    // Checkpoint integrity: manifest present and valid; corrupt one file.
    let ckpt = run.checkpoints.last().unwrap();
    assert!(ckpt.join("manifest.json").is_file());
    let info = validate_checkpoint(ckpt).unwrap();
    assert_eq!(info.step, run.global_step);
    let model_file = ckpt.join("optimizer.safetensors");
    let mut bytes = std::fs::read(&model_file).unwrap();
    bytes[0] ^= 0xff;
    std::fs::write(&model_file, &bytes).unwrap();
    let err = validate_checkpoint(ckpt).unwrap_err();
    assert!(err.to_string().contains("corrupt"), "{err}");
}

#[test]
fn gradient_checkpointing_and_eval_work() {
    let s = scratch("ckpt");
    fixture(&s.0).unwrap();
    let tok = Tokenizer::from_model_dir(&s.0).unwrap();
    let train = supervised(&tok, true).unwrap();
    let eval = supervised(&tok, true).unwrap();
    let mut model = from_pretrained(&s.0.to_string_lossy()).unwrap();
    enable_lora(
        &mut model,
        &LoraConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: Vec::new(),
            seed: 3,
            dropout: 0.0,
        },
    )
    .unwrap();
    let cfg = TrainerConfig {
        mode: TrainingMode::Lora,
        epochs: 1,
        batch_size: 2,
        gradient_accumulation: 1,
        learning_rate: 1e-2,
        schedule: t4_trainer::LrSchedule::LinearWarmup,
        warmup_steps: 1,
        max_grad_norm: Some(1.0),
        assistant_only_loss: true,
        gradient_checkpointing: true,
        eval_every_steps: Some(1),
        max_seq_length: Some(64),
        ..Default::default()
    };
    let train_batches: Vec<TrainingBatch> =
        train.iter().map(TrainingBatch::from_supervised).collect();
    let eval_batches: Vec<TrainingBatch> =
        eval.iter().map(TrainingBatch::from_supervised).collect();
    let adapters_before: Vec<Tensor> = model
        .lora_parameters()
        .iter()
        .map(|(_, v)| v.data().clone())
        .collect();
    let run = Trainer::new(cfg)
        .train_supervised_with_eval(
            &mut model,
            &train_batches,
            &eval_batches,
            Some(&s.0.join("out").to_string_lossy()),
            &mut |_| t4_trainer::TrainControl::Continue,
        )
        .unwrap();
    assert!(!run.eval_losses.is_empty());
    assert!(run.eval_losses.iter().all(|(_, l)| l.is_finite()));
    assert!(run.micro_losses.iter().all(|l| l.is_finite()));
    assert!(!model.gradient_checkpointing(), "flag should be restored");
    // checkpoint_always must keep the adapters trainable even though the
    // first block's input is a frozen embedding.
    let changed = model
        .lora_parameters()
        .iter()
        .zip(adapters_before.iter())
        .any(|((_, v), before)| !before.allclose(&v.data(), 0.0, 0.0).unwrap());
    assert!(changed, "gradient checkpointing froze the LoRA adapters");
}

#[test]
fn compact_qlora_storage_matches_dense_and_trains() {
    let s = scratch("compact");
    fixture(&s.0).unwrap();
    let tok = Tokenizer::from_model_dir(&s.0).unwrap();
    let batches = supervised(&tok, true).unwrap();
    let mut dense = from_pretrained(&s.0.to_string_lossy()).unwrap();
    let mut compact = from_pretrained(&s.0.to_string_lossy()).unwrap();
    quantize_base(&mut dense, FourBitScheme::Nf4, 4, true).unwrap();
    quantize_base(&mut compact, FourBitScheme::Nf4, 4, true).unwrap();
    let n = compact_quantized_base(&mut compact).unwrap();
    assert!(n > 0);
    assert!(uses_compact_quantized_base(&compact));
    enable_lora(
        &mut dense,
        &LoraConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: Vec::new(),
            seed: 3,
            dropout: 0.0,
        },
    )
    .unwrap();
    enable_lora(
        &mut compact,
        &LoraConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: Vec::new(),
            seed: 3,
            dropout: 0.0,
        },
    )
    .unwrap();
    let ids = Tensor::from_f64s(
        (0..8).map(|i| i as f64).collect(),
        Shape::new(vec![1, 8]).unwrap(),
        DType::I64,
    )
    .unwrap();
    let a = dense.forward(&ids).unwrap();
    let b = compact.forward(&ids).unwrap();
    assert!(
        a.data().allclose(&b.data(), 1e-5, 1e-6).unwrap(),
        "payload-only storage changed the forward"
    );

    let cfg = TrainerConfig {
        mode: TrainingMode::Qlora,
        epochs: 1,
        batch_size: 2,
        gradient_accumulation: 1,
        learning_rate: 1e-2,
        schedule: t4_trainer::LrSchedule::LinearWarmup,
        warmup_steps: 1,
        max_grad_norm: Some(1.0),
        assistant_only_loss: true,
        max_seq_length: Some(64),
        ..Default::default()
    };
    let train_batches: Vec<TrainingBatch> =
        batches.iter().map(TrainingBatch::from_supervised).collect();
    let run = Trainer::new(cfg)
        .train_supervised(
            &mut compact,
            &train_batches,
            Some(&s.0.join("out").to_string_lossy()),
        )
        .unwrap();
    assert!(run.micro_losses.iter().all(|l| l.is_finite()));
    assert!(run.metrics.tokens_processed > 0);
}
