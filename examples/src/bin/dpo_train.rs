//! Phase 10 example — DPO on a synthetic preference set.
//!
//! A tiny Llama-family model (built in-process) is trained with
//! [`t4_rl::train_dpo`] against a frozen copy of itself: completions
//! full of high token ids are "chosen", low ids "rejected". The run
//! prints the DPO loss, the preference accuracy and the implicit-reward
//! margin per epoch — watch the margin rise.

use t4_core::{DType, Shape};
use t4_models::{Architecture, CausalLM, LlamaCausalLM, ModelConfig};
use t4_rl::rng::SplitMix64;
use t4_rl::{freeze, train_dpo, DpoConfig};
use t4_tensor::Tensor;

fn main() -> t4_core::Result<()> {
    let cfg = ModelConfig {
        architecture: Architecture::Llama,
        hidden_size: 24,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        intermediate_size: 48,
        vocab_size: 64,
        max_position_embeddings: 32,
        rms_norm_eps: 1e-6,
        rope_theta: Some(10_000.0),
        head_dim_override: None,
        tie_word_embeddings: true,
        sliding_window: None,
        layer_norm_eps: None,
    };
    let policy = CausalLM::Llama(LlamaCausalLM::new(&cfg, 7, DType::F64)?);
    let reference = CausalLM::Llama(LlamaCausalLM::new(&cfg, 7, DType::F64)?);
    freeze(&reference);

    // A small preference set: 4 batches × [2, 8] (prompt 3 + chosen 5,
    // rejected 5 — the high-id half of the vocab wins).
    let mut rng = SplitMix64::new(2026);
    let mut batches = Vec::new();
    for _ in 0..4 {
        let mut chosen = Vec::new();
        let mut rejected = Vec::new();
        for _ in 0..2 {
            let prompt: Vec<f64> = (0..3).map(|_| (rng.next_u64() % 64) as f64).collect();
            chosen.extend(prompt.iter().cloned());
            chosen.extend((0..5).map(|_| 40.0 + (rng.next_u64() % 24) as f64));
            let prompt: Vec<f64> = (0..3).map(|_| (rng.next_u64() % 64) as f64).collect();
            rejected.extend(prompt.iter().cloned());
            rejected.extend((0..5).map(|_| (rng.next_u64() % 24) as f64));
        }
        let c = Tensor::from_f64s(chosen, Shape::new(vec![2, 8])?, DType::I64)?;
        let r = Tensor::from_f64s(rejected, Shape::new(vec![2, 8])?, DType::I64)?;
        batches.push((c, r, 3usize));
    }

    println!("== DPO on a synthetic preference set (Phase 10) ==");
    println!("4 batches of [2, 8] pairs, beta = 0.1, 5 epochs");
    let run = train_dpo(
        &policy,
        &reference,
        &batches,
        &DpoConfig {
            epochs: 5,
            learning_rate: 2e-3,
            beta: 0.1,
            warmup_steps: 1,
            max_grad_norm: Some(1.0),
            seed: 42,
        },
    )?;
    for (e, ((loss, acc), margin)) in run
        .epoch_losses
        .iter()
        .zip(run.epoch_accuracy.iter())
        .zip(run.epoch_margins.iter())
        .enumerate()
    {
        println!("epoch {e}: loss {loss:.4}  accuracy {acc:.2}  margin {margin:+.4}");
    }
    println!(
        "margin rose: {} → {}",
        run.epoch_margins[0],
        run.epoch_margins.last().unwrap()
    );
    Ok(())
}
