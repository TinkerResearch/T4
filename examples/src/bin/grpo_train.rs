//! Phase 10 example — GRPO on a synthetic preference environment.
//!
//! A tiny Llama-family policy (built in-process) is trained with
//! [`t4_rl::train_grpo`] against a frozen reference: prompts get groups
//! of sampled completions, the reward is the fraction of completion
//! tokens in the upper half of the vocab, and the group-relative
//! advantage pushes the policy upward. The run prints mean reward, KL
//! and loss per iteration.

use t4_core::{DType, Shape};
use t4_models::{Architecture, CausalLM, LlamaCausalLM, ModelConfig};
use t4_rl::rng::SplitMix64;
use t4_rl::{freeze, train_grpo, GrpoConfig};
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
    let policy = CausalLM::Llama(LlamaCausalLM::new(&cfg, 11, DType::F64)?);
    let reference = CausalLM::Llama(LlamaCausalLM::new(&cfg, 11, DType::F64)?);
    freeze(&reference);

    // Two prompts; the reward prefers completion tokens >= 32.
    let mut rng = SplitMix64::new(3);
    let mut prompts = Vec::new();
    for _ in 0..2 {
        prompts.push(Tensor::from_f64s(
            (0..3).map(|_| (rng.next_u64() % 64) as f64).collect(),
            Shape::new(vec![1, 3])?,
            DType::I64,
        )?);
    }
    let reward_fn = |seq: &Tensor| -> Vec<f64> {
        let (b, s) = (seq.dims()[0], seq.dims()[1]);
        let v = seq.to_f64s();
        (0..b)
            .map(|i| {
                let comp = &v[i * s + 3..(i + 1) * s];
                comp.iter().filter(|&&t| t >= 32.0).count() as f64 / comp.len() as f64
            })
            .collect()
    };

    println!("== GRPO on a synthetic reward (Phase 10) ==");
    println!("groups of 4 completions per prompt, 6 iterations");
    let run = train_grpo(
        &policy,
        &reference,
        &prompts,
        &reward_fn,
        &GrpoConfig {
            iterations: 6,
            group_size: 4,
            completion_len: 5,
            temperature: 1.2,
            beta: 0.1,
            normalize_by_std: true,
            learning_rate: 2e-3,
            warmup_steps: 0,
            max_grad_norm: Some(1.0),
            seed: 7,
        },
    )?;
    for (i, r) in run.mean_rewards.iter().enumerate() {
        println!(
            "iter {i}: mean reward {r:.3}  kl {:.4}  loss {:.4}",
            run.mean_kl[i], run.losses[i]
        );
    }
    println!(
        "reward rose: {:.3} → {:.3}",
        run.mean_rewards[0],
        run.mean_rewards.last().unwrap()
    );
    Ok(())
}
