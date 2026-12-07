//! Phase 10 example — PPO (actor + critic) on a synthetic reward.
//!
//! A tiny Llama-family actor and a critic ([`t4_rl::RewardModel`], a
//! separate LM with a value head) train with [`t4_rl::train_ppo`]:
//! rollouts sampled from the actor, GAE(λ) advantages from the critic's
//! values, the clipped surrogate + value loss updating both networks. The
//! run prints mean reward, approx-KL and clip fraction per iteration.

use t4_core::{DType, Shape};
use t4_models::{Architecture, CausalLM, LlamaCausalLM, ModelConfig};
use t4_rl::rng::SplitMix64;
use t4_rl::{train_ppo, PpoConfig, RewardModel};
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
    let actor = CausalLM::Llama(LlamaCausalLM::new(&cfg, 17, DType::F64)?);
    let critic_lm = CausalLM::Llama(LlamaCausalLM::new(&cfg, 19, DType::F64)?);
    let critic = RewardModel::new(critic_lm, 23, DType::F64)?;

    // Prompts; the reward prefers completion tokens >= 32.
    let mut rng = SplitMix64::new(5);
    let mut prompts = Vec::new();
    for _ in 0..2 {
        prompts.push(Tensor::from_f64s(
            (0..6).map(|_| (rng.next_u64() % 64) as f64).collect(),
            Shape::new(vec![2, 3])?,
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

    println!("== PPO on a synthetic reward (Phase 10) ==");
    println!("2 prompt batches × 2 rows, clip 0.2, GAE λ = 0.95");
    let run = train_ppo(
        &actor,
        &critic,
        &prompts,
        &reward_fn,
        &PpoConfig {
            iterations: 8,
            ppo_epochs: 2,
            completion_len: 5,
            temperature: 1.0,
            clip_eps: 0.2,
            vf_coef: 0.5,
            ent_coef: 0.0,
            gamma: 1.0,
            lam: 0.95,
            learning_rate: 5e-3,
            max_grad_norm: Some(1.0),
            seed: 11,
        },
    )?;
    for (i, r) in run.mean_rewards.iter().enumerate() {
        println!(
            "iter {i}: mean reward {r:.3}  approx-kl {:.4}  clip-frac {:.3}",
            run.approx_kls[i], run.clip_fractions[i]
        );
    }
    println!(
        "reward rose: {:.3} → {:.3}",
        run.mean_rewards[0],
        run.mean_rewards.last().unwrap()
    );
    Ok(())
}
