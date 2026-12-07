//! GRPO — Group Relative Policy Optimization (Phase 10).
//!
//! The DeepSeekMath line of work: prompts sampled into **groups** of G
//! completions; the group's own reward statistics become the advantage
//! — no value network anywhere:
//!
//! ```text
//! Â_i = (r_i − mean(r_group)) / (std(r_group) + ε)
//! L    = −E[ Â_i · log π(y_i|x_i) ] + β · E[ KL(π_θ ‖ π_ref) ]
//! ```
//!
//! (the std normalization is optional — [`GrpoConfig::normalize_by_std`];
//! the paper normalizes, some implementations only center).
//!
//! The KL uses the **k3 low-variance unbiased estimator** — per token,
//! `e^{Δ} − Δ − 1` with `Δ = log π_ref − log π_θ` — computed on
//! **detached** log-probs (the estimator carries no gradient, the same
//! choice TRL makes; the gradient path is the `-Â·log π` term alone).

use serde::{Deserialize, Serialize};

use t4_autograd::ops as aops;
use t4_autograd::{clip_grad_norm, Var};
use t4_core::{Error, Result, Shape};
use t4_optim::{AdamW, Optimizer};
use t4_tensor::Tensor;
use t4_trainer::LrScheduler;

use t4_models::CausalLM;

use crate::dpo::{completion_mask, masked_sequence_logprob};
use crate::sampling::sample;

/// Group advantages: centered by the group's mean, optionally scaled by
/// its std (`Â = (r − mean) / (std + eps)`). A constant group (std = 0)
/// with normalization on returns zeros honestly (no fake signal).
pub fn group_advantages(rewards: &[f64], normalize_by_std: bool, eps: f64) -> Vec<f64> {
    if rewards.is_empty() {
        return Vec::new();
    }
    let n = rewards.len() as f64;
    let mean: f64 = rewards.iter().sum::<f64>() / n;
    if !normalize_by_std {
        return rewards.iter().map(|&r| r - mean).collect();
    }
    let var: f64 = rewards
        .iter()
        .map(|&r| (r - mean) * (r - mean))
        .sum::<f64>()
        / n;
    let std = var.sqrt();
    rewards
        .iter()
        .map(|&r| {
            if std <= eps {
                0.0 // constant group: no signal, honestly
            } else {
                (r - mean) / (std + eps)
            }
        })
        .collect()
}

/// The GRPO loss over one group-batch: `logprobs [N]` (per-sequence
/// completion log-probabilities under the current policy — a Var),
/// `advantages [N]` (constants), `ref_logprobs [N]` (constants — the
/// frozen reference's completion log-probs), `beta` the KL weight, and
/// `tokens_per_seq` (the completion length, for the per-token KL).
///
/// Returns the scalar loss:
/// `-mean(Â·logπ) + β·mean(k3_kl)` with the per-sequence k3 KL summed
/// over its completion tokens. The advantage and KL are constants — the
/// only gradient path is `-Â·log π` (the estimator is detached, the
/// documented choice).
pub fn grpo_loss(
    logprobs: &Var,
    advantages: &[f64],
    ref_logprobs: &[f64],
    beta: f64,
) -> Result<Var> {
    let n = logprobs.numel();
    if logprobs.dims().len() != 1 || advantages.len() != n || ref_logprobs.len() != n {
        return Err(Error::InvalidArgument(format!(
            "grpo_loss: logprobs [N], advantages [N] and ref_logprobs [N] must match, got {} / {} / {}",
            n, advantages.len(), ref_logprobs.len()
        )));
    }
    if !(beta.is_finite() && beta >= 0.0) {
        return Err(Error::InvalidArgument(format!(
            "grpo_loss: beta must be >= 0, got {beta}"
        )));
    }
    // -mean(Â · log π)
    let adv_t = Tensor::from_f64s(advantages.to_vec(), Shape::new(vec![n])?, logprobs.dtype())?;
    let adv_var = Var::from_tensor(adv_t, false);
    let pg = aops::mul(logprobs, &adv_var)?;
    let pg_mean = aops::mean_all(&pg)?;
    let neg_pg = aops::neg(&pg_mean)?;
    if beta == 0.0 {
        return Ok(neg_pg);
    }
    // k3 KL per sequence: e^Δ − Δ − 1 with Δ = ref − pol (detached).
    let pol_vals = logprobs.data().to_f64s();
    let kl: Vec<f64> = (0..n)
        .map(|i| {
            let delta = ref_logprobs[i] - pol_vals[i];
            delta.exp() - delta - 1.0
        })
        .collect();
    let kl_t = Tensor::from_f64s(kl, Shape::new(vec![n])?, logprobs.dtype())?;
    let kl_var = Var::from_tensor(kl_t, false);
    let kl_mean = aops::mean_all(&kl_var)?;
    let weighted = aops::mul_scalar(&kl_mean, beta)?;
    aops::add(&neg_pg, &weighted)
}

/// GRPO training configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrpoConfig {
    /// Sampling iterations (prompt groups) over the prompt set.
    pub iterations: usize,
    /// Group size G — completions per prompt per iteration.
    pub group_size: usize,
    /// Completion length (tokens) to sample.
    pub completion_len: usize,
    /// Sampling temperature.
    pub temperature: f64,
    /// β — the reference-KL weight.
    pub beta: f64,
    /// Divide by group std (the GRPO paper) or only center.
    #[serde(default = "default_true")]
    pub normalize_by_std: bool,
    pub learning_rate: f64,
    pub warmup_steps: usize,
    pub max_grad_norm: Option<f64>,
    /// Data-ordering / sampling seed (deterministic rollouts).
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_true() -> bool {
    true
}
fn default_seed() -> u64 {
    42
}

impl Default for GrpoConfig {
    fn default() -> Self {
        GrpoConfig {
            iterations: 4,
            group_size: 4,
            completion_len: 4,
            temperature: 1.0,
            beta: 0.05,
            normalize_by_std: true,
            learning_rate: 1e-3,
            warmup_steps: 0,
            max_grad_norm: Some(1.0),
            seed: 42,
        }
    }
}

/// What one `train_grpo` call did.
#[derive(Debug, Clone)]
pub struct GrpoRun {
    /// Mean sampled reward per iteration (across all groups).
    pub mean_rewards: Vec<f64>,
    /// Mean per-sequence k3 KL to the reference per iteration.
    pub mean_kl: Vec<f64>,
    /// The loss per iteration.
    pub losses: Vec<f64>,
}

/// Train `model` with GRPO against a frozen `reference` on a prompt
/// set, with `reward_fn` scoring full `[B, S0+C]` sequences (returns
/// one f64 per row — sequence-level rewards; per-token dense rewards
/// are a signature away, not implemented).
///
/// Each iteration: every prompt is repeated `group_size` times and the
/// policy samples one batch of completions (one `sample` call per
/// group, one deterministic seed per iteration × prompt); rewards →
/// group advantages; the differentiable completion log-probs are
/// recomputed under the current policy in the same pass; one AdamW
/// step covers the whole prompt set (the per-group losses averaged).
pub fn train_grpo(
    model: &CausalLM,
    reference: &CausalLM,
    prompts: &[Tensor],
    reward_fn: &dyn Fn(&Tensor) -> Vec<f64>,
    config: &GrpoConfig,
) -> Result<GrpoRun> {
    if prompts.is_empty() {
        return Err(Error::InvalidArgument("train_grpo: no prompts".into()));
    }
    if config.group_size < 2 {
        return Err(Error::InvalidArgument(format!(
            "train_grpo: group_size must be >= 2 for group statistics, got {}",
            config.group_size
        )));
    }
    if config.completion_len == 0 {
        return Err(Error::InvalidArgument(
            "train_grpo: completion_len must be >= 1".into(),
        ));
    }
    for (name, w) in reference.named_parameters() {
        if w.requires_grad() {
            return Err(Error::InvalidArgument(format!(
                "train_grpo: reference parameter {name} still requires grad — freeze the \
                 reference first (t4_rl::freeze)"
            )));
        }
    }
    let params: Vec<Var> = model
        .named_parameters()
        .iter()
        .map(|(_, w)| w.clone())
        .collect();
    let param_refs: Vec<&Var> = params.iter().collect();
    let mut opt = AdamW::new(config.learning_rate, 0.9, 0.999, 1e-8, 0.01);
    let sched = LrScheduler::new(
        t4_trainer::LrSchedule::LinearWarmup,
        config.learning_rate,
        config.warmup_steps,
        config.iterations.max(1),
    )?;

    let mut mean_rewards = Vec::new();
    let mut mean_kl = Vec::new();
    let mut losses = Vec::new();
    for it in 0..config.iterations {
        let mut group_losses: Vec<Var> = Vec::new();
        let mut rewards_all: Vec<f64> = Vec::new();
        let mut pol_vals: Vec<f64> = Vec::new();
        let mut ref_vals: Vec<f64> = Vec::new();
        // --- rollouts + the differentiable policy log-probs, one pass ---
        for (pi, prompt) in prompts.iter().enumerate() {
            if prompt.shape().rank() != 2 || prompt.dims()[0] != 1 {
                return Err(Error::InvalidArgument(format!(
                    "train_grpo: prompt {pi} must be [1, seq], got {:?}",
                    prompt.dims()
                )));
            }
            let group_prompt = prompt.repeat_axis(0, config.group_size)?; // [G, S0]
            let seed = config
                .seed
                .wrapping_add((it as u64) * 1_000_003)
                .wrapping_add((pi as u64) * 31);
            let sampled = sample(
                model,
                &group_prompt,
                config.completion_len,
                config.temperature,
                seed,
            )?;
            // rewards on the full sequences
            let rewards = reward_fn(&sampled.tokens);
            if rewards.len() != config.group_size {
                return Err(Error::InvalidArgument(format!(
                    "train_grpo: reward_fn returned {} rewards for a group of {}",
                    rewards.len(),
                    config.group_size
                )));
            }
            let advs = group_advantages(&rewards, config.normalize_by_std, 1e-4);
            let mask = completion_mask(
                config.group_size,
                prompt.dims()[1],
                sampled.tokens.dims()[1],
            )?;
            // differentiable completion log-probs under the current policy
            let lp_pol =
                masked_sequence_logprob(&model.forward(&sampled.tokens)?, &sampled.tokens, &mask)?; // [G]
                                                                                                    // frozen reference's, values only
            let lp_ref = masked_sequence_logprob(
                &reference.forward(&sampled.tokens)?,
                &sampled.tokens,
                &mask,
            )?;
            rewards_all.extend(rewards);
            pol_vals.extend(lp_pol.data().to_f64s());
            ref_vals.extend(lp_ref.data().to_f64s());
            group_losses.push(grpo_loss(
                &lp_pol,
                &advs,
                lp_ref.data().to_f64s().as_slice(),
                config.beta,
            )?);
        }
        // --- one optimizer step over the whole prompt set ---
        for p in &params {
            p.zero_grad();
        }
        let mut total = group_losses
            .pop()
            .ok_or_else(|| Error::InvalidArgument("train_grpo: no groups".into()))?;
        for part in group_losses.iter() {
            total = aops::add(&total, part)?;
        }
        let loss = aops::div_scalar(&total, prompts.len() as f64)?;
        // k3 KL on the recorded values (detached estimator)
        let kl: f64 = (0..ref_vals.len())
            .map(|i| {
                let delta = ref_vals[i] - pol_vals[i];
                delta.exp() - delta - 1.0
            })
            .sum::<f64>()
            / ref_vals.len().max(1) as f64;
        let l = loss.data().item_f64()?;
        loss.backward()?;
        if let Some(max) = config.max_grad_norm {
            clip_grad_norm(&param_refs, max)?;
        }
        opt.set_lr(sched.lr_for_update(it));
        opt.step(&param_refs)?;
        mean_rewards.push(rewards_all.iter().sum::<f64>() / rewards_all.len() as f64);
        mean_kl.push(kl);
        losses.push(l);
    }
    Ok(GrpoRun {
        mean_rewards,
        mean_kl,
        losses,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::freeze;
    use crate::rng::SplitMix64;
    use t4_models::{Architecture, GptCausalLM, ModelConfig};

    fn toy_lm(seed: u64) -> CausalLM {
        let cfg = ModelConfig {
            architecture: Architecture::Gpt,
            hidden_size: 12,
            num_hidden_layers: 2,
            num_attention_heads: 3,
            num_key_value_heads: None,
            intermediate_size: 24,
            vocab_size: 16,
            max_position_embeddings: 32,
            rms_norm_eps: 1e-6,
            rope_theta: None,
            head_dim_override: None,
            tie_word_embeddings: true,
            sliding_window: None,
            layer_norm_eps: Some(1e-5),
        };
        CausalLM::Gpt(GptCausalLM::new(&cfg, seed, t4_core::DType::F64).unwrap())
    }

    fn prompt(seed: u64) -> Tensor {
        let mut rng = SplitMix64::new(seed);
        Tensor::from_f64s(
            (0..3).map(|_| (rng.next_u64() % 16) as f64).collect(),
            Shape::new(vec![1, 3]).unwrap(),
            t4_core::DType::I64,
        )
        .unwrap()
    }

    #[test]
    fn group_advantages_center_and_scale() {
        // (r − mean)/std for [1, 3]: mean 2, std sqrt(2)... population std.
        let a = group_advantages(&[1.0, 3.0], true, 1e-8);
        let mean = 2.0;
        let var: f64 = ((1.0f64 - 2.0).powi(2) + (3.0f64 - 2.0).powi(2)) / 2.0;
        let std = var.sqrt();
        for (got, &r) in a.iter().zip([1.0, 3.0].iter()) {
            assert!((got - (r - mean) / std).abs() < 1e-6); // std + eps in the impl
        }
        // center-only: r − mean
        let b = group_advantages(&[1.0, 3.0], false, 1e-8);
        assert_eq!(b, vec![-1.0, 1.0]);
        // constant group → zeros under std mode (honest), r−mean=0 anyway
        let c = group_advantages(&[2.0, 2.0], true, 1e-4);
        assert_eq!(c, vec![0.0, 0.0]);
        // empty ok
        assert!(group_advantages(&[], true, 1e-4).is_empty());
        // sums to zero in center mode (the sanity of advantage centering)
        let d = group_advantages(&[5.0, 1.0, 3.0], false, 1e-8);
        assert!(d.iter().sum::<f64>().abs() < 1e-12);
    }

    #[test]
    fn grpo_loss_hand_computed() {
        // logprobs [1.0, 0.5], adv [1.0, -1.0], refs [0.8, 0.9], β=0:
        // loss = -mean([1.0, -0.5]) = -0.25.
        let lp = Var::from_tensor(
            Tensor::from_f64s(
                vec![1.0, 0.5],
                Shape::new(vec![2]).unwrap(),
                t4_core::DType::F64,
            )
            .unwrap(),
            false,
        );
        let loss = grpo_loss(&lp, &[1.0, -1.0], &[0.8, 0.9], 0.0).unwrap();
        assert!((loss.data().item_f64().unwrap() - (-0.25)).abs() < 1e-12);
        // with β: k3(Δ = 0.8−1.0 = −0.2) = e^{−0.2} + 0.2 − 1; likewise
        // Δ = 0.4. loss = −0.25 + β·mean(k3).
        let k3 = |d: f64| d.exp() - d - 1.0;
        let want = -0.25 + 0.1 * (k3(-0.2) + k3(0.4)) / 2.0;
        let loss = grpo_loss(&lp, &[1.0, -1.0], &[0.8, 0.9], 0.1).unwrap();
        assert!((loss.data().item_f64().unwrap() - want).abs() < 1e-12);
        // guards
        assert!(grpo_loss(&lp, &[1.0], &[0.8], 0.0).is_err());
        assert!(grpo_loss(&lp, &[1.0, -1.0], &[0.8], 0.0).is_err());
        assert!(grpo_loss(&lp, &[1.0, -1.0], &[0.8, 0.9], -1.0).is_err());
    }

    #[test]
    fn grpo_loss_gradient_flows_to_logprobs() {
        // With a *differentiable* lp the loss's gradient on lp is -adv
        // (β=0): check against the hand value.
        let lp = Var::from_tensor(
            Tensor::from_f64s(
                vec![0.3, -0.2],
                Shape::new(vec![2]).unwrap(),
                t4_core::DType::F64,
            )
            .unwrap(),
            true,
        );
        let advs = [0.5, -1.5];
        let loss = grpo_loss(&lp, &advs, &[0.0, 0.0], 0.0).unwrap();
        loss.backward().unwrap();
        let g = lp.grad().unwrap().to_f64s();
        // d/d lp_i of -mean(adv·lp) = -adv_i / N
        assert!((g[0] - (-advs[0] / 2.0)).abs() < 1e-12);
        assert!((g[1] - (-advs[1] / 2.0)).abs() < 1e-12);
    }

    #[test]
    fn train_grpo_improves_mean_reward() {
        // Synthetic env: reward = fraction of completion tokens ≥ 8.
        // GRPO should push the policy toward high-id completions.
        let model = toy_lm(51);
        let reference = toy_lm(51);
        freeze(&reference);
        let prompts = vec![prompt(1), prompt(2)];
        let reward_fn = |seq: &Tensor| -> Vec<f64> {
            let (b, s) = (seq.dims()[0], seq.dims()[1]);
            let v = seq.to_f64s();
            (0..b)
                .map(|i| {
                    let comp = &v[i * s + 3..(i + 1) * s]; // completion len 5
                    comp.iter().filter(|&&t| t >= 8.0).count() as f64 / comp.len() as f64
                })
                .collect()
        };
        let cfg = GrpoConfig {
            iterations: 5,
            group_size: 4,
            completion_len: 5,
            temperature: 1.2,
            beta: 0.01,
            normalize_by_std: true,
            learning_rate: 4e-3,
            warmup_steps: 0,
            max_grad_norm: Some(1.0),
            seed: 7,
        };
        let run = train_grpo(&model, &reference, &prompts, &reward_fn, &cfg).unwrap();
        assert_eq!(run.mean_rewards.len(), 5);
        assert_eq!(run.losses.len(), 5);
        assert!(
            *run.mean_rewards.last().unwrap() > run.mean_rewards[0],
            "GRPO reward did not improve: {:?}",
            run.mean_rewards
        );
        // unfrozen reference refused
        let unfrozen = toy_lm(51);
        assert!(train_grpo(&model, &unfrozen, &prompts, &reward_fn, &cfg).is_err());
        // group_size 1 refused
        let mut cfg1 = cfg.clone();
        cfg1.group_size = 1;
        assert!(train_grpo(&model, &reference, &prompts, &reward_fn, &cfg1).is_err());
    }
}
