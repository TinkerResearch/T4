//! PPO — Proximal Policy Optimization for causal LMs (Phase 10): the
//! classic actor-critic RLHF loop, end to end.
//!
//! One iteration = one **rollout** phase + several **update** epochs:
//!
//! * **Rollout** ([`rollouts_with_values`]): the actor samples
//!   completions for each prompt batch (recording every token's
//!   log-probability — the "old" policy), the critic scores every
//!   state (token-level values), the reward function scores whole
//!   sequences (terminal reward — sequence-level, spread onto the last
//!   step), and GAE(λ) turns them into advantages and returns.
//! * **Update** ([`ppo_loss`]): the clipped surrogate
//!   `min(r·Â, clamp(r, 1−ε, 1+ε)·Â)` over recomputed ratios
//!   `r = exp(log π_θ − log π_old)`, plus the value loss
//!   `0.5·(V − R)²` and an entropy bonus — one backward through both
//!   the actor and the critic, two AdamW optimizers.
//!
//! The elementwise `min` is composed from checked primitives —
//! `min(a, b) = (a + b − |a − b|) / 2` — so the surrogate's gradient
//! inherits `abs`'s verified subgradient (zero exactly where the two
//! branches cross). The entropy is `-Σ p log p` from the softmax /
//! log-softmax pair, differentiable through the logits.

use serde::{Deserialize, Serialize};

use t4_autograd::nn as ann;
use t4_autograd::ops as aops;
use t4_autograd::{clip_grad_norm, Var};
use t4_core::{Error, Result, Shape};
use t4_optim::{AdamW, Optimizer};
use t4_tensor::Tensor;

use t4_models::CausalLM;

use crate::reward::RewardModel;
use crate::sampling::sample;

/// GAE(λ) over one trajectory: `rewards` and `values` per step
/// (terminal bootstrap `V_T = 0` — the episode ends with the
/// completion). Returns `(advantages, returns)`.
///
/// ```text
/// δ_t = r_t + γ·V_{t+1} − V_t        A_t = δ_t + γλ·A_{t+1}
/// R_t = A_t + V_t
/// ```
pub fn gae(rewards: &[f64], values: &[f64], gamma: f64, lam: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    if rewards.len() != values.len() {
        return Err(Error::InvalidArgument(format!(
            "gae: rewards and values must align, got {} vs {}",
            rewards.len(),
            values.len()
        )));
    }
    if !(gamma.is_finite() && (0.0..=1.0).contains(&gamma)) {
        return Err(Error::InvalidArgument(format!(
            "gae: gamma must be in [0, 1], got {gamma}"
        )));
    }
    if !(lam.is_finite() && (0.0..=1.0).contains(&lam)) {
        return Err(Error::InvalidArgument(format!(
            "gae: lambda must be in [0, 1], got {lam}"
        )));
    }
    let t = rewards.len();
    let mut adv = vec![0.0f64; t];
    let mut next_adv = 0.0f64;
    let mut next_value = 0.0f64; // terminal bootstrap
    for i in (0..t).rev() {
        let delta = rewards[i] + gamma * next_value - values[i];
        adv[i] = delta + gamma * lam * next_adv;
        next_adv = adv[i];
        next_value = values[i];
    }
    let ret: Vec<f64> = adv
        .iter()
        .zip(values.iter())
        .map(|(&a, &v)| a + v)
        .collect();
    Ok((adv, ret))
}

/// One sampled batch with everything PPO's update needs.
#[derive(Debug, Clone)]
pub struct Rollout {
    /// The full `[B, S0+C]` sequences (prompt + sampled completion).
    pub tokens: Tensor,
    /// The prompt length `S0`.
    pub prompt_len: usize,
    /// The completion length `C`.
    pub completion_len: usize,
    /// The policy's log-probs at sampling time (the "old" policy),
    /// per row per completion token — constants now.
    pub old_logprobs: Vec<Vec<f64>>,
    /// The critic's state values (at every completion-choosing state),
    /// per row per token — recorded at rollout time (the update
    /// recomputes them differentiably).
    pub values: Vec<Vec<f64>>,
    /// Dense per-token rewards (terminal reward on the last step).
    pub rewards: Vec<Vec<f64>>,
    /// GAE(λ) advantages per token.
    pub advantages: Vec<Vec<f64>>,
    /// GAE(λ) returns (value targets) per token.
    pub returns: Vec<Vec<f64>>,
}

/// A set of rollouts (one per prompt batch) plus its statistics.
#[derive(Debug, Clone)]
pub struct RolloutBatch {
    pub rollouts: Vec<Rollout>,
}

impl RolloutBatch {
    /// Mean sequence reward across every rollout row.
    pub fn mean_reward(&self) -> f64 {
        let mut sum = 0.0;
        let mut n = 0usize;
        for r in &self.rollouts {
            for row in &r.rewards {
                sum += row.iter().sum::<f64>();
                n += 1;
            }
        }
        if n == 0 {
            0.0
        } else {
            sum / n as f64
        }
    }
}

/// Sample completions from `actor` for each prompt batch, score them
/// with `reward_fn` (sequence-level, `Vec<f64>` of length B — the
/// terminal reward), value them with `critic`, and turn the three into
/// GAE(λ) advantages/returns. Deterministic per `seed`.
#[allow(clippy::too_many_arguments)] // the rollout API surface (stable public API)
pub fn rollouts_with_values(
    actor: &CausalLM,
    critic: &RewardModel,
    prompts: &[Tensor],
    completion_len: usize,
    temperature: f64,
    seed: u64,
    reward_fn: &dyn Fn(&Tensor) -> Vec<f64>,
    gamma: f64,
    lam: f64,
) -> Result<RolloutBatch> {
    if prompts.is_empty() {
        return Err(Error::InvalidArgument(
            "rollouts_with_values: no prompt batches".into(),
        ));
    }
    if completion_len == 0 {
        return Err(Error::InvalidArgument(
            "rollouts_with_values: completion_len must be >= 1".into(),
        ));
    }
    let mut rollouts = Vec::new();
    for (pi, prompt) in prompts.iter().enumerate() {
        if prompt.shape().rank() != 2 {
            return Err(Error::InvalidArgument(format!(
                "rollouts_with_values: prompt {pi} must be [batch, seq], got {:?}",
                prompt.dims()
            )));
        }
        let (b, s0) = (prompt.dims()[0], prompt.dims()[1]);
        let sampled = sample(
            actor,
            prompt,
            completion_len,
            temperature,
            seed.wrapping_add((pi as u64) * 131),
        )?;
        let tokens = sampled.tokens; // [B, S0+C]
                                     // rewards: sequence-level → dense terminal
        let seq_rewards = reward_fn(&tokens);
        if seq_rewards.len() != b {
            return Err(Error::InvalidArgument(format!(
                "rollouts_with_values: reward_fn returned {} rewards for a batch of {b}",
                seq_rewards.len()
            )));
        }
        let mut rewards = vec![vec![0.0f64; completion_len]; b];
        for (row, &r) in rewards.iter_mut().zip(seq_rewards.iter()) {
            row[completion_len - 1] = r;
        }
        // critic values at the completion-choosing states (positions
        // S0-1 .. S0+C-2 → C states), recorded (not differentiable here).
        let hidden = critic.lm.forward_hidden(&tokens)?; // [B, S, H]
        let v = critic.head.forward(&hidden)?; // [B, S]
        let vv = v.data().to_f64s();
        let mut values = vec![vec![0.0f64; completion_len]; b];
        for bi in 0..b {
            for j in 0..completion_len {
                values[bi][j] = vv[bi * (s0 + completion_len) + (s0 - 1 + j)];
            }
        }
        // GAE per row
        let mut advantages = Vec::with_capacity(b);
        let mut returns = Vec::with_capacity(b);
        for bi in 0..b {
            let (adv, ret) = gae(&rewards[bi], &values[bi], gamma, lam)?;
            advantages.push(adv);
            returns.push(ret);
        }
        rollouts.push(Rollout {
            tokens,
            prompt_len: s0,
            completion_len,
            old_logprobs: sampled.logprobs,
            values,
            rewards,
            advantages,
            returns,
        });
    }
    Ok(RolloutBatch { rollouts })
}

/// The PPO update objective over one rollout: recomputes the policy's
/// completion log-probs (differentiable through `logits`), the ratio
/// to the old policy, the clipped surrogate, the critic's value loss
/// (differentiable through `values`), and the entropy bonus.
///
/// * `logits` — the actor's forward over `rollout.tokens` `[B, S, V]`;
/// * `values` — the critic's token-level values `[B, S]` over the same
///   tokens (only the completion-choosing states are read);
/// * `clip_eps` — the PPO clip ε; `vf_coef` / `ent_coef` — the value
///   and entropy weights.
///
/// Returns `(loss_var, clip_fraction, approx_kl, entropy_mean)` — the
/// last three are the standard PPO diagnostics.
pub fn ppo_loss(
    logits: &Var,
    values: &Var,
    rollout: &Rollout,
    clip_eps: f64,
    vf_coef: f64,
    ent_coef: f64,
) -> Result<(Var, f64, f64, f64)> {
    if !(clip_eps.is_finite() && clip_eps > 0.0) {
        return Err(Error::InvalidArgument(format!(
            "ppo_loss: clip_eps must be > 0, got {clip_eps}"
        )));
    }
    if !(vf_coef.is_finite() && vf_coef >= 0.0) || !(ent_coef.is_finite() && ent_coef >= 0.0) {
        return Err(Error::InvalidArgument(format!(
            "ppo_loss: vf_coef and ent_coef must be >= 0, got {vf_coef} / {ent_coef}"
        )));
    }
    let tokens = &rollout.tokens;
    let (b, s) = (tokens.dims()[0], tokens.dims()[1]);
    let (p, c) = (rollout.prompt_len, rollout.completion_len);
    let ld = logits.dims();
    if ld.len() != 3 || ld[0] != b || ld[1] != s {
        return Err(Error::ShapeMismatch {
            expected: vec![b, s, 1],
            actual: ld,
            context: "ppo_loss: logits must be [batch, seq, vocab] of the rollout".into(),
        });
    }
    if values.dims() != vec![b, s] {
        return Err(Error::ShapeMismatch {
            expected: vec![b, s],
            actual: values.dims().to_vec(),
            context: "ppo_loss: values must be [batch, seq]".into(),
        });
    }
    if rollout.old_logprobs.len() != b || rollout.advantages.len() != b {
        return Err(Error::InvalidArgument(
            "ppo_loss: rollout stats must cover every batch row".into(),
        ));
    }
    // ---- policy log-probs over the completion tokens ----
    let shifted_logits = aops::narrow(logits, 1, p - 1, c)?; // [B, C, V]
    let targets = tokens.slice(1, p, p + c)?; // [B, C]
    let lp = ann::gather_log_softmax(&shifted_logits, &targets)?; // [B, C]
                                                                  // old log-probs as constants
    let mut flat_old = Vec::with_capacity(b * c);
    for row in rollout.old_logprobs.iter() {
        flat_old.extend(row.iter().copied());
    }
    let old_var = Var::from_tensor(
        Tensor::from_f64s(flat_old.clone(), Shape::new(vec![b, c])?, logits.dtype())?,
        false,
    );
    // ratio = exp(lp − old)
    let diff = aops::sub(&lp, &old_var)?;
    let ratio = aops::exp(&diff)?;
    // advantages as constants
    let mut flat_adv = Vec::with_capacity(b * c);
    let mut flat_ret = Vec::with_capacity(b * c);
    for row in rollout.advantages.iter() {
        flat_adv.extend(row.iter().copied());
    }
    for row in rollout.returns.iter() {
        flat_ret.extend(row.iter().copied());
    }
    let adv_var = Var::from_tensor(
        Tensor::from_f64s(flat_adv, Shape::new(vec![b, c])?, logits.dtype())?,
        false,
    );
    // surrogate terms + the clipped twin
    let s1 = aops::mul(&ratio, &adv_var)?;
    let clipped = aops::clamp(&ratio, 1.0 - clip_eps, 1.0 + clip_eps)?;
    let s2 = aops::mul(&clipped, &adv_var)?;
    // min(a, b) = (a + b − |a − b|) / 2 — from the checked primitives
    let amb = aops::sub(&s1, &s2)?;
    let abs_diff = aops::abs(&amb)?;
    let sum = aops::add(&s1, &s2)?;
    let min_surr = aops::sub(&sum, &abs_diff)?;
    let min_surr = aops::div_scalar(&min_surr, 2.0)?;
    let pol_gain = aops::mean_all(&min_surr)?; // maximize
                                               // ---- value loss over the completion-choosing states ----
    let v_states = aops::narrow(values, 1, p - 1, c)?; // [B, C]
    let ret_var = Var::from_tensor(
        Tensor::from_f64s(flat_ret, Shape::new(vec![b, c])?, logits.dtype())?,
        false,
    );
    let vdiff = aops::sub(&v_states, &ret_var)?;
    let vdiff2 = aops::mul(&vdiff, &vdiff)?;
    let value_loss = aops::mean_all(&vdiff2)?; // mean squared
                                               // ---- entropy over the completion prediction rows ----
    let p_dist = aops::softmax(&shifted_logits)?; // [B, C, V]
    let logp = aops::log_softmax(&shifted_logits)?; // [B, C, V]
    let prod = aops::mul(&p_dist, &logp)?;
    let neg_prod = aops::neg(&prod)?;
    let ent_per = aops::sum_axis(&neg_prod, 2, false)?; // [B, C]
    let entropy = aops::mean_all(&ent_per)?;
    // ---- total ----
    let mut loss = aops::neg(&pol_gain)?;
    if vf_coef != 0.0 {
        let vl = aops::mul_scalar(&value_loss, vf_coef)?;
        loss = aops::add(&loss, &vl)?;
    }
    if ent_coef != 0.0 {
        let e = aops::mul_scalar(&entropy, ent_coef)?;
        loss = aops::sub(&loss, &e)?;
    }
    // diagnostics (constants)
    let rv = ratio.data().to_f64s();
    let clipped_count = rv
        .iter()
        .filter(|&&r| r < 1.0 - clip_eps || r > 1.0 + clip_eps)
        .count();
    let clip_fraction = clipped_count as f64 / (b * c).max(1) as f64;
    let lpv = lp.data().to_f64s();
    let approx_kl: f64 = lpv
        .iter()
        .zip(flat_old.iter())
        .map(|(&a, &o)| (a - o).abs())
        .sum::<f64>()
        / (b * c).max(1) as f64;
    let ent_mean = entropy.data().item_f64()?;
    Ok((loss, clip_fraction, approx_kl, ent_mean))
}

/// PPO training configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PpoConfig {
    /// Iterations of (rollout → epochs of updates).
    pub iterations: usize,
    /// Update epochs per rollout.
    pub ppo_epochs: usize,
    /// Completion length to sample.
    pub completion_len: usize,
    /// Sampling temperature (rollouts).
    pub temperature: f64,
    /// The clip ε.
    pub clip_eps: f64,
    /// Value-loss coefficient.
    pub vf_coef: f64,
    /// Entropy bonus coefficient.
    pub ent_coef: f64,
    /// GAE discount / lambda.
    pub gamma: f64,
    pub lam: f64,
    pub learning_rate: f64,
    pub max_grad_norm: Option<f64>,
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_seed() -> u64 {
    42
}

impl Default for PpoConfig {
    fn default() -> Self {
        PpoConfig {
            iterations: 4,
            ppo_epochs: 2,
            completion_len: 4,
            temperature: 1.0,
            clip_eps: 0.2,
            vf_coef: 0.5,
            ent_coef: 0.0,
            gamma: 1.0,
            lam: 0.95,
            learning_rate: 1e-3,
            max_grad_norm: Some(1.0),
            seed: 42,
        }
    }
}

/// What one `train_ppo` call did.
#[derive(Debug, Clone)]
pub struct PpoRun {
    /// Mean sequence reward per iteration (across all rollout rows).
    pub mean_rewards: Vec<f64>,
    /// Mean |Δlog π| (the PPO approx-KL to the old policy) per iteration.
    pub approx_kls: Vec<f64>,
    /// Mean clip fraction per iteration.
    pub clip_fractions: Vec<f64>,
}

/// Train `actor` with PPO using `critic` (a [`RewardModel`] — its LM is
/// the value network's backbone) on a prompt set with `reward_fn`
/// (sequence-level rewards), the classic two-optimizer loop: one
/// backward through the shared loss, one AdamW step over the actor's
/// parameters and one over the critic's (backbone + head).
pub fn train_ppo(
    actor: &CausalLM,
    critic: &RewardModel,
    prompts: &[Tensor],
    reward_fn: &dyn Fn(&Tensor) -> Vec<f64>,
    config: &PpoConfig,
) -> Result<PpoRun> {
    if prompts.is_empty() {
        return Err(Error::InvalidArgument("train_ppo: no prompts".into()));
    }
    if config.ppo_epochs == 0 {
        return Err(Error::InvalidArgument(
            "train_ppo: ppo_epochs must be >= 1".into(),
        ));
    }
    let actor_params: Vec<Var> = actor
        .named_parameters()
        .iter()
        .map(|(_, w)| w.clone())
        .collect();
    let actor_refs: Vec<&Var> = actor_params.iter().collect();
    let critic_params: Vec<Var> = critic
        .named_parameters()
        .iter()
        .map(|(_, w)| w.clone())
        .collect();
    let critic_refs: Vec<&Var> = critic_params.iter().collect();
    let mut actor_opt = AdamW::new(config.learning_rate, 0.9, 0.999, 1e-8, 0.01);
    let mut critic_opt = AdamW::new(config.learning_rate, 0.9, 0.999, 1e-8, 0.01);

    let mut mean_rewards = Vec::new();
    let mut approx_kls = Vec::new();
    let mut clip_fractions = Vec::new();
    for it in 0..config.iterations {
        // ---- rollout ----
        let batch = rollouts_with_values(
            actor,
            critic,
            prompts,
            config.completion_len,
            config.temperature,
            config.seed.wrapping_add((it as u64) * 1_000_003),
            reward_fn,
            config.gamma,
            config.lam,
        )?;
        mean_rewards.push(batch.mean_reward());
        // ---- epochs of updates over the recorded rollout ----
        let mut kl_sum = 0.0f64;
        let mut clip_sum = 0.0f64;
        let mut updates = 0usize;
        for _epoch in 0..config.ppo_epochs {
            for p in actor_params.iter().chain(critic_params.iter()) {
                p.zero_grad();
            }
            let mut first: Option<(f64, f64)> = None;
            for rollout in batch.rollouts.iter() {
                let logits = actor.forward(&rollout.tokens)?;
                let hidden = critic.lm.forward_hidden(&rollout.tokens)?;
                let values = critic.head.forward(&hidden)?; // [B, S]
                let (loss, cf, kl, _ent) = ppo_loss(
                    &logits,
                    &values,
                    rollout,
                    config.clip_eps,
                    config.vf_coef,
                    config.ent_coef,
                )?;
                kl_sum += kl;
                clip_sum += cf;
                updates += 1;
                if first.is_none() {
                    first = Some((cf, kl));
                }
                loss.backward()?;
                if let Some(max) = config.max_grad_norm {
                    clip_grad_norm(&actor_refs, max)?;
                    clip_grad_norm(&critic_refs, max)?;
                }
                actor_opt.step(&actor_refs)?;
                critic_opt.step(&critic_refs)?;
            }
        }
        let n = updates.max(1) as f64;
        approx_kls.push(kl_sum / n);
        clip_fractions.push(clip_sum / n);
    }
    Ok(PpoRun {
        mean_rewards,
        approx_kls,
        clip_fractions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dpo::{completion_mask, masked_sequence_logprob};
    use crate::rng::SplitMix64;
    use t4_core::DType;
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
        CausalLM::Gpt(GptCausalLM::new(&cfg, seed, DType::F64).unwrap())
    }

    fn prompt(seed: u64) -> Tensor {
        let mut rng = SplitMix64::new(seed);
        Tensor::from_f64s(
            (0..2 * 3).map(|_| (rng.next_u64() % 16) as f64).collect(),
            Shape::new(vec![2, 3]).unwrap(),
            DType::I64,
        )
        .unwrap()
    }

    #[test]
    fn gae_hand_computed() {
        // rewards [0, 0, 1], values [0.5, 0.5, 0.5], γ=1, λ=1:
        // δ_2 = 1 + 0 − 0.5 = 0.5, A_2 = 0.5
        // δ_1 = 0 + 0.5 − 0.5 = 0, A_1 = 0 + 1·0.5 = 0.5
        // δ_0 = 0 + 0.5 − 0.5 = 0, A_0 = 0 + 1·0.5 = 0.5
        // returns = A + V = [1.0, 1.0, 1.0]
        let (adv, ret) = gae(&[0.0, 0.0, 1.0], &[0.5, 0.5, 0.5], 1.0, 1.0).unwrap();
        assert_eq!(adv, vec![0.5, 0.5, 0.5]);
        assert_eq!(ret, vec![1.0, 1.0, 1.0]);
        // λ=0: A_t = δ_t only
        let (adv, _) = gae(&[0.0, 0.0, 1.0], &[0.5, 0.5, 0.5], 1.0, 0.0).unwrap();
        assert_eq!(adv, vec![0.0, 0.0, 0.5]);
        // γ=0: A_t = r_t − V_t (+ no bootstrap)
        let (adv, ret) = gae(&[0.0, 0.0, 1.0], &[0.5, 0.5, 0.5], 0.0, 0.5).unwrap();
        assert_eq!(adv, vec![-0.5, -0.5, 0.5]);
        assert_eq!(ret, vec![0.0, 0.0, 1.0]);
        // guards
        assert!(gae(&[0.0], &[0.5, 0.5], 1.0, 0.5).is_err());
        assert!(gae(&[0.0], &[0.5], 1.5, 0.5).is_err());
        assert!(gae(&[0.0], &[0.5], 1.0, 1.5).is_err());
    }

    #[test]
    fn ppo_loss_identity_at_old_policy() {
        // When the recomputed policy equals the old one, every ratio is
        // 1: the surrogate is mean(Â) and the clip never fires.
        // Build a rollout whose old_logprobs ARE the current policy's.
        let model = toy_lm(9);
        let tokens = prompt(9); // [2, 3]
        let c = 2; // "completion" of the last 2 tokens
        let mask = completion_mask(2, 1, 3).unwrap();
        let lp = masked_sequence_logprob(&model.forward(&tokens).unwrap(), &tokens, &mask).unwrap();
        let lpv = lp.data().to_f64s(); // [2] sums... need per-token for old
                                       // per-token old logprobs from the same forward:
        let logits = model.forward(&tokens).unwrap();
        let shifted = aops::narrow(&logits, 1, 0, 2).unwrap(); // [2, 2, V]
        let targets = tokens.slice(1, 1, 3).unwrap();
        let per_tok = ann::gather_log_softmax(&shifted, &targets).unwrap();
        let pv = per_tok.data().to_f64s(); // [2*2]
        let old: Vec<Vec<f64>> = (0..2).map(|i| pv[i * 2..(i + 1) * 2].to_vec()).collect();
        // values/advantages/returns hand-made: adv [1, -1]/row, ret 0.
        let values = vec![vec![0.1f64; c]; 2];
        let rewards = vec![vec![0.0f64; c]; 2];
        let adv = vec![vec![1.0, 1.0]; 2];
        let ret = vec![vec![0.0, 0.0]; 2];
        let rollout = Rollout {
            tokens: tokens.clone(),
            prompt_len: 1,
            completion_len: c,
            old_logprobs: old,
            values,
            rewards,
            advantages: adv,
            returns: ret,
        };
        // value Var from the model hidden (any Var) — use zeros.
        let vvar = Var::from_tensor(
            Tensor::from_f64s(
                vec![0.0f64; 2 * 3],
                Shape::new(vec![2, 3]).unwrap(),
                DType::F64,
            )
            .unwrap(),
            false,
        );
        let (loss, cf, kl, _ent) = ppo_loss(&logits, &vvar, &rollout, 0.2, 0.5, 0.0).unwrap();
        assert!(cf < 1e-9, "clip fraction should be 0, got {cf}");
        assert!(kl < 1e-9, "approx kl should be 0, got {kl}");
        // surrogate = mean(Â) = 1 → pol_gain 1 → -1; value loss = mean(V²)
        // = 0 (vvar zeros at read positions...) — v states are all 0 →
        // vdiff = 0−0 → value_loss 0. loss = -1.
        assert!((loss.data().item_f64().unwrap() - (-1.0)).abs() < 1e-9);
        let _ = lpv;
    }

    #[test]
    fn ppo_loss_clip_fires_off_policy() {
        // old logprobs far from current → ratios clip → clip_fraction 1.
        let model = toy_lm(9);
        let tokens = prompt(9);
        let logits = model.forward(&tokens).unwrap();
        let old: Vec<Vec<f64>> = vec![vec![-5.0, -5.0]; 2];
        let rollout = Rollout {
            tokens: tokens.clone(),
            prompt_len: 1,
            completion_len: 2,
            old_logprobs: old,
            values: vec![vec![0.0; 2]; 2],
            rewards: vec![vec![0.0; 2]; 2],
            advantages: vec![vec![1.0, 1.0]; 2],
            returns: vec![vec![0.0, 0.0]; 2],
        };
        let vvar = Var::from_tensor(
            Tensor::from_f64s(
                vec![0.0f64; 2 * 3],
                Shape::new(vec![2, 3]).unwrap(),
                DType::F64,
            )
            .unwrap(),
            false,
        );
        let (_loss, cf, kl, _ent) = ppo_loss(&logits, &vvar, &rollout, 0.2, 0.5, 0.0).unwrap();
        assert!(cf > 0.9, "expected near-total clipping, got {cf}");
        assert!(kl > 1.0, "expected large approx-KL, got {kl}");
        // guards
        assert!(ppo_loss(&logits, &vvar, &rollout, 0.0, 0.5, 0.0).is_err());
        assert!(ppo_loss(&logits, &vvar, &rollout, 0.2, -0.5, 0.0).is_err());
    }

    #[test]
    fn train_ppo_improves_reward() {
        // Synthetic env: reward = fraction of completion tokens ≥ 8.
        let actor = toy_lm(61);
        let critic_lm = toy_lm(62);
        let critic = RewardModel::new(critic_lm, 63, DType::F64).unwrap();
        let prompts = vec![prompt(1), prompt(2)];
        let reward_fn = |seq: &Tensor| -> Vec<f64> {
            let (b, s) = (seq.dims()[0], seq.dims()[1]);
            let v = seq.to_f64s();
            (0..b)
                .map(|i| {
                    let comp = &v[i * s + 3..(i + 1) * s];
                    comp.iter().filter(|&&t| t >= 8.0).count() as f64 / comp.len() as f64
                })
                .collect()
        };
        let cfg = PpoConfig {
            iterations: 5,
            ppo_epochs: 2,
            completion_len: 5,
            temperature: 1.2,
            clip_eps: 0.2,
            vf_coef: 0.5,
            ent_coef: 0.0,
            gamma: 1.0,
            lam: 0.95,
            learning_rate: 5e-3,
            max_grad_norm: Some(1.0),
            seed: 11,
        };
        let run = train_ppo(&actor, &critic, &prompts, &reward_fn, &cfg).unwrap();
        assert_eq!(run.mean_rewards.len(), 5);
        assert!(
            *run.mean_rewards.last().unwrap() > run.mean_rewards[0],
            "PPO reward did not improve: {:?}",
            run.mean_rewards
        );
        // KL stays bounded by the clip (sanity, not a hard bound)
        assert!(run.approx_kls.iter().all(|k| k.is_finite()));
        // guards
        assert!(train_ppo(&actor, &critic, &[], &reward_fn, &cfg).is_err());
        let mut bad = cfg.clone();
        bad.ppo_epochs = 0;
        assert!(train_ppo(&actor, &critic, &prompts, &reward_fn, &bad).is_err());
    }
}
