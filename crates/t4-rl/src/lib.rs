//! `t4-rl` — T4's RL-from-preference engine (Phase 10).
//!
//! The RL half of the roadmap's "DPO/GRPO/PPO, VLM" line, built on the
//! same seams every other trainer runs through: a [`CausalLM`] (loaded or
//! built in-process), the [`t4_autograd`] tape, and [`t4_optim::AdamW`].
//! One new primitive carries every objective —
//! [`t4_autograd::nn::gather_log_softmax`], the *selective* log-softmax
//! whose element `[i]` is `log π(a_i | s_i)`: what DPO contrasts between
//! chosen and rejected, what GRPO weights by group-relative advantage,
//! and what PPO's importance ratio exponentiates.
//!
//! The four training surfaces, all validated on synthetic-but-real models
//! (the integration suite runs them end to end):
//!
//! * **Reward modeling** ([`reward`]) — a [`ValueHead`] over
//!   [`CausalLM::forward_hidden`] turned into a pairwise reward model,
//!   trained with the Bradley-Terry loss `-log σ(r_chosen − r_rejected)`.
//! * **DPO** ([`dpo`]) — Direct Preference Optimization: the preference
//!   data turned into an RL problem with no reward model, no sampling
//!   loop, no value network — the implicit reward
//!   `β·(log π_θ − log π_ref)` contrasted across chosen/rejected pairs.
//! * **GRPO** ([`grpo`]) — Group Relative Policy Optimization: prompts
//!   sampled into groups of G completions, advantages centered by the
//!   group's own mean (and scaled by its std), the policy pushed by
//!   `-Â·log π` with the reference KL (the detached k3 estimator)
//!   penalized — no value network anywhere.
//! * **PPO** ([`ppo`]) — the full actor-critic loop: rollouts sampled
//!   from the policy with per-token log-probabilities and values recorded,
//!   GAE(λ) advantages, the clipped surrogate objective
//!   `min(r·Â, clamp(r, 1±ε)·Â)` + value loss + entropy bonus, updated
//!   for multiple epochs per rollout batch.
//!
//! [`sampling`] owns the stochastic part — a seeded SplitMix64 driving
//! temperature multinomial token choice, deterministic per seed (the whole
//! crate's runs reproduce bit-exactly).
//!
//! The reference model in DPO/GRPO/PPO is the same [`CausalLM`] with
//! [`freeze`] applied — gradients provably never touch it.
//!
//! Honest scope (see IMPLEMENTATION_STATUS.md): everything here runs the
//! CPU path; the drivers are single-process (Phase 9's `Group` seam hosts
//! RL data-parallelism as future work); sequence-level rewards are
//! terminal-only in PPO rollouts (per-token dense rewards are a
//! `reward_fn` away, not implemented); the context is fixed-length
//! `[B, S]` rectangular batches like the rest of T4.

pub mod data;
pub mod dpo;
pub mod grpo;
pub mod ppo;
pub mod reward;
pub mod rng;
pub mod sampling;

pub use data::{read_preference_jsonl, PreferenceBatch, PreferencePair};
pub use dpo::{dpo_loss, sequence_logprob, train_dpo, DpoConfig, DpoRun};
pub use grpo::{group_advantages, grpo_loss, train_grpo, GrpoConfig, GrpoRun};
pub use ppo::{
    gae, ppo_loss, rollouts_with_values, train_ppo, PpoConfig, PpoRun, Rollout, RolloutBatch,
};
pub use reward::{
    bradley_terry_loss, train_reward_model, RewardConfig, RewardModel, RewardRun, ValueHead,
};
pub use rng::SplitMix64;

use t4_models::CausalLM;

/// Freeze every parameter of a model (the reference-model prep of
/// DPO/GRPO/PPO): gradients are provably never accumulated into it —
/// [`Var::set_requires_grad(false)`] is the freeze/unfreeze primitive
/// Phase 6 added for adapter training (freezing also drops any gradient
/// already accumulated).
pub fn freeze(model: &CausalLM) {
    for (_, w) in model.named_parameters() {
        w.set_requires_grad(false);
    }
}

/// Thaw every parameter (restore training readiness).
pub fn unfreeze(model: &CausalLM) {
    for (_, w) in model.named_parameters() {
        w.set_requires_grad(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freeze_and_thaw_round_trip() {
        let cfg = t4_models::ModelConfig {
            architecture: t4_models::Architecture::Gpt,
            hidden_size: 8,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: None,
            intermediate_size: 16,
            vocab_size: 12,
            max_position_embeddings: 16,
            rms_norm_eps: 1e-6,
            rope_theta: None,
            head_dim_override: None,
            tie_word_embeddings: true,
            sliding_window: None,
            layer_norm_eps: Some(1e-5),
        };
        let model =
            CausalLM::Gpt(t4_models::GptCausalLM::new(&cfg, 3, t4_core::DType::F64).unwrap());
        assert!(model
            .named_parameters()
            .iter()
            .all(|(_, w)| w.requires_grad()));
        freeze(&model);
        assert!(model
            .named_parameters()
            .iter()
            .all(|(_, w)| !w.requires_grad()));
        unfreeze(&model);
        assert!(model
            .named_parameters()
            .iter()
            .all(|(_, w)| w.requires_grad()));
    }
}
