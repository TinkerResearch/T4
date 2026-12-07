//! Reward modeling (Phase 10) — the preference-learned critic of the
//! RLHF loop: a scalar head over a causal LM's final hidden state,
//! trained pairwise with the Bradley-Terry likelihood.
//!
//! [`ValueHead`] is one linear map `hidden → scalar` over
//! [`CausalLM::forward_hidden`] (the post-trunk states, no LM head) —
//! the same object PPO's critic reuses for token-level values. A
//! **sequence reward** reads the last position ([`ValueHead::forward_last`],
//! the InstructGPT reward form); a **token-level value** reads every
//! position ([`ValueHead::forward`]).
//!
//! [`RewardModel`] pairs the LM with the head;
//! [`bradley_terry_loss`] is the pairwise training objective
//! `-log σ(r_chosen − r_rejected)` (the log-sigmoid Phase 10 added to
//! autograd, computed in its stable form);
//! [`train_reward_model`] drives AdamW over preference pairs with the
//! standard trainer discipline (schedule, clipping, checkpoint reuse).

use serde::{Deserialize, Serialize};

use t4_autograd::ops as aops;
use t4_autograd::{clip_grad_norm, Var};
use t4_core::{DType, Error, Result, Shape};
use t4_optim::{AdamW, Optimizer};
use t4_tensor::Tensor;
use t4_trainer::LrScheduler;

use t4_models::CausalLM;

/// A scalar linear head over hidden states: `v = h·w + b`.
///
/// One shape, two uses: sequence rewards (`[B,S,H] → [B]`, last
/// position — [`ValueHead::forward_last`]) and PPO's token-level values
/// (`[B,S,H] → [B,S]` — [`ValueHead::forward`]).
#[derive(Debug, Clone)]
pub struct ValueHead {
    /// Head weight `[H]`.
    pub w: Var,
    /// Head bias (scalar shape `[1]`).
    pub b: Var,
}

impl ValueHead {
    /// Deterministic init: fan-in-scaled weight, zero bias.
    pub fn new(hidden: usize, seed: u64, dtype: DType) -> Result<ValueHead> {
        if hidden == 0 {
            return Err(Error::InvalidArgument(
                "ValueHead: hidden must be >= 1".into(),
            ));
        }
        if !dtype.is_float() {
            return Err(Error::UnsupportedDtype {
                dtype,
                context: "ValueHead requires a float dtype".into(),
            });
        }
        let w = Tensor::rand(Shape::new(vec![hidden])?, dtype, seed)?
            .mul_scalar(1.0 / (hidden as f64).sqrt())?;
        Ok(ValueHead {
            w: Var::from_tensor(w, true),
            b: Var::from_tensor(Tensor::zeros(Shape::new(vec![1])?, dtype)?, true),
        })
    }

    /// Token-level values: `hidden [B,S,H]` → `values [B,S]` — PPO's
    /// critic surface (a value for every state).
    pub fn forward(&self, hidden: &Var) -> Result<Var> {
        let dims = hidden.dims();
        if dims.len() != 3 {
            return Err(Error::ShapeMismatch {
                expected: vec![1, 1, 1],
                actual: dims,
                context: "ValueHead::forward expects [batch, seq, hidden]".into(),
            });
        }
        let (_b, _s, h) = (dims[0], dims[1], dims[2]);
        let wcol = aops::reshape(&self.w, vec![1, 1, h])?; // broadcast over B,S
                                                           // v[b, s] = Σ_h hidden[b, s, h] · w[h]
        let prod = aops::mul(hidden, &wcol)?; // [B, S, H]
        let v = aops::sum_axis(&prod, 2, false)?; // [B, S]
        aops::add(&v, &self.b) // bias broadcast
    }

    /// Sequence-level rewards: `hidden [B,S,H]` → `rewards [B]` — the
    /// last position's value (the InstructGPT reward form).
    pub fn forward_last(&self, hidden: &Var) -> Result<Var> {
        let dims = hidden.dims();
        if dims.len() != 3 {
            return Err(Error::ShapeMismatch {
                expected: vec![1, 1, 1],
                actual: dims,
                context: "ValueHead::forward_last expects [batch, seq, hidden]".into(),
            });
        }
        let s = dims[1];
        if s == 0 {
            return Err(Error::InvalidArgument(
                "ValueHead::forward_last: empty sequence".into(),
            ));
        }
        let last = aops::narrow(hidden, 1, s - 1, 1)?; // [B, 1, H]
        let vals = self.forward(&last)?; // [B, 1]
        aops::reshape(&vals, vec![dims[0]])
    }

    /// Full names for checkpointing: `reward_head.weight` /
    /// `reward_head.bias`.
    pub fn named_parameters(&self) -> Vec<(String, Var)> {
        vec![
            ("reward_head.weight".into(), self.w.clone()),
            ("reward_head.bias".into(), self.b.clone()),
        ]
    }
}

/// A pairwise reward model: a causal LM + a [`ValueHead`] over its
/// final hidden states.
#[derive(Debug, Clone)]
pub struct RewardModel {
    /// The backbone (its weights train alongside the head by default).
    pub lm: CausalLM,
    /// The scalar reward head.
    pub head: ValueHead,
}

impl RewardModel {
    /// Deterministic init over an existing LM.
    pub fn new(lm: CausalLM, seed: u64, dtype: DType) -> Result<RewardModel> {
        let hidden = lm.config().hidden_size;
        Ok(RewardModel {
            lm,
            head: ValueHead::new(hidden, seed, dtype)?,
        })
    }

    /// Sequence rewards for `[B, S]` integer inputs: the last-position
    /// hidden state through the head.
    pub fn reward(&self, input_ids: &Tensor) -> Result<Var> {
        let hidden = self.lm.forward_hidden(input_ids)?; // [B, S, H]
        self.head.forward_last(&hidden) // [B]
    }

    /// All trainable weights: the LM's names plus `reward_head.*`.
    pub fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut out = self.lm.named_parameters();
        out.extend(self.head.named_parameters());
        out
    }
}

/// The Bradley-Terry pairwise loss over chosen/rejected reward pairs:
/// `-mean log σ(r_chosen − r_rejected)` — the preference-likelihood
/// objective every reward model trains on (InstructGPT's loss with the
/// label-smoothing term dropped; see the module docs).
///
/// Composed from the stable [`aops::log_sigmoid`] Phase 10 added. Both
/// reward vectors flow gradients (typically one is the policy-side...
/// in reward *training* both sides are the same model's outputs).
pub fn bradley_terry_loss(rewards_chosen: &Var, rewards_rejected: &Var) -> Result<Var> {
    let rc = rewards_chosen.dims();
    let rr = rewards_rejected.dims();
    if rc != rr {
        return Err(Error::ShapeMismatch {
            expected: rc,
            actual: rr,
            context: "bradley_terry_loss: chosen and rejected reward vectors must match".into(),
        });
    }
    if rc.len() != 1 {
        return Err(Error::InvalidArgument(
            "bradley_terry_loss: rewards must be rank-1 [batch]".into(),
        ));
    }
    let diff = aops::sub(rewards_chosen, rewards_rejected)?;
    let neg_logsig = aops::neg(&aops::log_sigmoid(&diff)?)?;
    aops::mean_all(&neg_logsig)
}

/// `train_reward_model` configuration (mirrors the trainer vocabulary).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RewardConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub warmup_steps: usize,
    pub max_grad_norm: Option<f64>,
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_seed() -> u64 {
    42
}

impl Default for RewardConfig {
    fn default() -> Self {
        RewardConfig {
            epochs: 3,
            learning_rate: 1e-3,
            warmup_steps: 0,
            max_grad_norm: Some(1.0),
            seed: 42,
        }
    }
}

/// What one `train_reward_model` call did.
#[derive(Debug, Clone)]
pub struct RewardRun {
    /// Mean loss per epoch (the whole run).
    pub epoch_losses: Vec<f64>,
    /// Pairwise accuracy per epoch (fraction with `r_c > r_r`).
    pub epoch_accuracy: Vec<f64>,
}

/// Train a [`RewardModel`] on preference batches (chosen first, then
/// rejected, through the same forward) with AdamW, an LR schedule and
/// gradient clipping — the same loop discipline as [`t4_trainer`].
///
/// Each batch runs two forwards (chosen sequences, rejected sequences);
/// the Bradley-Terry loss back-propagates into **both** the head and the
/// backbone. Batches are `[B, S]` rectangles per side; both sides must
/// share the seq length (fixed-length preference data, as
/// `t4-rl`'s data reader enforces).
pub fn train_reward_model(
    rm: &RewardModel,
    batches: &[(Tensor, Tensor)],
    config: &RewardConfig,
) -> Result<RewardRun> {
    if batches.is_empty() {
        return Err(Error::InvalidArgument(
            "train_reward_model: no batches (empty preference set)".into(),
        ));
    }
    let mut epoch_losses = Vec::new();
    let mut epoch_accuracy = Vec::new();
    let named = rm.named_parameters();
    let params: Vec<Var> = named.iter().map(|(_, w)| w.clone()).collect();
    let param_refs: Vec<&Var> = params.iter().collect();
    let mut opt = AdamW::new(config.learning_rate, 0.9, 0.999, 1e-8, 0.01);
    let sched = LrScheduler::new(
        t4_trainer::LrSchedule::LinearWarmup,
        config.learning_rate,
        config.warmup_steps,
        config.epochs.max(1) * batches.len(),
    )?;

    let mut step = 0usize;
    for epoch in 0..config.epochs {
        let mut sum = 0.0f64;
        let mut correct = 0usize;
        let mut count = 0usize;
        for (chosen, rejected) in batches.iter() {
            for p in &params {
                p.zero_grad();
            }
            let r_c = rm.reward(chosen)?;
            let r_r = rm.reward(rejected)?;
            // accuracy tracking on current rewards
            let (cv, rv) = (r_c.data().to_f64s(), r_r.data().to_f64s());
            for (c, r) in cv.iter().zip(rv.iter()) {
                correct += (c > r) as usize;
                count += 1;
            }
            let loss = bradley_terry_loss(&r_c, &r_r)?;
            sum += loss.data().item_f64()?;
            loss.backward()?;
            if let Some(max) = config.max_grad_norm {
                clip_grad_norm(&param_refs, max)?;
            }
            opt.set_lr(sched.lr_for_update(step));
            opt.step(&param_refs)?;
            step += 1;
        }
        let _ = epoch;
        epoch_losses.push(sum / batches.len() as f64);
        epoch_accuracy.push(if count > 0 {
            correct as f64 / count as f64
        } else {
            0.0
        });
    }
    Ok(RewardRun {
        epoch_losses,
        epoch_accuracy,
    })
}

/// Helper used by the integration suite (and the module tests): the
/// rewards of one preference pair batch, no training.
pub fn pair_rewards(rm: &RewardModel, chosen: &Tensor, rejected: &Tensor) -> Result<(Var, Var)> {
    let r_c = rm.reward(chosen)?;
    let r_r = rm.reward(rejected)?;
    Ok((r_c, r_r))
}

#[cfg(test)]
mod tests {
    use super::*;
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
            max_position_embeddings: 24,
            rms_norm_eps: 1e-6,
            rope_theta: None,
            head_dim_override: None,
            tie_word_embeddings: true,
            sliding_window: None,
            layer_norm_eps: Some(1e-5),
        };
        CausalLM::Gpt(GptCausalLM::new(&cfg, seed, DType::F64).unwrap())
    }

    #[test]
    fn value_head_shapes_and_grads() {
        let h = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 5, 12]).unwrap(), DType::F64, 3).unwrap(),
            false,
        );
        let vh = ValueHead::new(12, 7, DType::F64).unwrap();
        let v = vh.forward(&h).unwrap();
        assert_eq!(v.dims(), vec![2, 5]);
        let r = vh.forward_last(&h).unwrap();
        assert_eq!(r.dims(), vec![2]);
        // last-position values match forward's last column
        let vv = v.data().to_f64s();
        let rv = r.data().to_f64s();
        for i in 0..2 {
            assert_eq!(vv[i * 5 + 4], rv[i]);
        }
        // gradient flows into w and b
        let loss = aops::sum_all(&vh.forward_last(&h).unwrap()).unwrap();
        loss.backward().unwrap();
        assert!(vh.w.grad().is_some());
        assert!(vh.b.grad().is_some());
        // errors
        assert!(ValueHead::new(0, 1, DType::F64).is_err());
        assert!(ValueHead::new(4, 1, DType::I64).is_err());
    }

    #[test]
    fn bradley_terry_hand_computed() {
        // BT loss for r_c = [2, 0], r_r = [0, 1]:
        // diffs [2, -1] → -logσ: [log(1+e^-2), log(1+e^1)] → mean.
        let mk = |vals: Vec<f64>| {
            Var::from_tensor(
                Tensor::from_f64s(vals, Shape::new(vec![2]).unwrap(), DType::F64).unwrap(),
                false,
            )
        };
        let rc = mk(vec![2.0, 0.0]);
        let rr = mk(vec![0.0, 1.0]);
        let loss = bradley_terry_loss(&rc, &rr).unwrap();
        let want = ((1.0 + (-2.0f64).exp()).ln() + (1.0 + (1.0f64).exp()).ln()) / 2.0;
        assert!((loss.data().item_f64().unwrap() - want).abs() < 1e-12);
        // shape mismatch is loud
        let bad = Var::from_tensor(
            Tensor::from_f64s(vec![0.0], Shape::new(vec![1]).unwrap(), DType::F64).unwrap(),
            false,
        );
        assert!(bradley_terry_loss(&rc, &bad).is_err());
    }

    #[test]
    fn reward_model_learns_a_synthetic_preference() {
        // Preference: sequences whose tokens are all ≥ 8 are "chosen";
        // all < 8 "rejected". A reward model trained on such pairs must
        // separate the classes (accuracy 1.0, monotone falling loss).
        let lm = toy_lm(11);
        let rm = RewardModel::new(lm, 12, DType::F64).unwrap();
        let mut batches = Vec::new();
        for k in 0..4 {
            let mut rng = SplitMix64::new(100 + k);
            let chosen = Tensor::from_f64s(
                (0..2 * 6)
                    .map(|_| 8.0 + (rng.next_u64() % 8) as f64)
                    .collect(),
                Shape::new(vec![2, 6]).unwrap(),
                DType::I64,
            )
            .unwrap();
            let rejected = Tensor::from_f64s(
                (0..2 * 6).map(|_| (rng.next_u64() % 8) as f64).collect(),
                Shape::new(vec![2, 6]).unwrap(),
                DType::I64,
            )
            .unwrap();
            batches.push((chosen, rejected));
        }
        let run = train_reward_model(
            &rm,
            &batches,
            &RewardConfig {
                epochs: 6,
                learning_rate: 5e-3,
                warmup_steps: 2,
                max_grad_norm: Some(1.0),
                seed: 42,
            },
        )
        .unwrap();
        assert_eq!(run.epoch_losses.len(), 6);
        let first = run.epoch_losses[0];
        let last = *run.epoch_losses.last().unwrap();
        assert!(last < first, "BT loss did not fall: {first} → {last}");
        assert_eq!(run.epoch_accuracy.last().unwrap(), &1.0);
        // and the trained head generalizes to fresh pairs of the same shape
        let mut rng = SplitMix64::new(999);
        let fresh_c = Tensor::from_f64s(
            (0..3 * 6)
                .map(|_| 8.0 + (rng.next_u64() % 8) as f64)
                .collect(),
            Shape::new(vec![3, 6]).unwrap(),
            DType::I64,
        )
        .unwrap();
        let fresh_r = Tensor::from_f64s(
            (0..3 * 6).map(|_| (rng.next_u64() % 8) as f64).collect(),
            Shape::new(vec![3, 6]).unwrap(),
            DType::I64,
        )
        .unwrap();
        let (rc, rr) = pair_rewards(&rm, &fresh_c, &fresh_r).unwrap();
        let (cv, rv) = (rc.data().to_f64s(), rr.data().to_f64s());
        assert!(cv.iter().zip(rv.iter()).all(|(&c, &r)| c > r));
    }
}
