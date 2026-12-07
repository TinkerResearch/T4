//! DPO — Direct Preference Optimization (Phase 10).
//!
//! The insight DPO trains on: the preference-data RLHF objective has a
//! closed-form optimal reward `r*(x,y) = β·log(π*(y|x)/π_ref(y|x))`, so
//! preference data can optimize the policy **directly** — no reward
//! model, no sampling loop, no value network:
//!
//! ```text
//! L_DPO = −E[ log σ( β·( (log π_θ − log π_ref)(chosen) −
//!                          (log π_θ − log π_ref)(rejected) ) ) ]
//! ```
//!
//! Every log-probability is a **masked sequence sum** built on the one
//! Phase 10 autograd primitive ([`gather_log_softmax`]): the completion
//! tokens' log-probs, positions `[P, S)` predicted by logits `[P−1, S)`.
//! The reference model is a frozen [`CausalLM`] (the same model with
//! [`crate::freeze`] applied — gradients provably never touch it).

use serde::{Deserialize, Serialize};

use t4_autograd::nn as ann;
use t4_autograd::ops as aops;
use t4_autograd::{clip_grad_norm, Var};
use t4_core::{Error, Result, Shape};
use t4_optim::{AdamW, Optimizer};
use t4_tensor::Tensor;
use t4_trainer::LrScheduler;

use t4_models::CausalLM;

/// Masked sequence log-probability — the shared workhorse of
/// DPO/GRPO/PPO: given `logits [B, S, V]` (a full forward), `labels
/// [B, S]` (the sequence's own tokens) and `mask [B, S−1]` over the
/// **shifted** targets (row `t` marks the log-prob of `labels[t+1]`,
/// which `logits[t]` predicts), returns `[B]` — each sequence's sum of
/// the masked log-probabilities. Differentiable through the logits.
pub fn masked_sequence_logprob(logits: &Var, labels: &Tensor, mask: &Tensor) -> Result<Var> {
    let ld = logits.dims();
    if ld.len() != 3 {
        return Err(Error::ShapeMismatch {
            expected: vec![1, 1, 1],
            actual: ld,
            context: "masked_sequence_logprob: logits must be [batch, seq, vocab]".into(),
        });
    }
    let (b, s, _v) = (ld[0], ld[1], ld[2]);
    if labels.dims() != [b, s] {
        return Err(Error::ShapeMismatch {
            expected: vec![b, s],
            actual: labels.dims().to_vec(),
            context: "masked_sequence_logprob: labels must be [batch, seq]".into(),
        });
    }
    if !labels.dtype().is_integer() {
        return Err(Error::InvalidArgument(format!(
            "masked_sequence_logprob: labels must be integer, got {}",
            labels.dtype()
        )));
    }
    if mask.dims() != [b, s - 1] {
        return Err(Error::ShapeMismatch {
            expected: vec![b, s - 1],
            actual: mask.dims().to_vec(),
            context: "masked_sequence_logprob: mask must be [batch, seq-1] (shifted targets)"
                .into(),
        });
    }
    if s < 2 {
        return Err(Error::InvalidArgument(
            "masked_sequence_logprob: seq needs >= 2 for any prediction".into(),
        ));
    }
    let shifted_logits = aops::narrow(logits, 1, 0, s - 1)?; // [B, S-1, V]
    let shifted_labels = labels.slice(1, 1, s)?; // [B, S-1]
    let lp = ann::gather_log_softmax(&shifted_logits, &shifted_labels)?; // [B, S-1]
                                                                         // The mask adopts the logits' dtype (models load in F32 even from
                                                                         // F64 checkpoints — the loader's documented compute dtype).
    let mask_t = if mask.dtype() == logits.dtype() {
        mask.clone()
    } else {
        mask.to_dtype(logits.dtype())?
    };
    let mask_var = Var::from_tensor(mask_t, false);
    let masked = aops::mul(&lp, &mask_var)?; // [B, S-1]
    aops::sum_axis(&masked, 1, false) // [B]
}

/// The completion mask over shifted targets for a `[P + C]` sequence:
/// row `t` is 1 iff label position `t+1` is a completion token
/// (`t+1 ∈ [P, S)`), the positions whose log-probs the objectives
/// differentiate. `[B, S−1]` f64 (0.0/1.0).
pub fn completion_mask(b: usize, prompt_len: usize, seq_len: usize) -> Result<Tensor> {
    if prompt_len == 0 || seq_len <= prompt_len {
        return Err(Error::InvalidArgument(format!(
            "completion_mask: need prompt_len >= 1 and seq_len > prompt_len, got P={prompt_len} S={seq_len}"
        )));
    }
    let s = seq_len - 1;
    let row: Vec<f64> = (0..s)
        .map(|t| if (t + 1) >= prompt_len { 1.0 } else { 0.0 })
        .collect();
    let mut data = Vec::with_capacity(b * s);
    for _ in 0..b {
        data.extend_from_slice(&row);
    }
    Tensor::from_f64s(data, Shape::new(vec![b, s])?, t4_core::DType::F64)
}

/// The sequence log-probability of the completion tokens of `seq`
/// `[B, S]` under `model` — `log π(completion | prompt)`, the [B] Var.
/// Differentiable through the model.
pub fn sequence_logprob(model: &CausalLM, seq: &Tensor, prompt_len: usize) -> Result<Var> {
    if seq.shape().rank() != 2 || !seq.dtype().is_integer() {
        return Err(Error::InvalidArgument(
            "sequence_logprob expects [batch, seq] integer tokens".into(),
        ));
    }
    let (b, s) = (seq.dims()[0], seq.dims()[1]);
    let mask = completion_mask(b, prompt_len, s)?;
    let logits = model.forward(seq)?;
    masked_sequence_logprob(&logits, seq, &mask)
}

/// The DPO loss over chosen/rejected log-probability quadruples:
/// `-mean log σ(β·(Δchosen − Δrejected))` where
/// `Δ = log π_θ − log π_ref` per sequence. Policy log-probs are Vars;
/// reference log-probs are constants (the frozen model — pass
/// `.data()` values through a constant [`Var`], or a frozen model's
/// output directly: its graph is empty).
///
/// Returns the scalar loss plus (for logging) nothing — the margin
/// statistics live in [`DpoRun`].
pub fn dpo_loss(
    pol_chosen: &Var,
    ref_chosen: &Var,
    pol_rejected: &Var,
    ref_rejected: &Var,
    beta: f64,
) -> Result<Var> {
    if !(beta.is_finite() && beta > 0.0) {
        return Err(Error::InvalidArgument(format!(
            "dpo_loss: beta must be > 0, got {beta}"
        )));
    }
    let n = pol_chosen.dims();
    if n.len() != 1
        || n != ref_chosen.dims()
        || n != pol_rejected.dims()
        || n != ref_rejected.dims()
    {
        return Err(Error::InvalidArgument(format!(
            "dpo_loss: all four log-prob vectors must be rank-1 [batch], got {:?} / {:?} / {:?} / {:?}",
            pol_chosen.dims(), ref_chosen.dims(), pol_rejected.dims(), ref_rejected.dims()
        )));
    }
    let delta_c = aops::sub(pol_chosen, ref_chosen)?; // [B]
    let delta_l = aops::sub(pol_rejected, ref_rejected)?; // [B]
    let margin = aops::sub(&delta_c, &delta_l)?; // [B]
    let scaled = aops::mul_scalar(&margin, beta)?;
    let ls = aops::log_sigmoid(&scaled)?; // [B]
    let neg = aops::neg(&ls)?;
    aops::mean_all(&neg)
}

/// DPO training configuration (the trainer vocabulary: schedule,
/// clipping, AdamW hyperparameters, β).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DpoConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    /// β — the KL penalty strength (the implicit-reward temperature).
    pub beta: f64,
    pub warmup_steps: usize,
    pub max_grad_norm: Option<f64>,
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_seed() -> u64 {
    42
}

impl Default for DpoConfig {
    fn default() -> Self {
        DpoConfig {
            epochs: 3,
            learning_rate: 5e-4,
            beta: 0.1,
            warmup_steps: 0,
            max_grad_norm: Some(1.0),
            seed: 42,
        }
    }
}

/// What one `train_dpo` call did.
#[derive(Debug, Clone)]
pub struct DpoRun {
    /// Mean DPO loss per epoch.
    pub epoch_losses: Vec<f64>,
    /// Fraction of pairs with positive implicit-reward margin
    /// (`β·(ΔΔ) > 0`) per epoch — the training preference accuracy.
    pub epoch_accuracy: Vec<f64>,
    /// Mean implicit-reward margin `(Δchosen − Δrejected)` per epoch.
    pub epoch_margins: Vec<f64>,
}

/// Train `model` with DPO over preference batches against a frozen
/// `reference` (the same construction at a different weight state — or
/// literally the initial `model` cloned then frozen with
/// [`crate::freeze`]; the caller owns the pairing).
///
/// Each batch element is `(chosen_seq, rejected_seq, prompt_len)`:
/// two `[B, S]` integer tensors (prompt+completion rectangles —
/// `t4-rl`'s data reader enforces this) and the shared prompt length.
/// One optimizer step per batch (AdamW + schedule + clipping, the
/// trainer discipline); gradients flow only through `model` (the
/// reference is frozen — verified by its `requires_grad` state).
pub fn train_dpo(
    model: &CausalLM,
    reference: &CausalLM,
    batches: &[(Tensor, Tensor, usize)],
    config: &DpoConfig,
) -> Result<DpoRun> {
    if batches.is_empty() {
        return Err(Error::InvalidArgument(
            "train_dpo: no preference batches".into(),
        ));
    }
    // The reference must be frozen — DPO's constants, not a second student.
    for (name, w) in reference.named_parameters() {
        if w.requires_grad() {
            return Err(Error::InvalidArgument(format!(
                "train_dpo: reference parameter {name} still requires grad — freeze the \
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
        config.epochs.max(1) * batches.len(),
    )?;

    let mut epoch_losses = Vec::new();
    let mut epoch_accuracy = Vec::new();
    let mut epoch_margins = Vec::new();
    let mut step = 0usize;
    for _epoch in 0..config.epochs {
        let mut loss_sum = 0.0f64;
        let mut correct = 0usize;
        let mut margin_sum = 0.0f64;
        let mut count = 0usize;
        for (chosen, rejected, prompt_len) in batches.iter() {
            for p in &params {
                p.zero_grad();
            }
            let pol_c = sequence_logprob(model, chosen, *prompt_len)?;
            let pol_r = sequence_logprob(model, rejected, *prompt_len)?;
            let ref_c = sequence_logprob(reference, chosen, *prompt_len)?;
            let ref_r = sequence_logprob(reference, rejected, *prompt_len)?;
            let loss = dpo_loss(&pol_c, &ref_c, &pol_r, &ref_r, config.beta)?;
            // stats on the implicit reward margins
            let (pc, rc) = (pol_c.data().to_f64s(), ref_c.data().to_f64s());
            let (pr, rr) = (pol_r.data().to_f64s(), ref_r.data().to_f64s());
            for i in 0..pc.len() {
                let margin = (pc[i] - rc[i]) - (pr[i] - rr[i]);
                correct += (margin > 0.0) as usize;
                margin_sum += margin;
                count += 1;
            }
            loss_sum += loss.data().item_f64()?;
            loss.backward()?;
            if let Some(max) = config.max_grad_norm {
                clip_grad_norm(&param_refs, max)?;
            }
            opt.set_lr(sched.lr_for_update(step));
            opt.step(&param_refs)?;
            step += 1;
        }
        epoch_losses.push(loss_sum / batches.len() as f64);
        epoch_accuracy.push(correct as f64 / count as f64);
        epoch_margins.push(margin_sum / count.max(1) as f64);
    }
    Ok(DpoRun {
        epoch_losses,
        epoch_accuracy,
        epoch_margins,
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
            max_position_embeddings: 24,
            rms_norm_eps: 1e-6,
            rope_theta: None,
            head_dim_override: None,
            tie_word_embeddings: true,
            sliding_window: None,
            layer_norm_eps: Some(1e-5),
        };
        CausalLM::Gpt(GptCausalLM::new(&cfg, seed, t4_core::DType::F64).unwrap())
    }

    fn seq(seed: u64, b: usize, s: usize) -> Tensor {
        let mut rng = SplitMix64::new(seed);
        Tensor::from_f64s(
            (0..b * s).map(|_| (rng.next_u64() % 16) as f64).collect(),
            Shape::new(vec![b, s]).unwrap(),
            t4_core::DType::I64,
        )
        .unwrap()
    }

    #[test]
    fn completion_mask_is_the_shifted_region() {
        // P=2, S=6: label positions 2..5 are completion → shifted rows 1..4.
        let m = completion_mask(2, 2, 6).unwrap();
        assert_eq!(m.dims(), &[2, 5]);
        assert_eq!(
            m.to_f64s(),
            vec![0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        );
        assert!(completion_mask(2, 3, 3).is_err());
        assert!(completion_mask(2, 0, 3).is_err());
    }

    #[test]
    fn masked_sequence_logprob_matches_hand_sum() {
        // Build logits by hand so the sum is checkable: for a [1, 3] seq
        // with labels [a, b, c], the logprob of the "completion" (tokens
        // b, c from positions 0, 1) = lp(b|a) + lp(c|a,b).
        let model = toy_lm(5);
        let s = seq(5, 1, 3);
        let logits = model.forward(&s).unwrap();
        // hand-compute via log_softmax of each row
        let lv = logits.data().to_f64s();
        let mut want = 0.0;
        for t in 0..2 {
            let row = &lv[t * 16..(t + 1) * 16];
            let target = s.to_f64s()[t + 1] as usize;
            let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = row.iter().map(|x| (x - m).exp()).sum();
            want += row[target] - m - z.ln();
        }
        // P=1: completion = label positions 1,2 -> shifted rows 0,1 all set
        let mask = Tensor::from_f64s(
            vec![1.0, 1.0],
            Shape::new(vec![1, 2]).unwrap(),
            t4_core::DType::F64,
        )
        .unwrap();
        let got = masked_sequence_logprob(&logits, &s, &mask).unwrap();
        assert!(
            (got.data().item_f64().unwrap() - want).abs() < 1e-9,
            "{} vs {want}",
            got.data().item_f64().unwrap()
        );
    }

    #[test]
    fn sequence_logprob_is_grad_flowing_and_masked() {
        let model = toy_lm(9);
        let s = seq(9, 2, 6);
        let lp = sequence_logprob(&model, &s, 2).unwrap();
        assert_eq!(lp.dims(), vec![2]);
        let loss = aops::sum_all(&lp).unwrap();
        loss.backward().unwrap();
        for (name, w) in model.named_parameters() {
            assert!(w.grad().is_some(), "{name} has no grad");
        }
        // mask errors are loud
        assert!(sequence_logprob(&model, &s, 6).is_err()); // no completion
        assert!(sequence_logprob(&model, &s, 0).is_err());
    }

    #[test]
    fn dpo_loss_hand_computed() {
        // pol/ref logprobs by hand: Δc = 1.0, Δr = -0.5 → β·margin = 0.3
        // loss = -log σ(0.3).
        let mk = |vals: Vec<f64>| {
            Var::from_tensor(
                Tensor::from_f64s(vals, Shape::new(vec![2]).unwrap(), t4_core::DType::F64).unwrap(),
                false,
            )
        };
        let pc = mk(vec![1.0, 1.0]);
        let rc = mk(vec![0.0, 0.0]);
        let pr = mk(vec![0.0, 0.0]);
        let rr = mk(vec![0.5, 0.5]);
        let loss = dpo_loss(&pc, &rc, &pr, &rr, 0.2).unwrap();
        let want = -(0.3f64.exp() / (1.0 + 0.3f64.exp())).ln();
        assert!((loss.data().item_f64().unwrap() - want).abs() < 1e-12);
        // β guard
        assert!(dpo_loss(&pc, &rc, &pr, &rr, 0.0).is_err());
    }

    #[test]
    fn train_dpo_raises_margins_and_needs_frozen_ref() {
        // Preference: given the shared prompt, completions with high ids
        // (≥8) are chosen, low ids (<8) rejected. DPO must raise the
        // implicit-reward margin (and the loss falls).
        let model = toy_lm(31);
        let reference = toy_lm(31); // same init = the SFT state
        freeze(&reference);
        let mut batches = Vec::new();
        let mut rng = SplitMix64::new(77);
        let p = 2; // prompt len
        let c = 4; // completion len
        for _ in 0..3 {
            let prompt: Vec<f64> = (0..p).map(|_| (rng.next_u64() % 16) as f64).collect();
            let chosen: Vec<f64> = prompt
                .iter()
                .cloned()
                .chain((0..c).map(|_| 8.0 + (rng.next_u64() % 8) as f64))
                .collect();
            let rejected: Vec<f64> = prompt
                .iter()
                .cloned()
                .chain((0..c).map(|_| (rng.next_u64() % 8) as f64))
                .collect();
            let ch = Tensor::from_f64s(
                chosen,
                Shape::new(vec![1, p + c]).unwrap(),
                t4_core::DType::I64,
            )
            .unwrap();
            let rj = Tensor::from_f64s(
                rejected,
                Shape::new(vec![1, p + c]).unwrap(),
                t4_core::DType::I64,
            )
            .unwrap();
            batches.push((ch, rj, p));
        }
        // unfrozen reference must be refused
        let unfrozen = toy_lm(31);
        let err = train_dpo(&model, &unfrozen, &batches, &DpoConfig::default());
        assert!(err.is_err());
        // the reference provably never moved: bit-identical to its
        // pre-training snapshot, while the policy's embedding moved.
        let ref_before: Vec<Tensor> = reference
            .named_parameters()
            .iter()
            .map(|(_, w)| w.data().clone())
            .collect();
        let run = train_dpo(
            &model,
            &reference,
            &batches,
            &DpoConfig {
                epochs: 4,
                learning_rate: 2e-3,
                beta: 0.1,
                warmup_steps: 1,
                max_grad_norm: Some(1.0),
                seed: 42,
            },
        )
        .unwrap();
        assert_eq!(run.epoch_losses.len(), 4);
        assert!(
            *run.epoch_margins.last().unwrap() > run.epoch_margins[0],
            "margins did not rise: {:?}",
            run.epoch_margins
        );
        assert!(
            *run.epoch_losses.last().unwrap() < run.epoch_losses[0],
            "loss did not fall: {:?}",
            run.epoch_losses
        );
        for ((_, bw), before) in reference.named_parameters().iter().zip(ref_before.iter()) {
            assert!(
                bw.data().to_f64s() == before.to_f64s(),
                "a frozen reference weight moved"
            );
        }
        // and the policy did move (its embedding differs from the
        // reference's now — they started identical).
        let pol_emb = model
            .named_parameters()
            .iter()
            .find(|(n, _)| n.ends_with("wte.weight") || n.ends_with("embed_tokens.weight"))
            .unwrap()
            .1
            .data()
            .to_f64s();
        let ref_emb = reference
            .named_parameters()
            .iter()
            .find(|(n, _)| n.ends_with("wte.weight") || n.ends_with("embed_tokens.weight"))
            .unwrap()
            .1
            .data()
            .to_f64s();
        assert!(pol_emb.iter().zip(ref_emb.iter()).any(|(x, y)| x != y));
    }
}
