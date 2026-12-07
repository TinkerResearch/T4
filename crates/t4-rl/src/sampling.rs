//! Sampling from a [`CausalLM`] (Phase 10): temperature multinomial token
//! choice driven by [`SplitMix64`], deterministic per seed.
//!
//! [`sample_greedy`] exists on the model already; this module adds the
//! stochastic generation path every on-policy algorithm needs — GRPO's
//! group rollouts and PPO's trajectories both sample completions here
//! (and record the sampled tokens' log-probabilities, which PPO freezes
//! into its importance ratios).

use t4_core::{Error, Result, Shape};
use t4_tensor::Tensor;

use crate::rng::SplitMix64;
use t4_models::CausalLM;

/// One sampled continuation.
#[derive(Debug, Clone)]
pub struct Sampled {
    /// The full `[B, S + n]` sequence (prompt prefix + sampled suffix).
    pub tokens: Tensor,
    /// The `n` sampled tokens' log-probabilities under the sampling
    /// policy, per batch row — `log π(a_t | s_<t)` for each generated
    /// step (constants; detach them into PPO's "old" log-probs).
    pub logprobs: Vec<Vec<f64>>,
}

/// Sample one token from a `[V]` logits slice with `temperature`
/// (multinomial over the temperature-scaled softmax; `temperature = 0`
/// is rejected — greedy decoding is [`CausalLM::generate_greedy`]).
/// Returns the chosen id and its log-probability.
///
/// Numerics: probabilities are computed max-subtracted in f64 (the CPU
/// doctrine); the draw is an inverse-CDF walk over the cumulative sum,
/// so the choice is exactly a multinomial draw.
pub fn sample_token(
    logits_row: &[f64],
    temperature: f64,
    rng: &mut SplitMix64,
) -> Result<(usize, f64)> {
    if temperature <= 0.0 || !temperature.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "sampling temperature must be > 0 (greedy decoding is generate_greedy), got {temperature}"
        )));
    }
    let vocab = logits_row.len();
    if vocab == 0 {
        return Err(Error::InvalidArgument(
            "sample_token: empty logits row".into(),
        ));
    }
    let inv_t = 1.0 / temperature;
    // max-subtracted softmax in f64
    let m = logits_row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let probs: Vec<f64> = logits_row
        .iter()
        .map(|&x| ((x - m) * inv_t).exp())
        .collect();
    let z: f64 = probs.iter().sum();
    if !(z > 0.0 && z.is_finite()) {
        return Err(Error::InvalidArgument(
            "sample_token: softmax underflowed (logits too extreme for this temperature)".into(),
        ));
    }
    // Inverse-CDF multinomial draw.
    let u = rng.next_f64();
    let mut cdf = 0.0f64;
    let mut idx = vocab - 1;
    for (v, &p) in probs.iter().enumerate() {
        cdf += p / z;
        if u < cdf {
            idx = v;
            break;
        }
    }
    let lp = (probs[idx] / z).ln();
    if !lp.is_finite() {
        // p underflowed to 0 in f64 — numerically impossible for the
        // class that carried the CDF mass which drew u, but guarded
        // loudly anyway.
        return Err(Error::InvalidArgument(
            "sample_token: sampled class has zero probability (underflow)".into(),
        ));
    }
    Ok((idx, lp))
}

/// Sample `max_new_tokens` continuations for a `[B, S]` prompt batch,
/// re-running the full forward each step (no KV cache — the Phase 8
/// state). Deterministic per `seed`.
pub fn sample(
    model: &CausalLM,
    input_ids: &Tensor,
    max_new_tokens: usize,
    temperature: f64,
    seed: u64,
) -> Result<Sampled> {
    if input_ids.shape().rank() != 2 || !input_ids.dtype().is_integer() {
        return Err(Error::InvalidArgument(
            "sample expects [batch, seq] integer input_ids".into(),
        ));
    }
    if temperature <= 0.0 || !temperature.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "sample: temperature must be > 0, got {temperature}"
        )));
    }
    let cfg = model.config();
    let (b, s) = (input_ids.dims()[0], input_ids.dims()[1]);
    let horizon = s + max_new_tokens;
    if horizon > cfg.max_position_embeddings {
        return Err(Error::InvalidArgument(format!(
            "sample: horizon {horizon} exceeds max_position_embeddings {}",
            cfg.max_position_embeddings
        )));
    }
    if let Some(w) = cfg.sliding_window {
        if horizon > w {
            return Err(Error::NotImplemented(format!(
                "sample: horizon {horizon} exceeds the sliding_window {w} (SWA kernel is Phase 8)"
            )));
        }
    }
    let vocab = cfg.vocab_size;
    let mut rng = SplitMix64::new(seed);
    let mut ids = input_ids.to_contiguous()?.to_f64s();
    let mut cur_len = s;
    let mut logprobs: Vec<Vec<f64>> = vec![Vec::new(); b];
    for _step in 0..max_new_tokens {
        let cur = Tensor::from_f64s(
            ids.clone(),
            Shape::new(vec![b, cur_len])?,
            input_ids.dtype(),
        )?;
        let logits = model.forward(&cur)?;
        let last = logits.data().to_f64s();
        // last position's row for each batch element
        let mut new_ids = Vec::with_capacity(b);
        for (bi, row_lp) in logprobs.iter_mut().enumerate() {
            let base = bi * cur_len * vocab + (cur_len - 1) * vocab;
            let row = &last[base..base + vocab];
            let (id, lp) = sample_token(row, temperature, &mut rng)?;
            new_ids.push(id as f64);
            row_lp.push(lp);
        }
        ids.extend(new_ids);
        cur_len += 1;
    }
    Ok(Sampled {
        tokens: Tensor::from_f64s(ids, Shape::new(vec![b, cur_len])?, input_ids.dtype())?,
        logprobs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use t4_core::DType;

    fn toy_gpt() -> CausalLM {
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
        CausalLM::Gpt(t4_models::GptCausalLM::new(&cfg, 5, DType::F64).expect("toy gpt"))
    }

    fn ids(b: usize, s: usize) -> Tensor {
        Tensor::from_f64s(
            (0..b * s).map(|i| ((i * 5 + 1) % 10) as f64).collect(),
            Shape::new(vec![b, s]).unwrap(),
            DType::I64,
        )
        .unwrap()
    }

    #[test]
    fn sample_token_matches_distribution_at_low_temperature() {
        // Very peaked logits at temperature 0.01: essentially argmax.
        let mut rng = SplitMix64::new(1);
        let row = vec![0.0, 0.0, 8.0, 0.0, 0.0];
        for _ in 0..50 {
            let (id, lp) = sample_token(&row, 0.01, &mut rng).unwrap();
            assert_eq!(id, 2);
            assert!((lp - 0.0).abs() < 0.1); // ~log 1
        }
    }

    #[test]
    fn sample_token_is_multinomial_at_high_temperature() {
        // Uniform logits at temperature 10 → uniform multinomial; 1000
        // draws over 4 classes should hit all of them with roughly equal
        // counts (each within [100, 400]).
        let mut rng = SplitMix64::new(2);
        let row = vec![0.0f64; 4];
        let mut counts = [0usize; 4];
        let n = 1000;
        for _ in 0..n {
            let (id, _) = sample_token(&row, 10.0, &mut rng).unwrap();
            counts[id] += 1;
        }
        for (c, k) in counts.iter().enumerate() {
            assert!(*k > 100 && *k < 400, "class {c} count {k}");
        }
    }

    #[test]
    fn sample_token_lp_matches_log_softmax() {
        // The reported logprob equals log_softmax(logits/temp)[chosen].
        let row = vec![1.0, 3.0, -1.0, 0.5];
        let temp = 0.7;
        let mut rng = SplitMix64::new(3);
        // scaled logits' log-softmax by hand
        let scaled: Vec<f64> = row.iter().map(|x| x / temp).collect();
        let m = scaled.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = scaled.iter().map(|x| (x - m).exp()).sum();
        let want: Vec<f64> = scaled.iter().map(|x| x - m - z.ln()).collect();
        for _ in 0..20 {
            let (id, lp) = sample_token(&row, temp, &mut rng).unwrap();
            assert!((lp - want[id]).abs() < 1e-9, "{lp} vs {}", want[id]);
        }
    }

    #[test]
    fn sample_deterministic_and_shaped() {
        let model = toy_gpt();
        let a = sample(&model, &ids(2, 4), 3, 1.0, 99).unwrap();
        let b = sample(&model, &ids(2, 4), 3, 1.0, 99).unwrap();
        assert_eq!(a.tokens.dims(), vec![2, 7]);
        assert_eq!(a.tokens.to_f64s(), b.tokens.to_f64s());
        assert_eq!(a.logprobs.len(), 2);
        assert_eq!(a.logprobs[0].len(), 3);
        assert!(a.logprobs.iter().all(|r| r.iter().all(|v| v.is_finite())));
        // tokens are in range
        assert!(a
            .tokens
            .to_f64s()
            .iter()
            .all(|t| (*t as i64) >= 0 && (*t as i64) < 12));
        // horizon + guards
        assert!(sample(&model, &ids(2, 4), 13, 1.0, 1).is_err()); // 4+13 > 16
        assert!(sample(&model, &ids(2, 4), 3, 0.0, 1).is_err());
        let bad = Tensor::from_f64s(vec![1.0], Shape::new(vec![1]).unwrap(), DType::I64).unwrap();
        assert!(sample(&model, &bad, 1, 1.0, 1).is_err());
    }
}
