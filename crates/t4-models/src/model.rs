//! The full causal language models (Phase 4).
//!
//! [`LlamaCausalLM`] stacks what the Phase 3 block provides into a model:
//! token embedding → `num_hidden_layers` × [`TransformerBlock`] → final
//! RMSNorm → LM head over the vocabulary. Everything is differentiable —
//! the loaded model is training-ready (Phase 5), not just inference-ready.
//!
//! [`CausalLM`] is the front door: it dispatches between the two families
//! T4 actually runs (Llama-family and GPT-2, see [`gpt`]), and owns the
//! greedy-generation loop shared by both.

use std::collections::HashSet;

use t4_autograd::nn as ann;
use t4_autograd::{ops as aops, Var};
use t4_core::{DType, Device, Error, Result};
use t4_tensor::Tensor;

use crate::gpt::GptCausalLM;
use crate::{ModelConfig, TransformerBlock};

/// Either family T4 runs, behind one interface.
#[derive(Debug, Clone)]
pub enum CausalLM {
    /// Llama / Mistral / Qwen (RoPE + GQA + SwiGLU).
    Llama(LlamaCausalLM),
    /// GPT-2 (learned positions + LayerNorm + gelu_new MLP).
    Gpt(GptCausalLM),
}

impl CausalLM {
    /// Forward over `input_ids` `[batch, seq]` (integer tensor) → logits
    /// `[batch, seq, vocab]`. Fully differentiable w.r.t. every weight.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Var> {
        match self {
            CausalLM::Llama(m) => m.forward(input_ids),
            CausalLM::Gpt(m) => m.forward(input_ids),
        }
    }

    /// Forward with an additive attention mask and per-batch position ids
    /// (v1.0.2 supervised training; see the family `forward_with`).
    pub fn forward_with_options(
        &self,
        input_ids: &Tensor,
        mask: Option<&Tensor>,
        positions: Option<&Tensor>,
    ) -> Result<Var> {
        match self {
            CausalLM::Llama(m) => m.forward_with(input_ids, mask, positions),
            CausalLM::Gpt(m) => m.forward_with(input_ids, mask, positions),
        }
    }

    /// Enable activation checkpointing on every block (recompute in
    /// backward; gradients stay exact, activation memory drops).
    pub fn set_gradient_checkpointing(&mut self, enabled: bool) {
        match self {
            CausalLM::Llama(m) => m.set_gradient_checkpointing(enabled),
            CausalLM::Gpt(m) => m.set_gradient_checkpointing(enabled),
        }
    }

    /// Whether activation checkpointing is enabled.
    pub fn gradient_checkpointing(&self) -> bool {
        match self {
            CausalLM::Llama(m) => m.gradient_checkpointing(),
            CausalLM::Gpt(m) => m.gradient_checkpointing(),
        }
    }

    /// **Phase 10 seam** — the token embedding alone: `input_ids` `[B,S]`
    /// → `[B,S,H]` (Llama: `embed_tokens`; GPT: `wte`, no positions).
    /// The VLM's fused-embedding forward starts here (image tokens
    /// concatenate onto this), and reward/value heads chain off
    /// [`CausalLM::forward_hidden`]. Same guards as [`Self::forward`].
    pub fn token_embed(&self, input_ids: &Tensor) -> Result<Var> {
        match self {
            CausalLM::Llama(m) => m.token_embed(input_ids),
            CausalLM::Gpt(m) => m.token_embed(input_ids),
        }
    }

    /// **Phase 10 seam** — the transformer trunk: hidden states
    /// `[B,S,H]` → blocks → final norm → `[B,S,H]` (GPT adds its learned
    /// positions `wpe[0..S]` first — so a fused image-prefix sequence is
    /// positioned exactly like one long sequence).
    pub fn trunk(&self, h: &Var) -> Result<Var> {
        match self {
            CausalLM::Llama(m) => m.trunk(h),
            CausalLM::Gpt(m) => m.trunk(h),
        }
    }

    /// **Phase 10 seam** — the LM head: post-trunk hidden `[B,S,H]` →
    /// logits `[B,S,V]`.
    pub fn head(&self, hn: &Var) -> Result<Var> {
        match self {
            CausalLM::Llama(m) => m.head(hn),
            CausalLM::Gpt(m) => m.head(hn),
        }
    }

    /// **Phase 10 seam** — hidden states after the full trunk (embedding
    /// → blocks → final norm, no LM head): the surface the reward and
    /// value heads of `t4-rl` read — last position for sequence rewards,
    /// every position for token-level values.
    pub fn forward_hidden(&self, input_ids: &Tensor) -> Result<Var> {
        match self {
            CausalLM::Llama(m) => m.forward_hidden(input_ids),
            CausalLM::Gpt(m) => m.forward_hidden(input_ids),
        }
    }

    /// **Phase 10 seam** — forward from pre-made embeddings `h [B,S,H]`
    /// (trunk → head): the VLM's fused image+text sequence enters here.
    pub fn forward_from_embed(&self, h: &Var) -> Result<Var> {
        match self {
            CausalLM::Llama(m) => m.forward_from_embed(h),
            CausalLM::Gpt(m) => m.forward_from_embed(h),
        }
    }

    /// Name → var pairs with **full HF names** (`model.embed_tokens.weight`,
    /// `transformer.h.0.attn.c_attn.weight`, `lm_head.weight`, ...): the
    /// serialization surface for Phase 6 LoRA targets and checkpointing.
    /// With tied embeddings, `lm_head.weight` is the *same* Var as the token
    /// embedding (gradient accumulation covers both roles — by design, as
    /// in the reference implementations).
    pub fn named_parameters(&self) -> Vec<(String, Var)> {
        match self {
            CausalLM::Llama(m) => m.named_parameters(),
            CausalLM::Gpt(m) => m.named_parameters(),
        }
    }

    /// Move every parameter (and LoRA adapter) to `device`, in place.
    ///
    /// Returns the number of parameters actually moved. This is how the
    /// device-resident training path starts: load/inject on the host, then
    /// move once, before the trainer loop. Moving to CUDA requires
    /// `t4_kernels::install_gpu_backend()`; without it the call reports the
    /// missing backend instead of pretending.
    pub fn to_device(&mut self, device: Device) -> Result<usize> {
        let mut params = self.named_parameters();
        params.extend(self.lora_parameters());
        let mut seen = HashSet::new();
        let mut moved = 0usize;
        for (_, var) in params {
            if !seen.insert(var.id()) {
                continue;
            }
            if var.data().device() == device {
                continue;
            }
            let t = var.data().to_device(device)?;
            var.set_data(t)?;
            moved += 1;
        }
        Ok(moved)
    }

    /// The device the model's parameters live on (the first parameter's
    /// device; all parameters always share one device).
    pub fn device(&self) -> Device {
        self.named_parameters()
            .first()
            .map(|(_, v)| v.data().device())
            .unwrap_or(Device::Cpu)
    }

    /// The config the model was built from.
    pub fn config(&self) -> &ModelConfig {
        match self {
            CausalLM::Llama(m) => m.config(),
            CausalLM::Gpt(m) => m.config(),
        }
    }

    /// Convert every parameter **and every injected LoRA adapter** to
    /// `dtype` (the compute dtype). The loader brings weights up to F32;
    /// this is the door a `float16` request uses. Refuses non-float dtypes.
    ///
    /// Host-side: `Tensor::to_dtype` refuses device storage, so call this
    /// before [`CausalLM::to_device`]. A dtype change after adapters are
    /// injected would otherwise leave `A`/`B` in the old dtype and every
    /// adapter matmul would fail its dtype check.
    pub fn set_compute_dtype(&mut self, dtype: DType) -> Result<()> {
        if !dtype.is_float() {
            return Err(Error::UnsupportedDtype {
                dtype,
                context: "set_compute_dtype requires a float dtype".into(),
            });
        }
        for (_, v) in self.named_parameters() {
            if v.dtype() != dtype {
                let t = v.data().to_dtype(dtype)?;
                v.set_data(t)?;
            }
        }
        for (_, v) in self.lora_parameters() {
            if v.dtype() != dtype {
                let t = v.data().to_dtype(dtype)?;
                v.set_data(t)?;
            }
        }
        Ok(())
    }

    /// Total parameter element count, counting every `named_parameters()`
    /// entry (a tied lm_head therefore counts once under each name — the
    /// *stored* weight count is this minus `vocab * hidden` when tied).
    pub fn num_parameters(&self) -> usize {
        self.named_parameters()
            .iter()
            .map(|(_, w)| w.data().numel())
            .sum()
    }

    /// Greedy (argmax) decoding: appends up to `max_new_tokens` tokens,
    /// re-running the full forward each step (no KV cache — Phase 8). The
    /// returned tensor is `[batch, seq + generated]` in I64.
    ///
    /// Errors honestly instead of running wrong: the horizon is bounded by
    /// `max_position_embeddings`, and for Mistral checkpoints by the
    /// sliding window (the SWA kernel is Phase 8).
    pub fn generate_greedy(&self, input_ids: &Tensor, max_new_tokens: usize) -> Result<Tensor> {
        let cfg = self.config();
        let (b, s) = (input_ids.dims()[0], input_ids.dims()[1]);
        let horizon = s + max_new_tokens;
        if horizon > cfg.max_position_embeddings {
            return Err(Error::InvalidArgument(format!(
                "generate: horizon {horizon} exceeds max_position_embeddings {}",
                cfg.max_position_embeddings
            )));
        }
        if let Some(w) = cfg.sliding_window {
            if horizon > w {
                return Err(Error::NotImplemented(format!(
                    "generate: horizon {horizon} exceeds the sliding_window {w} of this \
                     Mistral checkpoint — the sliding-window attention kernel is Phase 8; \
                     causal attention is exact only up to the window"
                )));
            }
        }
        let vocab = cfg.vocab_size;
        let mut ids = input_ids.to_contiguous()?.to_f64s();
        let mut cur_len = s;
        for _ in 0..max_new_tokens {
            let cur = Tensor::from_f64s(
                ids.clone(),
                t4_core::Shape::new(vec![b, cur_len])?,
                input_ids.dtype(),
            )?;
            let logits = self.forward(&cur)?;
            let last = logits.data().to_f64s();
            // last row for each batch element: offset (b_i * cur_len * vocab) + (cur_len-1)*vocab
            let mut new_ids = Vec::with_capacity(b);
            for bi in 0..b {
                let base = bi * cur_len * vocab + (cur_len - 1) * vocab;
                let (mut best, mut best_i) = (f64::NEG_INFINITY, 0usize);
                for (t, &v) in last[base..base + vocab].iter().enumerate() {
                    if v > best {
                        best = v;
                        best_i = t;
                    }
                }
                new_ids.push(best_i as f64);
            }
            ids.extend(new_ids);
            cur_len += 1;
        }
        Tensor::from_f64s(
            ids,
            t4_core::Shape::new(vec![b, cur_len])?,
            input_ids.dtype(),
        )
    }
}

/// The Llama-family causal LM (Llama / Mistral / Qwen).
#[derive(Debug, Clone)]
pub struct LlamaCausalLM {
    pub(crate) cfg: ModelConfig,
    /// Token embedding `[vocab, hidden]`.
    pub embed_tokens: Var,
    /// Decoder layers.
    pub blocks: Vec<TransformerBlock>,
    /// Final RMSNorm gain `[hidden]`.
    pub norm: Var,
    /// LM head `[vocab, hidden]`; a clone *sharing* `embed_tokens`'s node
    /// when the model ties word embeddings (Qwen2.5-0.5B, Llama-3.2-1B...).
    pub lm_head: Var,
}

impl LlamaCausalLM {
    /// Deterministically initialize (training-from-scratch path; loading
    /// uses the Phase 4 loader instead). Init mirrors the block recipe:
    /// fan-in-scaled uniform matrices, norm gains at one.
    pub fn new(config: &ModelConfig, seed: u64, dtype: DType) -> Result<LlamaCausalLM> {
        crate::validate_config(config)?;
        if config.architecture == crate::Architecture::Gpt {
            return Err(Error::InvalidArgument(
                "LlamaCausalLM is the RoPE/RMSNorm family; use GptCausalLM for GPT-2".into(),
            ));
        }
        if !dtype.is_float() {
            return Err(Error::UnsupportedDtype {
                dtype,
                context: "LlamaCausalLM requires a float dtype".into(),
            });
        }
        let hidden = config.hidden_size;
        let scale = 1.0 / (hidden as f64).sqrt();
        let emb = Tensor::rand(
            t4_core::Shape::new(vec![config.vocab_size, hidden])?,
            dtype,
            seed,
        )?
        .mul_scalar(scale)?;
        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            blocks.push(TransformerBlock::new(
                config,
                seed.wrapping_add(i as u64).wrapping_mul(31),
                dtype,
            )?);
        }
        Ok(LlamaCausalLM {
            cfg: config.clone(),
            embed_tokens: Var::from_tensor(emb, true),
            blocks,
            norm: Var::from_tensor(
                Tensor::ones(t4_core::Shape::new(vec![hidden])?, dtype)?,
                true,
            ),
            lm_head: Var::from_tensor(
                Tensor::rand(
                    t4_core::Shape::new(vec![config.vocab_size, hidden])?,
                    dtype,
                    seed.wrapping_add(0x5eed),
                )?
                .mul_scalar(scale)?,
                true,
            ),
        })
    }

    /// The config the model was built from.
    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Enable/disable activation checkpointing on every block.
    pub fn set_gradient_checkpointing(&mut self, enabled: bool) {
        for blk in &mut self.blocks {
            blk.gradient_checkpointing = enabled;
        }
    }

    /// Whether activation checkpointing is enabled.
    pub fn gradient_checkpointing(&self) -> bool {
        self.blocks
            .first()
            .map(|b| b.gradient_checkpointing)
            .unwrap_or(false)
    }

    /// Forward over `input_ids` `[batch, seq]` (integer dtype) → logits
    /// `[batch, seq, vocab]`.
    ///
    /// Split (Phase 10) into [`Self::token_embed`] + [`Self::trunk`] +
    /// [`Self::head`] — the op order is unchanged, so results are
    /// bit-identical to the pre-split forward.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Var> {
        self.forward_with(input_ids, None, None)
    }

    /// Forward with an additive attention mask and per-batch position ids
    /// (v1.0.2 packed-conversation training).
    pub fn forward_with(
        &self,
        input_ids: &Tensor,
        mask: Option<&Tensor>,
        positions: Option<&Tensor>,
    ) -> Result<Var> {
        let tok = self.token_embed(input_ids)?;
        let hn = self.trunk_with(&tok, mask, positions)?;
        self.head(&hn)
    }

    /// Token embedding alone (Phase 10 seam — see
    /// [`crate::CausalLM::token_embed`]): runs exactly the input guards
    /// of [`Self::forward`], then the lookup.
    pub fn token_embed(&self, input_ids: &Tensor) -> Result<Var> {
        if input_ids.shape().rank() != 2 {
            return Err(Error::ShapeMismatch {
                expected: vec![1, 1],
                actual: input_ids.dims().to_vec(),
                context: "forward expects [batch, seq] integer input_ids".into(),
            });
        }
        if !input_ids.dtype().is_integer() {
            return Err(Error::InvalidArgument(format!(
                "forward expects integer input_ids (token ids), got {}",
                input_ids.dtype()
            )));
        }
        let s = input_ids.dims()[1];
        if s > self.cfg.max_position_embeddings {
            return Err(Error::InvalidArgument(format!(
                "seq {s} exceeds max_position_embeddings {}",
                self.cfg.max_position_embeddings
            )));
        }
        if let Some(w) = self.cfg.sliding_window {
            if s > w {
                return Err(Error::NotImplemented(format!(
                    "seq {s} exceeds the sliding_window {w} of this checkpoint; causal \
                     attention is exact only up to the window (the SWA kernel is Phase 8)"
                )));
            }
        }
        ann::embedding(input_ids, &self.embed_tokens) // [B, S, H]
    }

    /// The trunk (Phase 10 seam — see [`crate::CausalLM::trunk`]): hidden
    /// states `[B,S,H]` → blocks → final RMSNorm → `[B,S,H]`.
    pub fn trunk(&self, h: &Var) -> Result<Var> {
        self.trunk_with(h, None, None)
    }

    /// The trunk with mask/positions (see [`Self::forward_with`]).
    pub fn trunk_with(
        &self,
        h: &Var,
        mask: Option<&Tensor>,
        positions: Option<&Tensor>,
    ) -> Result<Var> {
        let dims = h.dims();
        if dims.len() != 3 || dims[2] != self.cfg.hidden_size {
            return Err(Error::ShapeMismatch {
                expected: vec![
                    dims.first().copied().unwrap_or(1),
                    dims.get(1).copied().unwrap_or(1),
                    self.cfg.hidden_size,
                ],
                actual: dims,
                context: "trunk expects [batch, seq, hidden] of the model's width".into(),
            });
        }
        let mut h = h.clone();
        for blk in &self.blocks {
            h = blk.forward_with(&h, mask, positions)?;
        }
        ann::rms_norm(&h, &self.norm, self.cfg.rms_norm_eps)
    }

    /// The LM head (Phase 10 seam — see [`crate::CausalLM::head`]):
    /// post-trunk hidden `[B,S,H]` → logits `[B,S,V]`.
    pub fn head(&self, hn: &Var) -> Result<Var> {
        let dims = hn.dims();
        if dims.len() != 3 || dims[2] != self.cfg.hidden_size {
            return Err(Error::ShapeMismatch {
                expected: vec![
                    dims.first().copied().unwrap_or(1),
                    dims.get(1).copied().unwrap_or(1),
                    self.cfg.hidden_size,
                ],
                actual: dims,
                context: "head expects [batch, seq, hidden] of the model's width".into(),
            });
        }
        let (b, s) = (dims[0], dims[1]);
        let flat = aops::reshape(hn, vec![b * s, self.cfg.hidden_size])?;
        let logits = aops::matmul(&flat, &aops::transpose(&self.lm_head, 0, 1)?)?; // [B*S, V]
        aops::reshape(&logits, vec![b, s, self.cfg.vocab_size])
    }

    /// Hidden states after the full trunk (Phase 10 seam — see
    /// [`crate::CausalLM::forward_hidden`]): `token_embed` → blocks →
    /// final norm, **no LM head** — the surface reward/value heads read.
    pub fn forward_hidden(&self, input_ids: &Tensor) -> Result<Var> {
        let tok = self.token_embed(input_ids)?;
        self.trunk(&tok)
    }

    /// Forward from pre-made embeddings (Phase 10 seam — see
    /// [`crate::CausalLM::forward_from_embed`]): `h [B,S,H]` →
    /// trunk → head. The VLM's fused image+text sequence enters here.
    pub fn forward_from_embed(&self, h: &Var) -> Result<Var> {
        let hn = self.trunk(h)?;
        self.head(&hn)
    }

    /// Full HF-style names (see [`CausalLM::named_parameters`]).
    pub fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut out = vec![(
            "model.embed_tokens.weight".into(),
            self.embed_tokens.clone(),
        )];
        for (i, blk) in self.blocks.iter().enumerate() {
            for (name, w) in blk.named_parameters() {
                out.push((format!("model.layers.{i}.{name}"), w));
            }
        }
        out.push(("model.norm.weight".into(), self.norm.clone()));
        out.push(("lm_head.weight".into(), self.lm_head.clone()));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Architecture, ModelConfig};
    use t4_autograd::ops::{mul, sum_all};

    fn toy_config() -> ModelConfig {
        ModelConfig {
            architecture: Architecture::Llama,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2), // GQA
            intermediate_size: 32,
            vocab_size: 64,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-6,
            rope_theta: Some(10_000.0),
            head_dim_override: None,
            tie_word_embeddings: false,
            sliding_window: None,
            layer_norm_eps: None,
        }
    }

    fn ids() -> Tensor {
        Tensor::from_f64s(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            t4_core::Shape::new(vec![2, 4]).unwrap(),
            DType::I64,
        )
        .unwrap()
    }

    #[test]
    fn forward_shape_finiteness() {
        let m = LlamaCausalLM::new(&toy_config(), 7, DType::F64).unwrap();
        let y = m.forward(&ids()).unwrap();
        assert_eq!(y.dims(), vec![2, 4, 64]);
        assert!(y.data().to_f64s().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn compute_dtype_converts_injected_adapters_too() {
        let mut m = CausalLM::Llama(LlamaCausalLM::new(&toy_config(), 3, DType::F32).unwrap());
        crate::lora::enable_lora(&mut m, &crate::lora::LoraConfig::default()).unwrap();
        m.set_compute_dtype(DType::F16).unwrap();
        assert!(m
            .named_parameters()
            .iter()
            .all(|(_, v)| v.dtype() == DType::F16));
        assert!(m
            .lora_parameters()
            .iter()
            .all(|(_, v)| v.dtype() == DType::F16));
        let y = m.forward(&ids()).unwrap();
        assert_eq!(y.dtype(), DType::F16);
        assert!(y.data().to_f64s().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn deterministic_init() {
        let a = LlamaCausalLM::new(&toy_config(), 7, DType::F64).unwrap();
        let b = LlamaCausalLM::new(&toy_config(), 7, DType::F64).unwrap();
        let ya = a.forward(&ids()).unwrap();
        let yb = b.forward(&ids()).unwrap();
        assert!(ya.data().allclose(&yb.data(), 1e-12, 1e-12).unwrap());
    }

    #[test]
    fn backward_through_the_whole_model() {
        // sum(logits^2) backward: gradients exist on embedding, lm_head,
        // every block weight — the loaded models of Phase 5 train through
        // this exact path.
        let m = LlamaCausalLM::new(&toy_config(), 11, DType::F64).unwrap();
        let y = m.forward(&ids()).unwrap();
        let loss = sum_all(&mul(&y, &y).unwrap()).unwrap();
        loss.backward().unwrap();
        assert!(m.embed_tokens.grad().is_some());
        assert!(m.lm_head.grad().is_some());
        assert!(m.norm.grad().is_some());
        for (name, w) in m.named_parameters() {
            let g = w.grad().unwrap();
            assert!(
                g.to_f64s().iter().all(|v| v.is_finite()),
                "{name} has non-finite grads"
            );
        }
    }

    #[test]
    fn guards() {
        let m = LlamaCausalLM::new(&toy_config(), 7, DType::F64).unwrap();
        // wrong rank
        let bad = Tensor::from_f64s(
            vec![1.0, 2.0],
            t4_core::Shape::new(vec![2]).unwrap(),
            DType::I64,
        )
        .unwrap();
        assert!(m.forward(&bad).is_err());
        // float ids
        let badf = Tensor::from_f64s(
            vec![1.0, 2.0],
            t4_core::Shape::new(vec![1, 2]).unwrap(),
            DType::F64,
        )
        .unwrap();
        assert!(m.forward(&badf).is_err());
        // out-of-vocab id
        let oov = Tensor::from_f64s(
            vec![999.0, 1.0],
            t4_core::Shape::new(vec![1, 2]).unwrap(),
            DType::I64,
        )
        .unwrap();
        assert!(m.forward(&oov).is_err());
        // GPT config refused
        let mut gpt_cfg = toy_config();
        gpt_cfg.architecture = Architecture::Gpt;
        assert!(LlamaCausalLM::new(&gpt_cfg, 1, DType::F64).is_err());
        // non-float dtype refused
        assert!(LlamaCausalLM::new(&toy_config(), 1, DType::I64).is_err());
    }

    #[test]
    fn sliding_window_guard_and_generation() {
        let mut cfg = toy_config();
        cfg.sliding_window = Some(4);
        let m = LlamaCausalLM::new(&cfg, 7, DType::F64).unwrap();
        assert!(m.forward(&ids()).is_ok()); // seq 4 == window
        let long = Tensor::from_f64s(
            (0..10).map(|i| (i % 60) as f64).collect(),
            t4_core::Shape::new(vec![1, 10]).unwrap(),
            DType::I64,
        )
        .unwrap();
        let err = m.forward(&long).unwrap_err();
        assert!(err.to_string().contains("sliding_window"));
        // greedy generation respects the window too
        let cm = CausalLM::Llama(m);
        assert!(cm
            .generate_greedy(&ids(), 2)
            .unwrap_err()
            .to_string()
            .contains("sliding_window"));

        // and generation works inside the horizon
        let m2 = CausalLM::Llama(LlamaCausalLM::new(&toy_config(), 7, DType::F64).unwrap());
        let out = m2.generate_greedy(&ids(), 3).unwrap();
        assert_eq!(out.dims(), vec![2, 7]);
        // determinism: same model+ids => same continuation
        let out2 = m2.generate_greedy(&ids(), 3).unwrap();
        assert_eq!(out.to_f64s(), out2.to_f64s());
    }

    #[test]
    fn names_are_full_hf_names() {
        let m = LlamaCausalLM::new(&toy_config(), 3, DType::F64).unwrap();
        let named = m.named_parameters();
        let names: Vec<&str> = named.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.contains(&"model.embed_tokens.weight"));
        assert!(names.contains(&"model.layers.0.self_attn.q_proj.weight"));
        assert!(names.contains(&"model.layers.1.mlp.down_proj.weight"));
        assert!(names.contains(&"model.norm.weight"));
        assert!(names.contains(&"lm_head.weight"));
        // 1 embed + 2 layers * 9 + 1 norm + 1 head = 21
        assert_eq!(names.len(), 21);
        // every parameter requires grad (training-ready)
        assert!(m.named_parameters().iter().all(|(_, w)| w.requires_grad()));
    }
}
