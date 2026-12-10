//! GPT-2-style causal LM (Phase 4) — the second family T4 runs.
//!
//! Differences from the Llama family ([`crate::model`]) are exactly the
//! ones GPT-2 ships: **learned positional embeddings** (no RoPE),
//! **LayerNorm** with weight+bias (not RMSNorm), a **`gelu_new`** MLP
//! (not SwiGLU), plain MHA (no GQA), and HF **Conv1D weight orientation**
//! `[in, out]` (forward is `x @ W + b`, no transpose). The fused
//! `c_attn` projection `[in, 3·hidden]` is split into Q/K/V by the new
//! differentiable [`t4_autograd::ops::narrow`] — so the checkpoint's single
//! weight stays one Var and gradients flow back into it whole.
//!
//! Embeddings are always tied: `lm_head` shares the `wte` node (GPT-2 has
//! no separate output embedding in any real checkpoint).

use t4_autograd::nn as ann;
use t4_autograd::{ops as aops, Var};
use t4_core::{DType, Error, Result, Shape};
use t4_tensor::Tensor;

use crate::lora::LoraAdapter;
use crate::ModelConfig;

/// One GPT-2 decoder layer. All fields are trainable [`Var`]s.
#[derive(Debug, Clone)]
pub struct GptBlock {
    pub(crate) cfg: ModelConfig,
    /// Pre-attention LayerNorm gain `[hidden]`.
    pub ln_1_w: Var,
    /// Pre-attention LayerNorm bias `[hidden]`.
    pub ln_1_b: Var,
    /// Fused QKV projection `[hidden, 3·hidden]` (HF Conv1D: `x @ W`).
    pub c_attn_w: Var,
    /// Fused QKV bias `[3·hidden]`.
    pub c_attn_b: Var,
    /// Attention output projection `[hidden, hidden]`.
    pub c_proj_w: Var,
    /// Attention output bias `[hidden]`.
    pub c_proj_b: Var,
    /// Pre-MLP LayerNorm gain `[hidden]`.
    pub ln_2_w: Var,
    /// Pre-MLP LayerNorm bias `[hidden]`.
    pub ln_2_b: Var,
    /// MLP input projection `[hidden, intermediate]`.
    pub c_fc_w: Var,
    /// MLP input bias `[intermediate]`.
    pub c_fc_b: Var,
    /// MLP output projection `[intermediate, hidden]`.
    pub mlp_c_proj_w: Var,
    /// MLP output bias `[hidden]`.
    pub mlp_c_proj_b: Var,
    /// LoRA adapters injected into this block's Conv1D layers (Phase 6),
    /// keyed by block-local target (`"attn.c_attn"`, `"mlp.c_fc"`, ...).
    /// Empty = a plain full-parameter block; see [`crate::lora`].
    pub lora: Vec<(String, LoraAdapter)>,
    /// The group-wise 4-bit packed payloads of the QLoRA base (Phase 7),
    /// keyed by the same block-local targets (stored over the canonical
    /// `[out, in]` orientation — the Conv1D `[in, out]` weight was
    /// transposed for quantization and back after); see [`crate::qlora`].
    pub qlora: Vec<(String, t4_quant::Quantized4)>,
    /// The double-quantization halves (Phase 8), as TransformerBlock's.
    pub qlora_dq: Vec<(String, t4_quant::DqScales)>,
    /// v1.0.2 payload-only QLoRA mode (see `TransformerBlock`).
    pub qlora_payload_only: bool,
    /// The `qlora_dq` halves are already folded (see `TransformerBlock`).
    pub qlora_dq_folded: bool,
    /// v1.0.2 activation checkpointing.
    pub gradient_checkpointing: bool,
}

impl GptBlock {
    /// Deterministic init (fan-in scaled matrices, zero biases, unit LN
    /// gains — the same recipe as the Llama-family block).
    pub fn new(config: &ModelConfig, seed: u64, dtype: DType) -> Result<GptBlock> {
        crate::validate_config(config)?;
        if config.architecture != crate::Architecture::Gpt {
            return Err(Error::InvalidArgument(
                "GptBlock is the GPT-2 family; use TransformerBlock for RoPE models".into(),
            ));
        }
        if !dtype.is_float() {
            return Err(Error::UnsupportedDtype {
                dtype,
                context: "GptBlock requires a float dtype".into(),
            });
        }
        let d = config.hidden_size;
        let inter = config.intermediate_size;
        let mk = |rows: usize, cols: usize, fan_in: usize, tag: u64| -> Result<Var> {
            let t = Tensor::rand(Shape::new(vec![rows, cols])?, dtype, seed.wrapping_add(tag))?;
            let scaled = t.mul_scalar(1.0 / (fan_in as f64).sqrt())?;
            Ok(Var::from_tensor(scaled, true))
        };
        let zeros = |n: usize| -> Result<Var> {
            Ok(Var::from_tensor(
                Tensor::zeros(Shape::new(vec![n])?, dtype)?,
                true,
            ))
        };
        let ones = |n: usize| -> Result<Var> {
            Ok(Var::from_tensor(
                Tensor::ones(Shape::new(vec![n])?, dtype)?,
                true,
            ))
        };
        Ok(GptBlock {
            cfg: config.clone(),
            ln_1_w: ones(d)?,
            ln_1_b: zeros(d)?,
            c_attn_w: mk(d, 3 * d, d, 1)?,
            c_attn_b: zeros(3 * d)?,
            c_proj_w: mk(d, d, d, 2)?,
            c_proj_b: zeros(d)?,
            ln_2_w: ones(d)?,
            ln_2_b: zeros(d)?,
            c_fc_w: mk(d, inter, d, 3)?,
            c_fc_b: zeros(inter)?,
            mlp_c_proj_w: mk(inter, d, inter, 4)?,
            mlp_c_proj_b: zeros(d)?,
            lora: Vec::new(),
            qlora: Vec::new(),
            qlora_dq: Vec::new(),
            qlora_payload_only: false,
            qlora_dq_folded: false,
            gradient_checkpointing: false,
        })
    }

    /// LayerNorm epsilon (HF GPT-2: 1e-5 unless the config overrides).
    pub fn ln_eps(&self) -> f64 {
        self.cfg.layer_norm_eps.unwrap_or(1e-5)
    }

    /// Forward over activations `x` `[batch, seq, hidden]`.
    pub fn forward(&self, x: &Var) -> Result<Var> {
        self.forward_with(x, None)
    }

    /// Forward with an optional additive attention mask (v1.0.2 padding /
    /// packed-sequence support). GPT-2 uses learned positions, so
    /// per-batch position ids are not applicable here.
    pub fn forward_with(&self, x: &Var, mask: Option<&Tensor>) -> Result<Var> {
        let dims = x.dims();
        if x.data().shape().rank() != 3 || dims[2] != self.cfg.hidden_size {
            return Err(Error::ShapeMismatch {
                expected: vec![
                    dims.first().copied().unwrap_or(1),
                    dims[1],
                    self.cfg.hidden_size,
                ],
                actual: dims,
                context: "GptBlock::forward expects [batch, seq, hidden]".into(),
            });
        }
        let attn_out = if self.gradient_checkpointing {
            let blk = self.clone();
            let mask = mask.cloned();
            t4_autograd::checkpoint_always(move |x| blk.attention_out(x, mask.as_ref()), x)?
        } else {
            self.attention_out(x, mask)?
        };
        let h = aops::add(x, &attn_out)?;
        let ff = if self.gradient_checkpointing {
            let blk = self.clone();
            t4_autograd::checkpoint_always(move |x| blk.ffn_out(x), &h)?
        } else {
            self.ffn_out(&h)?
        };
        aops::add(&h, &ff)
    }

    /// Attention sublayer output (pre-residual).
    fn attention_out(&self, x: &Var, mask: Option<&Tensor>) -> Result<Var> {
        let dims = x.dims();
        let (b, s, d) = (dims[0], dims[1], dims[2]);
        let heads = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim();
        let flat_n = b * s;
        let a = ann::layer_norm(x, &self.ln_1_w, &self.ln_1_b, self.ln_eps())?;
        let a_flat = aops::reshape(&a, vec![flat_n, d])?;
        let q = |target: &str| {
            if self.qlora_payload_only {
                self.quantized_of(target)
            } else {
                None
            }
        };
        let qkv = crate::lora::gpt_linear(
            &a_flat,
            &self.c_attn_w,
            &self.c_attn_b,
            self.lora_of("attn.c_attn"),
            q("attn.c_attn"),
        )?;
        let qv = aops::narrow(&qkv, 1, 0, d)?;
        let kv = aops::narrow(&qkv, 1, d, d)?;
        let vv = aops::narrow(&qkv, 1, 2 * d, d)?;
        let qv = aops::permute(
            &aops::reshape(&qv, vec![b, s, heads, hd])?,
            vec![0, 2, 1, 3],
        )?;
        let kv = aops::permute(
            &aops::reshape(&kv, vec![b, s, heads, hd])?,
            vec![0, 2, 1, 3],
        )?;
        let vv = aops::permute(
            &aops::reshape(&vv, vec![b, s, heads, hd])?,
            vec![0, 2, 1, 3],
        )?;
        let attn = ann::attention_with_mask(&qv, &kv, &vv, mask, true)?;
        let attn_seq = aops::permute(
            &aops::reshape(&attn, vec![b, heads, s, hd])?,
            vec![0, 2, 1, 3],
        )?;
        let attn_out = crate::lora::gpt_linear(
            &aops::reshape(&attn_seq, vec![flat_n, d])?,
            &self.c_proj_w,
            &self.c_proj_b,
            self.lora_of("attn.c_proj"),
            q("attn.c_proj"),
        )?;
        aops::reshape(&attn_out, vec![b, s, d])
    }

    /// Feed-forward sublayer output (pre-residual).
    fn ffn_out(&self, h: &Var) -> Result<Var> {
        let dims = h.dims();
        let (b, s, d) = (dims[0], dims[1], dims[2]);
        let flat_n = b * s;
        let m = ann::layer_norm(h, &self.ln_2_w, &self.ln_2_b, self.ln_eps())?;
        let m_flat = aops::reshape(&m, vec![flat_n, d])?;
        let q = |target: &str| {
            if self.qlora_payload_only {
                self.quantized_of(target)
            } else {
                None
            }
        };
        let fc = crate::lora::gpt_linear(
            &m_flat,
            &self.c_fc_w,
            &self.c_fc_b,
            self.lora_of("mlp.c_fc"),
            q("mlp.c_fc"),
        )?;
        let act = ann::gelu_new(&fc)?;
        let mo = crate::lora::gpt_linear(
            &act,
            &self.mlp_c_proj_w,
            &self.mlp_c_proj_b,
            self.lora_of("mlp.c_proj"),
            q("mlp.c_proj"),
        )?;
        aops::reshape(&mo, vec![b, s, d])
    }

    /// Name → var pairs in HF GPT-2 naming (`ln_1`, `attn.c_attn`, ...).
    pub fn named_parameters(&self) -> Vec<(String, Var)> {
        vec![
            ("ln_1.weight".into(), self.ln_1_w.clone()),
            ("ln_1.bias".into(), self.ln_1_b.clone()),
            ("attn.c_attn.weight".into(), self.c_attn_w.clone()),
            ("attn.c_attn.bias".into(), self.c_attn_b.clone()),
            ("attn.c_proj.weight".into(), self.c_proj_w.clone()),
            ("attn.c_proj.bias".into(), self.c_proj_b.clone()),
            ("ln_2.weight".into(), self.ln_2_w.clone()),
            ("ln_2.bias".into(), self.ln_2_b.clone()),
            ("mlp.c_fc.weight".into(), self.c_fc_w.clone()),
            ("mlp.c_fc.bias".into(), self.c_fc_b.clone()),
            ("mlp.c_proj.weight".into(), self.mlp_c_proj_w.clone()),
            ("mlp.c_proj.bias".into(), self.mlp_c_proj_b.clone()),
        ]
    }

    /// The config the block was built from.
    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// The group-wise 4-bit payload quantized onto `target`, if QLoRA is
    /// enabled (Phase 7).
    pub fn quantized_of(&self, target: &str) -> Option<&t4_quant::Quantized4> {
        self.qlora.iter().find(|(t, _)| t == target).map(|(_, q)| q)
    }
}

/// The GPT-2 causal LM: `wte`/`wpe` embeddings → blocks → `ln_f` → tied
/// LM head.
#[derive(Debug, Clone)]
pub struct GptCausalLM {
    pub(crate) cfg: ModelConfig,
    /// Token embedding `[vocab, hidden]` (doubles as the LM head).
    pub wte: Var,
    /// Learned positional embedding `[max_positions, hidden]`.
    pub wpe: Var,
    /// Decoder layers.
    pub blocks: Vec<GptBlock>,
    /// Final LayerNorm gain `[hidden]`.
    pub ln_f_w: Var,
    /// Final LayerNorm bias `[hidden]`.
    pub ln_f_b: Var,
    /// Tied LM head — the *same* Var node as `wte`.
    pub lm_head: Var,
}

impl GptCausalLM {
    /// Deterministic init for the training-from-scratch path.
    pub fn new(config: &ModelConfig, seed: u64, dtype: DType) -> Result<GptCausalLM> {
        crate::validate_config(config)?;
        if config.architecture != crate::Architecture::Gpt {
            return Err(Error::InvalidArgument(
                "GptCausalLM is the GPT-2 family; use LlamaCausalLM for RoPE models".into(),
            ));
        }
        if !dtype.is_float() {
            return Err(Error::UnsupportedDtype {
                dtype,
                context: "GptCausalLM requires a float dtype".into(),
            });
        }
        let d = config.hidden_size;
        let scale = 1.0 / (d as f64).sqrt();
        let wte = Tensor::rand(Shape::new(vec![config.vocab_size, d])?, dtype, seed)?
            .mul_scalar(scale)?;
        let wpe = Tensor::rand(
            Shape::new(vec![config.max_position_embeddings, d])?,
            dtype,
            seed.wrapping_add(0x9e37),
        )?
        .mul_scalar(scale)?;
        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            blocks.push(GptBlock::new(
                config,
                seed.wrapping_add(i as u64).wrapping_mul(37),
                dtype,
            )?);
        }
        let wte_var = Var::from_tensor(wte, true);
        Ok(GptCausalLM {
            cfg: config.clone(),
            wte: wte_var.clone(), // tied head shares the node
            wpe: Var::from_tensor(wpe, true),
            blocks,
            ln_f_w: Var::from_tensor(Tensor::ones(Shape::new(vec![d])?, dtype)?, true),
            ln_f_b: Var::from_tensor(Tensor::zeros(Shape::new(vec![d])?, dtype)?, true),
            lm_head: wte_var,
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
    pub fn forward(&self, input_ids: &Tensor) -> Result<Var> {
        self.forward_with(input_ids, None, None)
    }

    /// Forward with an additive attention mask. GPT-2 uses learned
    /// positions, so `position_ids` (if given) must be the default
    /// `0..seq` on every row; packed conversations that reset positions
    /// are not representable in this family and error honestly.
    pub fn forward_with(
        &self,
        input_ids: &Tensor,
        mask: Option<&Tensor>,
        position_ids: Option<&Tensor>,
    ) -> Result<Var> {
        let tok = self.token_embed(input_ids)?;
        let hn = self.trunk_with(&tok, mask, position_ids)?;
        self.head(&hn)
    }

    /// Token embedding alone (Phase 10 seam — see
    /// [`crate::CausalLM::token_embed`]): the `wte` lookup, **no
    /// positions** (the trunk adds them over the full fused length, so an
    /// image-prefix sequence is one long sequence).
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
                "seq {s} exceeds n_positions {}",
                self.cfg.max_position_embeddings
            )));
        }
        ann::embedding(input_ids, &self.wte) // [B, S, D]
    }

    /// The trunk (Phase 10 seam — see [`crate::CausalLM::trunk`]):
    /// `h [B,S,H]` (+ learned positions `wpe[0..S]`) → blocks → `ln_f`.
    pub fn trunk(&self, h: &Var) -> Result<Var> {
        self.trunk_with(h, None, None)
    }

    /// The trunk with an additive mask (see [`Self::forward_with`]).
    pub fn trunk_with(
        &self,
        h: &Var,
        mask: Option<&Tensor>,
        position_ids: Option<&Tensor>,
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
        let s = dims[1];
        if let Some(p) = position_ids {
            if p.dims().len() != 2 || p.dims()[0] != dims[0] || p.dims()[1] != s {
                return Err(Error::ShapeMismatch {
                    expected: vec![dims[0], s],
                    actual: p.dims().to_vec(),
                    context: "GPT-2 position_ids must be [batch, seq]".into(),
                });
            }
            let v = p.to_f64s();
            for (i, x) in v.iter().enumerate() {
                if *x != (i % s) as f64 {
                    return Err(Error::InvalidArgument(
                        "GPT-2 uses learned positions and cannot reset position ids for \
                         packed conversations; use padding (no position_ids) or a RoPE model"
                            .into(),
                    ));
                }
            }
        }
        // x = h + wpe[0..s]  (learned positions over the full length)
        let positions = Tensor::from_f64s(
            (0..s).map(|p| p as f64).collect(),
            Shape::new(vec![s])?,
            DType::I64,
        )?;
        let pos = ann::embedding(&positions, &self.wpe)?; // [S, D]
        let mut hh = aops::add(h, &pos)?; // broadcast [S,D] -> [B,S,D]
        for blk in &self.blocks {
            hh = blk.forward_with(&hh, mask)?;
        }
        ann::layer_norm(
            &hh,
            &self.ln_f_w,
            &self.ln_f_b,
            self.cfg.layer_norm_eps.unwrap_or(1e-5),
        )
    }

    /// The LM head (Phase 10 seam — see [`crate::CausalLM::head`]):
    /// post-trunk hidden `[B,S,H]` → logits `[B,S,V]` (tied `wte` head).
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
        // Tied head: logits = h @ wte^T.
        let logits = aops::matmul(&flat, &aops::transpose(&self.wte, 0, 1)?)?; // [B*S, V]
        aops::reshape(&logits, vec![b, s, self.cfg.vocab_size])
    }

    /// Hidden states after the full trunk (Phase 10 seam — see
    /// [`crate::CausalLM::forward_hidden`]) — the surface reward/value
    /// heads read.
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

    /// Full HF-style names (see [`crate::CausalLM::named_parameters`]).
    /// `lm_head.weight` is the same Var as `transformer.wte.weight` (tied).
    pub fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut out = vec![
            ("transformer.wte.weight".into(), self.wte.clone()),
            ("transformer.wpe.weight".into(), self.wpe.clone()),
        ];
        for (i, blk) in self.blocks.iter().enumerate() {
            for (name, w) in blk.named_parameters() {
                out.push((format!("transformer.h.{i}.{name}"), w));
            }
        }
        out.push(("transformer.ln_f.weight".into(), self.ln_f_w.clone()));
        out.push(("transformer.ln_f.bias".into(), self.ln_f_b.clone()));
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
            architecture: Architecture::Gpt,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: None,
            intermediate_size: 64, // 4 * n_embd
            vocab_size: 64,
            max_position_embeddings: 32,
            rms_norm_eps: 0.0,
            rope_theta: None,
            head_dim_override: None,
            tie_word_embeddings: true,
            sliding_window: None,
            layer_norm_eps: Some(1e-5),
        }
    }

    fn ids() -> Tensor {
        Tensor::from_f64s(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            Shape::new(vec![2, 4]).unwrap(),
            DType::I64,
        )
        .unwrap()
    }

    fn x_var(seed: u64) -> Var {
        Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 5, 16]).unwrap(), DType::F64, seed).unwrap(),
            true,
        )
    }

    #[test]
    fn block_forward_shape_finiteness_determinism() {
        let cfg = toy_config();
        let b1 = GptBlock::new(&cfg, 7, DType::F64).unwrap();
        let y = b1.forward(&x_var(3)).unwrap();
        assert_eq!(y.dims(), vec![2, 5, 16]);
        assert!(y.data().to_f64s().iter().all(|v| v.is_finite()));
        let b2 = GptBlock::new(&cfg, 7, DType::F64).unwrap();
        let y2 = b2.forward(&x_var(3)).unwrap();
        assert!(y.data().allclose(&y2.data(), 1e-12, 1e-12).unwrap());
    }

    #[test]
    fn block_gradient_check_via_model() {
        // The block is differentiable w.r.t. its input (central differences).
        let cfg = toy_config();
        let b = GptBlock::new(&cfg, 23, DType::F64).unwrap();
        let x0 = x_var(31);
        let base = x0.data().to_f64s();
        for i in (0..base.len()).step_by(13) {
            let mut up = base.clone();
            up[i] += 1e-6;
            let mut dn = base.clone();
            dn[i] -= 1e-6;
            let f = |vals: Vec<f64>| -> f64 {
                let xv = Var::from_tensor(
                    Tensor::from_f64s(vals, Shape::new(vec![2, 5, 16]).unwrap(), DType::F64)
                        .unwrap(),
                    true,
                );
                let y = b.forward(&xv).unwrap();
                sum_all(&mul(&y, &y).unwrap())
                    .unwrap()
                    .data()
                    .item_f64()
                    .unwrap()
            };
            let numeric = (f(up) - f(dn)) / 2e-6;
            let y = b.forward(&x0).unwrap();
            let loss = sum_all(&mul(&y, &y).unwrap()).unwrap();
            loss.backward().unwrap();
            let auto = x0.grad().unwrap().to_f64s()[i];
            assert!(
                (auto - numeric).abs() <= 1e-4 * (1.0 + numeric.abs()),
                "x[{i}]: autograd {auto} vs numeric {numeric}"
            );
            x0.zero_grad();
        }
    }

    #[test]
    fn model_forward_and_backward() {
        let m = GptCausalLM::new(&toy_config(), 7, DType::F64).unwrap();
        let y = m.forward(&ids()).unwrap();
        assert_eq!(y.dims(), vec![2, 4, 64]);
        assert!(y.data().to_f64s().iter().all(|v| v.is_finite()));
        let loss = sum_all(&mul(&y, &y).unwrap()).unwrap();
        loss.backward().unwrap();
        // tied: both roles accumulate into the same gradient slot
        assert!(m.wte.grad().is_some());
        for (name, w) in m.named_parameters() {
            assert!(
                w.grad().unwrap().to_f64s().iter().all(|v| v.is_finite()),
                "{name} non-finite grads"
            );
        }
    }

    #[test]
    fn deterministic_model_init() {
        let a = GptCausalLM::new(&toy_config(), 7, DType::F64).unwrap();
        let b = GptCausalLM::new(&toy_config(), 7, DType::F64).unwrap();
        let ya = a.forward(&ids()).unwrap();
        let yb = b.forward(&ids()).unwrap();
        assert!(ya.data().allclose(&yb.data(), 1e-12, 1e-12).unwrap());
    }

    #[test]
    fn guards() {
        let m = GptCausalLM::new(&toy_config(), 7, DType::F64).unwrap();
        let bad =
            Tensor::from_f64s(vec![1.0, 2.0], Shape::new(vec![2]).unwrap(), DType::I64).unwrap();
        assert!(m.forward(&bad).is_err()); // rank 1
        let badf =
            Tensor::from_f64s(vec![1.0, 2.0], Shape::new(vec![1, 2]).unwrap(), DType::F32).unwrap();
        assert!(m.forward(&badf).is_err()); // float ids
        let oov = Tensor::from_f64s(
            vec![999.0, 1.0],
            Shape::new(vec![1, 2]).unwrap(),
            DType::I64,
        )
        .unwrap();
        assert!(m.forward(&oov).is_err()); // out of vocab
                                           // seq beyond n_positions
        let long: Vec<f64> = (0..40).map(|i| (i % 60) as f64).collect();
        let long = Tensor::from_f64s(long, Shape::new(vec![1, 40]).unwrap(), DType::I64).unwrap();
        let err = m.forward(&long).unwrap_err();
        assert!(err.to_string().contains("n_positions"));
        // non-GPT config refused
        let mut llama_cfg = toy_config();
        llama_cfg.architecture = Architecture::Llama;
        assert!(GptCausalLM::new(&llama_cfg, 1, DType::F64).is_err());
        assert!(GptBlock::new(&llama_cfg, 1, DType::F64).is_err());
        assert!(GptCausalLM::new(&toy_config(), 1, DType::I64).is_err());
    }

    #[test]
    fn names_are_full_hf_names_and_head_is_tied() {
        let m = GptCausalLM::new(&toy_config(), 3, DType::F64).unwrap();
        let named = m.named_parameters();
        let names: Vec<&str> = named.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.contains(&"transformer.wte.weight"));
        assert!(names.contains(&"transformer.wpe.weight"));
        assert!(names.contains(&"transformer.h.0.attn.c_attn.weight"));
        assert!(names.contains(&"transformer.h.1.mlp.c_proj.bias"));
        assert!(names.contains(&"transformer.ln_f.weight"));
        assert!(names.contains(&"lm_head.weight"));
        // 2 embeddings + 2 layers * 12 + 2 ln_f + 1 head = 29
        assert_eq!(names.len(), 29);
        // lm_head is literally the wte node (tied): mutating one is
        // observable through the other.
        let zeroed = Tensor::zeros(Shape::new(vec![64, 16]).unwrap(), DType::F64).unwrap();
        m.lm_head.set_data(zeroed).unwrap();
        assert!(m.wte.data().to_f64s().iter().all(|&v| v == 0.0));
    }
}
