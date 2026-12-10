//! The Llama-family transformer block (Phase 3).
//!
//! One pre-norm decoder layer over the Phase 3 primitives
//! (`t4-autograd::nn`), wired the way Llama/Qwen/Mistral/Gemma ship it:
//!
//! ```text
//! h   = x + W_o · attention(RMSNorm(x; norm1), RoPE, causal, GQA)
//! out = h + W_down · SwiGLU(RMSNorm(h; norm2))
//! ```
//!
//! * Weights are stored `[out_features, in_features]` (HF orientation) and
//!   applied as `x @ W^T` — the layout Phase 4's weight loader maps onto.
//! * GQA (`num_key_value_heads < num_attention_heads`) is expressed
//!   natively by the attention op.
//! * Initialization is deterministic per `(config, seed, dtype)` via the
//!   reproducible `Tensor::rand`: uniform in `[-1, 1)` scaled by
//!   `1/sqrt(fan_in)`; norm weights start at one (the common recipe).
//! * Backward works through the whole block — gradient-checked against
//!   central differences in the tests below; the training loop lives in
//!   `tests/integration/transformer_block.rs`.
//!
//! What this is **not** yet: a full model (token embedding, final norm,
//! LM head, positional handling for GPT-style learned positions and
//! checkpoint loading are Phase 4). `Architecture::Gpt` therefore errors
//! explicitly here instead of silently running the RoPE path.

use t4_autograd::nn as ann;
use t4_autograd::{ops as aops, Var};
use t4_core::{DType, Error, Result, Shape};
use t4_tensor::Tensor;

use crate::lora::LoraAdapter;
use crate::{Architecture, ModelConfig};

/// One decoder layer. All fields are trainable [`Var`]s.
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    pub(crate) cfg: ModelConfig,
    // ---- attention projections ----
    /// Query projection `[num_heads * head_dim, hidden]`.
    pub wq: Var,
    /// Key projection `[num_kv_heads * head_dim, hidden]`.
    pub wk: Var,
    /// Value projection `[num_kv_heads * head_dim, hidden]`.
    pub wv: Var,
    /// Output projection `[hidden, num_heads * head_dim]`.
    pub wo: Var,
    /// Query bias `[num_heads * head_dim]` (Qwen2 ships these; Llama/
    /// Mistral checkpoints omit them — `None` then, and `o_proj` never has
    /// a bias in this family).
    pub q_bias: Option<Var>,
    /// Key bias `[num_kv_heads * head_dim]` (Qwen2).
    pub k_bias: Option<Var>,
    /// Value bias `[num_kv_heads * head_dim]` (Qwen2; usually zero).
    pub v_bias: Option<Var>,
    // ---- SwiGLU feed-forward ----
    /// Gate projection `[intermediate, hidden]`.
    pub w_gate: Var,
    /// Up projection `[intermediate, hidden]`.
    pub w_up: Var,
    /// Down projection `[hidden, intermediate]`.
    pub w_down: Var,
    // ---- norms ----
    /// Pre-attention RMSNorm gain `[hidden]`.
    pub attn_norm: Var,
    /// Pre-FFN RMSNorm gain `[hidden]`.
    pub ffn_norm: Var,
    // ---- adapters (Phase 6) / quantized base (Phase 7) ----
    /// LoRA adapters injected into this block's linear layers, keyed by
    /// block-local target (`"self_attn.q_proj"`, `"mlp.down_proj"`, ...).
    /// Empty = a plain full-parameter block; see [`crate::lora`].
    pub lora: Vec<(String, LoraAdapter)>,
    /// The group-wise 4-bit packed payloads of the QLoRA base (Phase 7),
    /// keyed by the same block-local targets. The weight Var's data holds
    /// the **dequantized** values (bit-exactly `dequantize_4bit` of these
    /// payloads, in the Var's dtype) — the reference the forwards compute
    /// with; see [`crate::qlora`].
    pub qlora: Vec<(String, t4_quant::Quantized4)>,
    /// The double-quantization halves of the payloads above (Phase 8,
    /// `QloraConfig::double_quant`): the per-group F32 scales of each
    /// payload quantized to INT8 + one shared scale-of-scales. Empty
    /// unless `enable_qlora` ran with double quantization on.
    pub qlora_dq: Vec<(String, t4_quant::DqScales)>,
    /// v1.0.2 payload-only mode: the base weight Vars hold broadcast zero
    /// placeholders and the forward computes straight off `qlora`
    /// payloads (no dense dequantized copy resident). Set by
    /// `t4_models::qlora::compact_quantized_base`.
    pub qlora_payload_only: bool,
    /// The `qlora_dq` halves have been folded into the payload's group
    /// scales (by `compact_quantized_base`). Kept separately from
    /// `qlora_payload_only` so a compact → expand → compact round trip
    /// does not fold them twice.
    pub qlora_dq_folded: bool,
    /// v1.0.2 activation checkpointing: recompute each sublayer in
    /// backward instead of storing its intermediates.
    pub gradient_checkpointing: bool,
}

impl TransformerBlock {
    /// Deterministically initialize a block from a validated config.
    ///
    /// `seed` drives the reproducible random init (see `Tensor::rand`);
    /// `dtype` must be a float dtype.
    pub fn new(config: &ModelConfig, seed: u64, dtype: DType) -> Result<TransformerBlock> {
        crate::validate_config(config)?;
        match config.architecture {
            Architecture::Gpt => {
                // The RoPE path below is the Llama-family layout; GPT-style
                // learned positional embeddings arrive with Phase 4.
                return Err(Error::NotImplemented(
                    "GPT-style blocks (learned positions, LayerNorm path) land in Phase 4; \
                     Llama/Qwen/Mistral/Gemma (RoPE) are the Phase 3 scope"
                        .into(),
                ));
            }
            Architecture::Llama
            | Architecture::Qwen
            | Architecture::Mistral
            | Architecture::Gemma => {}
        }
        if !dtype.is_float() {
            return Err(Error::UnsupportedDtype {
                dtype,
                context: "TransformerBlock requires a float dtype".into(),
            });
        }

        let hidden = config.hidden_size;
        let heads = config.num_attention_heads;
        let kv = config.kv_heads();
        let head_dim = config.head_dim();
        let inter = config.intermediate_size;

        // ---- attention projections: [out, in] HF orientation ----
        let mk = |rows: usize, cols: usize, fan_in: usize, tag: u64| -> Result<Var> {
            let t = Tensor::rand(Shape::new(vec![rows, cols])?, dtype, seed.wrapping_add(tag))?;
            let scaled = t.mul_scalar(1.0 / (fan_in as f64).sqrt())?;
            Ok(Var::from_tensor(scaled, true))
        };

        Ok(TransformerBlock {
            cfg: config.clone(),
            wq: mk(heads * head_dim, hidden, hidden, 1)?,
            wk: mk(kv * head_dim, hidden, hidden, 2)?,
            wv: mk(kv * head_dim, hidden, hidden, 3)?,
            wo: mk(hidden, heads * head_dim, heads * head_dim, 4)?,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            w_gate: mk(inter, hidden, hidden, 5)?,
            w_up: mk(inter, hidden, hidden, 6)?,
            w_down: mk(hidden, inter, inter, 7)?,
            attn_norm: Var::from_tensor(Tensor::ones(Shape::new(vec![hidden])?, dtype)?, true),
            ffn_norm: Var::from_tensor(Tensor::ones(Shape::new(vec![hidden])?, dtype)?, true),
            lora: Vec::new(),
            qlora: Vec::new(),
            qlora_dq: Vec::new(),
            qlora_payload_only: false,
            qlora_dq_folded: false,
            gradient_checkpointing: false,
        })
    }

    /// The block's RoPE base (`rope_theta`, Llama-family default 10000).
    pub fn rope_theta(&self) -> f64 {
        self.cfg.rope_theta.unwrap_or(10_000.0)
    }

    /// Forward over activations `x` of shape `[batch, seq, hidden]`.
    pub fn forward(&self, x: &Var) -> Result<Var> {
        self.forward_with(x, None, None)
    }

    /// Forward with an optional additive attention mask (`[B,1,S,S]`,
    /// `[B,S,S]` or `[S,S]`, `0` = allowed / `-inf` = blocked) and
    /// optional per-batch position ids (`[B,S]`, integer). These are the
    /// v1.0.2 supervised-training seams: packed conversations pass a
    /// block-diagonal mask plus positions that restart at each boundary.
    pub fn forward_with(
        &self,
        x: &Var,
        mask: Option<&Tensor>,
        positions: Option<&Tensor>,
    ) -> Result<Var> {
        let dims = x.dims();
        if x.data().shape().rank() != 3 || dims[2] != self.cfg.hidden_size {
            return Err(Error::ShapeMismatch {
                expected: vec![
                    dims.first().copied().unwrap_or(1),
                    dims[1],
                    self.cfg.hidden_size,
                ],
                actual: dims,
                context: "TransformerBlock::forward expects [batch, seq, hidden]".into(),
            });
        }
        let (b, s, _d) = (dims[0], dims[1], dims[2]);
        if let Some(p) = positions {
            if p.dims() != vec![b, s] {
                return Err(Error::ShapeMismatch {
                    expected: vec![b, s],
                    actual: p.dims().to_vec(),
                    context: "TransformerBlock::forward positions must be [batch, seq]".into(),
                });
            }
        }
        if let Some(m) = mask {
            if m.shape().rank() < 2 {
                return Err(Error::InvalidArgument(
                    "TransformerBlock::forward mask must be rank >= 2".into(),
                ));
            }
        }

        let attn_out = if self.gradient_checkpointing {
            let blk = self.clone();
            let mask = mask.cloned();
            let positions = positions.cloned();
            t4_autograd::checkpoint_always(
                move |x| blk.attention_out(x, mask.as_ref(), positions.as_ref()),
                x,
            )?
        } else {
            self.attention_out(x, mask, positions)?
        };
        let h = aops::add(x, &attn_out)?; // residual 1

        let ff = if self.gradient_checkpointing {
            let blk = self.clone();
            t4_autograd::checkpoint_always(move |x| blk.ffn_out(x), &h)?
        } else {
            self.ffn_out(&h)?
        };
        aops::add(&h, &ff) // residual 2
    }

    /// The attention sublayer's output (pre-residual): RMSNorm → q/k/v →
    /// RoPE → GQA attention → output projection.
    fn attention_out(
        &self,
        x: &Var,
        mask: Option<&Tensor>,
        positions: Option<&Tensor>,
    ) -> Result<Var> {
        let dims = x.dims();
        let (b, s, d) = (dims[0], dims[1], dims[2]);
        let flat_n = b * s;
        let (heads, kv, hd) = (
            self.cfg.num_attention_heads,
            self.cfg.kv_heads(),
            self.cfg.head_dim(),
        );
        let eps = self.cfg.rms_norm_eps;
        let theta = self.rope_theta();

        let xn = ann::rms_norm(x, &self.attn_norm, eps)?;
        let xn_flat = aops::reshape(&xn, vec![flat_n, d])?;
        let proj = |w: &Var, b: &Option<Var>, target: &str| -> Result<Var> {
            let q = if self.qlora_payload_only {
                self.quantized_of(target)
            } else {
                None
            };
            crate::lora::llama_linear(&xn_flat, w, b.as_ref(), self.lora_of(target), q)
        };
        let q_proj = proj(&self.wq, &self.q_bias, "self_attn.q_proj")?;
        let k_proj = proj(&self.wk, &self.k_bias, "self_attn.k_proj")?;
        let v_proj = proj(&self.wv, &self.v_bias, "self_attn.v_proj")?;

        let q = aops::permute(
            &aops::reshape(&q_proj, vec![b, s, heads, hd])?,
            vec![0, 2, 1, 3],
        )?;
        let k = aops::permute(
            &aops::reshape(&k_proj, vec![b, s, kv, hd])?,
            vec![0, 2, 1, 3],
        )?;
        let v = aops::permute(
            &aops::reshape(&v_proj, vec![b, s, kv, hd])?,
            vec![0, 2, 1, 3],
        )?;

        let qr = ann::rope_with_positions(&q, theta, positions)?;
        let kr = ann::rope_with_positions(&k, theta, positions)?;
        let attn = ann::attention_with_mask(&qr, &kr, &v, mask, true)?;

        let attn_seq = aops::permute(
            &aops::reshape(&attn, vec![b, heads, s, hd])?,
            vec![0, 2, 1, 3],
        )?;
        let attn_flat = aops::reshape(&attn_seq, vec![flat_n, heads * hd])?;
        let q = if self.qlora_payload_only {
            self.quantized_of("self_attn.o_proj")
        } else {
            None
        };
        let attn_out = crate::lora::llama_linear(
            &attn_flat,
            &self.wo,
            None,
            self.lora_of("self_attn.o_proj"),
            q,
        )?;
        aops::reshape(&attn_out, vec![b, s, d])
    }

    /// The feed-forward sublayer's output (pre-residual): RMSNorm →
    /// gate/up → SwiGLU → down projection.
    fn ffn_out(&self, h: &Var) -> Result<Var> {
        let dims = h.dims();
        let (b, s, d) = (dims[0], dims[1], dims[2]);
        let flat_n = b * s;
        let inter = self.cfg.intermediate_size;
        let hn = ann::rms_norm(h, &self.ffn_norm, self.cfg.rms_norm_eps)?;
        let hn_flat = aops::reshape(&hn, vec![flat_n, d])?;
        let q = |target: &str| {
            if self.qlora_payload_only {
                self.quantized_of(target)
            } else {
                None
            }
        };
        let gate = aops::reshape(
            &crate::lora::llama_linear(
                &hn_flat,
                &self.w_gate,
                None,
                self.lora_of("mlp.gate_proj"),
                q("mlp.gate_proj"),
            )?,
            vec![b, s, inter],
        )?;
        let up = aops::reshape(
            &crate::lora::llama_linear(
                &hn_flat,
                &self.w_up,
                None,
                self.lora_of("mlp.up_proj"),
                q("mlp.up_proj"),
            )?,
            vec![b, s, inter],
        )?;
        let act = ann::swiglu(&gate, &up)?;
        let act_flat = aops::reshape(&act, vec![flat_n, inter])?;
        let ff = crate::lora::llama_linear(
            &act_flat,
            &self.w_down,
            None,
            self.lora_of("mlp.down_proj"),
            q("mlp.down_proj"),
        )?;
        aops::reshape(&ff, vec![b, s, d])
    }

    /// Name → var pairs in HF-style naming (the serialization surface: LoRA
    /// targets, checkpoint dicts, state-diff tooling). Qwen-style attention
    /// biases appear under their HF names only when present.
    pub fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut out = vec![
            ("self_attn.q_proj.weight".into(), self.wq.clone()),
            ("self_attn.k_proj.weight".into(), self.wk.clone()),
            ("self_attn.v_proj.weight".into(), self.wv.clone()),
            ("self_attn.o_proj.weight".into(), self.wo.clone()),
            ("mlp.gate_proj.weight".into(), self.w_gate.clone()),
            ("mlp.up_proj.weight".into(), self.w_up.clone()),
            ("mlp.down_proj.weight".into(), self.w_down.clone()),
            ("input_layernorm.weight".into(), self.attn_norm.clone()),
            (
                "post_attention_layernorm.weight".into(),
                self.ffn_norm.clone(),
            ),
        ];
        if let Some(b) = &self.q_bias {
            out.push(("self_attn.q_proj.bias".into(), b.clone()));
        }
        if let Some(b) = &self.k_bias {
            out.push(("self_attn.k_proj.bias".into(), b.clone()));
        }
        if let Some(b) = &self.v_bias {
            out.push(("self_attn.v_proj.bias".into(), b.clone()));
        }
        out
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

#[cfg(test)]
mod tests {
    use super::*;
    use t4_autograd::ops::{mul, sum_all};

    fn toy_config() -> ModelConfig {
        ModelConfig {
            architecture: Architecture::Llama,
            hidden_size: 16,
            num_hidden_layers: 1,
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

    fn x_var(seed: u64) -> Var {
        Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 5, 16]).unwrap(), DType::F64, seed).unwrap(),
            true,
        )
    }

    /// Central-difference gradient of sum(y^2) w.r.t. selected elements of a
    /// weight var (subsampled when the weight is large, for test speed).
    fn gradcheck_weight(block: &TransformerBlock, w: &Var, name: &str, max_elems: usize) {
        let cfg_ok = crate::validate_config(block.config()).is_ok();
        assert!(cfg_ok);
        let x0 = x_var(9);
        let base = w.data().to_f64s();
        let n = base.len().min(max_elems);
        let dims = w.dims();
        for i in 0..n {
            let mut up = base.clone();
            up[i] += 1e-6;
            let mut dn = base.clone();
            dn[i] -= 1e-6;
            let fwd = |vals: Vec<f64>| -> f64 {
                let wv = Var::from_tensor(
                    Tensor::from_f64s(vals, Shape::new(dims.clone()).unwrap(), DType::F64).unwrap(),
                    true,
                );
                let mut b2 = block.clone();
                b2.replace_weight(name, wv);
                let y = b2.forward(&x0).unwrap();
                let sq = mul(&y, &y).unwrap();
                sum_all(&sq).unwrap().data().item_f64().unwrap()
            };
            let numeric = (fwd(up) - fwd(dn)) / 2e-6;
            // autograd pass with the same perturbation
            let mut b2 = block.clone();
            let wv = Var::from_tensor(
                Tensor::from_f64s(base.clone(), Shape::new(dims.clone()).unwrap(), DType::F64)
                    .unwrap(),
                true,
            );
            b2.replace_weight(name, wv.clone());
            let y = b2.forward(&x0).unwrap();
            let loss = sum_all(&mul(&y, &y).unwrap()).unwrap();
            loss.backward().unwrap();
            let auto = wv.grad().unwrap().to_f64s()[i];
            assert!(
                (auto - numeric).abs() <= 1e-4 * (1.0 + numeric.abs()),
                "{name}[{i}]: autograd {auto} vs numeric {numeric}"
            );
        }
    }

    impl TransformerBlock {
        fn replace_weight(&mut self, name: &str, w: Var) {
            match name {
                "wq" => self.wq = w,
                "wk" => self.wk = w,
                "wv" => self.wv = w,
                "wo" => self.wo = w,
                "w_gate" => self.w_gate = w,
                "w_up" => self.w_up = w,
                "w_down" => self.w_down = w,
                "attn_norm" => self.attn_norm = w,
                "ffn_norm" => self.ffn_norm = w,
                _ => panic!("unknown weight {name}"),
            }
        }
    }

    #[test]
    fn forward_shape_finiteness_determinism() {
        let cfg = toy_config();
        let b1 = TransformerBlock::new(&cfg, 7, DType::F64).unwrap();
        let y = b1.forward(&x_var(3)).unwrap();
        assert_eq!(y.dims(), vec![2, 5, 16]);
        assert!(y.data().to_f64s().iter().all(|v| v.is_finite()));

        // Same seed => identical weights => identical output.
        let b2 = TransformerBlock::new(&cfg, 7, DType::F64).unwrap();
        let y2 = b2.forward(&x_var(3)).unwrap();
        assert!(y.data().allclose(&y2.data(), 1e-12, 1e-12).unwrap());

        // Different seed => different output.
        let b3 = TransformerBlock::new(&cfg, 8, DType::F64).unwrap();
        let y3 = b3.forward(&x_var(3)).unwrap();
        assert!(!y.data().allclose(&y3.data(), 1e-3, 1e-3).unwrap());
    }

    #[test]
    fn mha_config_runs_too() {
        // num_key_value_heads = None -> full MHA.
        let mut cfg = toy_config();
        cfg.num_key_value_heads = None;
        let b = TransformerBlock::new(&cfg, 7, DType::F64).unwrap();
        let y = b.forward(&x_var(3)).unwrap();
        assert_eq!(y.dims(), vec![2, 5, 16]);
        assert!(y.data().to_f64s().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn gpt_errors_explicitly() {
        let mut cfg = toy_config();
        cfg.architecture = Architecture::Gpt;
        let err = TransformerBlock::new(&cfg, 1, DType::F64).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("Phase 4"));
        assert!(msg.contains("not implemented"));
    }

    #[test]
    fn f32_forward_works() {
        let cfg = toy_config();
        let b = TransformerBlock::new(&cfg, 7, DType::F32).unwrap();
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 5, 16]).unwrap(), DType::F32, 4).unwrap(),
            true,
        );
        let y = b.forward(&x).unwrap();
        assert_eq!(y.dtype(), DType::F32);
        assert!(y.data().to_f64s().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn guards() {
        let cfg = toy_config();
        let b = TransformerBlock::new(&cfg, 7, DType::F64).unwrap();
        assert!(TransformerBlock::new(&cfg, 7, DType::I32).is_err());
        let bad_x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![5, 16]).unwrap(), DType::F64, 5).unwrap(),
            true,
        );
        assert!(b.forward(&bad_x).is_err()); // rank 2
        let bad_d = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 5, 8]).unwrap(), DType::F64, 6).unwrap(),
            true,
        );
        assert!(b.forward(&bad_d).is_err()); // wrong hidden
    }

    #[test]
    fn gradcheck_all_weights() {
        let cfg = toy_config();
        let b = TransformerBlock::new(&cfg, 17, DType::F64).unwrap();
        // Full checks on the small weights, subsampled on the matrices
        // (every additional element is another 2 full forwards).
        gradcheck_weight(&b, &b.attn_norm.clone(), "attn_norm", 16);
        gradcheck_weight(&b, &b.ffn_norm.clone(), "ffn_norm", 16);
        gradcheck_weight(&b, &b.wo.clone(), "wo", 8);
        gradcheck_weight(&b, &b.wq.clone(), "wq", 8);
        gradcheck_weight(&b, &b.wk.clone(), "wk", 8);
        gradcheck_weight(&b, &b.wv.clone(), "wv", 8);
        gradcheck_weight(&b, &b.w_gate.clone(), "w_gate", 8);
        gradcheck_weight(&b, &b.w_up.clone(), "w_up", 8);
        gradcheck_weight(&b, &b.w_down.clone(), "w_down", 8);
    }

    #[test]
    fn gradcheck_input_activations() {
        // The block is differentiable w.r.t. its input too (stacking proof).
        let cfg = toy_config();
        let b = TransformerBlock::new(&cfg, 23, DType::F64).unwrap();
        let x0 = Var::from_tensor(
            Tensor::rand(Shape::new(vec![1, 3, 16]).unwrap(), DType::F64, 31).unwrap(),
            true,
        );
        let base = x0.data().to_f64s();
        for i in (0..base.len()).step_by(7) {
            let mut up = base.clone();
            up[i] += 1e-6;
            let mut dn = base.clone();
            dn[i] -= 1e-6;
            let f = |vals: Vec<f64>| -> f64 {
                let xv = Var::from_tensor(
                    Tensor::from_f64s(vals, Shape::new(vec![1, 3, 16]).unwrap(), DType::F64)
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
    fn named_parameters_surface() {
        let cfg = toy_config();
        let b = TransformerBlock::new(&cfg, 3, DType::F64).unwrap();
        let names: Vec<String> = b
            .named_parameters()
            .iter()
            .map(|(n, _)| n.clone())
            .collect();
        let names: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
            ]
        );
        assert!(b.named_parameters().iter().all(|(_, w)| w.requires_grad()));
    }

    #[test]
    fn rope_theta_default() {
        let mut cfg = toy_config();
        cfg.rope_theta = None;
        let b = TransformerBlock::new(&cfg, 1, DType::F64).unwrap();
        assert_eq!(b.rope_theta(), 10_000.0);
    }
}
