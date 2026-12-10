//! Vision-language models (Phase 10) — the multimodal half of the
//! roadmap's "DPO/GRPO/PPO, VLM" line.
//!
//! [`VisionEncoder`] is a small ViT-style tower built **entirely from
//! already-gradient-checked primitives** (the composition doctrine of
//! ARCHITECTURE.md #8: no new unverified math, only new assemblies):
//! patchify → patch projection → learned positions → pre-LN transformer
//! blocks ([`layer_norm`] + **non-causal** [`attention`] + gelu_new MLP)
//! → final LayerNorm. No RoPE, no GQA — vision is bidirectional.
//!
//! [`Vlm`] is the LLaVA-style assembly over any [`CausalLM`]:
//!
//! ```text
//! pixels [B,C,H,W] → patchify → VisionEncoder → [B,P,Dv]
//!   → Projector (linear Dv → H)                    → [B,P,H]  image tokens
//! ids    [B,S]     → CausalLM::token_embed        → [B,S,H]  text tokens
//! concat(image, text, axis=seq)                   → [B,P+S,H]
//!   → CausalLM::forward_from_embed (trunk + head) → [B,P+S,V] logits
//! ```
//!
//! The image is a **prefix**: the fused sequence is one long sequence to
//! the LLM (GPT's learned positions cover it; RoPE positions run through
//! it), so the text is predicted under full attention to the image.
//! Training uses [`causal_lm_loss_after_prefix`] — next-token loss over
//! the text suffix (image positions condition, they are never labels).
//!
//! Honest scope: pixel tensors come in as `[B,C,H,W]` f64 tensors —
//! **image-file decoding (JPEG/PNG) is not implemented** (a loud
//! `NotImplemented` error names this); vision checkpoints load through
//! the Phase 11 layout ([`Vlm::from_pretrained_dir`]:
//! `vision_config.json` and `vision.safetensors`), and the tower is
//! validated against an independent f64 reference in
//! `tests/integration/vlm.rs`.

use serde::{Deserialize, Serialize};

use t4_autograd::nn as ann;
use t4_autograd::ops as aops;
use t4_autograd::Var;
use t4_core::{DType, Error, Result, Shape};
use t4_tensor::Tensor;

use crate::CausalLM;

/// The vision tower's layout (a scaled-down ViT vocabulary).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionConfig {
    /// Square input resolution (`image_size × image_size` pixels).
    pub image_size: usize,
    /// Patch side (`image_size` must be divisible by it).
    pub patch_size: usize,
    /// Color channels (RGB = 3).
    pub channels: usize,
    /// Vision embedding width `Dv` — the tower's hidden size.
    pub vision_dim: usize,
    /// Number of [`VisionBlock`] layers.
    pub num_layers: usize,
    /// Attention heads (plain MHA — `vision_dim` must divide evenly).
    pub num_heads: usize,
    /// MLP intermediate width.
    pub intermediate: usize,
    /// LayerNorm epsilon (ViT: 1e-6).
    #[serde(default = "default_ln_eps")]
    pub layer_norm_eps: f64,
}

fn default_ln_eps() -> f64 {
    1e-6
}

impl VisionConfig {
    /// Patches per image: `(image_size / patch_size)²`.
    pub fn patch_count(&self) -> usize {
        let g = self.image_size / self.patch_size;
        g * g
    }

    /// Validate the internal consistency (divisibilities, positivity).
    pub fn validate(&self) -> Result<()> {
        if self.patch_size == 0 || !self.image_size.is_multiple_of(self.patch_size) {
            return Err(Error::InvalidArgument(format!(
                "image_size {} not divisible by patch_size {}",
                self.image_size, self.patch_size
            )));
        }
        if self.channels == 0 {
            return Err(Error::InvalidArgument("channels must be >= 1".into()));
        }
        if self.num_heads == 0 || !self.vision_dim.is_multiple_of(self.num_heads) {
            return Err(Error::InvalidArgument(format!(
                "vision_dim {} not divisible by num_heads {}",
                self.vision_dim, self.num_heads
            )));
        }
        if self.num_layers == 0 {
            return Err(Error::InvalidArgument("num_layers must be >= 1".into()));
        }
        if !(self.layer_norm_eps.is_finite() && self.layer_norm_eps > 0.0) {
            return Err(Error::InvalidArgument(format!(
                "layer_norm_eps must be > 0, got {}",
                self.layer_norm_eps
            )));
        }
        Ok(())
    }
}

/// Extract non-overlapping patches from `[B, C, H, W]` pixels into
/// `[B, P, C·patch²]` rows, patches in row-major (top-left →
/// bottom-right) order, each patch flattened channel-major then
/// row-major within the patch — the order a `[C, patch, patch]` conv
/// kernel produces.
pub fn patchify(pixels: &Tensor, cfg: &VisionConfig) -> Result<Tensor> {
    if pixels.shape().rank() != 4 {
        return Err(Error::ShapeMismatch {
            expected: vec![1, 1, 1, 1],
            actual: pixels.dims().to_vec(),
            context: "patchify expects [batch, channels, height, width]".into(),
        });
    }
    if !pixels.dtype().is_float() {
        return Err(Error::UnsupportedDtype {
            dtype: pixels.dtype(),
            context: "patchify expects float pixel values".into(),
        });
    }
    let (b, c, h, w) = (
        pixels.dims()[0],
        pixels.dims()[1],
        pixels.dims()[2],
        pixels.dims()[3],
    );
    if c != cfg.channels {
        return Err(Error::InvalidArgument(format!(
            "pixels have {c} channels but the vision config expects {}",
            cfg.channels
        )));
    }
    if h != cfg.image_size || w != cfg.image_size {
        return Err(Error::InvalidArgument(format!(
            "pixels are [{h}, {w}] but the vision config expects {}×{}",
            cfg.image_size, cfg.image_size
        )));
    }
    let p = cfg.patch_size;
    let gh = h / p;
    let gw = w / p;
    let n_patches = gh * gw;
    let vals = pixels.to_contiguous()?.to_f64s();
    let mut out = Vec::with_capacity(b * n_patches * c * p * p);
    for bi in 0..b {
        for py in 0..gh {
            for px in 0..gw {
                for ci in 0..c {
                    for j in 0..p {
                        for i in 0..p {
                            let src =
                                (bi * c * h * w) + ci * h * w + (py * p + j) * w + (px * p + i);
                            out.push(vals[src]);
                        }
                    }
                }
            }
        }
    }
    Tensor::from_f64s(
        out,
        Shape::new(vec![b, n_patches, c * p * p])?,
        pixels.dtype(),
    )
}

/// One pre-LN ViT block: `x + Attn(LN(x))` then `x + MLP(LN(x))`, with
/// plain MHA (no GQA — vision is bidirectional and small), biases on
/// every projection (the ViT recipe), gelu_new activations.
///
/// Composition of verified ops only: [`ann::layer_norm`],
/// [`ann::attention`] with `causal = false`, [`ann::gelu_new`],
/// matmul/add broadcasting. Its gradients inherit the primitives'
/// checked correctness (the whole tower is diffed against an
/// independent f64 reference in the integration suite).
#[derive(Debug, Clone)]
pub struct VisionBlock {
    cfg: VisionConfig,
    pub ln_1_w: Var,
    pub ln_1_b: Var,
    pub wq: Var, // [D, D]
    pub wk: Var,
    pub wv: Var,
    pub wo: Var,
    pub q_b: Var, // [D]
    pub k_b: Var,
    pub v_b: Var,
    pub o_b: Var,
    pub ln_2_w: Var,
    pub ln_2_b: Var,
    pub fc_w: Var,  // [I, D]
    pub fc_b: Var,  // [I]
    pub out_w: Var, // [D, I]
    pub out_b: Var, // [D]
}

impl VisionBlock {
    /// Deterministic init (fan-in-scaled matrices, zero biases, unit LN
    /// gains — the same recipe as the text blocks).
    pub fn new(cfg: &VisionConfig, seed: u64, dtype: DType) -> Result<VisionBlock> {
        cfg.validate()?;
        if !dtype.is_float() {
            return Err(Error::UnsupportedDtype {
                dtype,
                context: "VisionBlock requires a float dtype".into(),
            });
        }
        let d = cfg.vision_dim;
        let inter = cfg.intermediate;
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
        Ok(VisionBlock {
            cfg: cfg.clone(),
            ln_1_w: ones(d)?,
            ln_1_b: zeros(d)?,
            wq: mk(d, d, d, 1)?,
            wk: mk(d, d, d, 2)?,
            wv: mk(d, d, d, 3)?,
            wo: mk(d, d, d, 4)?,
            q_b: zeros(d)?,
            k_b: zeros(d)?,
            v_b: zeros(d)?,
            o_b: zeros(d)?,
            ln_2_w: ones(d)?,
            ln_2_b: zeros(d)?,
            fc_w: mk(inter, d, d, 5)?,
            fc_b: zeros(inter)?,
            out_w: mk(d, inter, inter, 6)?,
            out_b: zeros(d)?,
        })
    }

    /// `[B, P, D]` → `[B, P, D]` (residual both sublayers).
    pub fn forward(&self, x: &Var) -> Result<Var> {
        let dims = x.dims();
        if dims.len() != 3 || dims[2] != self.cfg.vision_dim {
            return Err(Error::ShapeMismatch {
                expected: vec![
                    dims.first().copied().unwrap_or(1),
                    dims.get(1).copied().unwrap_or(1),
                    self.cfg.vision_dim,
                ],
                actual: dims,
                context: "VisionBlock::forward expects [batch, patches, vision_dim]".into(),
            });
        }
        let (b, s, d) = (dims[0], dims[1], dims[2]);
        let heads = self.cfg.num_heads;
        let hd = self.cfg.vision_dim / self.cfg.num_heads;
        let eps = self.cfg.layer_norm_eps;
        let flat_n = b * s;

        // ---- attention sublayer (non-causal) ----
        let a = ann::layer_norm(x, &self.ln_1_w, &self.ln_1_b, eps)?;
        let a_flat = aops::reshape(&a, vec![flat_n, d])?;
        let q = aops::add(
            &aops::matmul(&a_flat, &aops::transpose(&self.wq, 0, 1)?)?,
            &self.q_b,
        )?;
        let k = aops::add(
            &aops::matmul(&a_flat, &aops::transpose(&self.wk, 0, 1)?)?,
            &self.k_b,
        )?;
        let v = aops::add(
            &aops::matmul(&a_flat, &aops::transpose(&self.wv, 0, 1)?)?,
            &self.v_b,
        )?;
        let q = aops::permute(&aops::reshape(&q, vec![b, s, heads, hd])?, vec![0, 2, 1, 3])?;
        let k = aops::permute(&aops::reshape(&k, vec![b, s, heads, hd])?, vec![0, 2, 1, 3])?;
        let v = aops::permute(&aops::reshape(&v, vec![b, s, heads, hd])?, vec![0, 2, 1, 3])?;
        let attn = ann::attention(&q, &k, &v, false)?; // [B, H, S, Dh]
        let attn_seq = aops::permute(
            &aops::reshape(&attn, vec![b, heads, s, hd])?,
            vec![0, 2, 1, 3],
        )?; // [B, S, H*Dh]
        let proj = aops::add(
            &aops::matmul(
                &aops::reshape(&attn_seq, vec![flat_n, d])?,
                &aops::transpose(&self.wo, 0, 1)?,
            )?,
            &self.o_b,
        )?; // [N, D]
        let attn_out = aops::reshape(&proj, vec![b, s, d])?;
        let h = aops::add(x, &attn_out)?; // residual 1

        // ---- gelu_new MLP sublayer ----
        let m = ann::layer_norm(&h, &self.ln_2_w, &self.ln_2_b, eps)?;
        let m_flat = aops::reshape(&m, vec![flat_n, d])?;
        let fc = aops::add(
            &aops::matmul(&m_flat, &aops::transpose(&self.fc_w, 0, 1)?)?,
            &self.fc_b,
        )?; // [N, I]
        let act = ann::gelu_new(&fc)?;
        let mo = aops::add(
            &aops::matmul(&act, &aops::transpose(&self.out_w, 0, 1)?)?,
            &self.out_b,
        )?; // [N, D]
        let mo = aops::reshape(&mo, vec![b, s, d])?;
        aops::add(&h, &mo) // residual 2
    }

    fn named_parameters(&self) -> Vec<(String, Var)> {
        vec![
            ("ln_1.weight".into(), self.ln_1_w.clone()),
            ("ln_1.bias".into(), self.ln_1_b.clone()),
            ("attn.query.weight".into(), self.wq.clone()),
            ("attn.key.weight".into(), self.wk.clone()),
            ("attn.value.weight".into(), self.wv.clone()),
            ("attn.proj.weight".into(), self.wo.clone()),
            ("attn.query.bias".into(), self.q_b.clone()),
            ("attn.key.bias".into(), self.k_b.clone()),
            ("attn.value.bias".into(), self.v_b.clone()),
            ("attn.proj.bias".into(), self.o_b.clone()),
            ("ln_2.weight".into(), self.ln_2_w.clone()),
            ("ln_2.bias".into(), self.ln_2_b.clone()),
            ("mlp.fc.weight".into(), self.fc_w.clone()),
            ("mlp.fc.bias".into(), self.fc_b.clone()),
            ("mlp.out.weight".into(), self.out_w.clone()),
            ("mlp.out.bias".into(), self.out_b.clone()),
        ]
    }
}

/// The ViT-style vision tower: patch projection + learned positions +
/// [`VisionBlock`] stack + final LayerNorm.
#[derive(Debug, Clone)]
pub struct VisionEncoder {
    cfg: VisionConfig,
    /// Patch projection `[Dv, C·patch²]`.
    pub patch_w: Var,
    pub patch_b: Var, // [Dv]
    /// Learned absolute positions `[P, Dv]`.
    pub pos_embed: Var,
    pub blocks: Vec<VisionBlock>,
    /// Final LayerNorm gain `[Dv]`.
    pub ln_w: Var,
    pub ln_b: Var,
}

impl VisionEncoder {
    /// Deterministically initialize a tower (see the block recipe).
    pub fn new(cfg: &VisionConfig, seed: u64, dtype: DType) -> Result<VisionEncoder> {
        cfg.validate()?;
        if !dtype.is_float() {
            return Err(Error::UnsupportedDtype {
                dtype,
                context: "VisionEncoder requires a float dtype".into(),
            });
        }
        let d = cfg.vision_dim;
        let p = cfg.patch_count();
        let in_dims = cfg.channels * cfg.patch_size * cfg.patch_size;
        let patch_w = Tensor::rand(Shape::new(vec![d, in_dims])?, dtype, seed.wrapping_add(101))?
            .mul_scalar(1.0 / (in_dims as f64).sqrt())?;
        let pos = Tensor::rand(Shape::new(vec![p, d])?, dtype, seed.wrapping_add(102))?
            .mul_scalar(0.02)?; // ViT's small position-embedding init
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(VisionBlock::new(
                cfg,
                seed.wrapping_add(i as u64).wrapping_mul(31),
                dtype,
            )?);
        }
        Ok(VisionEncoder {
            cfg: cfg.clone(),
            patch_w: Var::from_tensor(patch_w, true),
            patch_b: Var::from_tensor(Tensor::zeros(Shape::new(vec![d])?, dtype)?, true),
            pos_embed: Var::from_tensor(pos, true),
            blocks,
            ln_w: Var::from_tensor(Tensor::ones(Shape::new(vec![d])?, dtype)?, true),
            ln_b: Var::from_tensor(Tensor::zeros(Shape::new(vec![d])?, dtype)?, true),
        })
    }

    /// The config the tower was built from.
    pub fn config(&self) -> &VisionConfig {
        &self.cfg
    }

    /// Pixels `[B, C, H, W]` (float) → patch tokens `[B, P, Dv]`:
    /// patchify → project → + positions → blocks → final LN.
    pub fn forward(&self, pixels: &Tensor) -> Result<Var> {
        let patches = patchify(pixels, &self.cfg)?; // [B, P, C·p²]
        let (b, p_count, _inp) = (patches.dims()[0], patches.dims()[1], patches.dims()[2]);
        let d = self.cfg.vision_dim;
        let pv = Var::from_tensor(patches, false); // pixels carry no gradient
        let flat = aops::reshape(&pv, vec![b * p_count, _inp])?;
        let x = aops::add(
            &aops::matmul(&flat, &aops::transpose(&self.patch_w, 0, 1)?)?,
            &self.patch_b,
        )?; // [B·P, D]
        let mut x = aops::reshape(&x, vec![b, p_count, d])?;
        x = aops::add(&x, &self.pos_embed)?; // broadcast [P, D] → [B, P, D]
        for blk in &self.blocks {
            x = blk.forward(&x)?;
        }
        ann::layer_norm(&x, &self.ln_w, &self.ln_b, self.cfg.layer_norm_eps)
    }

    /// Full names (`vision.patch_embed.weight`, `vision.blocks.0.…`).
    pub fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut out = vec![
            ("vision.patch_embed.weight".into(), self.patch_w.clone()),
            ("vision.patch_embed.bias".into(), self.patch_b.clone()),
            ("vision.position_embeddings".into(), self.pos_embed.clone()),
        ];
        for (i, blk) in self.blocks.iter().enumerate() {
            for (name, w) in blk.named_parameters() {
                out.push((format!("vision.blocks.{i}.{name}"), w));
            }
        }
        out.push(("vision.ln.weight".into(), self.ln_w.clone()));
        out.push(("vision.ln.bias".into(), self.ln_b.clone()));
        out
    }
}

/// The vision-language model: [`VisionEncoder`] + projector + any
/// [`CausalLM`], fused through the Phase 10 seams
/// ([`CausalLM::token_embed`] / [`CausalLM::forward_from_embed`]).
#[derive(Debug, Clone)]
pub struct Vlm {
    pub vision: VisionEncoder,
    /// Projector `[H_llm, Dv]` — LLaVA-1's single linear adapter.
    pub projector: Var,
    /// The language model (its own weights are trainable as usual).
    pub lm: CausalLM,
}

impl Vlm {
    /// Deterministic init: the tower, a fan-in-scaled projector into the
    /// LM's hidden size, and the (already-built) LM.
    pub fn new(cfg: &VisionConfig, lm: CausalLM, seed: u64, dtype: DType) -> Result<Vlm> {
        cfg.validate()?;
        if !dtype.is_float() {
            return Err(Error::UnsupportedDtype {
                dtype,
                context: "Vlm requires a float dtype".into(),
            });
        }
        let vision = VisionEncoder::new(cfg, seed, dtype)?;
        let h = lm.config().hidden_size;
        let dv = cfg.vision_dim;
        let proj = Tensor::rand(Shape::new(vec![h, dv])?, dtype, seed.wrapping_add(0x7a11))?
            .mul_scalar(1.0 / (dv as f64).sqrt())?;
        Ok(Vlm {
            vision,
            projector: Var::from_tensor(proj, true),
            lm,
        })
    }

    /// The image-token count `P` for this tower's config.
    pub fn num_image_tokens(&self) -> usize {
        self.vision.config().patch_count()
    }

    /// Pixels `[B,C,H,W]` + text `input_ids` `[B,S]` → logits
    /// `[B, P+S, V]`: image tokens are the prefix; the text is predicted
    /// under full attention to them.
    pub fn forward(&self, pixels: &Tensor, input_ids: &Tensor) -> Result<Var> {
        if input_ids.shape().rank() != 2 || !input_ids.dtype().is_integer() {
            return Err(Error::InvalidArgument(
                "Vlm::forward expects [batch, seq] integer input_ids".into(),
            ));
        }
        let img = self.vision.forward(pixels)?; // [B, P, Dv]
        let (b, p_count, dv) = (img.dims()[0], img.dims()[1], img.dims()[2]);
        let h = self.lm.config().hidden_size;
        // Project into the LM's hidden space.
        let flat = aops::reshape(&img, vec![b * p_count, dv])?;
        let proj = aops::matmul(&flat, &aops::transpose(&self.projector, 0, 1)?)?; // [B·P, H]
        let img_tokens = aops::reshape(&proj, vec![b, p_count, h])?; // [B, P, H]
                                                                     // Fuse: image prefix + text embeddings, then the LM's own trunk.
        let tok = self.lm.token_embed(input_ids)?; // [B, S, H]
        let fused = aops::concat(&[&img_tokens, &tok], 1)?; // [B, P+S, H]
        let fused_len = fused.dims()[1];
        if fused_len > self.lm.config().max_position_embeddings {
            return Err(Error::InvalidArgument(format!(
                "fused sequence length {fused_len} ({} image + {} text) exceeds \
                 max_position_embeddings {} — shrink the image grid or the text",
                p_count,
                input_ids.dims()[1],
                self.lm.config().max_position_embeddings
            )));
        }
        if let Some(w) = self.lm.config().sliding_window {
            if fused_len > w {
                return Err(Error::NotImplemented(format!(
                    "fused sequence length {fused_len} exceeds the sliding_window {w} of this \
                     checkpoint (the SWA kernel is Phase 8)"
                )));
            }
        }
        self.lm.forward_from_embed(&fused)
    }

    /// The multimodal training objective (Phase 10):
    /// [`ann::causal_lm_loss`] over the **text suffix** of `logits`
    /// `[B, P+S, V]` against `text_labels [B, S]` — image positions
    /// condition through attention, they are never labels. `prefix_len`
    /// must equal this VLM's `num_image_tokens()`.
    pub fn causal_lm_loss(&self, logits: &Var, text_labels: &Tensor) -> Result<Var> {
        let p = self.num_image_tokens();
        causal_lm_loss_after_prefix(logits, text_labels, p)
    }

    /// Greedy (argmax) decoding conditioned on the image: appends up to
    /// `max_new_tokens` text tokens, re-running the fused forward each
    /// step (no KV cache — the Phase 8 state). Returns `[B, S + n]`
    /// (the text only; the image prefix is an input, not an output).
    pub fn generate_greedy(
        &self,
        pixels: &Tensor,
        input_ids: &Tensor,
        max_new_tokens: usize,
    ) -> Result<Tensor> {
        if input_ids.shape().rank() != 2 {
            return Err(Error::ShapeMismatch {
                expected: vec![1, 1],
                actual: input_ids.dims().to_vec(),
                context: "generate_greedy expects [batch, seq] input_ids".into(),
            });
        }
        let cfg = self.lm.config();
        let (b, s) = (input_ids.dims()[0], input_ids.dims()[1]);
        let p = self.num_image_tokens();
        let horizon = p + s + max_new_tokens;
        if horizon > cfg.max_position_embeddings {
            return Err(Error::InvalidArgument(format!(
                "generate: horizon {horizon} ({p} image + {s} text + {max_new_tokens} new) \
                 exceeds max_position_embeddings {}",
                cfg.max_position_embeddings
            )));
        }
        if let Some(w) = cfg.sliding_window {
            if horizon > w {
                return Err(Error::NotImplemented(format!(
                    "generate: horizon {horizon} exceeds the sliding_window {w} of this \
                     Mistral checkpoint (the SWA kernel is Phase 8)"
                )));
            }
        }
        let vocab = cfg.vocab_size;
        let mut ids = input_ids.to_contiguous()?.to_f64s();
        let mut cur_len = s;
        for _ in 0..max_new_tokens {
            let cur = Tensor::from_f64s(
                ids.clone(),
                Shape::new(vec![b, cur_len])?,
                input_ids.dtype(),
            )?;
            let logits = self.forward(pixels, &cur)?;
            let last = logits.data().to_f64s();
            let mut new_ids = Vec::with_capacity(b);
            for bi in 0..b {
                let base = bi * (p + cur_len) * vocab + (p + cur_len - 1) * vocab;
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
        Tensor::from_f64s(ids, Shape::new(vec![b, cur_len])?, input_ids.dtype())
    }

    /// All trainable weights with full names: the vision tower, the
    /// projector, then the LM's own names.
    pub fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut out = self.vision.named_parameters();
        out.push(("vlm.projector.weight".into(), self.projector.clone()));
        out.extend(self.lm.named_parameters());
        out
    }
}

// ---------------------------------------------------------------------------
// Checkpoint loading (Phase 11)
// ---------------------------------------------------------------------------

use std::collections::BTreeMap;

/// Remove `name` from the map, validating shape; convert to `dtype`.
fn vtake(
    weights: &mut BTreeMap<String, Tensor>,
    name: &str,
    shape: &[usize],
    dtype: DType,
) -> Result<Var> {
    let t = weights.remove(name).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "vision checkpoint is missing '{name}' (looked for {name})"
        ))
    })?;
    if t.dims() != shape {
        return Err(Error::ShapeMismatch {
            expected: shape.to_vec(),
            actual: t.dims().to_vec(),
            context: format!("vision tensor '{name}'"),
        });
    }
    let t = if t.dtype() == dtype {
        t
    } else {
        t.to_dtype(dtype)?
    };
    Ok(Var::from_tensor(t, true))
}

impl VisionBlock {
    /// Build one block from a checkpoint map (the per-block names of
    /// [`VisionBlock::named_parameters`], **without** the
    /// `vision.blocks.{i}.` prefix). Strict: a wrong shape or a missing
    /// tensor is a named error.
    pub fn from_weights(
        cfg: &VisionConfig,
        weights: &mut BTreeMap<String, Tensor>,
        dtype: DType,
    ) -> Result<VisionBlock> {
        cfg.validate()?;
        let d = cfg.vision_dim;
        let inter = cfg.intermediate;
        Ok(VisionBlock {
            cfg: cfg.clone(),
            ln_1_w: vtake(weights, "ln_1.weight", &[d], dtype)?,
            ln_1_b: vtake(weights, "ln_1.bias", &[d], dtype)?,
            wq: vtake(weights, "attn.query.weight", &[d, d], dtype)?,
            wk: vtake(weights, "attn.key.weight", &[d, d], dtype)?,
            wv: vtake(weights, "attn.value.weight", &[d, d], dtype)?,
            wo: vtake(weights, "attn.proj.weight", &[d, d], dtype)?,
            q_b: vtake(weights, "attn.query.bias", &[d], dtype)?,
            k_b: vtake(weights, "attn.key.bias", &[d], dtype)?,
            v_b: vtake(weights, "attn.value.bias", &[d], dtype)?,
            o_b: vtake(weights, "attn.proj.bias", &[d], dtype)?,
            ln_2_w: vtake(weights, "ln_2.weight", &[d], dtype)?,
            ln_2_b: vtake(weights, "ln_2.bias", &[d], dtype)?,
            fc_w: vtake(weights, "mlp.fc.weight", &[inter, d], dtype)?,
            fc_b: vtake(weights, "mlp.fc.bias", &[inter], dtype)?,
            out_w: vtake(weights, "mlp.out.weight", &[d, inter], dtype)?,
            out_b: vtake(weights, "mlp.out.bias", &[d], dtype)?,
        })
    }
}

impl VisionEncoder {
    /// Build the tower from a checkpoint map carrying the **full** names
    /// of [`VisionEncoder::named_parameters`] (`vision.patch_embed.weight`,
    /// `vision.blocks.0.attn.query.weight`, ...). Strict: leftover tensors
    /// after the take are an error (a wrong directory is a wrong model).
    pub fn from_weights(
        cfg: &VisionConfig,
        weights: &mut BTreeMap<String, Tensor>,
        dtype: DType,
    ) -> Result<VisionEncoder> {
        cfg.validate()?;
        if !dtype.is_float() {
            return Err(Error::UnsupportedDtype {
                dtype,
                context: "VisionEncoder::from_weights requires a float dtype".into(),
            });
        }
        let d = cfg.vision_dim;
        let p = cfg.patch_count();
        let in_dims = cfg.channels * cfg.patch_size * cfg.patch_size;
        let patch_w = vtake(weights, "vision.patch_embed.weight", &[d, in_dims], dtype)?;
        let patch_b = vtake(weights, "vision.patch_embed.bias", &[d], dtype)?;
        let pos_embed = vtake(weights, "vision.position_embeddings", &[p, d], dtype)?;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            // Peel the block's names out of the map under the block prefix.
            let prefix = format!("vision.blocks.{i}.");
            let mut block_map: BTreeMap<String, Tensor> = weights
                .keys()
                .filter(|k| k.starts_with(&prefix))
                .cloned()
                .collect::<Vec<_>>()
                .into_iter()
                .map(|k| {
                    let t = weights.remove(&k).unwrap();
                    (k.trim_start_matches(&prefix).to_string(), t)
                })
                .collect();
            blocks.push(VisionBlock::from_weights(cfg, &mut block_map, dtype)?);
            if !block_map.is_empty() {
                return Err(Error::InvalidArgument(format!(
                    "vision checkpoint has unknown tensors under vision.blocks.{i}.: {}",
                    block_map.keys().cloned().collect::<Vec<_>>().join(", ")
                )));
            }
        }
        let ln_w = vtake(weights, "vision.ln.weight", &[d], dtype)?;
        let ln_b = vtake(weights, "vision.ln.bias", &[d], dtype)?;
        if !weights.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "vision checkpoint contains tensors the tower does not use: {}",
                weights.keys().cloned().collect::<Vec<_>>().join(", ")
            )));
        }
        Ok(VisionEncoder {
            cfg: cfg.clone(),
            patch_w,
            patch_b,
            pos_embed,
            blocks,
            ln_w,
            ln_b,
        })
    }
}

/// The files a VLM directory must carry (Phase 11 layout):
///
/// ```text
/// config.json          — the LM's HF config (Phase 4 reader)
/// model.safetensors    — the LM's weights
/// vision_config.json   — this crate's VisionConfig schema
/// vision.safetensors   — vision.* tower names + vlm.projector.weight
/// tokenizer.json       — optional
/// ```
///
/// Loading is strict everywhere (the Phase 4 doctrine): missing or
/// leftover tensors are named errors, and the round trip through the
/// safetensors writer is bit-identical (see the tests).
pub fn vlm_config_file(dir: &str) -> String {
    format!("{dir}/vision_config.json")
}

impl Vlm {
    /// Load a VLM checkpoint directory (the layout above): the LM through
    /// the Phase 4 loader, the tower + projector through
    /// [`VisionEncoder::from_weights`].
    pub fn from_pretrained_dir(dir: &str) -> Result<Vlm> {
        let lm = crate::loading::from_pretrained_dir(dir)?;
        let cfg_path = vlm_config_file(dir);
        let cfg_json = std::fs::read_to_string(&cfg_path)
            .map_err(|e| Error::Io(format!("{cfg_path}: {e}")))?;
        let vc: VisionConfig = serde_json::from_str(&cfg_json)
            .map_err(|e| Error::Serde(format!("vision_config.json: {e}")))?;
        let vision_path = format!("{dir}/vision.safetensors");
        let f = t4_export::safetensors::read_file(&vision_path)?;
        let mut weights: BTreeMap<String, Tensor> =
            f.tensors.into_iter().collect::<BTreeMap<_, _>>();
        let h = lm.config().hidden_size;
        let dv = vc.vision_dim;
        let projector = vtake(&mut weights, "vlm.projector.weight", &[h, dv], DType::F32)?;
        let vision = VisionEncoder::from_weights(&vc, &mut weights, DType::F32)?;
        Ok(Vlm {
            vision,
            projector,
            lm,
        })
    }

    /// Write this VLM as a checkpoint directory (the inverse of
    /// [`Vlm::from_pretrained_dir`]): vision_config.json + vision.safetensors
    /// alongside whatever the LM directory already provides — the caller
    /// supplies the LM files (typically via `t4_models::export::to_safetensors`
    /// on `vlm.lm`, or a symlink/copy of the source checkpoint).
    pub fn save_vision_checkpoint(&self, dir: &str) -> Result<()> {
        std::fs::create_dir_all(dir).map_err(|e| Error::Io(format!("{dir}: {e}")))?;
        let cfg_json = serde_json::to_string_pretty(&self.vision.config())
            .map_err(|e| Error::Serde(format!("vision_config.json: {e}")))?;
        let cfg_path = vlm_config_file(dir);
        std::fs::write(&cfg_path, cfg_json).map_err(|e| Error::Io(format!("{cfg_path}: {e}")))?;
        let mut tensors: Vec<(String, Tensor)> = Vec::new();
        for (n, w) in self.vision.named_parameters() {
            tensors.push((n, w.data().to_cpu()?.to_dtype(DType::F32)?));
        }
        tensors.push((
            "vlm.projector.weight".into(),
            self.projector.data().to_cpu()?.to_dtype(DType::F32)?,
        ));
        t4_export::safetensors::write_file(&format!("{dir}/vision.safetensors"), &tensors, None)?;
        Ok(())
    }
}

/// The image-file decoding the VLM does **not** do (a loud, honest
/// boundary: pixels arrive as tensors; JPEG/PNG decode is out of scope).
pub fn load_image_file(_path: &str) -> Result<Tensor> {
    Err(Error::NotImplemented(
        "image-file decoding (JPEG/PNG → [B,C,H,W] tensors) is out of T4's scope for now — \
         load pixels with your own decoder (e.g. the `image` crate) and pass the tensor \
         to Vlm::forward; model checkpoints themselves load through \
         Vlm::from_pretrained_dir (Phase 11)"
            .into(),
    ))
}

/// Causal-LM loss over the text suffix of a prefix-fused logit tensor
/// (the VLM training objective, exported for the integration suite):
/// `logits [B, P+S, V]`, `labels [B, S]`, the text occupies positions
/// `P..P+S`, and the loss is next-token cross-entropy **within the text**
/// (the image conditions every prediction through attention).
pub fn causal_lm_loss_after_prefix(
    logits: &Var,
    text_labels: &Tensor,
    prefix_len: usize,
) -> Result<Var> {
    let ld = logits.dims();
    if ld.len() != 3 {
        return Err(Error::ShapeMismatch {
            expected: vec![1, 1, 1],
            actual: ld,
            context: "causal_lm_loss_after_prefix: logits must be [batch, seq, vocab]".into(),
        });
    }
    let (b, total, vocab) = (ld[0], ld[1], ld[2]);
    if text_labels.dims().len() != 2
        || text_labels.dims()[0] != b
        || text_labels.dims()[1] + prefix_len != total
    {
        return Err(Error::ShapeMismatch {
            expected: vec![b, total - prefix_len],
            actual: text_labels.dims().to_vec(),
            context: "causal_lm_loss_after_prefix: labels must be [batch, seq - prefix]".into(),
        });
    }
    let s = total - prefix_len;
    if s < 2 {
        return Err(Error::InvalidArgument(format!(
            "causal_lm_loss_after_prefix: text length {s} has no next-token pair to \
             predict (needs >= 2)"
        )));
    }
    let _ = vocab;
    let text_logits = aops::narrow(logits, 1, prefix_len, s)?; // [B, S, V]
    ann::causal_lm_loss(&text_logits, text_labels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Architecture, LlamaCausalLM, ModelConfig};
    use t4_optim::{AdamW, Optimizer};

    fn toy_vision_cfg() -> VisionConfig {
        VisionConfig {
            image_size: 8,
            patch_size: 4,
            channels: 3,
            vision_dim: 16,
            num_layers: 2,
            num_heads: 4,
            intermediate: 32,
            layer_norm_eps: 1e-6,
        }
    }

    fn toy_lm_cfg() -> ModelConfig {
        ModelConfig {
            architecture: Architecture::Llama,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            intermediate_size: 32,
            vocab_size: 48,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-6,
            rope_theta: Some(10_000.0),
            head_dim_override: None,
            tie_word_embeddings: true,
            sliding_window: None,
            layer_norm_eps: None,
        }
    }

    fn pixels(seed: u64, b: usize) -> Tensor {
        Tensor::rand(Shape::new(vec![b, 3, 8, 8]).unwrap(), DType::F64, seed)
            .unwrap()
            .mul_scalar(0.2)
            .unwrap()
            .add_scalar(0.4)
            .unwrap()
    }

    fn ids(b: usize, s: usize) -> Tensor {
        Tensor::from_f64s(
            (0..b * s).map(|i| ((i * 7 + 3) % 40) as f64).collect(),
            Shape::new(vec![b, s]).unwrap(),
            DType::I64,
        )
        .unwrap()
    }

    #[test]
    fn patchify_layout() {
        let cfg = toy_vision_cfg(); // 8×8 → 4 patches of 4×4×3=48
        let mut data = vec![0f64; 3 * 8 * 8];
        for (i, v) in data.iter_mut().enumerate() {
            *v = i as f64;
        }
        let px =
            Tensor::from_f64s(data, Shape::new(vec![1, 3, 8, 8]).unwrap(), DType::F64).unwrap();
        let got = patchify(&px, &cfg).unwrap();
        assert_eq!(got.dims(), &[1, 4, 48]);
        // Patch (0,0) = channels c, rows 0..4, cols 0..4 — first element
        // of patch 0 is pixel[0,0,0,0].
        let v = got.to_f64s();
        assert_eq!(v[0], 0.0);
        // Patch (0,1) (top-right) starts at col 4: pixel[c=0, row=0, col=4]
        // flat index = 0*64 + 0*8 + 4 = 4.
        assert_eq!(v[48], 4.0);
        // Patch (1,0) (second row) starts at row 4: flat 4*8 = 32.
        assert_eq!(v[96], 32.0);
        // Channel-major within the patch: element 16 (1/3 into the patch)
        // is channel 1's first pixel.
        assert_eq!(v[16], 8.0 * 8.0); // c=1 base offset = 64
    }

    #[test]
    fn vision_forward_shape_and_finiteness() {
        let cfg = toy_vision_cfg();
        let v = VisionEncoder::new(&cfg, 5, DType::F64).unwrap();
        let out = v.forward(&pixels(7, 2)).unwrap();
        assert_eq!(out.dims(), vec![2, 4, 16]);
        assert!(out.data().to_f64s().iter().all(|x| x.is_finite()));
        // deterministic init
        let v2 = VisionEncoder::new(&cfg, 5, DType::F64).unwrap();
        let out2 = v2.forward(&pixels(7, 2)).unwrap();
        assert!(out.data().allclose(&out2.data(), 1e-12, 1e-12).unwrap());
        // named parameters: 3 + 2 blocks × 16 + 2 = 37
        assert_eq!(v.named_parameters().len(), 3 + 2 * 16 + 2);
    }

    #[test]
    fn vlm_forward_and_seams() {
        let lm = LlamaCausalLM::new(&toy_lm_cfg(), 11, DType::F64).unwrap();
        let vlm = Vlm::new(&toy_vision_cfg(), CausalLM::Llama(lm), 11, DType::F64).unwrap();
        let px = pixels(3, 2);
        let ids = ids(2, 6);
        let logits = vlm.forward(&px, &ids).unwrap();
        assert_eq!(logits.dims(), vec![2, 4 + 6, 48]);
        assert!(logits.data().to_f64s().iter().all(|x| x.is_finite()));
        // The seams compose to the same thing: forward == concat + from_embed
        let img = vlm.vision.forward(&px).unwrap();
        let proj = aops::matmul(
            &aops::reshape(&img, vec![2 * 4, 16]).unwrap(),
            &aops::transpose(&vlm.projector, 0, 1).unwrap(),
        )
        .unwrap();
        let img_tokens = aops::reshape(&proj, vec![2, 4, 16]).unwrap();
        let tok = vlm.lm.token_embed(&ids).unwrap();
        let fused = aops::concat(&[&img_tokens, &tok], 1).unwrap();
        let via_seams = vlm.lm.forward_from_embed(&fused).unwrap();
        assert!(logits
            .data()
            .allclose(&via_seams.data(), 1e-12, 1e-12)
            .unwrap());
        // conditioning: a different image changes the logits
        let logits2 = vlm.forward(&pixels(4, 2), &ids).unwrap();
        assert!(!logits.data().allclose(&logits2.data(), 1e-3, 1e-3).unwrap());
    }

    #[test]
    fn vlm_training_decreases_loss() {
        let lm = LlamaCausalLM::new(&toy_lm_cfg(), 21, DType::F64).unwrap();
        let vlm = Vlm::new(&toy_vision_cfg(), CausalLM::Llama(lm), 21, DType::F64).unwrap();
        let px = pixels(21, 2);
        let txt = ids(2, 8);
        let named = vlm.named_parameters();
        let params: Vec<Var> = named.iter().map(|(_, w)| w.clone()).collect();
        let mut opt = AdamW::with_lr(3e-3);
        let mut first = None;
        let mut last = None;
        for step in 0..12 {
            let logits = vlm.forward(&px, &txt).unwrap();
            let loss = vlm.causal_lm_loss(&logits, &txt).unwrap();
            let l = loss.data().item_f64().unwrap();
            if step == 0 {
                first = Some(l);
            }
            last = Some(l);
            for p in &params {
                p.zero_grad();
            }
            loss.backward().unwrap();
            opt.step(&params.iter().collect::<Vec<_>>()).unwrap();
        }
        assert!(
            last.unwrap() < first.unwrap() * 0.9,
            "loss did not fall: {:?} → {:?}",
            first,
            last
        );
        // gradients flowed into the vision tower (not just the LM)
        // — checked on a fresh loss.
        let logits = vlm.forward(&px, &txt).unwrap();
        let loss = vlm.causal_lm_loss(&logits, &txt).unwrap();
        loss.backward().unwrap();
        assert!(vlm.vision.patch_w.grad().is_some());
        assert!(vlm.projector.grad().is_some());
    }

    #[test]
    fn vlm_generation_and_guards() {
        let lm = LlamaCausalLM::new(&toy_lm_cfg(), 33, DType::F64).unwrap();
        let vlm = Vlm::new(&toy_vision_cfg(), CausalLM::Llama(lm), 33, DType::F64).unwrap();
        let px = pixels(33, 1);
        let txt = ids(1, 6);
        let out = vlm.generate_greedy(&px, &txt, 3).unwrap();
        assert_eq!(out.dims(), vec![1, 9]);
        let out2 = vlm.generate_greedy(&px, &txt, 3).unwrap();
        assert_eq!(out.to_f64s(), out2.to_f64s()); // deterministic
                                                   // horizon guard: 4 + 6 + 60 > 64
        assert!(vlm.generate_greedy(&px, &txt, 60).is_err());
        // fused-length guard: text too long for image + text
        let long = ids(1, 62);
        assert!(vlm.forward(&px, &long).is_err());
        // wrong pixel shape
        let bad_px = Tensor::rand(Shape::new(vec![1, 3, 7, 7]).unwrap(), DType::F64, 1).unwrap();
        assert!(vlm.forward(&bad_px, &txt).is_err());
        // non-float pixels
        let int_px = Tensor::from_f64s(
            vec![0.0; 3 * 8 * 8],
            Shape::new(vec![1, 3, 8, 8]).unwrap(),
            DType::I64,
        )
        .unwrap();
        assert!(vlm.forward(&int_px, &txt).is_err());
        // image decoding is a loud honest error
        assert!(load_image_file("cat.jpg").is_err());
    }

    #[test]
    fn causal_lm_loss_after_prefix_math() {
        // The prefix loss equals the plain causal_lm_loss of the sliced
        // logits — checked numerically on a random tensor.
        let logits = Var::from_tensor(
            Tensor::rand(Shape::new(vec![1, 6, 5]).unwrap(), DType::F64, 9).unwrap(),
            false,
        );
        let labels = Tensor::from_f64s(
            vec![1.0, 2.0, 3.0, 4.0, 4.0],
            Shape::new(vec![1, 5]).unwrap(),
            DType::I64,
        )
        .unwrap();
        let via_prefix = causal_lm_loss_after_prefix(&logits, &labels, 1).unwrap();
        let sliced = aops::narrow(&logits, 1, 1, 5).unwrap();
        let direct = ann::causal_lm_loss(&sliced, &labels).unwrap();
        assert_eq!(
            via_prefix.data().item_f64().unwrap(),
            direct.data().item_f64().unwrap()
        );
        // guards
        let wrong =
            Tensor::from_f64s(vec![1.0, 2.0], Shape::new(vec![1, 2]).unwrap(), DType::I64).unwrap();
        assert!(causal_lm_loss_after_prefix(&logits, &wrong, 1).is_err());
        assert!(causal_lm_loss_after_prefix(&logits, &labels, 2).is_err());
    }
}
