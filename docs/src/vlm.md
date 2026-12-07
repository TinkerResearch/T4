# Vision-Language Models

**Phase 10 is delivered and validated — from Rust.** This page is the
guide to `t4-models::vlm`.

## The assembly

A [`Vlm`] is a ViT-style vision tower + a linear projector + any
[`CausalLM`], fused as an image **prefix**:

```text
pixels [B,C,H,W] → patchify → VisionEncoder → [B,P,Dv]
  → Projector (linear Dv → H)                    → [B,P,H]   image tokens
ids    [B,S]     → CausalLM::token_embed          → [B,S,H]   text tokens
concat(image, text, axis=seq)                     → [B,P+S,H]
  → CausalLM::forward_from_embed (trunk + head)  → [B,P+S,V] logits
```

The image never forks the language model: the fused sequence is one
long sequence to the LM (GPT's learned positions cover it; RoPE runs
through it), so the text is predicted under full attention to the
image.

```rust
use t4_core::DType;
use t4_models::vlm::{VisionConfig, Vlm};
use t4_models::{from_pretrained, CausalLM};

let lm: CausalLM = from_pretrained("path/to/model/dir")?;
let vision_cfg = VisionConfig {
    image_size: 224, patch_size: 32, channels: 3,
    vision_dim: 192, num_layers: 2, num_heads: 6,
    intermediate: 384, layer_norm_eps: 1e-6,
};
let vlm = Vlm::new(&vision_cfg, lm, 42, DType::F32)?;

let logits = vlm.forward(&pixels, &input_ids)?;          // [B, P+S, V]
let loss = vlm.causal_lm_loss(&logits, &text_labels)?;    // text-suffix LM loss
loss.backward()?;                                          // into tower + projector + LM
let more = vlm.generate_greedy(&pixels, &input_ids, 8)?;  // image-conditioned
```

## The vision tower

[`VisionEncoder`] is composed entirely from already-gradient-checked
primitives (the composition doctrine): patchify → patch projection →
learned positions → pre-LN transformer blocks (LayerNorm + **non-causal**
attention + gelu_new MLP, with biases — the ViT recipe) → final
LayerNorm. No RoPE, no GQA — vision is bidirectional. Patch order is
row-major (top-left → bottom-right), each patch flattened channel-major
(the order a `[C, patch, patch]` conv kernel produces).

The whole tower is diffed against an **independent f64 reference** in
the integration suite (`tests/integration/vlm.rs`) — the reference
re-implements every stage in plain loops and must agree within 1e-9.

## Training

`Vlm::causal_lm_loss` is the text-suffix next-token loss:
`logits[:, P:P+S]` against the text labels — the image positions
condition every prediction through attention, they are never labels.
Gradients flow into the tower, the projector **and** the LM (all three
asserted in the suite).

## Honest limits

- **Image files are not decoded** — pixels arrive as `[B, C, H, W]`
  float tensors; `load_image_file` is the explicit refusal (use any
  decoder and pass the tensor). Remote model downloads land with the
  Phase 11 ecosystem work.
- The vision tower initializes deterministically (seeded fan-in-scaled
  init); loading pretrained ViT checkpoints is Phase 11 work.
- No KV cache for generation (the Phase 8 state), and the Python surface
  is stubs that name the roadmap phase.
