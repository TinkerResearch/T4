//! Phase 10 example — training and generating with a vision-language
//! model.
//!
//! A tiny ViT-style [`t4_models::vlm::Vlm`] (vision tower + linear
//! projector + a Llama-family LM) is built in-process, trained on
//! (pixels, text) pairs with the multimodal causal-LM loss, and then
//! generates a short continuation conditioned on the image — the run
//! prints the falling loss curve and the generated tokens.

use t4_core::{DType, Shape};
use t4_models::vlm::{VisionConfig, Vlm};
use t4_models::{Architecture, CausalLM, LlamaCausalLM, ModelConfig};
use t4_optim::{AdamW, Optimizer};
use t4_tensor::Tensor;

fn main() -> t4_core::Result<()> {
    let vision_cfg = VisionConfig {
        image_size: 8,
        patch_size: 4,
        channels: 3,
        vision_dim: 16,
        num_layers: 2,
        num_heads: 4,
        intermediate: 32,
        layer_norm_eps: 1e-6,
    };
    let lm_cfg = ModelConfig {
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
    };
    let lm = CausalLM::Llama(LlamaCausalLM::new(&lm_cfg, 29, DType::F64)?);
    let vlm = Vlm::new(&vision_cfg, lm, 29, DType::F64)?;

    // (image, caption) pairs: random images, shared text.
    let pixels = Tensor::rand(Shape::new(vec![2, 3, 8, 8])?, DType::F64, 91)?
        .mul_scalar(0.2)?
        .add_scalar(0.4)?;
    let text = Tensor::from_f64s(
        (0..2 * 8).map(|i| ((i * 7 + 3) % 40) as f64).collect(),
        Shape::new(vec![2, 8])?,
        DType::I64,
    )?;

    println!("== VLM training on (pixels, text) pairs (Phase 10) ==");
    println!("4 image tokens (2x2 patches) prefix + 8 text tokens");
    let named = vlm.named_parameters();
    let params: Vec<t4_autograd::Var> = named.iter().map(|(_, w)| w.clone()).collect();
    let mut opt = AdamW::with_lr(3e-3);
    let mut first = None;
    for step in 0..10 {
        let logits = vlm.forward(&pixels, &text)?;
        let loss = vlm.causal_lm_loss(&logits, &text)?;
        let l = loss.data().item_f64()?;
        if step == 0 {
            first = Some(l);
            println!("initial loss: {l:.4}");
        }
        for p in &params {
            p.zero_grad();
        }
        loss.backward()?;
        let refs: Vec<&t4_autograd::Var> = params.iter().collect();
        opt.step(&refs)?;
    }
    // the final loss on the same pair
    let logits = vlm.forward(&pixels, &text)?;
    let loss = vlm.causal_lm_loss(&logits, &text)?;
    println!(
        "final loss:   {:.4} ({:.1}% of the initial)",
        loss.data().item_f64()?,
        100.0 * loss.data().item_f64()? / first.unwrap()
    );

    // image-conditioned generation
    let one_px = pixels.slice(0, 0, 1)?;
    let prompt = text.slice(0, 0, 1)?.slice(1, 0, 5)?;
    let out = vlm.generate_greedy(&one_px, &prompt, 4)?;
    println!(
        "generated continuation tokens: {:?}",
        out.to_f64s()[5..]
            .iter()
            .map(|t| *t as i64)
            .collect::<Vec<_>>()
    );
    Ok(())
}
