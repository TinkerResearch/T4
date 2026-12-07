//! Transformer block: build a Llama-style decoder layer (RMSNorm + RoPE +
//! GQA attention + SwiGLU) with the T4 stack, verify gradients against
//! central differences, then distill it toward a noisy teacher with SGD.
//!
//! Run: `cargo run -p t4-examples --bin transformer_block`

use t4_autograd::ops::{add, mean_all, mul, neg};
use t4_autograd::Var;
use t4_core::{DType, Result, Shape};
use t4_models::{Architecture, ModelConfig, TransformerBlock};
use t4_optim::{Optimizer, Sgd};
use t4_tensor::Tensor;

fn main() -> Result<()> {
    println!("== T4 transformer block demo (Phase 3) ==");

    // A small Qwen-style config: 4 heads, 2 KV heads (GQA), RoPE 10k.
    let cfg = ModelConfig {
        architecture: Architecture::Qwen,
        hidden_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        intermediate_size: 64,
        vocab_size: 256,
        max_position_embeddings: 128,
        rms_norm_eps: 1e-6,
        rope_theta: Some(10_000.0),
        head_dim_override: None,
        tie_word_embeddings: false,
        sliding_window: None,
        layer_norm_eps: None,
    };

    let student = TransformerBlock::new(&cfg, 42, DType::F32)?;
    println!(
        "block: hidden={} heads={} kv_heads={} ffn={} theta={}",
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.kv_heads(),
        cfg.intermediate_size,
        student.rope_theta()
    );
    let n_params: usize = student
        .named_parameters()
        .iter()
        .map(|(_, w)| w.numel())
        .sum();
    println!("parameters: {n_params} total");

    // Activations: [batch, seq, hidden].
    let x = Var::from_tensor(
        Tensor::rand(Shape::new(vec![2, 12, 32])?, DType::F32, 7)?,
        false,
    );

    // ---- forward sanity ----
    let y = student.forward(&x)?;
    println!(
        "forward: {:?} -> {:?} (all finite: {})",
        x.dims(),
        y.dims(),
        y.data().to_f64s().iter().all(|v| v.is_finite())
    );

    // ---- gradient spot-check against central differences ----
    let loss = mean_all(&mul(&y, &y)?)?;
    loss.backward()?;
    let auto = student.w_down.grad().expect("grad").to_f64s();
    let base = student.w_down.data().to_f64s();
    let dims = student.w_down.dims();
    let mut checked = 0usize;
    let mut max_rel = 0.0f64;
    for i in (0..base.len()).step_by(101) {
        let mut up = base.clone();
        up[i] += 1e-5;
        let mut dn = base.clone();
        dn[i] -= 1e-5;
        let f = |vals: Vec<f64>| -> f64 {
            let wv = Var::from_tensor(
                Tensor::from_f64s(vals, Shape::new(dims.clone()).unwrap(), DType::F32).unwrap(),
                false,
            );
            let mut b2 = student.clone();
            b2.w_down = wv;
            let y2 = b2.forward(&x).unwrap();
            mean_all(&mul(&y2, &y2).unwrap())
                .unwrap()
                .data()
                .item_f64()
                .unwrap()
        };
        let numeric = (f(up) - f(dn)) / 2e-5;
        let rel = (auto[i] - numeric).abs() / (1.0 + numeric.abs());
        max_rel = max_rel.max(rel);
        checked += 1;
    }
    println!("gradient check: {checked} sampled w_down elements, max rel err {max_rel:.2e}");

    // ---- distillation toward a noisy teacher ----
    let teacher = TransformerBlock::new(&cfg, 42, DType::F32)?;
    for (i, (_, w)) in teacher.named_parameters().iter().enumerate() {
        let noise = Tensor::rand(w.data().shape().clone(), DType::F32, 500 + i as u64)?;
        let perturbed = w.data().add(&noise.mul_scalar(0.1)?)?;
        w.set_data(perturbed)?;
    }
    let target = teacher.forward(&x)?;

    let params: Vec<Var> = student
        .named_parameters()
        .into_iter()
        .map(|(_, w)| w)
        .collect();
    let mut opt = Sgd::new(0.3);
    let first = {
        let y = student.forward(&x)?;
        let d = add(&y, &neg(&target)?)?;
        mean_all(&mul(&d, &d)?)?.data().item_f64()?
    };
    println!("training: distilling toward the noisy teacher (SGD lr=0.3)");
    let mut last = first;
    for step in 0..120 {
        let y = student.forward(&x)?;
        let d = add(&y, &neg(&target)?)?;
        let loss = mean_all(&mul(&d, &d)?)?;
        loss.backward()?;
        let refs: Vec<&Var> = params.iter().collect();
        opt.step(&refs)?;
        for p in &params {
            p.zero_grad();
        }
        last = loss.data().item_f64()?;
        if step % 20 == 0 {
            println!("  step {step:>3}: distill loss {last:.6}");
        }
    }
    println!(
        "distill loss: {first:.6} -> {last:.6} ({:.2}x reduction)",
        first / last
    );
    println!(
        "done — forward, backward (RMSNorm/RoPE/GQA/SwiGLU paths) and the \
         SGD step all ran on T4's own engine, no PyTorch underneath."
    );
    Ok(())
}
