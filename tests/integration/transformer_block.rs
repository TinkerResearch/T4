//! Phase 3 integration: the transformer block, end to end.
//!
//! Cross-crate proof that the Phase 3 engine pieces compose:
//! `t4-models` (block) + `t4-autograd` (differentiable ops) +
//! `t4-optim` (SGD) + `t4-tensor` (storage/compute). Two assertions:
//!
//! 1. The block's full forward+backward matches central-difference
//!    gradients on a real (GQA) config — the Phase 3 acceptance criterion.
//! 2. A distillation training loop drives the loss down by >= 5x through
//!    the *real* optimizer path — forward, backward, gradient step — not a
//!    mocked one. The teacher is the student's init plus small noise (a
//!    recovery problem near initialization, so plain fixed-lr SGD can
//!    demonstrably solve it within the test budget).

use t4_autograd::ops::{add, mean_all, mul};
use t4_autograd::Var;
use t4_core::{DType, Shape};
use t4_models::{Architecture, ModelConfig, TransformerBlock};
use t4_optim::{Optimizer, Sgd};
use t4_tensor::Tensor;

fn toy_gqa_config() -> ModelConfig {
    ModelConfig {
        architecture: Architecture::Qwen,
        hidden_size: 16,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: Some(2), // GQA: group of 2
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

/// MSE against teacher outputs, averaged over all elements.
fn distill_loss(student_out: &Var, teacher_out: &Var) -> t4_core::Result<Var> {
    let neg_t = t4_autograd::ops::neg(teacher_out)?;
    let diff = add(student_out, &neg_t)?;
    let sq = mul(&diff, &diff)?;
    mean_all(&sq)
}

/// The teacher: the student's exact initialization plus small per-weight
/// noise (deterministic). A recovery problem near init — solvable by
/// plain SGD within the test budget, and still a full-stack proof.
fn noisy_teacher(cfg: &ModelConfig) -> TransformerBlock {
    let teacher = TransformerBlock::new(cfg, 101, DType::F32).unwrap();
    for (i, (_, w)) in teacher.named_parameters().iter().enumerate() {
        let noise = Tensor::rand(w.data().shape().clone(), DType::F32, 900 + i as u64).unwrap();
        let perturbed = w.data().add(&noise.mul_scalar(0.1).unwrap()).unwrap();
        w.set_data(perturbed).unwrap();
    }
    teacher
}

#[test]
fn block_gradient_check_integration() {
    let cfg = toy_gqa_config();
    let block = TransformerBlock::new(&cfg, 77, DType::F64).unwrap();
    let x = Var::from_tensor(
        Tensor::rand(Shape::new(vec![2, 6, 16]).unwrap(), DType::F64, 55).unwrap(),
        false,
    );

    // Autograd gradient w.r.t. the output-projection weights.
    let y = block.forward(&x).unwrap();
    let loss = mean_all(&mul(&y, &y).unwrap()).unwrap();
    loss.backward().unwrap();
    let auto = block.wo.grad().unwrap().to_f64s();

    // Central differences on a sample of elements (2 forwards per element).
    let base = block.wo.data().to_f64s();
    let dims = block.wo.dims();
    for i in (0..base.len()).step_by(61) {
        let mut up = base.clone();
        up[i] += 1e-6;
        let mut dn = base.clone();
        dn[i] -= 1e-6;
        let f = |vals: Vec<f64>| -> f64 {
            let wv = Var::from_tensor(
                Tensor::from_f64s(vals, Shape::new(dims.clone()).unwrap(), DType::F64).unwrap(),
                false,
            );
            let mut b2 = block.clone();
            b2.wo = wv;
            let y = b2.forward(&x).unwrap();
            let sq = mul(&y, &y).unwrap();
            mean_all(&sq).unwrap().data().item_f64().unwrap()
        };
        let numeric = (f(up) - f(dn)) / 2e-6;
        assert!(
            (auto[i] - numeric).abs() <= 1e-4 * (1.0 + numeric.abs()),
            "wo[{i}]: autograd {} vs numeric {numeric}",
            auto[i]
        );
    }
}

#[test]
fn block_trains_through_real_optimizer() {
    let cfg = toy_gqa_config();
    let student = TransformerBlock::new(&cfg, 101, DType::F32).unwrap();
    let teacher = noisy_teacher(&cfg); // frozen target
    let x = Var::from_tensor(
        Tensor::rand(Shape::new(vec![4, 8, 16]).unwrap(), DType::F32, 66).unwrap(),
        false,
    );
    let target = teacher.forward(&x).unwrap();

    let params: Vec<Var> = student
        .named_parameters()
        .into_iter()
        .map(|(_, w)| w)
        .collect();
    let mut opt = Sgd::new(0.3);

    let first = {
        let y = student.forward(&x).unwrap();
        distill_loss(&y, &target)
            .unwrap()
            .data()
            .item_f64()
            .unwrap()
    };
    let mut last = first;
    for step in 0..150 {
        let y = student.forward(&x).unwrap();
        let loss = distill_loss(&y, &target).unwrap();
        loss.backward().unwrap();
        let refs: Vec<&Var> = params.iter().collect();
        opt.step(&refs).unwrap();
        for p in &params {
            p.zero_grad();
        }
        last = loss.data().item_f64().unwrap();
        if step % 25 == 0 {
            println!("step {step:>3}: distill loss {last:.6}");
        }
    }
    println!(
        "distillation loss: {first:.6} -> {last:.6} ({:.2}x reduction)",
        first / last
    );

    // The loop must actually optimize: >= 5x reduction through the real
    // forward -> backward -> SGD path (measured ~10x on the dev machine;
    // a broken gradient would stall or diverge instead).
    assert!(
        last < first / 5.0,
        "training did not converge: {first} -> {last}"
    );
}
