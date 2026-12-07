//! Autograd + training: build a tiny MLP with the Var API, train it on
//! y = sin(x) with SGD, and watch the loss fall.
//!
//! Run: `cargo run -p t4-examples --bin autograd_mlp`

use t4_autograd::ops;
use t4_autograd::Var;
use t4_core::{DType, Result, Shape};
use t4_optim::{Optimizer, Sgd};
use t4_tensor::Tensor;

fn main() -> Result<()> {
    println!("== T4 autograd + training demo ==");

    // Dataset: y = sin(x), 96 points.
    let n = 96usize;
    let xs: Vec<f64> = (0..n)
        .map(|i| -3.0 + 6.0 * (i as f64 / (n - 1) as f64))
        .collect();
    let ys: Vec<f64> = xs.iter().map(|x| x.sin()).collect();
    let x = Var::from_tensor(
        Tensor::from_f64s(xs, Shape::new(vec![n, 1])?, DType::F64)?,
        false,
    );
    let y = Var::from_tensor(
        Tensor::from_f64s(ys, Shape::new(vec![n, 1])?, DType::F64)?,
        false,
    );

    // Parameters.
    let w1 = Var::from_tensor(
        Tensor::rand(Shape::new(vec![1, 32])?, DType::F64, 7)?.mul_scalar(0.5)?,
        true,
    );
    let w2 = Var::from_tensor(
        Tensor::rand(Shape::new(vec![32, 1])?, DType::F64, 8)?.mul_scalar(0.3)?,
        true,
    );
    let b1 = Var::zeros(Shape::new(vec![32])?, DType::F64, true)?;
    let b2 = Var::zeros(Shape::new(vec![1])?, DType::F64, true)?;
    let params: Vec<&Var> = vec![&w1, &b1, &w2, &b2];
    let mut opt = Sgd::new(0.05);

    // Training loop: forward -> backward -> SGD step -> zero_grad.
    for step in 0..400 {
        let h = ops::tanh(&ops::add(&ops::matmul(&x, &w1)?, &b1)?)?;
        let pred = ops::add(&ops::matmul(&h, &w2)?, &b2)?;
        let diff = ops::sub(&pred, &y)?;
        let loss = ops::mean_all(&ops::mul(&diff, &diff)?)?;
        loss.backward()?;
        opt.step(&params)?;
        for p in &params {
            p.zero_grad();
        }
        if step % 100 == 0 || step == 399 {
            println!("step {:>3}: loss = {:.6}", step, loss.data().item_f64()?);
        }
    }

    // Probe the trained function.
    for xv in [0.0f64, 1.0, 2.0] {
        let single = Var::from_tensor(
            Tensor::from_f64s(vec![xv], Shape::new(vec![1, 1])?, DType::F64)?,
            false,
        );
        let h = ops::tanh(&ops::add(&ops::matmul(&single, &w1)?, &b1)?)?;
        let out = ops::add(&ops::matmul(&h, &w2)?, &b2)?;
        println!(
            "f({xv:.3}) = {:.4} (sin = {:.4})",
            out.data().item_f64()?,
            xv.sin()
        );
    }
    Ok(())
}
