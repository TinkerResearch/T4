//! Integration: a REAL end-to-end training run — the Phase 2 acceptance
//! criterion. An MLP is trained on `y = sin(x)` with SGD through
//! `t4-autograd` + `t4-optim`, and the loss must fall by an order of
//! magnitude. This exercises: Var graph construction, backward,
//! gradient accumulation, zero_grad, the SGD update, and set_data on
//! leaves — the whole training loop minus the model/data engine.

use t4_autograd::Var;
use t4_core::{DType, Result, Shape};
use t4_optim::{Optimizer, Sgd};
use t4_tensor::Tensor;
use t4_testsuite::mlp::Mlp;

#[test]
fn train_mlp_on_sine() -> Result<()> {
    // Deterministic dataset: y = sin(x) over [-pi, pi].
    let n = 128usize;
    let xs: Vec<f64> = (0..n)
        .map(|i| -std::f64::consts::PI + 2.0 * std::f64::consts::PI * (i as f64 / (n - 1) as f64))
        .collect();
    let ys: Vec<f64> = xs.iter().map(|x| x.sin()).collect();
    let x = Var::from_tensor(
        Tensor::from_f64s(xs.clone(), Shape::new(vec![n, 1])?, DType::F64)?,
        false,
    );
    let y = Var::from_tensor(
        Tensor::from_f64s(ys.clone(), Shape::new(vec![n, 1])?, DType::F64)?,
        false,
    );

    let model = Mlp::new(1, 48, 1, 42)?;
    let mut opt = Sgd::new(0.03);

    let initial_loss = model.mse_loss(&x, &y)?.data().item_f64()?;

    let mut steps = 0;
    const EPOCHS: usize = 3000;
    for _ in 0..EPOCHS {
        // Fresh forward each step (the graph is consumed by backward).
        let loss = model.mse_loss(&x, &y)?;
        loss.backward()?;
        opt.step(&model.params())?;
        for p in model.params() {
            p.zero_grad();
        }
        steps += 1;
    }
    assert_eq!(steps, EPOCHS);

    let final_loss = model.mse_loss(&x, &y)?.data().item_f64()?;

    // Acceptance: loss must drop by >= 10x AND reach a small absolute value.
    assert!(
        final_loss < initial_loss / 10.0,
        "loss did not fall 10x: initial {initial_loss} final {final_loss}"
    );
    assert!(
        final_loss < 0.02,
        "final loss {final_loss} above threshold 0.02"
    );

    // The trained function must actually approximate sin at checkpoints.
    for (i, xv) in [0.0f64, std::f64::consts::FRAC_PI_2, std::f64::consts::PI]
        .iter()
        .enumerate()
    {
        let single = Var::from_tensor(
            Tensor::from_f64s(vec![*xv], Shape::new(vec![1, 1])?, DType::F64)?,
            false,
        );
        let pred = model.forward(&single)?.data().item_f64()?;
        let target = xv.sin();
        assert!(
            (pred - target).abs() < 0.2,
            "checkpoint {i}: f({xv}) = {pred}, expected ~{target}"
        );
    }

    println!(
        "train_mlp_on_sine: initial MSE {initial_loss:.5} -> final MSE {final_loss:.6} after {EPOCHS} SGD steps"
    );
    Ok(())
}

#[test]
fn training_reproducibility() -> Result<()> {
    // Same seed -> same loss trajectory: the xorshift rand and the
    // optimizer make runs bit-identical (a documented T4 guarantee).
    let run = || -> Result<f64> {
        let n = 32usize;
        let xs: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect();
        let ys: Vec<f64> = xs.iter().map(|x| 2.0 * x * x).collect();
        let x = Var::from_tensor(
            Tensor::from_f64s(xs, Shape::new(vec![n, 1])?, DType::F64)?,
            false,
        );
        let y = Var::from_tensor(
            Tensor::from_f64s(ys, Shape::new(vec![n, 1])?, DType::F64)?,
            false,
        );
        let model = Mlp::new(1, 16, 1, 1234)?;
        let mut opt = Sgd::new(0.1);
        for _ in 0..8000 {
            let loss = model.mse_loss(&x, &y)?;
            loss.backward()?;
            opt.step(&model.params())?;
            for p in model.params() {
                p.zero_grad();
            }
        }
        model.mse_loss(&x, &y)?.data().item_f64()
    };
    let a = run()?;
    let b = run()?;
    assert_eq!(format!("{a:.10}"), format!("{b:.10}"), "runs differ");
    assert!(a < 0.005, "did not fit y=2x^2: {a}");
    Ok(())
}
