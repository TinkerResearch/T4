//! Integration: autograd numerics across crates (gradient checks with
//! central differences, accumulation semantics, mixed precision).

use t4_autograd::ops;
use t4_autograd::Var;
use t4_core::{DType, Result, Shape};
use t4_tensor::Tensor;

fn var(data: Vec<f64>, dims: Vec<usize>) -> Var {
    Var::from_tensor(
        Tensor::from_f64s(data, Shape::new(dims).unwrap(), DType::F64).unwrap(),
        true,
    )
}

fn num_grad(f: impl Fn(&Var) -> Result<Var>, x0: &Var, h: f64) -> Vec<f64> {
    let dims = x0.dims();
    let base = x0.data().to_f64s();
    (0..base.len())
        .map(|i| {
            let mut up = base.clone();
            up[i] += h;
            let mut dn = base.clone();
            dn[i] -= h;
            let fp = f(&Var::from_tensor(
                Tensor::from_f64s(up, Shape::new(dims.clone()).unwrap(), DType::F64).unwrap(),
                true,
            ))
            .unwrap()
            .data()
            .item_f64()
            .unwrap();
            let fd = f(&Var::from_tensor(
                Tensor::from_f64s(dn, Shape::new(dims.clone()).unwrap(), DType::F64).unwrap(),
                true,
            ))
            .unwrap()
            .data()
            .item_f64()
            .unwrap();
            (fp - fd) / (2.0 * h)
        })
        .collect()
}

#[test]
fn two_layer_network_gradcheck() {
    // loss = mean((tanh(x@W) @ V - y)^2): full gradcheck of a mini stack.
    let w = Var::from_tensor(
        Tensor::rand(Shape::new(vec![4, 6]).unwrap(), DType::F64, 10).unwrap(),
        false,
    );
    let v = Var::from_tensor(
        Tensor::rand(Shape::new(vec![6, 2]).unwrap(), DType::F64, 20).unwrap(),
        false,
    );
    let y = var((0..8).map(|i| (i % 3) as f64 * 0.1).collect(), vec![4, 2]);
    let x = var(
        (0..16).map(|i| (i as f64 - 7.5) * 0.3).collect(),
        vec![4, 4],
    );

    let loss = |x: &Var| -> Result<Var> {
        let h = ops::tanh(&ops::matmul(x, &w)?)?;
        let o = ops::matmul(&h, &v)?;
        let d = ops::sub(&o, &y)?;
        let sq = ops::mul(&d, &d)?;
        ops::mean_all(&sq)
    };

    let l = loss(&x).unwrap();
    l.backward().unwrap();
    let got = x.grad().unwrap().to_f64s();
    let want = num_grad(loss, &x, 1e-6);
    for (i, (g, wn)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - wn).abs() <= 1e-8 * (1.0 + wn.abs()),
            "grad mismatch @ {i}: {g} vs {wn}"
        );
    }
}

#[test]
fn gradient_accumulation_across_steps() -> Result<()> {
    let x = var(vec![3.0], vec![1]);
    // Three separate backward passes accumulate into the leaf.
    for k in 1..=3i64 {
        let l = ops::mul_scalar(&x, k as f64)?;
        l.backward().unwrap();
    }
    assert!((x.grad().unwrap().item_f64().unwrap() - 6.0).abs() < 1e-9); // 1+2+3
    Ok(())
}

#[test]
fn grad_clipping_integration() -> Result<()> {
    let x = var(vec![30.0, 40.0], vec![2]);
    let m = ops::mul(&x, &x)?;
    let l = ops::sum_all(&m)?;
    l.backward().unwrap();
    let norm = t4_autograd::clip_grad_norm(&[&x], 1.0).unwrap();
    assert!((norm - 100.0).abs() < 1e-9); // grad of sum(x^2) is 2x -> [60,80] -> norm 100
    let g = x.grad().unwrap();
    let new_norm = g.to_f64s().iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!((new_norm - 1.0).abs() < 1e-5);
    Ok(())
}

#[test]
fn mixed_precision_f16_training_math() -> Result<()> {
    // f16 forward with f32 loss; grads return in f16 storage.
    let x = Var::from_tensor(
        Tensor::from_f64s(
            vec![0.5, 1.0, 2.0],
            Shape::new(vec![3]).unwrap(),
            DType::F16,
        )
        .unwrap(),
        true,
    );
    let xf = ops::to_dtype(&x, DType::F32)?;
    let m = ops::mul(&xf, &xf)?;
    let l = ops::sum_all(&m)?;
    l.backward().unwrap();
    let g = x.grad().unwrap();
    assert_eq!(g.dtype(), DType::F16);
    for (i, want) in [1.0f64, 2.0, 4.0].iter().enumerate() {
        assert!((g.to_f64s()[i] - want).abs() < 0.05, "f16 grad {i}");
    }
    Ok(())
}

#[test]
fn softmax_attention_shaped_gradcheck() {
    // A score-softmax (row-wise) over a [2, 4] matrix — the shape attention
    // will use — differentiates correctly end to end.
    let scores = var(vec![0.2, -0.1, 0.5, 0.3, -0.4, 0.1, 0.0, 0.2], vec![2, 4]);
    let target = var(vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], vec![2, 4]);
    let f = |s: &Var| -> Result<Var> {
        let p = ops::softmax(s)?;
        let d = ops::sub(&p, &target)?;
        let sq = ops::mul(&d, &d)?;
        ops::sum_all(&sq)
    };
    let l = f(&scores).unwrap();
    l.backward().unwrap();
    let got = scores.grad().unwrap().to_f64s();
    let want = num_grad(f, &scores, 1e-6);
    for (i, (g, wn)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - wn).abs() <= 1e-8 * (1.0 + wn.abs()),
            "softmax grad mismatch @ {i}: {g} vs {wn}"
        );
    }
}
