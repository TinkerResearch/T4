//! A tiny two-layer MLP used by the integration tests and the training
//! acceptance test.
//!
//! `f(x) = tanh(x @ W1 + b1) @ W2 + b2`, differentiable through
//! `t4-autograd` and trained with `t4-optim::Sgd`.

use t4_autograd::Var;
use t4_core::{DType, Result, Shape};
use t4_tensor::Tensor;

pub struct Mlp {
    pub w1: Var,
    pub b1: Var,
    pub w2: Var,
    pub b2: Var,
}

impl Mlp {
    /// Deterministic init (xorshift-based rand, fixed seed).
    pub fn new(input: usize, hidden: usize, output: usize, seed: u64) -> Result<Mlp> {
        let scale = (1.0 / (input as f64).sqrt()) * 0.5;
        let w1 = Var::from_tensor(
            Tensor::rand(Shape::new(vec![input, hidden])?, DType::F64, seed)?.mul_scalar(scale)?,
            true,
        );
        let b1 = Var::zeros(Shape::new(vec![hidden])?, DType::F64, true)?;
        let w2 = Var::from_tensor(
            Tensor::rand(Shape::new(vec![hidden, output])?, DType::F64, seed + 7)?
                .mul_scalar((1.0 / hidden as f64).sqrt() * 0.5)?,
            true,
        );
        let b2 = Var::zeros(Shape::new(vec![output])?, DType::F64, true)?;
        Ok(Mlp { w1, b1, w2, b2 })
    }

    /// Forward pass over a batch `[n, input]`.
    pub fn forward(&self, x: &Var) -> Result<Var> {
        use t4_autograd::ops;
        let h = ops::matmul(x, &self.w1)?;
        let h = ops::add(&h, &self.b1)?;
        let h = ops::tanh(&h)?;
        let o = ops::matmul(&h, &self.w2)?;
        ops::add(&o, &self.b2)
    }

    /// All trainable parameters.
    pub fn params(&self) -> Vec<&Var> {
        vec![&self.w1, &self.b1, &self.w2, &self.b2]
    }

    /// MSE loss against `target`.
    pub fn mse_loss(&self, x: &Var, target: &Var) -> Result<Var> {
        use t4_autograd::ops;
        let pred = self.forward(x)?;
        let diff = ops::sub(&pred, target)?;
        let sq = ops::mul(&diff, &diff)?;
        ops::mean_all(&sq)
    }
}
