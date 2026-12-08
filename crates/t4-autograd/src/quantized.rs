//! Quantized-linear autograd (v1.0.2).
//!
//! QLoRA keeps the base weights in packed 4-bit form. Training must be able
//! to run a linear layer **straight off that payload** — without keeping a
//! full-precision dequantized copy of every weight resident — while still
//! backpropagating into the activations (the base itself is frozen, so no
//! weight gradient is needed).
//!
//! [`linear_4bit`] is that op:
//!
//! ```text
//! y = linear_4bit(x, W_q)          // forward, packed nibbles + group scales
//! dL/dx = dL/dy @ dequant(W_q)     // backward (transient dequant only)
//! ```
//!
//! The forward never materializes `W`; the backward dequantizes one weight
//! at a time (the transient is dropped as soon as the gradient is formed).
//! Gradient-checked against a full-precision linear in the tests.

use t4_core::{DType, Error, Result};
use t4_quant::{dequantize_4bit, linear_4bit as q_linear, Quantized4};

use crate::var::{History, Var};

/// `y = x @ dequant(W_q)ᵀ` computed directly from the packed payload.
///
/// `x` is `[n, in]`; `W_q` is the `[out, in]` group-wise 4-bit weight. The
/// result is `[n, out]` in F32 (the quantized kernels' accumulation dtype).
pub fn linear_4bit(x: &Var, w: &Quantized4) -> Result<Var> {
    if x.data().shape().rank() != 2 {
        return Err(Error::InvalidArgument(format!(
            "linear_4bit: x must be [n, in], got {:?}",
            x.dims()
        )));
    }
    let mut out = q_linear(&x.data(), w)?;
    if out.dtype() != x.dtype() {
        out = out.to_dtype(x.dtype())?;
    }
    if !x.requires_grad() {
        return Ok(Var::from_tensor(out, false));
    }
    let (n, _c) = (x.dims()[0], x.dims()[1]);
    let x_dtype = x.dtype();
    let w = w.clone();
    let hist = History {
        parents: vec![x.clone()],
        backward: Box::new(move |g| {
            let g2 = if g.shape().rank() == 2 {
                g.clone()
            } else {
                g.reshape(vec![n, w.rows])?
            };
            // Transient full-precision weight: freed when this closure
            // returns. The resident model storage stays packed.
            let dq = dequantize_4bit(&w)?;
            let g32 = if g2.dtype() == DType::F32 {
                g2.clone()
            } else {
                g2.to_dtype(DType::F32)?
            };
            let dx = g32.matmul(&dq)?; // [n, out] @ [out, in] = [n, in]
            let dx = if dx.dtype() == x_dtype {
                dx
            } else {
                dx.to_dtype(x_dtype)?
            };
            Ok(vec![Some(dx)])
        }),
    };
    Ok(Var::from_parts(out, true, Some(hist)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::matmul;
    use t4_core::{DType, Shape};
    use t4_quant::{quantize_4bit, FourBitScheme};
    use t4_tensor::Tensor;

    #[test]
    fn forward_matches_dequantized_matmul() {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![3, 8]).unwrap(), DType::F32, 1).unwrap(),
            true,
        );
        let w = Tensor::rand(Shape::new(vec![5, 8]).unwrap(), DType::F32, 2).unwrap();
        let q = quantize_4bit(&w, FourBitScheme::Nf4, 4).unwrap();
        let y = linear_4bit(&x, &q).unwrap();
        let dq = dequantize_4bit(&q).unwrap();
        let want = matmul(&x, &Var::from_tensor(dq.transpose(0, 1).unwrap(), false)).unwrap();
        assert!(y.data().allclose(&want.data(), 1e-4, 1e-5).unwrap());
    }

    #[test]
    fn gradient_matches_dequantized_matmul() {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![2, 6]).unwrap(), DType::F32, 3).unwrap(),
            true,
        );
        let w = Tensor::rand(Shape::new(vec![4, 6]).unwrap(), DType::F32, 4).unwrap();
        let q = quantize_4bit(&w, FourBitScheme::Nf4, 3).unwrap();
        let y = linear_4bit(&x, &q).unwrap();
        let loss = crate::ops::sum_all(&y).unwrap();
        loss.backward().unwrap();
        let g = x.grad().unwrap();

        let x2 = Var::from_tensor(x.data().clone(), true);
        let dq = Var::from_tensor(dequantize_4bit(&q).unwrap(), false);
        let y2 = matmul(
            &x2,
            &Var::from_tensor(dq.data().transpose(0, 1).unwrap(), false),
        )
        .unwrap();
        crate::ops::sum_all(&y2).unwrap().backward().unwrap();
        let g2 = x2.grad().unwrap();
        assert!(g.allclose(&g2, 1e-5, 1e-6).unwrap());
    }
}
