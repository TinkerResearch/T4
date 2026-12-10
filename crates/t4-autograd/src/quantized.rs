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

use t4_core::{DType, Device, Error, Result};
use t4_quant::{dequantize_4bit, linear_4bit as q_linear, FourBitScheme, Quantized4};
use t4_tensor::{Storage, Tensor};

use crate::var::{History, Var};

/// Dequantize `w` straight onto `device` with the CUDA dequant kernel.
///
/// The packed payload and its group scales are the only things uploaded;
/// the dense f32 weight exists on the device only for the duration of one
/// GEMM (the same transient the CPU path creates).
fn dequantize_4bit_device(w: &Quantized4, device: Device) -> Result<Tensor> {
    if w.scheme != FourBitScheme::Nf4 {
        return Err(Error::NotImplemented(format!(
            "linear_4bit on CUDA supports the NF4 grid only (kernel `dequant_nf4_f32`); this weight is {:?} — \
             run it on the CPU or re-quantize to NF4",
            w.scheme
        )));
    }
    let payload = match w.payload.storage() {
        Storage::U8(v) => v,
        other => {
            return Err(Error::DtypeMismatch {
                expected: DType::U8,
                actual: other.dtype(),
                context: "linear_4bit: the packed payload must be U8".into(),
            })
        }
    };
    let scales: Vec<f32> = w.scales.to_f64s().iter().map(|&v| v as f32).collect();
    let backend = t4_tensor::device_backend()?;
    let buf = backend.dequant_nf4(device, payload, &scales, w.rows, w.cols, w.group_size)?;
    Tensor::from_cuda(buf, t4_core::Shape::new(vec![w.rows, w.cols])?)
}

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
    if x.data().is_cuda() {
        return linear_4bit_on_device(x, w);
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

/// Device variant: dequantize on the GPU, then a device GEMM.
fn linear_4bit_on_device(x: &Var, w: &Quantized4) -> Result<Var> {
    let device = x.data().device();
    if x.dims()[1] != w.cols {
        return Err(Error::ShapeMismatch {
            expected: vec![x.dims()[0], w.cols],
            actual: x.dims().to_vec(),
            context: "linear_4bit: x [n, in] must match the weight's cols".into(),
        });
    }
    let dq = dequantize_4bit_device(w, device)?;
    // x [n, in] @ dq^T [in, out] -> [n, out]
    let out = x.data().matmul(&dq.transpose(0, 1)?)?;
    if !x.requires_grad() {
        return Ok(Var::from_tensor(out, false));
    }
    let n = x.dims()[0];
    let w = w.clone();
    let hist = History {
        parents: vec![x.clone()],
        backward: Box::new(move |g| {
            let g2 = if g.shape().rank() == 2 {
                g.clone()
            } else {
                g.reshape(vec![n, w.rows])?
            };
            let dq = dequantize_4bit_device(&w, g2.device())?;
            let dx = g2.matmul(&dq)?; // [n, out] @ [out, in] = [n, in]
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
