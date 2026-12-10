//! Gradient utilities: unbroadcast and global-norm clipping.

use t4_core::{Error, Result};
use t4_tensor::Tensor;

use crate::var::Var;

/// Reduce a gradient computed at the *broadcast output* shape back down to
/// the original tensor's shape: sums over leading extra dims and over dims
/// that were broadcast (size 1 in the original, larger in the output).
///
/// This is the inverse of broadcasting, required by every elementwise
/// backward.
pub fn unbroadcast(g: &Tensor, shape: &[usize]) -> Result<Tensor> {
    if g.dims() == shape {
        return Ok(g.clone());
    }
    let mut t = g.to_contiguous()?;
    // 1. Strip leading dims the target does not have.
    while t.dims().len() > shape.len() {
        t = t.sum_axis(0, false)?;
    }
    if t.dims().len() < shape.len() {
        return Err(Error::InvalidArgument(format!(
            "unbroadcast: gradient rank {} below target rank {}",
            t.dims().len(),
            shape.len()
        )));
    }
    // 2. Sum out dims that were broadcast (target size 1, grad larger).
    let rank = t.dims().len();
    for axis in (0..rank).rev() {
        if shape[axis] == 1 && t.dims()[axis] > 1 {
            t = t.sum_axis(axis, true)?;
        }
    }
    // 3. Exact reshape to the target shape (numel now matches).
    if t.dims() != shape {
        t = t.reshape(shape.to_vec())?;
    }
    Ok(t)
}

/// Clip gradients to a global (across the given vars) L2 norm. Returns the
/// pre-clip norm. No-op if the norm is within `max_norm`.
pub fn clip_grad_norm(vars: &[&Var], max_norm: f64) -> Result<f64> {
    // Device gradients: accumulate the sum of squares with kernels, read
    // back only the scalar norm, and rescale with a device multiply.
    if vars
        .iter()
        .any(|v| v.grad().map(|g| g.is_cuda()).unwrap_or(false))
    {
        let mut acc: Option<Tensor> = None;
        for v in vars {
            if let Some(g) = v.grad() {
                if !g.is_cuda() {
                    return Err(Error::InvalidArgument(
                        "clip_grad_norm: mixed CPU and CUDA gradients — move the whole model \
                         to one device"
                            .into(),
                    ));
                }
                let sq = g.mul(&g)?.sum_all()?;
                acc = Some(match acc {
                    Some(a) => a.add(&sq)?,
                    None => sq,
                });
            }
        }
        let norm = match acc {
            Some(a) => a.item_f64()?.sqrt(),
            None => 0.0,
        };
        if norm > max_norm && norm > 0.0 && norm.is_finite() {
            let scale = max_norm / norm;
            for v in vars {
                if let Some(g) = v.grad() {
                    v.set_grad(g.mul_scalar(scale)?)?;
                }
            }
        }
        return Ok(norm);
    }

    let mut total_sq = 0.0f64;
    for v in vars {
        if let Some(g) = v.grad() {
            total_sq += g.to_f64s().iter().map(|x| x * x).sum::<f64>();
        }
    }
    let norm = total_sq.sqrt();
    if norm > max_norm && norm > 0.0 && norm.is_finite() {
        let scale = max_norm / norm;
        for v in vars {
            if let Some(g) = v.grad() {
                let clipped = g.mul_scalar(scale)?;
                *v.inner.grad.borrow_mut() = Some(clipped);
            }
        }
    }
    Ok(norm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use t4_core::Shape;

    fn t(data: Vec<f32>, dims: Vec<usize>) -> Tensor {
        Tensor::from_f32s(data, Shape::new(dims).unwrap()).unwrap()
    }

    #[test]
    fn unbroadcast_shapes() {
        // [2,3] grad -> [3] target: sum over the leading dim.
        let g = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let u = unbroadcast(&g, &[3]).unwrap();
        assert_eq!(u.dims(), &[3]);
        assert_eq!(u.to_f64s(), vec![5.0, 7.0, 9.0]);

        // [2,3] grad -> [2,1] target: sum over last dim.
        let u = unbroadcast(&g, &[2, 1]).unwrap();
        assert_eq!(u.to_f64s(), vec![6.0, 15.0]);

        // [2,3] grad -> scalar target.
        let u = unbroadcast(&g, &[]).unwrap();
        assert!(u.is_scalar());
        assert!((u.item_f64().unwrap() - 21.0).abs() < 1e-9);

        // [2,3] grad -> [2,3] target: identity.
        let u = unbroadcast(&g, &[2, 3]).unwrap();
        assert_eq!(u.to_f64s(), g.to_f64s());
    }

    #[test]
    fn clip_reduces_norm() {
        let x = Var::from_tensor(t(vec![3.0, 4.0], vec![2]), true);
        x.accumulate(t(vec![3.0, 4.0], vec![2])).unwrap();
        let norm = clip_grad_norm(&[&x], 1.0).unwrap();
        assert!((norm - 5.0).abs() < 1e-9);
        let g = x.grad().unwrap();
        let new_norm = g.to_f64s().iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((new_norm - 1.0).abs() < 1e-5);

        // Within bound: unchanged.
        let y = Var::from_tensor(t(vec![1.0], vec![1]), true);
        y.accumulate(t(vec![0.5], vec![1])).unwrap();
        let n2 = clip_grad_norm(&[&y], 10.0).unwrap();
        assert!((n2 - 0.5).abs() < 1e-9);
        assert_eq!(y.grad().unwrap().to_f64s(), vec![0.5]);
    }
}
