//! Reductions (`sum` / `mean` / `max` / `min` / `argmax`) and softmax.
//!
//! Floating-point accumulation happens in f64 (integers in i64) so long
//! reductions stay accurate across F16/BF16 inputs — correctness before
//! speed; tree reductions land with the Phase 8 kernels.

use t4_core::{Error, Result, Shape};

use crate::device::{device_backend, ReduceOp};
use crate::tensor::Tensor;

impl Tensor {
    /// Sum over all elements. Integer inputs promote to I64 (documented
    /// behavior: narrow accumulator types would silently overflow).
    pub fn sum_all(&self) -> Result<Tensor> {
        if self.dtype().is_integer() {
            let mut acc = 0i64;
            for i in 0..self.numel() {
                acc += self.storage().get_i64(self.flat_offset(i));
            }
            return Tensor::from_storage(crate::Storage::I64(vec![acc]), Shape::scalar());
        }
        if self.is_cuda() {
            let backend = device_backend()?;
            let buf = backend.reduce(ReduceOp::Sum, &self.device_view()?, None)?;
            return Tensor::from_cuda(buf, Shape::scalar());
        }
        let acc: f64 = self.to_f64s().iter().sum();
        Tensor::from_storage(
            crate::Storage::from_f64s(vec![acc], self.dtype()),
            Shape::scalar(),
        )
    }

    /// Mean over all elements (float dtypes).
    pub fn mean_all(&self) -> Result<Tensor> {
        if !self.dtype().is_float() {
            return Err(Error::UnsupportedDtype {
                dtype: self.dtype(),
                context: "mean_all is defined for float dtypes".into(),
            });
        }
        if self.is_cuda() {
            let backend = device_backend()?;
            let buf = backend.reduce(ReduceOp::Mean, &self.device_view()?, None)?;
            return Tensor::from_cuda(buf, Shape::scalar());
        }
        let s = self.sum_all()?;
        let v = s.item_f64()? / self.numel() as f64;
        Tensor::from_storage(
            crate::Storage::from_f64s(vec![v], self.dtype()),
            Shape::scalar(),
        )
    }

    /// Maximum over all elements.
    pub fn max_all(&self) -> Result<Tensor> {
        self.extreme_all(true, "max_all")
    }

    /// Minimum over all elements.
    pub fn min_all(&self) -> Result<Tensor> {
        self.extreme_all(false, "min_all")
    }

    fn extreme_all(&self, is_max: bool, opname: &str) -> Result<Tensor> {
        if self.numel() == 0 {
            return Err(Error::InvalidArgument(format!("{opname}: empty tensor")));
        }
        if self.dtype().is_integer() {
            let mut best = self.storage().get_i64(self.flat_offset(0));
            for i in 1..self.numel() {
                let v = self.storage().get_i64(self.flat_offset(i));
                if (is_max && v > best) || (!is_max && v < best) {
                    best = v;
                }
            }
            return Tensor::from_storage(
                crate::Storage::from_f64s(vec![best as f64], self.dtype()),
                Shape::scalar(),
            );
        }
        if self.is_cuda() {
            let backend = device_backend()?;
            let op = if is_max { ReduceOp::Max } else { ReduceOp::Min };
            let buf = backend.reduce(op, &self.device_view()?, None)?;
            return Tensor::from_cuda(buf, Shape::scalar());
        }
        let vals = self.to_f64s();
        let best = if is_max {
            vals.iter().copied().fold(f64::NAN, f64::max)
        } else {
            vals.iter().copied().fold(f64::NAN, f64::min)
        };
        Tensor::from_storage(
            crate::Storage::from_f64s(vec![best], self.dtype()),
            Shape::scalar(),
        )
    }

    /// Reduce `axis` with `keepdim` semantics. Float dtypes keep their dtype
    /// (f64 accumulation); integers promote to I64.
    pub fn sum_axis(&self, axis: usize, keepdim: bool) -> Result<Tensor> {
        let rank = self.shape().rank();
        if axis >= rank {
            return Err(Error::InvalidArgument(format!(
                "sum_axis: axis {axis} out of range for rank {rank}"
            )));
        }
        let t = self.to_layout_contiguous()?;
        let dims = t.dims();
        let axis_dim = dims[axis];
        let suf: usize = dims[axis + 1..].iter().product::<usize>().max(1); // stride of axis
        let block = axis_dim * suf;

        if t.is_cuda() {
            let mut out_dims = dims.to_vec();
            if keepdim {
                out_dims[axis] = 1;
            } else {
                out_dims.remove(axis);
            }
            let backend = device_backend()?;
            let buf = backend.reduce(ReduceOp::Sum, &t.device_view()?, Some(axis))?;
            return Tensor::from_cuda(buf, Shape::new(out_dims)?);
        }

        let mut out_dims = dims.to_vec();
        if keepdim {
            out_dims[axis] = 1;
        } else {
            out_dims.remove(axis);
        }
        let out_numel: usize = out_dims.iter().product::<usize>().max(1);

        if t.dtype().is_integer() {
            let mut acc = vec![0i64; out_numel];
            for flat in 0..t.numel() {
                let of = (flat / block) * suf + (flat % block) % suf;
                acc[of] += t.storage().get_i64(t.offset() + flat);
            }
            return Tensor::from_storage(crate::Storage::I64(acc), Shape::new(out_dims)?);
        }
        let mut acc = vec![0.0f64; out_numel];
        for flat in 0..t.numel() {
            let of = (flat / block) * suf + (flat % block) % suf;
            acc[of] += t.storage().get_f64(t.offset() + flat);
        }
        Tensor::from_storage(
            crate::Storage::from_f64s(acc, t.dtype()),
            Shape::new(out_dims)?,
        )
    }

    /// Mean over `axis`.
    pub fn mean_axis(&self, axis: usize, keepdim: bool) -> Result<Tensor> {
        if !self.dtype().is_float() {
            return Err(Error::UnsupportedDtype {
                dtype: self.dtype(),
                context: "mean_axis is defined for float dtypes".into(),
            });
        }
        // sum_axis validates the axis first; only then is dims[axis] safe.
        let s = self.sum_axis(axis, keepdim)?;
        let scale = 1.0 / self.dims()[axis] as f64;
        s.mul_scalar(scale)
    }

    /// Max over `axis` (float dtypes; needed by softmax and later kernels).
    pub fn max_axis(&self, axis: usize, keepdim: bool) -> Result<Tensor> {
        let rank = self.shape().rank();
        if axis >= rank {
            return Err(Error::InvalidArgument(format!(
                "max_axis: axis {axis} out of range for rank {rank}"
            )));
        }
        if !self.dtype().is_float() {
            return Err(Error::UnsupportedDtype {
                dtype: self.dtype(),
                context: "max_axis is defined for float dtypes (integer variants: Phase 3)".into(),
            });
        }
        let t = self.to_layout_contiguous()?;
        let dims = t.dims();
        let axis_dim = dims[axis];
        let suf: usize = dims[axis + 1..].iter().product::<usize>().max(1);
        let block = axis_dim * suf;

        let mut out_dims = dims.to_vec();
        if keepdim {
            out_dims[axis] = 1;
        } else {
            out_dims.remove(axis);
        }
        if t.is_cuda() {
            let backend = device_backend()?;
            let buf = backend.reduce(ReduceOp::Max, &t.device_view()?, Some(axis))?;
            return Tensor::from_cuda(buf, Shape::new(out_dims)?);
        }
        let out_numel: usize = out_dims.iter().product::<usize>().max(1);
        let mut acc = vec![f64::NEG_INFINITY; out_numel];
        for flat in 0..t.numel() {
            let of = (flat / block) * suf + (flat % block) % suf;
            let v = t.storage().get_f64(t.offset() + flat);
            if v > acc[of] {
                acc[of] = v;
            }
        }
        Tensor::from_storage(
            crate::Storage::from_f64s(acc, t.dtype()),
            Shape::new(out_dims)?,
        )
    }

    /// Index (flat, row-major) of the maximum element. Returns an I64 scalar.
    pub fn argmax(&self) -> Result<Tensor> {
        if !self.dtype().is_float() {
            return Err(Error::UnsupportedDtype {
                dtype: self.dtype(),
                context: "argmax is defined for float dtypes".into(),
            });
        }
        if self.is_cuda() {
            return Err(Error::UnsupportedDevice {
                device: self.device(),
                context: "argmax is not implemented on device tensors yet (greedy decoding \
                          is a CPU path); download with to_device(Device::Cpu) first"
                    .into(),
            });
        }
        let vals = self.to_f64s();
        let mut best_i = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (i, &v) in vals.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        Tensor::from_storage(crate::Storage::I64(vec![best_i as i64]), Shape::scalar())
    }

    /// Numerically stable softmax over the last axis (rows sum to 1).
    pub fn softmax(&self) -> Result<Tensor> {
        let rank = self.shape().rank();
        if rank == 0 {
            return Err(Error::InvalidArgument("softmax: needs rank >= 1".into()));
        }
        if !self.dtype().is_float() {
            return Err(Error::UnsupportedDtype {
                dtype: self.dtype(),
                context: "softmax is defined for float dtypes".into(),
            });
        }
        let axis = rank - 1;
        if self.is_cuda() {
            let t = self.to_contiguous()?;
            let dim = t.dims()[axis];
            let rows = t.numel() / dim;
            let backend = device_backend()?;
            let buf = backend.softmax(&t.device_view()?, rows, dim)?;
            return Tensor::from_cuda(buf, self.shape.clone());
        }
        let m = self.max_axis(axis, true)?;
        let e = self.sub(&m)?.exp()?;
        let s = e.sum_axis(axis, true)?;
        e.div(&s)
    }

    /// Numerically stable log-softmax over the last axis (Phase 10 — the
    /// RL workhorse oracle): `x - max(x) - log Σ exp(x - max(x))` per row.
    /// The values are the logs of [`Tensor::softmax`]'s outputs —
    /// `exp(log_softmax(x)) == softmax(x)` — but never form a probability
    /// below the smallest positive f64. Rows of a rank-1 tensor are its
    /// single axis.
    pub fn log_softmax(&self) -> Result<Tensor> {
        let rank = self.shape().rank();
        if rank == 0 {
            return Err(Error::InvalidArgument(
                "log_softmax: needs rank >= 1".into(),
            ));
        }
        if !self.dtype().is_float() {
            return Err(Error::UnsupportedDtype {
                dtype: self.dtype(),
                context: "log_softmax is defined for float dtypes".into(),
            });
        }
        let axis = rank - 1;
        let m = self.max_axis(axis, true)?;
        let shifted = self.sub(&m)?;
        let s = shifted.exp()?.sum_axis(axis, true)?.log()?;
        shifted.sub(&s)
    }

    /// Gather the log-probabilities of chosen classes out of a
    /// log-softmax over the last axis (Phase 10): `self` is `[..., V]`
    /// float logits, `targets` is an integer tensor of exactly the
    /// leading shape `[..., V]` drops, and the result is
    /// `log_softmax(self)[target]` per row — the per-position
    /// `log π(action | state)` every policy-gradient objective needs.
    ///
    /// This is the selective sibling of [`Tensor::softmax`]: only the
    /// chosen class's log-probability is materialized, never the `[V]`
    /// row of probabilities (the same gap [`crate::nn`] bridges between
    /// `softmax` and cross-entropy).
    pub fn gather_log_softmax(&self, targets: &Tensor) -> Result<Tensor> {
        let rank = self.shape().rank();
        if rank < 2 {
            return Err(Error::InvalidArgument(
                "gather_log_softmax: needs rank >= 2 (..., classes)".into(),
            ));
        }
        if !self.dtype().is_float() {
            return Err(Error::UnsupportedDtype {
                dtype: self.dtype(),
                context: "gather_log_softmax: logits must be a float dtype".into(),
            });
        }
        if !targets.dtype().is_integer() {
            return Err(Error::InvalidArgument(format!(
                "gather_log_softmax: targets must be an integer tensor, got {}",
                targets.dtype()
            )));
        }
        let lead: Vec<usize> = self.dims()[..rank - 1].to_vec();
        if targets.dims() != lead {
            return Err(Error::ShapeMismatch {
                expected: lead,
                actual: targets.dims().to_vec(),
                context: "gather_log_softmax: targets must match logits' leading shape".into(),
            });
        }
        let vocab = self.dims()[rank - 1];
        let rows = lead.iter().product::<usize>();
        if rows == 0 || vocab == 0 {
            return Err(Error::InvalidArgument(
                "gather_log_softmax: empty logits".into(),
            ));
        }
        if self.is_cuda() {
            return Err(Error::UnsupportedDevice {
                device: self.device(),
                context: "gather_log_softmax is not implemented on device tensors yet; the \
                          training losses use the fused device cross-entropy instead"
                    .into(),
            });
        }
        let lvals = self.to_contiguous()?.to_f64s();
        let tvals = targets.to_contiguous()?.to_f64s();
        let mut out = Vec::with_capacity(rows);
        for i in 0..rows {
            let ti = tvals[i] as i64;
            if ti < 0 || ti >= vocab as i64 {
                return Err(Error::InvalidArgument(format!(
                    "gather_log_softmax: target {ti} out of range for vocab {vocab}"
                )));
            }
            let row = &lvals[i * vocab..(i + 1) * vocab];
            let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut z = 0.0f64;
            for &x in row.iter() {
                z += (x - m).exp();
            }
            out.push(row[ti as usize] - m - z.ln());
        }
        Tensor::from_f64s(out, Shape::new(lead)?, self.dtype())
    }

    /// Logical (row-major) storage offset of flat index `f`.
    fn flat_offset(&self, f: usize) -> usize {
        if self.is_layout_contiguous() {
            self.offset() + f
        } else {
            let dims = self.dims();
            let mut idx = vec![0usize; dims.len()];
            let mut rem = f;
            for d in (0..dims.len()).rev() {
                idx[d] = rem % dims[d];
                rem /= dims[d];
            }
            self.offset()
                + idx
                    .iter()
                    .zip(self.strides())
                    .map(|(&i, &s)| i * s)
                    .sum::<usize>()
        }
    }

    /// Broadcast a size-1 (or missing) `axis` to `times`, producing a new
    /// tensor: the inverse of reduction. `axis` may equal the tensor rank
    /// (append) or be an existing size-1 dim.
    ///
    /// This is the gradient companion of `sum_axis` and the seed of
    /// embedding-style scatter used later by gather ops.
    pub fn repeat_axis(&self, axis: usize, times: usize) -> Result<Tensor> {
        let rank = self.shape().rank();
        if axis > rank {
            return Err(Error::InvalidArgument(format!(
                "repeat_axis: axis {axis} out of range for rank {rank}"
            )));
        }
        if times == 0 {
            return Err(Error::InvalidArgument(
                "repeat_axis: times must be >= 1".into(),
            ));
        }
        // Normalize: make the axis exist with size 1 (view when possible).
        let src = if axis < rank {
            if self.dims()[axis] != 1 {
                return Err(Error::InvalidArgument(
                    "repeat_axis: existing axis must have size 1 to repeat".into(),
                ));
            }
            self.clone()
        } else {
            self.unsqueeze(axis)? // materializes via reshape
        };
        let src = src.to_layout_contiguous()?;

        let mut out_dims = src.dims().to_vec();
        out_dims[axis] = times;
        if src.is_cuda() {
            let mut strides = src.strides().to_vec();
            strides[axis] = 0;
            let mut view = src.device_view()?;
            view.strides = &strides;
            let backend = device_backend()?;
            let buf = backend.copy(&view, &out_dims)?;
            return Tensor::from_cuda(buf, Shape::new(out_dims)?);
        }
        let out_numel: usize = out_dims.iter().product();
        let src_strides = src.strides().to_vec();
        let mut out = Vec::with_capacity(out_numel);
        let mut idx = vec![0usize; out_dims.len()];
        for _ in 0..out_numel {
            let off = idx
                .iter()
                .enumerate()
                .map(|(d, &i)| if d == axis { 0 } else { i * src_strides[d] })
                .sum::<usize>()
                + src.offset();
            out.push(src.storage().get_f64(off));
            for d in (0..out_dims.len()).rev() {
                idx[d] += 1;
                if idx[d] < out_dims[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        Tensor::from_storage(
            crate::Storage::from_f64s(out, self.dtype()),
            Shape::new(out_dims)?,
        )
    }

    /// Tile one axis: `[..., D, ...] -> [..., D * times, ...]`, repeating
    /// each slice along `axis` `times` times **consecutively** (NumPy
    /// `np.repeat` semantics — the inverse of summing groups of `times`).
    ///
    /// Unlike [`Tensor::repeat_axis`] the source axis may have any size.
    /// This is the GQA expansion (each KV head is repeated for its group of
    /// query heads) and the gradient companion of the chunked sum in the
    /// `tile_axis` autograd op.
    pub fn tile_axis(&self, axis: usize, times: usize) -> Result<Tensor> {
        let rank = self.shape().rank();
        if axis >= rank {
            return Err(Error::InvalidArgument(format!(
                "tile_axis: axis {axis} out of range for rank {rank}"
            )));
        }
        if times == 0 {
            return Err(Error::InvalidArgument(
                "tile_axis: times must be >= 1".into(),
            ));
        }
        let src = self.to_layout_contiguous()?;
        let src_strides = src.strides().to_vec();
        let mut out_dims = src.dims().to_vec();
        out_dims[axis] *= times;
        if src.is_cuda() {
            let backend = device_backend()?;
            let buf = backend.tile_axis(&src.device_view()?, axis, times)?;
            return Tensor::from_cuda(buf, Shape::new(out_dims)?);
        }
        let out_numel: usize = out_dims.iter().product();
        let mut out = Vec::with_capacity(out_numel);
        let mut idx = vec![0usize; out_dims.len()];
        for _ in 0..out_numel {
            // out index `axis` j maps to source index j / times (repeat).
            let off = idx
                .iter()
                .enumerate()
                .map(|(d, &i)| {
                    let si = if d == axis { i / times } else { i };
                    si * src_strides[d]
                })
                .sum::<usize>()
                + src.offset();
            out.push(src.storage().get_f64(off));
            for d in (0..out_dims.len()).rev() {
                idx[d] += 1;
                if idx[d] < out_dims[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        Tensor::from_storage(
            crate::Storage::from_f64s(out, self.dtype()),
            Shape::new(out_dims)?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use t4_core::{DType, Shape};

    fn t2(data: Vec<f32>, dims: Vec<usize>) -> Tensor {
        Tensor::from_f32s(data, Shape::new(dims).unwrap()).unwrap()
    }

    #[test]
    fn sum_all_paths() {
        let a = t2(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        assert_eq!(a.sum_all().unwrap().item_f64().unwrap(), 10.0);
        assert!((a.mean_all().unwrap().item_f64().unwrap() - 2.5).abs() < 1e-9);
        assert_eq!(a.max_all().unwrap().item_f64().unwrap(), 4.0);
        assert_eq!(a.min_all().unwrap().item_f64().unwrap(), 1.0);
        assert_eq!(a.argmax().unwrap().item_f64().unwrap(), 3.0);

        let i = Tensor::from_f64s(
            vec![1.0, 2.0, 3.0],
            Shape::new(vec![3]).unwrap(),
            DType::I32,
        )
        .unwrap();
        assert_eq!(i.sum_all().unwrap().dtype(), DType::I64);
        assert_eq!(i.sum_all().unwrap().item_f64().unwrap(), 6.0);
    }

    #[test]
    fn sum_axis_cases() {
        let a = t2(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let rows = a.sum_axis(0, false).unwrap();
        assert_eq!(rows.dims(), &[3]);
        assert_eq!(rows.to_f64s(), vec![5.0, 7.0, 9.0]);
        let rows_k = a.sum_axis(0, true).unwrap();
        assert_eq!(rows_k.dims(), &[1, 3]);
        let cols = a.sum_axis(1, false).unwrap();
        assert_eq!(cols.dims(), &[2]);
        assert_eq!(cols.to_f64s(), vec![6.0, 15.0]);
        let cols_k = a.sum_axis(1, true).unwrap();
        assert_eq!(cols_k.dims(), &[2, 1]);
        assert!(a.sum_axis(2, false).is_err());

        // 3-D: middle axis (sum over rows within each batch)
        let b = t2((1..=8).map(|x| x as f32).collect(), vec![2, 2, 2]);
        let m = b.sum_axis(1, false).unwrap();
        assert_eq!(m.dims(), &[2, 2]);
        assert_eq!(m.to_f64s(), vec![4.0, 6.0, 12.0, 14.0]);
    }

    #[test]
    fn mean_axis_values() {
        let a = t2(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let m = a.mean_axis(0, false).unwrap();
        assert_eq!(m.to_f64s(), vec![2.0, 3.0]);
        assert!(m
            .allclose(&a.mean_axis(0, false).unwrap(), 1e-9, 1e-9)
            .unwrap());
    }

    #[test]
    fn max_axis_values() {
        let a = t2(vec![1.0, 9.0, 3.0, 4.0, 5.0, 2.0], vec![2, 3]);
        let m = a.max_axis(1, true).unwrap();
        assert_eq!(m.dims(), &[2, 1]);
        assert_eq!(m.to_f64s(), vec![9.0, 5.0]);
        let i =
            Tensor::from_f64s(vec![1.0, 2.0], Shape::new(vec![1, 2]).unwrap(), DType::I32).unwrap();
        assert!(i.max_axis(1, true).is_err());
    }

    #[test]
    fn softmax_rows_sum_to_one_and_stable() {
        let a = t2(vec![1.0, 2.0, 3.0, 1000.0, 1001.0, 1002.0], vec![2, 3]);
        let s = a.softmax().unwrap();
        assert_eq!(s.dims(), &[2, 3]);
        let rows = s.sum_axis(1, false).unwrap();
        assert!((rows.to_f64s()[0] - 1.0).abs() < 1e-6);
        assert!((rows.to_f64s()[1] - 1.0).abs() < 1e-6);
        // stability: huge logits produce sane probabilities, no overflow.
        let big = s.to_f64s();
        assert!(big[3] > 0.0 && big[3] < 0.5 && big[5] > 0.5);

        // manual reference
        let x = vec![1.0f32, 2.0, 3.0];
        let m = 3.0f32;
        let e: Vec<f32> = x.iter().map(|v| (v - m).exp()).collect();
        let es: f32 = e.iter().sum();
        let expect: Vec<f64> = e.iter().map(|v| (*v as f64) / (es as f64)).collect();
        let got = t2(x.clone(), vec![1, 3]).softmax().unwrap().to_f64s();
        for (g, ee) in got.iter().zip(expect.iter()) {
            assert!((g - ee).abs() < 1e-6);
        }
    }

    #[test]
    fn repeat_axis_values() {
        let a = t2(vec![5.0, 7.0], vec![2]);
        let r = a.repeat_axis(1, 3).unwrap(); // [2] -> [2,3]
        assert_eq!(r.dims(), &[2, 3]);
        assert_eq!(r.to_f64s(), vec![5.0, 5.0, 5.0, 7.0, 7.0, 7.0]);
        let r2 = a.repeat_axis(1, 2).unwrap(); // append new axis -> [2, 2]
        assert_eq!(r2.dims(), &[2, 2]);
        assert_eq!(r2.to_f64s(), vec![5.0, 5.0, 7.0, 7.0]); // rows broadcast
                                                            // sum over the repeated axis triples the values (inverse up to /times).
        let s = r.sum_axis(1, false).unwrap();
        assert_eq!(s.to_f64s(), vec![15.0, 21.0]);
        let m = r.mean_axis(1, false).unwrap();
        assert_eq!(m.to_f64s(), vec![5.0, 7.0]); // mean recovers the original
        assert!(a.repeat_axis(0, 0).is_err());
        let two = t2(vec![1.0, 2.0, 3.0], vec![3]);
        assert!(two.repeat_axis(0, 2).is_err()); // size-3 axis not repeatable
    }

    #[test]
    fn tile_axis_values() {
        // 1-D: np.repeat semantics — each element repeated consecutively.
        let a = t2(vec![5.0, 7.0], vec![2]);
        let r = a.tile_axis(0, 3).unwrap();
        assert_eq!(r.dims(), &[6]);
        assert_eq!(r.to_f64s(), vec![5.0, 5.0, 5.0, 7.0, 7.0, 7.0]);

        // GQA shape: [B, Hkv, S, D] -> [B, Hkv * group, S, D], kv head i
        // repeated for its group of query heads.
        let k = t2((1..=8).map(|x| x as f32).collect(), vec![1, 2, 2, 2]);
        let g = k.tile_axis(1, 2).unwrap();
        assert_eq!(g.dims(), &[1, 4, 2, 2]);
        // head 0,1 = kv head 0; head 2,3 = kv head 1.
        let v = g.to_f64s();
        assert_eq!(&v[0..4], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(&v[4..8], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(&v[8..12], &[5.0, 6.0, 7.0, 8.0]);
        assert_eq!(&v[12..16], &[5.0, 6.0, 7.0, 8.0]);

        // Inverse: summing groups of `times` recovers the original values.
        let s = a.tile_axis(0, 4).unwrap().reshape(vec![2, 4]).unwrap();
        let back = s.sum_axis(1, false).unwrap().div_scalar(4.0).unwrap();
        assert_eq!(back.to_f64s(), vec![5.0, 7.0]);

        // Strided views tile in logical order, same as other ops.
        let m = t2(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let mt = m.t().unwrap(); // [c0, c1] as rows
        let tiled = mt.tile_axis(0, 2).unwrap();
        assert_eq!(
            tiled.to_f64s(),
            vec![1.0, 3.0, 1.0, 3.0, 2.0, 4.0, 2.0, 4.0]
        );

        assert!(a.tile_axis(1, 2).is_err()); // axis out of range
        assert!(a.tile_axis(0, 0).is_err()); // zero times
    }

    #[test]
    fn reductions_on_views() {
        // Transposed view reductions equal contiguous reductions.
        let a = t2(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let at = a.t().unwrap();
        let via_view = at.sum_axis(0, false).unwrap(); // columns of original
        assert_eq!(via_view.to_f64s(), vec![6.0, 15.0]);
    }
}

#[cfg(test)]
mod phase10_tests {
    use super::*;
    use t4_core::DType;

    fn f64t(data: Vec<f64>, dims: Vec<usize>) -> Tensor {
        Tensor::from_f64s(data, Shape::new(dims).unwrap(), DType::F64).unwrap()
    }

    #[test]
    fn log_softmax_exp_equals_softmax() {
        let x = f64t(vec![0.1, -2.0, 3.0, 0.0, 1.5, -0.5], vec![2, 3]);
        let ls = x.log_softmax().unwrap();
        let sm = x.softmax().unwrap();
        for (l, s) in ls.to_f64s().iter().zip(sm.to_f64s().iter()) {
            assert!((l.exp() - s).abs() < 1e-12, "{} vs {}", l.exp(), s);
        }
    }

    #[test]
    fn log_softmax_is_stable_under_large_logits() {
        let x = f64t(vec![1000.0, 1000.0, 999.0], vec![3]);
        let ls = x.log_softmax().unwrap().to_f64s();
        // no NaN/inf even with logits ~1e3
        assert!(ls.iter().all(|v| v.is_finite()));
        assert!(ls[0] > ls[2]); // equal-max classes share the top logprob
    }

    #[test]
    fn gather_log_softmax_picks_the_right_class() {
        let x = f64t(vec![1.0, 4.0, 2.0, 0.0, 3.0, 1.0], vec![2, 3]);
        let targets =
            Tensor::from_f64s(vec![1.0, 0.0], Shape::new(vec![2]).unwrap(), DType::I64).unwrap();
        let got = x.gather_log_softmax(&targets).unwrap();
        assert_eq!(got.dims(), &[2]);
        let ls = x.log_softmax().unwrap().to_f64s();
        assert_eq!(got.to_f64s(), vec![ls[1], ls[3]]);
    }

    #[test]
    fn gather_log_softmax_higher_rank_and_errors() {
        let x = f64t((0..8).map(|i| i as f64).collect(), vec![2, 2, 2]);
        let t = Tensor::from_f64s(
            vec![0.0, 1.0, 1.0, 0.0],
            Shape::new(vec![2, 2]).unwrap(),
            DType::I64,
        )
        .unwrap();
        let got = x.gather_log_softmax(&t).unwrap();
        assert_eq!(got.dims(), &[2, 2]);
        // rank-1 refused, float targets refused, out-of-vocab refused,
        // shape mismatch refused
        let x1 = f64t(vec![1.0, 2.0], vec![2]);
        assert!(x1.gather_log_softmax(&x1).is_err());
        let ftargets =
            Tensor::from_f64s(vec![0.0], Shape::new(vec![1]).unwrap(), DType::F64).unwrap();
        assert!(x.gather_log_softmax(&ftargets).is_err());
        let oov = Tensor::from_f64s(
            vec![0.0, 1.0, 1.0, 9.0],
            Shape::new(vec![2, 2]).unwrap(),
            DType::I64,
        )
        .unwrap();
        assert!(x.gather_log_softmax(&oov).is_err());
        let wrong =
            Tensor::from_f64s(vec![0.0, 1.0], Shape::new(vec![2]).unwrap(), DType::I64).unwrap();
        assert!(x.gather_log_softmax(&wrong).is_err());
    }
}
