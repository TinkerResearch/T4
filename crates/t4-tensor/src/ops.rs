//! Broadcasting elementwise operations.
//!
//! Semantics follow NumPy broadcasting. Compute happens in f64 (or f32 on
//! the fast path) and rounds back into the tensor's dtype — correctness
//! first, vectorization and fused kernels come with Phase 8.

use t4_core::{bcast_strides, broadcast_shapes, DType, Error, Result, Shape};

use crate::device::{device_backend, require_same_device, BinaryOp, UnaryOp};
use crate::tensor::Tensor;

impl Tensor {
    /// Broadcast two tensors into a common shape and zip them through `f`.
    fn binary_impl(
        &self,
        other: &Tensor,
        op: BinaryOp,
        f: impl Fn(f64, f64) -> f64,
        opname: &str,
    ) -> Result<Tensor> {
        if !self.dtype().is_float() || !other.dtype().is_float() {
            return Err(Error::UnsupportedDtype {
                dtype: if self.dtype().is_float() {
                    other.dtype()
                } else {
                    self.dtype()
                },
                context: format!("{opname} supports float dtypes; convert with to_dtype"),
            });
        }
        if self.dtype() != other.dtype() {
            return Err(Error::DtypeMismatch {
                expected: self.dtype(),
                actual: other.dtype(),
                context: format!("{opname} requires identical dtypes; convert with to_dtype"),
            });
        }
        let out_dims = broadcast_shapes(self.dims(), other.dims())?;
        if self.is_cuda() || other.is_cuda() {
            require_same_device(self.device(), other.device(), opname)?;
            let backend = device_backend()?;
            let a = self.to_layout_contiguous()?;
            let b = other.to_layout_contiguous()?;
            let sa = bcast_strides(a.dims(), &out_dims)?;
            let sb = bcast_strides(b.dims(), &out_dims)?;
            let mut a_view = a.device_view()?;
            a_view.strides = &sa;
            let mut b_view = b.device_view()?;
            b_view.strides = &sb;
            let buf = backend.binary(op, &a_view, &b_view, &out_dims)?;
            return Tensor::from_cuda(buf, Shape::new(out_dims)?);
        }
        let a = self.to_layout_contiguous()?;
        let b = other.to_layout_contiguous()?;
        let sa = bcast_strides(a.dims(), &out_dims)?;
        let sb = bcast_strides(b.dims(), &out_dims)?;
        let n: usize = out_dims.iter().product::<usize>().max(1);

        // Fast path: both f32, same shape, no broadcast, no offsets.
        if self.dtype() == DType::F32
            && out_dims == a.dims()
            && out_dims == b.dims()
            && sa == a.strides().to_vec()
        {
            let (a_slice, a_off) = f32_range(&a);
            let (b_slice, b_off) = f32_range(&b);
            let out: Vec<f32> = (0..n)
                .map(|i| f(a_slice[a_off + i] as f64, b_slice[b_off + i] as f64) as f32)
                .collect();
            return Tensor::from_storage(
                crate::Storage::from_f32s(out, DType::F32),
                Shape::new(out_dims)?,
            );
        }

        // General path: broadcast strides + f64 compute.
        let mut out = Vec::with_capacity(n);
        let mut idx = vec![0usize; out_dims.len()];
        for _ in 0..n {
            let ia = idx
                .iter()
                .zip(sa.iter())
                .map(|(&i, &s)| i * s)
                .sum::<usize>()
                + a.offset();
            let ib = idx
                .iter()
                .zip(sb.iter())
                .map(|(&i, &s)| i * s)
                .sum::<usize>()
                + b.offset();
            out.push(f(a.storage().get_f64(ia), b.storage().get_f64(ib)));
            // odometer increment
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

    fn unary_impl(
        &self,
        op: UnaryOp,
        scalar: f64,
        lo: f64,
        hi: f64,
        f: impl Fn(f64) -> f64,
        opname: &str,
    ) -> Result<Tensor> {
        if !self.dtype().is_float() {
            return Err(Error::UnsupportedDtype {
                dtype: self.dtype(),
                context: format!("{opname} supports float dtypes"),
            });
        }
        if self.is_cuda() {
            let backend = device_backend()?;
            let a = self.to_contiguous()?;
            let buf = backend.unary(op, &a.device_view()?, scalar, lo, hi)?;
            return Tensor::from_cuda(buf, self.shape.clone());
        }
        let n = self.numel();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(f(self.get_flat(i)));
        }
        Tensor::from_storage(
            crate::Storage::from_f64s(out, self.dtype()),
            self.shape.clone(),
        )
    }

    // ---- binary ----

    /// Elementwise `self + other` (broadcast).
    pub fn add(&self, other: &Tensor) -> Result<Tensor> {
        self.binary_impl(other, BinaryOp::Add, |a, b| a + b, "add")
    }
    /// Elementwise `self - other` (broadcast).
    pub fn sub(&self, other: &Tensor) -> Result<Tensor> {
        self.binary_impl(other, BinaryOp::Sub, |a, b| a - b, "sub")
    }
    /// Elementwise `self * other` (broadcast).
    pub fn mul(&self, other: &Tensor) -> Result<Tensor> {
        self.binary_impl(other, BinaryOp::Mul, |a, b| a * b, "mul")
    }
    /// Elementwise `self / other` (broadcast).
    pub fn div(&self, other: &Tensor) -> Result<Tensor> {
        self.binary_impl(other, BinaryOp::Div, |a, b| a / b, "div")
    }

    // ---- scalar ----

    /// `self + scalar`.
    pub fn add_scalar(&self, v: f64) -> Result<Tensor> {
        self.unary_impl(UnaryOp::AddScalar, v, 0.0, 0.0, |x| x + v, "add_scalar")
    }
    /// `self - scalar`.
    pub fn sub_scalar(&self, v: f64) -> Result<Tensor> {
        self.unary_impl(UnaryOp::SubScalar, v, 0.0, 0.0, |x| x - v, "sub_scalar")
    }
    /// `scalar - self`.
    pub fn rsub_scalar(&self, v: f64) -> Result<Tensor> {
        self.unary_impl(UnaryOp::RsubScalar, v, 0.0, 0.0, |x| v - x, "rsub_scalar")
    }
    /// `self * scalar`.
    pub fn mul_scalar(&self, v: f64) -> Result<Tensor> {
        self.unary_impl(UnaryOp::MulScalar, v, 0.0, 0.0, |x| x * v, "mul_scalar")
    }
    /// `self / scalar`.
    pub fn div_scalar(&self, v: f64) -> Result<Tensor> {
        if v == 0.0 {
            return Err(Error::InvalidArgument(
                "div_scalar: division by zero".into(),
            ));
        }
        self.unary_impl(UnaryOp::DivScalar, v, 0.0, 0.0, |x| x / v, "div_scalar")
    }

    // ---- unary ----

    /// Negation.
    pub fn neg(&self) -> Result<Tensor> {
        self.unary_impl(UnaryOp::Neg, 0.0, 0.0, 0.0, |x| -x, "neg")
    }
    /// Absolute value.
    pub fn abs(&self) -> Result<Tensor> {
        self.unary_impl(UnaryOp::Abs, 0.0, 0.0, 0.0, |x| x.abs(), "abs")
    }
    /// Natural exponential.
    pub fn exp(&self) -> Result<Tensor> {
        self.unary_impl(UnaryOp::Exp, 0.0, 0.0, 0.0, |x| x.exp(), "exp")
    }
    /// Natural logarithm (errors on non-positive input by producing NaN —
    /// checked variant `log_checked` exists for loss computation).
    pub fn log(&self) -> Result<Tensor> {
        self.unary_impl(UnaryOp::Log, 0.0, 0.0, 0.0, |x| x.ln(), "log")
    }
    /// Square root.
    pub fn sqrt(&self) -> Result<Tensor> {
        self.unary_impl(UnaryOp::Sqrt, 0.0, 0.0, 0.0, |x| x.sqrt(), "sqrt")
    }
    /// Hyperbolic tangent.
    pub fn tanh(&self) -> Result<Tensor> {
        self.unary_impl(UnaryOp::Tanh, 0.0, 0.0, 0.0, |x| x.tanh(), "tanh")
    }
    /// Logistic sigmoid.
    pub fn sigmoid(&self) -> Result<Tensor> {
        self.unary_impl(
            UnaryOp::Sigmoid,
            0.0,
            0.0,
            0.0,
            |x| 1.0 / (1.0 + (-x).exp()),
            "sigmoid",
        )
    }
    /// Stable log-sigmoid `log σ(x) = -log(1 + e^{-x})` (Phase 10 — the
    /// Bradley-Terry / DPO loss core), computed in the two-branch form
    /// that never exponentiates a positive number: exact for all finite
    /// inputs, no overflow, no underflow-induced `-inf`.
    pub fn log_sigmoid(&self) -> Result<Tensor> {
        self.unary_impl(
            UnaryOp::LogSigmoid,
            0.0,
            0.0,
            0.0,
            |x| {
                if x >= 0.0 {
                    -((1.0 + (-x).exp()).ln())
                } else {
                    x - (1.0 + x.exp()).ln()
                }
            },
            "log_sigmoid",
        )
    }
    /// Clamp (min/max saturation) elementwise to `[lo, hi]` (Phase 10 —
    /// PPO's ratio clip). `lo` may be `-inf`, `hi` `+inf`; requires
    /// `lo <= hi`.
    pub fn clamp(&self, lo: f64, hi: f64) -> Result<Tensor> {
        // NaN on either bound (or lo > hi) errors: partial_cmp is None.
        if !matches!(
            lo.partial_cmp(&hi),
            Some(std::cmp::Ordering::Less) | Some(std::cmp::Ordering::Equal)
        ) {
            return Err(Error::InvalidArgument(format!(
                "clamp: lower bound {lo} exceeds upper bound {hi}"
            )));
        }
        self.unary_impl(UnaryOp::Clamp, 0.0, lo, hi, |x| x.clamp(lo, hi), "clamp")
    }
}

/// Concatenate tensors along `axis` (Phase 10 — the VLM's image-prefix
/// fusion). Every input must share the same rank, the same dtype, and the
/// same dims on all other axes; the result's `axis` dim is the sum.
/// Non-contiguous views are materialized first (concatenation is a data
/// movement, not a view).
///
/// Values pass through widened f64 (the CPU doctrine) and are written back
/// in the inputs' dtype — exact for F64/F32/I64 and for F16/BF16 through
/// the same bit-level conversions every other op uses.
pub fn concat(tensors: &[&Tensor], axis: usize) -> Result<Tensor> {
    if tensors.is_empty() {
        return Err(Error::InvalidArgument(
            "concat: needs at least one tensor".into(),
        ));
    }
    let rank = tensors[0].shape().rank();
    if rank == 0 {
        return Err(Error::InvalidArgument(
            "concat: rank-0 scalars cannot concatenate".into(),
        ));
    }
    if axis >= rank {
        return Err(Error::InvalidArgument(format!(
            "concat: axis {axis} out of range for rank {rank}"
        )));
    }
    let dtype = tensors[0].dtype();
    let dims0 = tensors[0].dims().to_vec();
    for (i, t) in tensors.iter().enumerate() {
        if t.shape().rank() != rank {
            return Err(Error::InvalidArgument(format!(
                "concat: all tensors must share rank {rank}, got rank {} on tensor {i}",
                t.shape().rank()
            )));
        }
        if t.dtype() != dtype {
            return Err(Error::DtypeMismatch {
                expected: dtype,
                actual: t.dtype(),
                context: "concat: all tensors must share one dtype".into(),
            });
        }
        let d = t.dims();
        for (ax, (&want, &got)) in dims0.iter().zip(d.iter()).enumerate() {
            if want != got && ax != axis {
                return Err(Error::InvalidArgument(format!(
                    "concat: tensor {i} differs on axis {ax} ({want} vs {got}); only axis {axis} may vary"
                )));
            }
        }
    }
    // Concatenation is a host-side reference path (it materializes through
    // f64). Refuse a device input instead of silently downloading it and
    // returning a CPU tensor from a CUDA graph.
    if let Some(t) = tensors.iter().find(|t| t.is_cuda()) {
        return Err(Error::UnsupportedDevice {
            device: t.device(),
            context: "concat is a CPU reference op; move the inputs to the host first".into(),
        });
    }
    let total: usize = tensors.iter().map(|t| t.dims()[axis]).sum();
    let mut out_dims = dims0.clone();
    out_dims[axis] = total;

    // Contiguous values per input, plus that input's row-major strides.
    let parts: Vec<(Vec<f64>, Vec<usize>, usize)> = tensors
        .iter()
        .map(|t| {
            let c = t.to_contiguous()?;
            let k = t.dims()[axis];
            let strides = {
                let d = t.dims();
                let mut s = vec![1usize; rank];
                for i in (0..rank.saturating_sub(1)).rev() {
                    s[i] = s[i + 1] * d[i + 1];
                }
                s
            };
            Ok((c.to_f64s(), strides, k))
        })
        .collect::<Result<Vec<_>>>()?;

    // Walk the output in its own row-major order (an odometer over
    // `out_dims`); at each element resolve which input owns the current
    // `axis` coordinate and read that input's element. This is correct
    // for every axis — a grouped "outer index, then axis run" emission
    // would only be right for a trailing axis.
    let total_numel: usize = out_dims.iter().product::<usize>();
    let mut out = Vec::with_capacity(total_numel);
    let mut idx = vec![0usize; rank];
    for _ in 0..total_numel {
        // Which input owns idx[axis], and its local coordinate.
        let mut acc = 0usize;
        let mut owner = 0usize;
        for (ti, (_, _, k)) in parts.iter().enumerate() {
            if idx[axis] < acc + k {
                owner = ti;
                break;
            }
            acc += k;
        }
        let (vals, strides, _) = &parts[owner];
        let mut flat = 0usize;
        for d in 0..rank {
            if d == axis {
                // The owner's local coordinate along the concat axis.
                flat += (idx[axis] - acc) * strides[axis];
            } else {
                flat += idx[d] * strides[d];
            }
        }
        out.push(vals[flat]);
        // Odometer increment (last axis varies fastest).
        for d in (0..rank).rev() {
            idx[d] += 1;
            if idx[d] < out_dims[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Tensor::from_f64s(out, Shape::new(out_dims)?, dtype)
}

/// Borrow the f32 slice and element offset of a layout-contiguous F32 tensor.
fn f32_range(t: &Tensor) -> (&[f32], usize) {
    let slice = t.storage().as_f32_slice().expect("F32 storage");
    (slice, t.offset())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t2(data: Vec<f32>, dims: Vec<usize>) -> Tensor {
        Tensor::from_f32s(data, Shape::new(dims).unwrap()).unwrap()
    }

    #[test]
    fn add_shapes_broadcast() {
        let a = t2(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = t2(vec![10.0, 20.0, 30.0], vec![3]);
        let c = a.add(&b).unwrap();
        assert_eq!(c.dims(), &[2, 3]);
        assert_eq!(c.to_f64s(), vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);

        // column vector broadcast
        let col = t2(vec![1.0, 2.0], vec![2, 1]);
        let d = a.add(&col).unwrap();
        assert_eq!(d.to_f64s(), vec![2.0, 3.0, 4.0, 6.0, 7.0, 8.0]);

        // scalar broadcast
        let s = Tensor::full(Shape::scalar(), DType::F32, 1.0).unwrap();
        assert_eq!(
            a.add(&s).unwrap().to_f64s(),
            vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        );

        // incompatible
        let bad = t2(vec![1.0, 2.0], vec![2]);
        assert!(a.add(&bad).is_err());
    }

    #[test]
    fn arithmetic_values() {
        let a = t2(vec![4.0, 6.0], vec![2]);
        let b = t2(vec![2.0, 3.0], vec![2]);
        assert_eq!(a.sub(&b).unwrap().to_f64s(), vec![2.0, 3.0]);
        assert_eq!(a.mul(&b).unwrap().to_f64s(), vec![8.0, 18.0]);
        assert_eq!(a.div(&b).unwrap().to_f64s(), vec![2.0, 2.0]);
        assert_eq!(a.neg().unwrap().to_f64s(), vec![-4.0, -6.0]);
        assert_eq!(a.add_scalar(1.0).unwrap().to_f64s(), vec![5.0, 7.0]);
        assert_eq!(a.rsub_scalar(10.0).unwrap().to_f64s(), vec![6.0, 4.0]);
        assert_eq!(a.mul_scalar(2.0).unwrap().to_f64s(), vec![8.0, 12.0]);
        assert!(a.div_scalar(0.0).is_err());
    }

    #[test]
    fn unary_values() {
        let a = t2(vec![-1.0, 0.0, 1.0], vec![3]);
        assert_eq!(a.abs().unwrap().to_f64s(), vec![1.0, 0.0, 1.0]);
        let e = t2(vec![0.0, 1.0], vec![2]).exp().unwrap();
        assert!((e.to_f64s()[0] - 1.0).abs() < 1e-9);
        assert!((e.to_f64s()[1] - std::f64::consts::E).abs() < 1e-6); // f32 storage precision
        let l = t2(vec![1.0f32, std::f64::consts::E as f32], vec![2])
            .log()
            .unwrap();
        assert!((l.to_f64s()[0] - 0.0).abs() < 1e-9);
        assert!((l.to_f64s()[1] - 1.0).abs() < 1e-6); // f32 storage of E is inexact
        let th = t2(vec![0.0], vec![1]).tanh().unwrap();
        assert_eq!(th.to_f64s(), vec![0.0]);
        let sg = t2(vec![0.0], vec![1]).sigmoid().unwrap();
        assert!((sg.to_f64s()[0] - 0.5).abs() < 1e-9);
        assert_eq!(t2(vec![9.0], vec![1]).sqrt().unwrap().to_f64s(), vec![3.0]);
    }

    #[test]
    fn dtype_guards() {
        let i =
            Tensor::from_f64s(vec![1.0, 2.0], Shape::new(vec![2]).unwrap(), DType::I32).unwrap();
        let f = t2(vec![1.0, 2.0], vec![2]);
        assert!(i.add(&f).is_err());
        let h = f.to_dtype(DType::Bf16).unwrap();
        assert!(f.add(&h).is_err()); // mixed dtype must be explicit
    }

    #[test]
    fn fast_path_matches_general() {
        // Same-shape f32 (fast path) vs broadcast-shaped (general path).
        let a = Tensor::rand(Shape::new(vec![64, 64]).unwrap(), DType::F32, 7).unwrap();
        let b = Tensor::rand(Shape::new(vec![64, 64]).unwrap(), DType::F32, 9).unwrap();
        let fast = a.add(&b).unwrap();
        let b_col = b.reshape(vec![4096, 1]).unwrap();
        let gen = a
            .reshape(vec![4096])
            .unwrap()
            .unsqueeze(1)
            .unwrap()
            .add(&b_col)
            .unwrap()
            .reshape(vec![64, 64])
            .unwrap();
        assert!(fast.allclose(&gen, 1e-6, 1e-6).unwrap());
    }

    #[test]
    fn works_on_strided_views() {
        let a = t2(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let at = a.t().unwrap(); // [3,2] strided
        let row = t2(vec![10.0, 20.0], vec![2]);
        let c = at.add(&row).unwrap(); // [3,2] + [2] -> [3,2]
        assert_eq!(c.dims(), &[3, 2]);
        // row 0 of at is [1,4]: +[10,20] -> [11,24]; etc.
        assert_eq!(c.to_f64s(), vec![11.0, 24.0, 12.0, 25.0, 13.0, 26.0]);
    }
}

#[cfg(test)]
mod phase10_tests {
    use super::*;

    fn f64t(data: Vec<f64>, dims: Vec<usize>) -> Tensor {
        Tensor::from_f64s(data, Shape::new(dims).unwrap(), DType::F64).unwrap()
    }

    #[test]
    fn log_sigmoid_matches_naive_in_safe_range() {
        let x = f64t(vec![-8.0, -2.0, -0.5, 0.0, 0.5, 2.0, 8.0], vec![7]);
        let want: Vec<f64> = x
            .to_f64s()
            .iter()
            .map(|v| (1.0 / (1.0 + (-v).exp())).ln())
            .collect();
        let got = x.log_sigmoid().unwrap();
        assert_eq!(got.dims(), &[7]);
        for (g, w) in got.to_f64s().iter().zip(want.iter()) {
            assert!((g - w).abs() < 1e-12, "{g} vs {w}");
        }
    }

    #[test]
    fn log_sigmoid_extreme_values_are_finite() {
        // The naive form underflows to -inf around x < -745; the stable
        // branch must stay exact and finite.
        let x = f64t(vec![-1000.0, -745.0, 1000.0], vec![3]);
        let got = x.log_sigmoid().unwrap().to_f64s();
        assert_eq!(got[0], -1000.0); // log σ(-1000) ≈ -1000 exactly
        assert!(got[1].is_finite() && got[1] < -740.0);
        assert!(got[2].abs() < 1e-300); // log σ(1000) ≈ 0
    }

    #[test]
    fn clamp_saturates() {
        let x = f64t(vec![-3.0, -0.5, 0.0, 0.7, 2.5], vec![5]);
        let got = x.clamp(-1.0, 1.0).unwrap();
        assert_eq!(got.to_f64s(), vec![-1.0, -0.5, 0.0, 0.7, 1.0]);
        assert!(x.clamp(1.0, -1.0).is_err());
        // infinite bounds allowed (one-sided)
        assert_eq!(
            x.clamp(0.0, f64::INFINITY).unwrap().to_f64s(),
            vec![0.0, 0.0, 0.0, 0.7, 2.5]
        );
    }

    #[test]
    fn concat_last_axis_interleaves_rows() {
        let a = f64t(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let b = f64t(vec![9.0, 8.0, 7.0, 6.0], vec![2, 2]);
        let c = concat(&[&a, &b], 1).unwrap();
        assert_eq!(c.dims(), &[2, 4]);
        assert_eq!(c.to_f64s(), vec![1.0, 2.0, 9.0, 8.0, 3.0, 4.0, 7.0, 6.0]);
    }

    #[test]
    fn concat_axis0_and_rank1() {
        let a = f64t(vec![1.0, 2.0], vec![2]);
        let b = f64t(vec![3.0], vec![1]);
        let c = concat(&[&a, &b], 0).unwrap();
        assert_eq!(c.to_f64s(), vec![1.0, 2.0, 3.0]);
        // axis 0 of a rank-3: rows stack in order
        let m = f64t((0..8).map(|i| i as f64).collect(), vec![2, 2, 2]);
        let n = f64t((10..14).map(|i| i as f64).collect(), vec![1, 2, 2]);
        let got = concat(&[&m, &n], 0).unwrap();
        assert_eq!(got.dims(), &[3, 2, 2]);
        assert_eq!(got.to_f64s().len(), 12);
        assert_eq!(got.to_f64s()[8..], vec![10.0, 11.0, 12.0, 13.0]);
    }

    #[test]
    fn concat_middle_axis_is_correct() {
        // axis 1 of [B, K, H]: out[b] = a[b] ++ b[b]
        let a = f64t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3, 1]);
        let b = f64t(vec![10.0, 20.0], vec![2, 1, 1]);
        let got = concat(&[&a, &b], 1).unwrap();
        assert_eq!(got.dims(), &[2, 4, 1]);
        assert_eq!(
            got.to_f64s(),
            vec![1.0, 2.0, 3.0, 10.0, 4.0, 5.0, 6.0, 20.0]
        );
    }

    #[test]
    fn concat_errors_are_loud() {
        let a = f64t(vec![1.0, 2.0], vec![2]);
        let b = f64t(vec![3.0, 4.0, 5.0, 6.0], vec![2, 2]);
        let c = f64t(vec![1.0, 2.0], vec![2]);
        assert!(concat(&[], 0).is_err());
        assert!(concat(&[&a, &b], 0).is_err()); // rank mismatch (1 vs 2)
        assert!(concat(&[&a, &c], 1).is_err()); // axis out of range
        let d =
            Tensor::from_f64s(vec![1.0, 2.0], Shape::new(vec![2]).unwrap(), DType::F32).unwrap();
        assert!(concat(&[&a, &d], 0).is_err()); // dtype mismatch
        let e = f64t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]);
        let f = f64t(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            vec![3, 3],
        );
        assert!(concat(&[&e, &f], 0).is_err()); // non-axis dims differ
                                                // different lengths ON the concat axis are the point, not an error
        let s1 = f64t(vec![1.0, 2.0], vec![2]);
        let s2 = f64t(vec![3.0], vec![1]);
        assert_eq!(
            concat(&[&s1, &s2], 0).unwrap().to_f64s(),
            vec![1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn concat_works_on_integer_and_views() {
        let a = Tensor::from_f64s(
            vec![1.0, 2.0, 3.0, 4.0],
            Shape::new(vec![2, 2]).unwrap(),
            DType::I64,
        )
        .unwrap();
        let b = Tensor::from_f64s(
            vec![5.0, 6.0, 7.0, 8.0],
            Shape::new(vec![2, 2]).unwrap(),
            DType::I64,
        )
        .unwrap();
        let got = concat(&[&a, &b], 0).unwrap();
        assert_eq!(got.dtype(), DType::I64);
        assert_eq!(got.to_f64s(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        // transposed view (non-contiguous) materializes correctly: rows
        // of at, then rows of bt
        let at = a.transpose(0, 1).unwrap();
        let bt = b.transpose(0, 1).unwrap();
        let got = concat(&[&at, &bt], 0).unwrap();
        assert_eq!(got.dims(), &[4, 2]);
        assert_eq!(got.to_f64s(), vec![1.0, 3.0, 2.0, 4.0, 5.0, 7.0, 6.0, 8.0]);
    }
}
