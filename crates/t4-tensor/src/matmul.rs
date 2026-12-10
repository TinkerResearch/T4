//! Matrix multiplication: cache-blocked CPU kernel + naive reference.
//!
//! * F32 tensors: f32 accumulation in the blocked kernel.
//! * F16/BF16 tensors: upcast to f32, f32 accumulation, rounded back to the
//!   storage dtype (matches mixed-precision practice without tensor cores;
//!   Phase 8's dedicated kernels will change this).
//! * F64 tensors: f64 accumulation.
//!
//! `matmul_naive` is the obvious triple loop in f64 — deliberately kept
//! dumb so it can act as the ground truth in tests and benchmarks.

use t4_core::{DType, Error, Result, Shape};

use crate::device::{device_backend, require_same_device};
use crate::tensor::Tensor;

/// Minimal arithmetic trait so the blocked kernel works for f32 and f64.
trait Arith: Copy + Default {
    fn mul(self, o: Self) -> Self;
    fn add(self, o: Self) -> Self;
}

impl Arith for f32 {
    fn mul(self, o: f32) -> f32 {
        self * o
    }
    fn add(self, o: f32) -> f32 {
        self + o
    }
}

impl Arith for f64 {
    fn mul(self, o: f64) -> f64 {
        self * o
    }
    fn add(self, o: f64) -> f64 {
        self + o
    }
}

/// Cache-blocked GEMM: `c = a * b`, all row-major, `a` is `[m, k]`, `b` is
/// `[k, n]`. Loop order i-k-j with 64-sized tiles keeps the `b` row in
/// cache lines while streaming `a`.
fn blocked_gemm<T: Arith>(a: &[T], b: &[T], m: usize, k: usize, n: usize) -> Vec<T> {
    let mut c = vec![T::default(); m * n];
    const T_BLOCK: usize = 64;
    for i0 in (0..m).step_by(T_BLOCK) {
        let im = (i0 + T_BLOCK).min(m);
        for k0 in (0..k).step_by(T_BLOCK) {
            let km = (k0 + T_BLOCK).min(k);
            for j0 in (0..n).step_by(T_BLOCK) {
                let jm = (j0 + T_BLOCK).min(n);
                for i in i0..im {
                    for kk in k0..km {
                        // No zero fast-skip: `0 * NaN` must still poison the
                        // accumulator (the naive reference and every other
                        // backend propagate it), and a zero-weight row must
                        // not hide a non-finite activation.
                        let av = a[i * k + kk];
                        let b_row = &b[kk * n..(kk + 1) * n];
                        let c_row = &mut c[i * n..(i + 1) * n];
                        for j in j0..jm {
                            c_row[j] = c_row[j].add(av.mul(b_row[j]));
                        }
                    }
                }
            }
        }
    }
    c
}

impl Tensor {
    /// 2-D matrix multiplication `self @ other`.
    pub fn matmul(&self, other: &Tensor) -> Result<Tensor> {
        if self.shape().rank() != 2 || other.shape().rank() != 2 {
            return Err(Error::InvalidArgument(format!(
                "matmul: expected 2-D operands, got ranks {} and {} (use batched_matmul for 3-D)",
                self.shape().rank(),
                other.shape().rank()
            )));
        }
        let (m, k) = (self.dims()[0], self.dims()[1]);
        let (k2, n) = (other.dims()[0], other.dims()[1]);
        if k != k2 {
            return Err(Error::ShapeMismatch {
                expected: vec![k],
                actual: vec![k2],
                context: "matmul: inner dimensions must agree".into(),
            });
        }
        if !self.dtype().is_float() || !other.dtype().is_float() {
            return Err(Error::UnsupportedDtype {
                dtype: if self.dtype().is_float() {
                    other.dtype()
                } else {
                    self.dtype()
                },
                context: "matmul supports float dtypes".into(),
            });
        }
        if self.dtype() != other.dtype() {
            return Err(Error::DtypeMismatch {
                expected: self.dtype(),
                actual: other.dtype(),
                context: "matmul requires identical dtypes; convert with to_dtype".into(),
            });
        }

        if self.is_cuda() || other.is_cuda() {
            require_same_device(self.device(), other.device(), "matmul")?;
            let a = self.to_layout_contiguous()?;
            let b = other.to_layout_contiguous()?;
            let backend = device_backend()?;
            let buf = backend.matmul(&a.device_view()?, &b.device_view()?, m, k, n)?;
            return Tensor::from_cuda(buf, Shape::new(vec![m, n])?);
        }
        let a = self.to_layout_contiguous()?;
        let b = other.to_layout_contiguous()?;
        let out_shape = Shape::new(vec![m, n])?;

        match self.dtype() {
            DType::F64 => {
                let (av, ao) = f64_range(&a);
                let (bv, bo) = f64_range(&b);
                let c = blocked_gemm(&av[ao..ao + m * k], &bv[bo..bo + k * n], m, k, n);
                Tensor::from_storage(crate::Storage::F64(c), out_shape)
            }
            DType::F32 => {
                let (av, ao) = f32_range(&a);
                let (bv, bo) = f32_range(&b);
                let c = blocked_gemm(&av[ao..ao + m * k], &bv[bo..bo + k * n], m, k, n);
                Tensor::from_storage(crate::Storage::F32(c), out_shape)
            }
            DType::F16 | DType::Bf16 => {
                // Upcast to f32, accumulate in f32, round back to storage dtype.
                let av = av_slice(&a, m * k);
                let bv = av_slice(&b, k * n);
                let c = blocked_gemm(&av, &bv, m, k, n);
                Tensor::from_storage(crate::Storage::from_f32s(c, self.dtype()), out_shape)
            }
            dt => Err(Error::UnsupportedDtype {
                dtype: dt,
                context: "unreachable: float check above".into(),
            }),
        }
    }

    /// Batched 3-D matmul over a leading batch dimension (sizes must match).
    pub fn batched_matmul(&self, other: &Tensor) -> Result<Tensor> {
        if self.shape().rank() != 3 || other.shape().rank() != 3 {
            return Err(Error::InvalidArgument(format!(
                "batched_matmul: expected 3-D operands, got ranks {} and {}",
                self.shape().rank(),
                other.shape().rank()
            )));
        }
        let (bs, m, k) = (self.dims()[0], self.dims()[1], self.dims()[2]);
        let (bs2, k2, n) = (other.dims()[0], other.dims()[1], other.dims()[2]);
        if bs != bs2 || k != k2 {
            return Err(Error::ShapeMismatch {
                expected: self.dims().to_vec(),
                actual: other.dims().to_vec(),
                context: "batched_matmul: batch and inner dims must agree".into(),
            });
        }
        if self.dtype() != other.dtype() {
            return Err(Error::DtypeMismatch {
                expected: self.dtype(),
                actual: other.dtype(),
                context: "batched_matmul requires identical dtypes".into(),
            });
        }
        if self.is_cuda() || other.is_cuda() {
            require_same_device(self.device(), other.device(), "batched_matmul")?;
            let a = self.to_layout_contiguous()?;
            let b = other.to_layout_contiguous()?;
            let backend = device_backend()?;
            let buf = backend.batched_matmul(&a.device_view()?, &b.device_view()?, bs, m, k, n)?;
            return Tensor::from_cuda(buf, Shape::new(vec![bs, m, n])?);
        }
        let a = self.to_layout_contiguous()?;
        let b = other.to_layout_contiguous()?;
        let mut rows: Vec<f64> = Vec::with_capacity(bs * m * n);
        for i in 0..bs {
            let av = a.view_batch(i, m, k);
            let bv = b.view_batch(i, k, n);
            let c = av.matmul(&bv)?;
            rows.extend(c.to_f64s());
        }
        Tensor::from_storage(
            crate::Storage::from_f64s(rows, self.dtype()),
            Shape::new(vec![bs, m, n])?,
        )
    }

    /// A 2-D contiguous view of batch `i` of a 3-D layout-contiguous tensor.
    fn view_batch(&self, i: usize, rows: usize, cols: usize) -> Tensor {
        debug_assert!(self.is_layout_contiguous());
        Tensor::from_parts(
            self.storage_arc(),
            Shape::new(vec![rows, cols]).expect("valid batch shape"),
            vec![cols, 1],
            self.offset + i * rows * cols,
        )
    }

    /// Naive reference matmul in f64 (ground truth for tests/benchmarks).
    pub fn matmul_naive(&self, other: &Tensor) -> Result<Tensor> {
        if self.shape().rank() != 2 || other.shape().rank() != 2 {
            return Err(Error::InvalidArgument(
                "matmul_naive: 2-D operands only".into(),
            ));
        }
        let (m, k) = (self.dims()[0], self.dims()[1]);
        let (k2, n) = (other.dims()[0], other.dims()[1]);
        if k != k2 {
            return Err(Error::ShapeMismatch {
                expected: vec![k],
                actual: vec![k2],
                context: "matmul_naive: inner dims must agree".into(),
            });
        }
        if self.is_cuda() || other.is_cuda() {
            return Err(Error::UnsupportedDevice {
                device: if self.is_cuda() {
                    self.device()
                } else {
                    other.device()
                },
                context: "matmul_naive is the host reference kernel; use matmul on device \
                          tensors"
                    .into(),
            });
        }
        let a = self.to_f64s();
        let b = other.to_f64s();
        let mut c = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0;
                for p in 0..k {
                    acc += a[i * k + p] * b[p * n + j];
                }
                c[i * n + j] = acc;
            }
        }
        Tensor::from_storage(
            crate::Storage::from_f64s(c, DType::F64),
            Shape::new(vec![m, n])?,
        )
    }
}

fn f64_range(t: &Tensor) -> (&[f64], usize) {
    let s = t.storage().as_f64_slice().expect("F64 storage");
    (s, t.offset())
}

fn f32_range(t: &Tensor) -> (&[f32], usize) {
    let s = t.storage().as_f32_slice().expect("F32 storage");
    (s, t.offset())
}

fn av_slice(t: &Tensor, len: usize) -> Vec<f32> {
    // f32 widening of a contiguous region honoring the tensor offset.
    (0..len)
        .map(|i| t.storage().get_f64(t.offset() + i) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t2(data: Vec<f32>, dims: Vec<usize>) -> Tensor {
        Tensor::from_f32s(data, Shape::new(dims).unwrap()).unwrap()
    }

    #[test]
    fn hand_computed_matmul() {
        let a = t2(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let b = t2(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]);
        // [[1,2],[3,4]] @ [[5,6],[7,8]] = [[19,22],[43,50]]
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.dims(), &[2, 2]);
        assert_eq!(c.to_f64s(), vec![19.0, 22.0, 43.0, 50.0]);

        // non-square
        let a = t2(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = t2(vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0], vec![3, 2]);
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.to_f64s(), vec![6.0, 6.0, 15.0, 15.0]);
    }

    #[test]
    fn blocked_matches_naive() {
        for n in [17usize, 64, 130] {
            let a =
                Tensor::rand(Shape::new(vec![n, n]).unwrap(), DType::F32, n as u64 + 1).unwrap();
            let b =
                Tensor::rand(Shape::new(vec![n, n]).unwrap(), DType::F32, n as u64 + 99).unwrap();
            let blocked = a.matmul(&b).unwrap();
            let naive = a.matmul_naive(&b).unwrap();
            let n = n as f64;
            let tol = 1e-4 * n; // error grows with accumulation length
            assert!(
                blocked.allclose(&naive, tol, tol).unwrap(),
                "blocked vs naive mismatch at size {}",
                n
            );
        }
    }

    #[test]
    fn blocked_gemm_propagates_non_finite_products() {
        // A zero left operand must not hide a NaN/Inf right operand: the
        // accumulator has to see `0 * NaN = NaN` and `0 * Inf = NaN`.
        let a = t2(vec![1.0, 0.0], vec![1, 2]);
        let b = t2(vec![1.0, f32::NAN, f32::INFINITY, 1.0], vec![2, 2]);
        let c = a.matmul(&b).unwrap();
        let vals = c.to_f64s();
        assert!(vals[0].is_nan(), "0 * NaN was dropped: {vals:?}");
        assert!(vals[1].is_nan(), "0 * Inf was dropped: {vals:?}");
        assert!(a.matmul_naive(&b).unwrap().to_f64s()[0].is_nan());
    }

    #[test]
    fn f16_bf16_matmul_via_f32() {
        let a = Tensor::arange(1.0, 7.0, 1.0, DType::F16)
            .unwrap()
            .reshape(vec![2, 3])
            .unwrap();
        let b = Tensor::ones(Shape::new(vec![3, 2]).unwrap(), DType::F16).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.dtype(), DType::F16);
        assert!(c.to_f64s()[0] - 6.0 < 0.02 && c.to_f64s()[3] - 15.0 < 0.02);

        let ab = a.to_dtype(DType::Bf16).unwrap();
        let bb = b.to_dtype(DType::Bf16).unwrap();
        let cb = ab.matmul(&bb).unwrap();
        assert_eq!(cb.dtype(), DType::Bf16);
        assert!(cb.to_f64s()[0] - 6.0 < 0.1);
    }

    #[test]
    fn f64_matmul() {
        let a = t2(vec![2.0, 0.0, 0.0, 2.0], vec![2, 2])
            .to_dtype(DType::F64)
            .unwrap();
        let b = t2(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2])
            .to_dtype(DType::F64)
            .unwrap();
        assert_eq!(a.matmul(&b).unwrap().to_f64s(), vec![2.0, 4.0, 6.0, 8.0]);
    }

    #[test]
    fn batched_matmul_values() {
        let a = Tensor::arange(0.0, 12.0, 1.0, DType::F32)
            .unwrap()
            .reshape(vec![2, 2, 3])
            .unwrap();
        let b = Tensor::ones(Shape::new(vec![2, 3, 2]).unwrap(), DType::F32).unwrap();
        let c = a.batched_matmul(&b).unwrap();
        assert_eq!(c.dims(), &[2, 2, 2]);
        assert_eq!(
            c.to_f64s(),
            vec![3.0, 3.0, 12.0, 12.0, 21.0, 21.0, 30.0, 30.0]
        );
    }

    #[test]
    fn guards() {
        let a = t2(vec![1.0, 2.0], vec![1, 2]);
        let bad = t2(vec![1.0, 2.0, 3.0], vec![3, 1]);
        assert!(a.matmul(&bad).is_err());
        let i =
            Tensor::from_f64s(vec![1.0, 2.0], Shape::new(vec![1, 2]).unwrap(), DType::I32).unwrap();
        assert!(i.matmul(&a.reshape(vec![2, 1]).unwrap()).is_err());
        assert!(a.matmul(&a.to_dtype(DType::F16).unwrap()).is_err());
    }

    #[test]
    fn strided_views_matmul() {
        // (A^T)^T @ B must equal A @ B through the view machinery.
        let a = Tensor::rand(Shape::new(vec![8, 5]).unwrap(), DType::F32, 3).unwrap();
        let b = Tensor::rand(Shape::new(vec![5, 7]).unwrap(), DType::F32, 4).unwrap();
        let direct = a.matmul(&b).unwrap();
        let a_view = a.t().unwrap().t().unwrap();
        assert!(direct
            .allclose(&a_view.matmul(&b).unwrap(), 1e-5, 1e-5)
            .unwrap());
    }
}
