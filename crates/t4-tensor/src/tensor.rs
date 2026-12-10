//! The `Tensor` type: creation, views, layout, dtype conversion.

use std::fmt;
use std::sync::Arc;

use t4_core::{bcast_strides, broadcast_shapes, DType, Device, Error, Result, Shape};

use crate::device::{device_backend, CudaStorage, DeviceView};
use crate::storage::Storage;

/// An immutable, shareable tensor: typed storage + shape + strides.
///
/// * Cheap clones (the storage is `Arc`-shared).
/// * Views (`transpose`, `permute`, `slice`) are zero-copy.
/// * Arithmetic is functional: `a.add(&b)` returns a new tensor.
///
/// Tensors are CPU-resident in Phase 1-2; GPU buffers are managed by
/// `t4-cuda::CudaBuffer` until tensor-level device placement lands with the
/// kernel integration (see ROADMAP.md).
#[derive(Clone)]
pub struct Tensor {
    pub(crate) storage: Arc<Storage>,
    pub(crate) shape: Shape,
    pub(crate) strides: Vec<usize>,
    pub(crate) offset: usize,
}

impl Tensor {
    /// Wrap storage (must match `shape`'s element count) as a contiguous tensor.
    pub fn from_storage(storage: Storage, shape: Shape) -> Result<Tensor> {
        if shape.numel() != storage.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![storage.len()],
                actual: shape.dims().to_vec(),
                context: "from_storage: element count must equal numel".into(),
            });
        }
        let strides = shape.contig_strides();
        Ok(Tensor {
            storage: Arc::new(storage),
            shape,
            strides,
            offset: 0,
        })
    }

    /// Assemble a tensor from pre-validated parts (used for views).
    pub(crate) fn from_parts(
        storage: Arc<Storage>,
        shape: Shape,
        strides: Vec<usize>,
        offset: usize,
    ) -> Tensor {
        Tensor {
            storage,
            shape,
            strides,
            offset,
        }
    }

    /// A **broadcast** zero tensor: the logical `shape` with a single
    /// zero element of backing storage and zero strides (every position
    /// reads the same element). Used by the QLoRA payload-only mode to
    /// keep a weight Var's shape contract while storing no dense copy.
    pub fn broadcast_zero(shape: Shape, dtype: DType) -> Result<Tensor> {
        if shape.numel() == 0 {
            return Err(Error::InvalidArgument(
                "broadcast_zero: shape must have at least one element".into(),
            ));
        }
        let rank = shape.rank();
        Ok(Tensor::from_parts(
            Arc::new(Storage::zeros(dtype, 1)),
            shape,
            vec![0; rank],
            0,
        ))
    }

    /// A zero tensor.
    pub fn zeros(shape: Shape, dtype: DType) -> Result<Tensor> {
        Tensor::from_storage(Storage::zeros(dtype, shape.numel()), shape)
    }

    /// An all-ones tensor.
    pub fn ones(shape: Shape, dtype: DType) -> Result<Tensor> {
        Tensor::full(shape, dtype, 1.0)
    }

    /// A tensor filled with a constant value.
    pub fn full(shape: Shape, dtype: DType, value: f64) -> Result<Tensor> {
        let n = shape.numel();
        Tensor::from_storage(Storage::from_f64s(vec![value; n], dtype), shape)
    }

    /// 1-D tensor `[start, start+step, ...)` up to (exclusive) `end`.
    pub fn arange(start: f64, end: f64, step: f64, dtype: DType) -> Result<Tensor> {
        if step == 0.0 {
            return Err(Error::InvalidArgument(
                "arange: step must be non-zero".into(),
            ));
        }
        if (step > 0.0 && end <= start) || (step < 0.0 && end >= start) {
            return Err(Error::InvalidArgument(format!(
                "arange: empty range start={start} end={end} step={step}"
            )));
        }
        let n = ((end - start) / step).ceil().max(0.0) as usize;
        let vals: Vec<f64> = (0..n).map(|i| start + i as f64 * step).collect();
        Tensor::from_storage(Storage::from_f64s(vals, dtype), Shape::new(vec![n])?)
    }

    /// Identity matrix `n x n`.
    pub fn eye(n: usize, dtype: DType) -> Result<Tensor> {
        let mut vals = vec![0.0; n * n];
        for i in 0..n {
            vals[i * n + i] = 1.0;
        }
        Tensor::from_storage(Storage::from_f64s(vals, dtype), Shape::new(vec![n, n])?)
    }

    /// An f32 tensor from a flat f32 vector.
    pub fn from_f32s(data: Vec<f32>, shape: Shape) -> Result<Tensor> {
        Tensor::from_storage(Storage::F32(data), shape)
    }

    /// A tensor of `dtype` from a flat f64 vector.
    pub fn from_f64s(data: Vec<f64>, shape: Shape, dtype: DType) -> Result<Tensor> {
        Tensor::from_storage(Storage::from_f64s(data, dtype), shape)
    }

    /// Zero tensor on `device` (allocated directly on a GPU when requested).
    pub fn zeros_on(device: Device, shape: Shape, dtype: DType) -> Result<Tensor> {
        match device {
            Device::Cpu => Tensor::zeros(shape, dtype),
            Device::Cuda { .. } => {
                if dtype != DType::F32 {
                    return Err(Error::UnsupportedDtype {
                        dtype,
                        context: "zeros_on: device tensors are F32-only".into(),
                    });
                }
                let backend = device_backend()?;
                let buf = backend.alloc_f32(device, shape.numel())?;
                Tensor::from_storage(Storage::Cuda(Arc::new(CudaStorage::new(buf))), shape)
            }
        }
    }

    /// Ones tensor on `device`.
    pub fn ones_on(device: Device, shape: Shape, dtype: DType) -> Result<Tensor> {
        Tensor::full_on(device, shape, dtype, 1.0)
    }

    /// Constant-filled tensor on `device`.
    pub fn full_on(device: Device, shape: Shape, dtype: DType, value: f64) -> Result<Tensor> {
        match device {
            Device::Cpu => Tensor::full(shape, dtype, value),
            Device::Cuda { .. } => {
                let t = Tensor::zeros_on(device, shape, dtype)?;
                let backend = device_backend()?;
                let cuda = t
                    .storage
                    .cuda()
                    .expect("zeros_on(Cuda) built a device tensor");
                backend.fill_f32(cuda.buffer().as_ref(), value as f32)?;
                Ok(t)
            }
        }
    }

    /// A host-built f32 tensor uploaded to `device`.
    pub fn from_f32s_on(device: Device, data: Vec<f32>, shape: Shape) -> Result<Tensor> {
        let host = Tensor::from_f32s(data, shape)?;
        host.to_device(device)
    }

    /// Deterministic pseudo-random tensor on `device` (same values as the
    /// CPU generator — the stream is defined in host code).
    pub fn rand_on(device: Device, shape: Shape, dtype: DType, seed: u64) -> Result<Tensor> {
        Tensor::rand(shape, dtype, seed)?.to_device(device)
    }

    /// Deterministic pseudo-random uniform tensor in `[-1, 1)`.
    ///
    /// Uses a hand-rolled xorshift64* generator seeded by `seed`: results are
    /// fully reproducible across platforms and releases (this is a feature,
    /// not an accident). Not cryptographically secure — fine for tests,
    /// initialization and benchmarks.
    pub fn rand(shape: Shape, dtype: DType, seed: u64) -> Result<Tensor> {
        if !dtype.is_float() {
            return Err(Error::UnsupportedDtype {
                dtype,
                context: "rand is only defined for float dtypes".into(),
            });
        }
        let mut state = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        let n = shape.numel();
        let vals: Vec<f64> = (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let x = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
                ((x >> 11) as f64) / (1u64 << 53) as f64 * 2.0 - 1.0
            })
            .collect();
        Tensor::from_storage(Storage::from_f64s(vals, dtype), shape)
    }

    // ------------------------------------------------------------------
    // Introspection
    // ------------------------------------------------------------------

    /// The tensor's shape.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The tensor's dims.
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }

    /// The tensor's dtype.
    pub fn dtype(&self) -> DType {
        self.storage.dtype()
    }

    /// The number of elements.
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// True for rank-0 tensors.
    pub fn is_scalar(&self) -> bool {
        self.shape.is_scalar()
    }

    /// Element strides (in elements, not bytes).
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Storage offset of the first element (in elements).
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// The backing storage.
    pub fn storage(&self) -> &Storage {
        &self.storage
    }

    /// The `Arc` handle to the backing storage (crate-internal).
    pub(crate) fn storage_arc(&self) -> Arc<Storage> {
        Arc::clone(&self.storage)
    }

    /// The device this tensor lives on.
    pub fn device(&self) -> Device {
        self.storage.device()
    }

    /// True when the tensor is device-resident (CUDA).
    pub fn is_cuda(&self) -> bool {
        self.storage.is_cuda()
    }

    /// The device view the backend consumes (device tensors only).
    ///
    /// Public because the GPU engine (`t4-kernels`) and the autograd
    /// device paths hand views to `DeviceBackend`; it never exposes host
    /// memory.
    pub fn device_view(&self) -> Result<DeviceView<'_>> {
        let cuda = self.storage.cuda().ok_or_else(|| {
            Error::InvalidArgument(
                "device_view: tensor is not device-resident (internal misuse)".into(),
            )
        })?;
        Ok(DeviceView::new(
            cuda.buffer().as_ref(),
            self.offset,
            self.dims(),
            self.strides(),
        ))
    }

    /// Wrap a freshly allocated device buffer with an explicit shape
    /// (the inverse of [`Tensor::device_view`]).
    pub fn from_cuda(buf: Arc<dyn crate::device::DeviceBuffer>, shape: Shape) -> Result<Tensor> {
        Tensor::from_storage(Storage::Cuda(Arc::new(CudaStorage::new(buf))), shape)
    }

    /// Row-major contiguity of the *layout* (offset may still be non-zero —
    /// used by matmul, which can work on contiguous blocks).
    pub fn is_layout_contiguous(&self) -> bool {
        self.strides == self.shape.contig_strides()
    }

    /// Full contiguity (layout + zero offset). Required by `reshape`.
    pub fn is_contiguous(&self) -> bool {
        self.offset == 0 && self.is_layout_contiguous()
    }

    /// Move to another device.
    ///
    /// * CPU → CUDA uploads a contiguous F32 copy (other dtypes are
    ///   rejected explicitly; there is no silent down-cast).
    /// * CUDA → CPU downloads the logical content.
    /// * CUDA → CUDA (another index) round-trips through the host.
    ///
    /// Moving to CUDA requires an installed GPU backend
    /// (`t4_kernels::install_gpu_backend()`); without one the call reports
    /// `NotImplemented` instead of pretending the tensor moved.
    pub fn to_device(&self, device: Device) -> Result<Tensor> {
        if self.device() == device {
            return Ok(self.clone());
        }
        match (self.device(), device) {
            (Device::Cpu, Device::Cuda { .. }) => {
                if self.dtype() != DType::F32 {
                    return Err(Error::UnsupportedDtype {
                        dtype: self.dtype(),
                        context: "to_device(Cuda): only F32 tensors are device-resident \
                                  (convert with to_dtype(DType::F32) on the host first)"
                            .into(),
                    });
                }
                let backend = device_backend()?;
                let vals = self.to_f32s();
                let buf = backend.upload_f32(device, &vals)?;
                Tensor::from_cuda(buf, self.shape.clone())
            }
            (Device::Cuda { .. }, Device::Cpu) => {
                let vals = self.to_f64s();
                Tensor::from_storage(Storage::from_f64s(vals, self.dtype()), self.shape.clone())
            }
            (Device::Cuda { .. }, Device::Cuda { .. }) => {
                let host = self.to_device(Device::Cpu)?;
                host.to_device(device)
            }
            (Device::Cpu, Device::Cpu) => Ok(self.clone()),
        }
    }

    /// Host copy of a device tensor (identity for CPU tensors).
    pub fn to_cpu(&self) -> Result<Tensor> {
        self.to_device(Device::Cpu)
    }

    // ------------------------------------------------------------------
    // Element access
    // ------------------------------------------------------------------

    /// Read the value at a logical multi-index.
    pub fn at(&self, idx: &[usize]) -> Result<f64> {
        if idx.len() != self.shape.rank() {
            return Err(Error::InvalidArgument(format!(
                "at: expected {} indices, got {}",
                self.shape.rank(),
                idx.len()
            )));
        }
        let mut off = self.offset;
        for (d, &i) in idx.iter().enumerate() {
            if i >= self.shape.dims()[d] {
                return Err(Error::InvalidArgument(format!(
                    "at: index {i} out of bounds for dim {d} of size {}",
                    self.shape.dims()[d]
                )));
            }
            off += i * self.strides[d];
        }
        Ok(self.storage.get_f64(off))
    }

    /// Logical (row-major) element access by flat index.
    pub(crate) fn get_flat(&self, flat: usize) -> f64 {
        self.storage.get_f64(self.flat_offset(flat))
    }

    /// Logical (row-major) storage offset of flat index `f` (handles views).
    pub(crate) fn flat_offset(&self, f: usize) -> usize {
        debug_assert!(f < self.numel());
        if self.is_layout_contiguous() {
            self.offset + f
        } else {
            let dims = self.shape.dims();
            let mut idx = vec![0usize; dims.len()];
            let mut rem = f;
            for d in (0..dims.len()).rev() {
                idx[d] = rem % dims[d];
                rem /= dims[d];
            }
            self.offset
                + idx
                    .iter()
                    .zip(self.strides.iter())
                    .map(|(&i, &s)| i * s)
                    .sum::<usize>()
        }
    }

    /// Materialize the logical (row-major) content as f64.
    pub fn to_f64s(&self) -> Vec<f64> {
        if self.is_layout_contiguous() {
            let end = self.offset + self.numel();
            (self.offset..end)
                .map(|i| self.storage.get_f64(i))
                .collect()
        } else {
            (0..self.numel()).map(|f| self.get_flat(f)).collect()
        }
    }

    /// Materialize the logical (row-major) content as i64.
    ///
    /// Exact for every integer dtype, including i64 values above 2^53 that
    /// [`Tensor::to_f64s`] cannot represent; float dtypes truncate.
    pub fn to_i64s(&self) -> Vec<i64> {
        if self.is_layout_contiguous() {
            let end = self.offset + self.numel();
            (self.offset..end)
                .map(|i| self.storage.get_i64(i))
                .collect()
        } else {
            (0..self.numel())
                .map(|f| self.storage.get_i64(self.flat_offset(f)))
                .collect()
        }
    }

    /// Materialize as f32.
    pub fn to_f32s(&self) -> Vec<f32> {
        self.to_f64s().into_iter().map(|v| v as f32).collect()
    }

    /// The single value of a scalar tensor.
    pub fn item_f64(&self) -> Result<f64> {
        if self.numel() != 1 {
            return Err(Error::InvalidArgument(format!(
                "item_f64: tensor has {} elements, expected exactly 1",
                self.numel()
            )));
        }
        Ok(self.get_flat(0))
    }

    /// Materialize a contiguous copy (identity if already contiguous).
    pub fn to_contiguous(&self) -> Result<Tensor> {
        if self.is_contiguous() {
            return Ok(self.clone());
        }
        if self.storage.is_cuda() {
            let backend = device_backend()?;
            let view = self.device_view()?;
            let buf = backend.copy(&view, self.dims())?;
            return Tensor::from_cuda(buf, self.shape.clone());
        }
        if self.is_layout_contiguous() {
            // Offset-only view: copy the used range to a fresh tensor.
            return Ok(self.to_contiguous_offset_zero());
        }
        Ok(self.rematerialize())
    }

    /// Copy the logical elements into a fresh dense storage of the same
    /// dtype. Exact for every dtype: a strided I64 tensor must not be routed
    /// through `f64` (values above 2^53 would change), and F16/BF16 NaN
    /// payloads must survive.
    fn rematerialize(&self) -> Tensor {
        let n = self.numel();
        let at = |f: usize| self.flat_offset(f);
        let storage = match self.storage.as_ref() {
            Storage::F64(_) => Storage::F64(self.to_f64s()),
            Storage::F32(_) => {
                Storage::F32((0..n).map(|f| self.storage.get_f64(at(f)) as f32).collect())
            }
            Storage::F16(v) => Storage::F16((0..n).map(|f| v[at(f)]).collect()),
            Storage::Bf16(v) => Storage::Bf16((0..n).map(|f| v[at(f)]).collect()),
            Storage::I64(v) => Storage::I64((0..n).map(|f| v[at(f)]).collect()),
            Storage::I32(v) => Storage::I32((0..n).map(|f| v[at(f)]).collect()),
            Storage::I8(v) => Storage::I8((0..n).map(|f| v[at(f)]).collect()),
            Storage::U8(v) => Storage::U8((0..n).map(|f| v[at(f)]).collect()),
            Storage::Cuda(_) => unreachable!("device tensors take the device branch"),
        };
        Tensor::from_storage(storage, self.shape.clone())
            .expect("contiguous rematerialization cannot fail")
    }

    /// Internal: an offset-0 contiguous tensor for offset-only views.
    /// Only valid when layout is contiguous; copies the used range.
    fn to_contiguous_offset_zero(&self) -> Tensor {
        debug_assert!(self.is_layout_contiguous());
        if self.offset == 0 {
            return self.clone();
        }
        self.rematerialize()
    }

    /// Materialize a contiguous-*layout* tensor (offset may be kept).
    pub(crate) fn to_layout_contiguous(&self) -> Result<Tensor> {
        if self.is_layout_contiguous() {
            Ok(self.clone())
        } else {
            self.to_contiguous()
        }
    }

    // ------------------------------------------------------------------
    // Views
    // ------------------------------------------------------------------

    /// Reshape (numel must match). Materializes if the tensor is strided.
    pub fn reshape(&self, dims: Vec<usize>) -> Result<Tensor> {
        let new_shape = Shape::new(dims)?;
        if new_shape.numel() != self.numel() {
            return Err(Error::ShapeMismatch {
                expected: vec![self.numel()],
                actual: new_shape.dims().to_vec(),
                context: "reshape: numel must match".into(),
            });
        }
        let base = self.to_contiguous()?;
        let strides = new_shape.contig_strides();
        Ok(Tensor::from_parts(
            base.storage_arc(),
            new_shape,
            strides,
            0,
        ))
    }

    /// Zero-copy swap of two dimensions.
    pub fn transpose(&self, d0: usize, d1: usize) -> Result<Tensor> {
        let rank = self.shape.rank();
        if d0 >= rank || d1 >= rank {
            return Err(Error::InvalidArgument(format!(
                "transpose: dims {d0}, {d1} out of range for rank {rank}"
            )));
        }
        let mut dims = self.shape.dims().to_vec();
        let mut strides = self.strides.clone();
        dims.swap(d0, d1);
        strides.swap(d0, d1);
        Ok(Tensor::from_parts(
            Arc::clone(&self.storage),
            Shape::new(dims)?,
            strides,
            self.offset,
        ))
    }

    /// Convenience: 2-D transpose.
    pub fn t(&self) -> Result<Tensor> {
        if self.shape.rank() != 2 {
            return Err(Error::InvalidArgument(format!(
                "t: expected 2-D tensor, got rank {}",
                self.shape.rank()
            )));
        }
        self.transpose(0, 1)
    }

    /// Zero-copy dimension reordering: out dim `i` is input dim `order[i]`.
    pub fn permute(&self, order: Vec<usize>) -> Result<Tensor> {
        let rank = self.shape.rank();
        if order.len() != rank {
            return Err(Error::InvalidArgument(format!(
                "permute: order length {} != rank {rank}",
                order.len()
            )));
        }
        let mut seen = vec![false; rank];
        for &o in order.iter() {
            if o >= rank || seen[o] {
                return Err(Error::InvalidArgument(format!(
                    "permute: {order:?} is not a valid permutation for rank {rank}"
                )));
            }
            seen[o] = true;
        }
        let dims: Vec<usize> = order.iter().map(|&o| self.shape.dims()[o]).collect();
        let strides: Vec<usize> = order.iter().map(|&o| self.strides[o]).collect();
        Ok(Tensor::from_parts(
            Arc::clone(&self.storage),
            Shape::new(dims)?,
            strides,
            self.offset,
        ))
    }

    /// Flatten to 1-D.
    pub fn flatten(&self) -> Result<Tensor> {
        self.reshape(vec![self.numel()])
    }

    /// Remove all size-1 dimensions.
    pub fn squeeze(&self) -> Result<Tensor> {
        let dims: Vec<usize> = self
            .shape
            .dims()
            .iter()
            .copied()
            .filter(|&d| d != 1)
            .collect();
        self.reshape(dims)
    }

    /// Insert a size-1 dimension at `axis`.
    pub fn unsqueeze(&self, axis: usize) -> Result<Tensor> {
        let rank = self.shape.rank();
        if axis > rank {
            return Err(Error::InvalidArgument(format!(
                "unsqueeze: axis {axis} out of range for rank {rank}"
            )));
        }
        let mut dims = self.shape.dims().to_vec();
        dims.insert(axis, 1);
        self.reshape(dims)
    }

    /// Zero-copy slice along one dimension: `[start, end)`.
    pub fn slice(&self, dim: usize, start: usize, end: usize) -> Result<Tensor> {
        let rank = self.shape.rank();
        if dim >= rank {
            return Err(Error::InvalidArgument(format!(
                "slice: dim {dim} out of range for rank {rank}"
            )));
        }
        let size = self.shape.dims()[dim];
        if start >= end || end > size {
            return Err(Error::InvalidArgument(format!(
                "slice: range [{start}, {end}) invalid for dim {dim} of size {size}"
            )));
        }
        let mut dims = self.shape.dims().to_vec();
        dims[dim] = end - start;
        Ok(Tensor::from_parts(
            Arc::clone(&self.storage),
            Shape::new(dims)?,
            self.strides.clone(),
            self.offset + start * self.strides[dim],
        ))
    }

    // ------------------------------------------------------------------
    // Conversion & comparison
    // ------------------------------------------------------------------

    /// Convert to another dtype (values pass through f64).
    pub fn to_dtype(&self, dtype: DType) -> Result<Tensor> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }
        if self.storage.is_cuda() {
            return Err(Error::UnsupportedDtype {
                dtype,
                context: "device tensors are F32-only; move to the host with \
                          to_device(Device::Cpu) before converting dtype"
                    .into(),
            });
        }
        let data = self.to_f64s();
        Tensor::from_storage(Storage::from_f64s(data, dtype), self.shape.clone())
    }

    /// NumPy-style `allclose` (shape check + elementwise tolerance).
    pub fn allclose(&self, other: &Tensor, rtol: f64, atol: f64) -> Result<bool> {
        if self.shape != other.shape {
            return Err(Error::ShapeMismatch {
                expected: self.shape.dims().to_vec(),
                actual: other.shape.dims().to_vec(),
                context: "allclose: shapes must match".into(),
            });
        }
        let a = self.to_f64s();
        let b = other.to_f64s();
        for (x, y) in a.iter().zip(b.iter()) {
            // `NaN - y` is NaN and `NaN > tol` is false, so the plain
            // comparison below would call NaN "close" to anything. NumPy's
            // default (`equal_nan=False`) is the reference: any NaN is a
            // mismatch; infinities compare exactly as usual.
            if x.is_nan() || y.is_nan() {
                return Ok(false);
            }
            if (x - y).abs() > atol + rtol * y.abs() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Broadcast-compatible `allclose` (shapes broadcast against each other).
    pub fn broadcast_allclose(&self, other: &Tensor, rtol: f64, atol: f64) -> Result<bool> {
        let out = broadcast_shapes(self.dims(), other.dims())?;
        let sa = bcast_strides(self.dims(), &out)?;
        let sb = bcast_strides(other.dims(), &out)?;
        let a = self.to_contiguous()?;
        let b = other.to_contiguous()?;
        let mut idx = vec![0usize; out.len()];
        for _ in 0..out.iter().product::<usize>().max(1) {
            let ia = idx
                .iter()
                .zip(sa.iter())
                .map(|(&i, &s)| i * s)
                .sum::<usize>();
            let ib = idx
                .iter()
                .zip(sb.iter())
                .map(|(&i, &s)| i * s)
                .sum::<usize>();
            let x = a.storage.get_f64(ia);
            let y = b.storage.get_f64(ib);
            if x.is_nan() || y.is_nan() {
                return Ok(false);
            }
            if (x - y).abs() > atol + rtol * y.abs() {
                return Ok(false);
            }
            for d in (0..out.len()).rev() {
                idx[d] += 1;
                if idx[d] < out[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        Ok(true)
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Tensor(shape={}, dtype={}, device={})",
            self.shape,
            self.dtype(),
            self.device()
        )
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Tensor({}, {}, {})",
            self.shape,
            self.dtype(),
            self.device()
        )?;
        let n = self.numel();
        let preview = n.min(8);
        let vals: Vec<String> = (0..preview)
            .map(|i| format!("{}", self.get_flat(i)))
            .collect();
        if n <= preview {
            write!(f, "[{}]", vals.join(", "))
        } else {
            write!(f, "[{}, ..., n={}]", vals.join(", "), n)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use t4_core::F16;

    fn f32_vec(v: Vec<f32>) -> Tensor {
        let n = v.len();
        Tensor::from_f32s(v, Shape::new(vec![n]).unwrap()).unwrap()
    }

    #[test]
    fn creation_values() {
        let t = Tensor::zeros(Shape::new(vec![2, 3]).unwrap(), DType::F32).unwrap();
        assert_eq!(t.numel(), 6);
        assert_eq!(t.to_f64s(), vec![0.0; 6]);

        let t = Tensor::ones(Shape::new(vec![2]).unwrap(), DType::Bf16).unwrap();
        assert_eq!(t.to_f64s(), vec![1.0, 1.0]);

        let t = Tensor::arange(0.0, 6.0, 1.5, DType::F32).unwrap();
        assert_eq!(t.to_f64s(), vec![0.0, 1.5, 3.0, 4.5]);

        let t = Tensor::arange(5.0, 0.0, -1.0, DType::F32).unwrap();
        assert_eq!(t.to_f64s(), vec![5.0, 4.0, 3.0, 2.0, 1.0]);

        let eye = Tensor::eye(3, DType::F64).unwrap();
        assert_eq!(
            eye.to_f64s(),
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        );

        assert!(Tensor::arange(1.0, 1.0, 1.0, DType::F32).is_err());
        assert!(Tensor::arange(0.0, 5.0, 0.0, DType::F32).is_err());
    }

    #[test]
    fn rand_is_deterministic() {
        let s = Shape::new(vec![100]).unwrap();
        let a = Tensor::rand(s.clone(), DType::F32, 42).unwrap();
        let b = Tensor::rand(s.clone(), DType::F32, 42).unwrap();
        assert_eq!(a.to_f64s(), b.to_f64s());
        let c = Tensor::rand(Shape::new(vec![100]).unwrap(), DType::F32, 43).unwrap();
        assert_ne!(a.to_f64s(), c.to_f64s());
        let v = a.to_f64s();
        assert!(v.iter().all(|&x| (-1.0..1.0).contains(&x)));
        assert!(Tensor::rand(s, DType::I32, 1).is_err());
    }

    #[test]
    fn views_transpose_permute_slice() {
        let t = Tensor::from_f32s(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            Shape::new(vec![2, 3]).unwrap(),
        )
        .unwrap();
        let tt = t.t().unwrap();
        assert_eq!(tt.dims(), &[3, 2]);
        assert_eq!(tt.strides(), &[1, 3]);
        assert_eq!(tt.to_f64s(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_eq!(tt.at(&[1, 0]).unwrap(), 2.0); // element (0,1) of original

        // slice then read through the view
        let s = t.slice(1, 1, 3).unwrap();
        assert_eq!(s.dims(), &[2, 2]);
        assert_eq!(s.to_f64s(), vec![2.0, 3.0, 5.0, 6.0]);

        let p = t.permute(vec![1, 0]).unwrap();
        assert_eq!(p.to_f64s(), tt.to_f64s());
        assert!(t.transpose(0, 5).is_err());
        assert!(t.permute(vec![0, 0]).is_err());
    }

    #[test]
    fn strided_views_rematerialize_without_narrowing() {
        // i64 above 2^53 is not representable in f64; materializing a
        // strided view must not route through f64.
        let vals = vec![i64::MAX, 1, (1i64 << 53) + 1, 2, -3, i64::MIN];
        let t = Tensor::from_storage(Storage::I64(vals.clone()), Shape::new(vec![2, 3]).unwrap())
            .unwrap();
        let view = t.t().unwrap();
        let dense = view.to_contiguous().unwrap();
        assert_eq!(dense.dims(), &[3, 2]);
        assert_eq!(dense.storage().dtype(), DType::I64);
        assert_eq!(dense.to_i64s(), view.to_i64s());
        assert!(dense.to_i64s().contains(&i64::MAX));

        // F16 NaN payloads and -0.0 survive a strided materialization.
        let bits = [0x7C01u16, 0x3C00, 0x8000, 0x0001, 0xFC00, 0x0000];
        let t = Tensor::from_storage(
            Storage::F16(bits.iter().map(|&b| F16::from_bits(b)).collect()),
            Shape::new(vec![2, 3]).unwrap(),
        )
        .unwrap();
        let dense = t.t().unwrap().to_contiguous().unwrap();
        let got: Vec<u16> = match dense.storage() {
            Storage::F16(v) => v.iter().map(|x| x.to_bits()).collect(),
            other => panic!("dtype changed to {:?}", other.dtype()),
        };
        assert_eq!(got, vec![0x7C01, 0x0001, 0x3C00, 0xFC00, 0x8000, 0x0000]);
    }

    #[test]
    fn reshape_and_squeeze() {
        let t = Tensor::arange(0.0, 12.0, 1.0, DType::F32).unwrap();
        let r = t.reshape(vec![3, 4]).unwrap();
        assert_eq!(r.at(&[2, 3]).unwrap(), 11.0);
        // strided reshape materializes in *logical* order: flattening a
        // transpose yields the transposed sequence (same as PyTorch).
        let rt = r.t().unwrap().reshape(vec![12]).unwrap();
        assert_eq!(
            rt.to_f64s(),
            vec![0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0]
        );
        let sq = r.reshape(vec![3, 4]).unwrap().unsqueeze(1).unwrap();
        assert_eq!(sq.dims(), &[3, 1, 4]);
        assert_eq!(sq.squeeze().unwrap().dims(), &[3, 4]);
        assert!(r.reshape(vec![5, 2]).is_err());
    }

    #[test]
    fn dtype_conversion() {
        let t = Tensor::arange(0.25, 5.0, 0.5, DType::F32).unwrap();
        let h = t.to_dtype(DType::F16).unwrap();
        assert_eq!(h.dtype(), DType::F16);
        let back = h.to_dtype(DType::F32).unwrap();
        assert!(t.allclose(&back, 1e-3, 1e-3).unwrap());

        let b = t
            .to_dtype(DType::Bf16)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        assert!(t.allclose(&b, 1e-2, 1e-2).unwrap());
    }

    #[test]
    fn allclose_checks() {
        let a = f32_vec(vec![1.0, 2.0, 3.0]);
        let b = f32_vec(vec![1.0001, 2.0, 3.0]);
        assert!(a.allclose(&b, 1e-3, 1e-4).unwrap());
        assert!(!a.allclose(&b, 1e-6, 1e-6).unwrap());
        let c = Tensor::from_f32s(vec![1.0], Shape::scalar()).unwrap();
        assert!(a.allclose(&c, 1e-3, 1e-3).is_err()); // shape mismatch is an error
        let d = f32_vec(vec![3.0, 2.0, 1.0]);
        assert!(a.broadcast_allclose(&b, 1e-3, 1e-4).unwrap());
        assert!(!a.broadcast_allclose(&d, 0.1, 0.1).unwrap());

        // NaN is never close (NumPy's equal_nan=False); infinities match
        // themselves and differ from finite values.
        let nan = f32_vec(vec![f32::NAN, 2.0, 3.0]);
        assert!(!nan.allclose(&nan, 1.0, 1.0).unwrap());
        assert!(!a.allclose(&nan, 1.0, 1.0).unwrap());
        assert!(!a.broadcast_allclose(&nan, 1.0, 1.0).unwrap());
        let inf = f32_vec(vec![f32::INFINITY, 2.0, 3.0]);
        assert!(inf.allclose(&inf, 1e-3, 1e-3).unwrap());
        assert!(!inf.allclose(&a, 1e-3, 1e-3).unwrap());
    }

    #[test]
    fn item_and_display() {
        let s = Tensor::full(Shape::scalar(), DType::F32, 7.5).unwrap();
        assert_eq!(s.item_f64().unwrap(), 7.5);
        assert!((s.to_f64s()[0] - 7.5).abs() < 1e-6);
        let repr = format!("{}", Tensor::arange(0.0, 100.0, 1.0, DType::F32).unwrap());
        assert!(repr.contains("Tensor([100], f32, cpu)"));
        assert!(repr.contains("..."));
    }

    #[test]
    fn clone_is_cheap_and_safe() {
        let a = Tensor::arange(0.0, 10.0, 1.0, DType::F64).unwrap();
        let b = a.clone();
        let c = a.slice(0, 2, 5).unwrap();
        assert_eq!(c.to_f64s(), vec![2.0, 3.0, 4.0]);
        assert_eq!(b.to_f64s(), a.to_f64s());
        // slice keeps the original alive but does not let it alias-mutate
        // (tensors are immutable by construction).
        let d = c.to_contiguous().unwrap();
        assert_eq!(d.to_f64s(), vec![2.0, 3.0, 4.0]);
        assert_eq!(d.offset(), 0);
    }
}
