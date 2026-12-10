//! Device-resident tensor storage and the GPU op backend.
//!
//! `t4-tensor` owns the *trait*; the CUDA implementation lives in
//! `t4-kernels` (which depends on `t4-cuda` and this crate, so the
//! dependency graph stays acyclic). A backend is installed once per process
//! with [`set_device_backend`]; without one, every device operation reports
//! `NotImplemented` — never a silent CPU fallback.

use std::any::Any;
use std::sync::{Arc, OnceLock};

use t4_core::{DType, Device, Error, Result};

/// One allocated device buffer (f32 elements), owned by a [`CudaStorage`].
///
/// Implemented by the GPU engine (`t4-kernels`) over `CudaBuffer`. The
/// methods are the only host-visible surface: shape/layout live in
/// [`crate::Tensor`], not in the buffer.
pub trait DeviceBuffer: Send + Sync {
    /// Element count.
    fn len(&self) -> usize;
    /// Element dtype (the training path is F32-only).
    fn dtype(&self) -> DType;
    /// The device this buffer lives on.
    fn device(&self) -> Device;
    /// Copy the whole buffer to the host.
    fn download_f32(&self) -> Result<Vec<f32>>;
    /// Downcast door for the backend that owns the concrete type.
    fn as_any(&self) -> &dyn Any;

    /// True when empty (clippy companion to [`DeviceBuffer::len`]).
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A device tensor's backing storage plus a lazily materialized host copy.
///
/// The host copy exists only for host-facing reads (`to_f64s`, `item_f64`,
/// checkpoint writers, metrics). No arithmetic path reads it: compute ops
/// dispatch through [`DeviceBackend`].
pub struct CudaStorage {
    buf: Arc<dyn DeviceBuffer>,
    host: OnceLock<Vec<f32>>,
}

impl CudaStorage {
    /// Wrap an allocated buffer.
    pub fn new(buf: Arc<dyn DeviceBuffer>) -> CudaStorage {
        CudaStorage {
            buf,
            host: OnceLock::new(),
        }
    }

    /// The underlying buffer.
    pub fn buffer(&self) -> &Arc<dyn DeviceBuffer> {
        &self.buf
    }

    /// Host view of the values (downloads once, then cached).
    pub fn host(&self) -> &[f32] {
        self.host.get_or_init(|| {
            self.buf
                .download_f32()
                .unwrap_or_else(|e| panic!("device readback failed for a live CUDA buffer: {e}"))
        })
    }

    /// Drop any cached host copy (the caller has just written the buffer).
    pub fn invalidate_host(&mut self) {
        self.host = OnceLock::new();
    }
}

impl Clone for CudaStorage {
    fn clone(&self) -> CudaStorage {
        CudaStorage {
            buf: Arc::clone(&self.buf),
            host: match self.host.get() {
                Some(v) => OnceLock::from(v.clone()),
                None => OnceLock::new(),
            },
        }
    }
}

impl std::fmt::Debug for CudaStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "CudaStorage({:?}, {} elements)",
            self.buf.device(),
            self.buf.len()
        )
    }
}

/// A tensor operand as the backend sees it: buffer + element offset +
/// logical shape + element strides (views are not materialized).
#[derive(Clone, Copy)]
pub struct DeviceView<'a> {
    pub buf: &'a dyn DeviceBuffer,
    pub offset: usize,
    pub dims: &'a [usize],
    pub strides: &'a [usize],
}

impl std::fmt::Debug for DeviceView<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "DeviceView({:?}, offset={}, dims={:?}, strides={:?})",
            self.buf.device(),
            self.offset,
            self.dims,
            self.strides
        )
    }
}

impl<'a> DeviceView<'a> {
    /// Build a view from its parts.
    pub fn new(
        buf: &'a dyn DeviceBuffer,
        offset: usize,
        dims: &'a [usize],
        strides: &'a [usize],
    ) -> DeviceView<'a> {
        DeviceView {
            buf,
            offset,
            dims,
            strides,
        }
    }

    /// True when the view is row-major contiguous with zero offset.
    pub fn is_contiguous(&self) -> bool {
        if self.offset != 0 {
            return false;
        }
        let mut expect = 1usize;
        for i in (0..self.dims.len()).rev() {
            if self.dims[i] != 1 && self.strides[i] != expect {
                return false;
            }
            expect *= self.dims[i];
        }
        true
    }
}

/// Elementwise binary operations (NumPy broadcasting is resolved by the
/// caller: the strides already encode it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
}

/// Elementwise unary operations, including the scalar-sugar forms the
/// tensor API exposes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    Tanh,
    Sigmoid,
    Silu,
    GeluNew,
    LogSigmoid,
    AddScalar,
    SubScalar,
    RsubScalar,
    MulScalar,
    DivScalar,
    Clamp,
}

/// Axis reductions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
}

/// AdamW hyperparameters for the fused device update.
#[derive(Clone, Copy, Debug)]
pub struct AdamwParams {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step: u64,
}

/// The GPU operation surface the tensor engine dispatches to.
///
/// Every method takes and returns *buffers*; shapes, broadcasting and
/// contiguity are the caller's contract. Implementations must return
/// `NotImplemented` (never a CPU result) for anything they cannot run on the
/// device.
pub trait DeviceBackend: Send + Sync {
    /// Human-readable backend name (diagnostics).
    fn name(&self) -> &'static str;

    /// True when `device` is usable by this backend.
    fn is_available(&self, device: Device) -> bool;

    /// Zero-filled f32 buffer of `numel` elements.
    fn alloc_f32(&self, device: Device, numel: usize) -> Result<Arc<dyn DeviceBuffer>>;

    /// Upload host f32 data.
    fn upload_f32(&self, device: Device, data: &[f32]) -> Result<Arc<dyn DeviceBuffer>>;

    /// Fill a buffer with a value.
    fn fill_f32(&self, buf: &dyn DeviceBuffer, value: f32) -> Result<()>;

    /// `out[i] = a[i] op b[i]` over `out_dims`, with per-operand strides.
    fn binary(
        &self,
        op: BinaryOp,
        a: &DeviceView<'_>,
        b: &DeviceView<'_>,
        out_dims: &[usize],
    ) -> Result<Arc<dyn DeviceBuffer>>;

    /// `out[i] = f(a[i])` over `a`'s logical shape (contiguous output).
    fn unary(
        &self,
        op: UnaryOp,
        a: &DeviceView<'_>,
        scalar: f64,
        lo: f64,
        hi: f64,
    ) -> Result<Arc<dyn DeviceBuffer>>;

    /// Strided copy into a contiguous buffer of `out_dims`
    /// (transpose / slice / broadcast / materialization).
    fn copy(&self, a: &DeviceView<'_>, out_dims: &[usize]) -> Result<Arc<dyn DeviceBuffer>>;

    /// Reduce over one axis (or all elements when `axis` is `None`).
    fn reduce(
        &self,
        op: ReduceOp,
        a: &DeviceView<'_>,
        axis: Option<usize>,
    ) -> Result<Arc<dyn DeviceBuffer>>;

    /// `c[m, n] = a[m, k] @ b[k, n]`.
    fn matmul(
        &self,
        a: &DeviceView<'_>,
        b: &DeviceView<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Arc<dyn DeviceBuffer>>;

    /// Batched `c[b, m, n] = a[b, m, k] @ b[b, k, n]`.
    fn batched_matmul(
        &self,
        a: &DeviceView<'_>,
        b: &DeviceView<'_>,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Arc<dyn DeviceBuffer>>;

    /// Numerically stable row softmax over `[rows, dim]`.
    fn softmax(&self, a: &DeviceView<'_>, rows: usize, dim: usize)
        -> Result<Arc<dyn DeviceBuffer>>;

    /// RoPE with explicit (possibly negative) positions, one per sequence
    /// step; layout `[..., seq, dim]`.
    #[allow(clippy::too_many_arguments)]
    fn rope(
        &self,
        a: &DeviceView<'_>,
        batch: usize,
        heads: usize,
        seq: usize,
        dim: usize,
        theta: f64,
        positions: &[i64],
    ) -> Result<Arc<dyn DeviceBuffer>>;

    /// GQA head expansion: repeat each slice of `axis` `times` times.
    fn tile_axis(
        &self,
        a: &DeviceView<'_>,
        axis: usize,
        times: usize,
    ) -> Result<Arc<dyn DeviceBuffer>>;

    /// Embedding lookup: gather rows of `w [vocab, dim]` by host ids.
    fn gather_rows(
        &self,
        w: &DeviceView<'_>,
        ids: &[i64],
        dim: usize,
    ) -> Result<Arc<dyn DeviceBuffer>>;

    /// Embedding backward: scatter-add `g [rows, dim]` into a zeroed
    /// `[vocab, dim]` buffer.
    fn scatter_add_rows(
        &self,
        g: &DeviceView<'_>,
        ids: &[i64],
        vocab: usize,
        dim: usize,
    ) -> Result<Arc<dyn DeviceBuffer>>;

    /// Cross-entropy over `[rows, vocab]` logits against host targets.
    /// Returns the per-row loss buffer (0 for ignored rows) and the number
    /// of kept rows.
    fn cross_entropy(
        &self,
        logits: &DeviceView<'_>,
        targets: &[i64],
        rows: usize,
        vocab: usize,
        ignore: Option<i64>,
    ) -> Result<(Arc<dyn DeviceBuffer>, usize)>;

    /// `dlogits = scale * (softmax(logits) - onehot(target))`, ignored rows
    /// stay zero.
    fn cross_entropy_backward(
        &self,
        logits: &DeviceView<'_>,
        targets: &[i64],
        rows: usize,
        vocab: usize,
        ignore: Option<i64>,
        scale: f64,
    ) -> Result<Arc<dyn DeviceBuffer>>;

    /// Inverted-dropout mask (splitmix64, identical to the CPU path).
    fn dropout(&self, a: &DeviceView<'_>, p: f64, seed: u64) -> Result<Arc<dyn DeviceBuffer>>;

    /// Dequantize a group-wise 4-bit NF4 weight on the device.
    ///
    /// The packed payload and its group scales are host-resident inside
    /// `t4_quant::Quantized4`; this uploads them and runs the dequant
    /// kernel, so a payload-only QLoRA forward keeps its activations on the
    /// GPU instead of computing the projection on the host.
    #[allow(clippy::too_many_arguments)]
    fn dequant_nf4(
        &self,
        device: Device,
        payload: &[u8],
        scales: &[f32],
        rows: usize,
        cols: usize,
        group_size: usize,
    ) -> Result<Arc<dyn DeviceBuffer>>;

    /// Fused AdamW: returns the updated parameter buffer; `m`/`v` are
    /// updated in place.
    #[allow(clippy::too_many_arguments)]
    fn adamw(
        &self,
        p: &DeviceView<'_>,
        g: &DeviceView<'_>,
        m: &dyn DeviceBuffer,
        v: &dyn DeviceBuffer,
        hp: &AdamwParams,
        n: usize,
    ) -> Result<Arc<dyn DeviceBuffer>>;
}

static BACKEND: OnceLock<Arc<dyn DeviceBackend>> = OnceLock::new();

/// Install the process-wide GPU backend (idempotent; the first install
/// wins). Called by `t4_kernels::install_gpu_backend()`.
pub fn set_device_backend(backend: Arc<dyn DeviceBackend>) -> Result<()> {
    BACKEND
        .set(backend)
        .map_err(|_| Error::InvalidArgument("a GPU backend is already installed".into()))
}

/// The installed backend, or an explicit error naming the missing install.
pub fn device_backend() -> Result<&'static Arc<dyn DeviceBackend>> {
    BACKEND.get().ok_or_else(|| {
        Error::NotImplemented(
            "no GPU backend is installed in this process: call \
             `t4_kernels::install_gpu_backend()` before moving tensors to \
             Device::Cuda (the CPU engine needs no backend)"
                .into(),
        )
    })
}

/// True when a GPU backend has been installed.
pub fn device_backend_installed() -> bool {
    BACKEND.get().is_some()
}

/// Device agreement guard for every dispatched op.
pub(crate) fn require_same_device(a: Device, b: Device, what: &str) -> Result<()> {
    if a == b {
        Ok(())
    } else {
        Err(Error::InvalidArgument(format!(
            "{what}: operands live on different devices ({a} vs {b}); move them with \
             Tensor::to_device first"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_backend_is_an_explicit_error() {
        if device_backend_installed() {
            return; // another test installed it; the message is covered there
        }
        let err = match device_backend() {
            Ok(_) => panic!("a backend was installed unexpectedly"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(msg.contains("install_gpu_backend"), "{msg}");
        assert!(!device_backend_installed());
    }

    #[test]
    fn device_guard_names_both_devices() {
        let err = require_same_device(Device::Cpu, Device::Cuda { index: 0 }, "add").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("cpu") && msg.contains("cuda:0"), "{msg}");
        assert!(require_same_device(Device::Cpu, Device::Cpu, "add").is_ok());
    }

    static FAKE: FakeBuffer = FakeBuffer;

    #[test]
    fn contiguous_view_detection() {
        let dims = [2usize, 3];
        let strides = [3usize, 1];
        // A fake buffer is not needed: is_contiguous only reads layout.
        let v = DeviceView {
            buf: &FAKE,
            offset: 0,
            dims: &dims,
            strides: &strides,
        };
        assert!(v.is_contiguous());
        let v_off = DeviceView {
            buf: &FAKE,
            offset: 2,
            dims: &dims,
            strides: &strides,
        };
        assert!(!v_off.is_contiguous());
        let t_strides = [1usize, 3];
        let v_t = DeviceView {
            buf: &FAKE,
            offset: 0,
            dims: &dims,
            strides: &t_strides,
        };
        assert!(!v_t.is_contiguous());
    }

    struct FakeBuffer;

    impl DeviceBuffer for FakeBuffer {
        fn len(&self) -> usize {
            0
        }
        fn dtype(&self) -> DType {
            DType::F32
        }
        fn device(&self) -> Device {
            Device::Cuda { index: 0 }
        }
        fn download_f32(&self) -> Result<Vec<f32>> {
            Ok(Vec::new())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }
}
