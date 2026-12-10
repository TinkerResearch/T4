//! The CUDA implementation of `t4_tensor::DeviceBackend` (Phase 23).
//!
//! This is the engine behind device-resident tensors: `t4-tensor` owns the
//! trait and the dispatch, this module owns the buffers and the launches.
//! Install it once with [`install_gpu_backend`]; from then on
//! `Tensor::to_device(Device::Cuda { .. })` produces real device storage
//! and every dispatched op runs a kernel.
//!
//! Honesty rules inherited from the kernel layer:
//!
//! * without the `cuda-kernels` feature (or without a driver) the launches
//!   return `NotImplemented` / the driver error — never a CPU result;
//! * there is no host fallback anywhere in this file: every op either
//!   launches a kernel or fails;
//! * only F32 buffers exist here (the tensor layer rejects other dtypes
//!   before they reach the backend).

use std::any::Any;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use t4_core::{DType, Device, Error, Result};
use t4_cuda::{CudaBuffer, CudaContext};
use t4_tensor::{
    AdamwParams, BinaryOp, DeviceBackend, DeviceBuffer, DeviceView, ReduceOp, UnaryOp,
};

use crate::ffi_phase23::T4Broadcast;

/// A device buffer as `t4-tensor` sees it.
pub struct GpuBuffer {
    buf: CudaBuffer,
}

impl std::fmt::Debug for GpuBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "GpuBuffer({:?}, {} f32)",
            self.buf.device(),
            self.buf.len_bytes() / 4
        )
    }
}

impl DeviceBuffer for GpuBuffer {
    fn len(&self) -> usize {
        self.buf.len_bytes() / 4
    }

    fn dtype(&self) -> DType {
        DType::F32
    }

    fn device(&self) -> Device {
        self.buf.device()
    }

    fn download_f32(&self) -> Result<Vec<f32>> {
        let n = self.len();
        let mut bytes = vec![0u8; n * 4];
        self.buf.copy_to_host(&mut bytes)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// The CUDA backend (one lazily created context per device index).
pub struct GpuBackend {
    contexts: Mutex<HashMap<usize, Arc<CudaContext>>>,
}

impl Default for GpuBackend {
    fn default() -> Self {
        GpuBackend::new()
    }
}

fn op_code(op: BinaryOp) -> i32 {
    match op {
        BinaryOp::Add => 0,
        BinaryOp::Sub => 1,
        BinaryOp::Mul => 2,
        BinaryOp::Div => 3,
    }
}

fn unary_code(op: UnaryOp) -> i32 {
    match op {
        UnaryOp::Neg => 0,
        UnaryOp::Abs => 1,
        UnaryOp::Exp => 2,
        UnaryOp::Log => 3,
        UnaryOp::Sqrt => 4,
        UnaryOp::Tanh => 5,
        UnaryOp::Sigmoid => 6,
        UnaryOp::Silu => 7,
        UnaryOp::GeluNew => 8,
        UnaryOp::AddScalar => 9,
        UnaryOp::SubScalar => 10,
        UnaryOp::RsubScalar => 11,
        UnaryOp::MulScalar => 12,
        UnaryOp::DivScalar => 13,
        UnaryOp::Clamp => 14,
        UnaryOp::LogSigmoid => 15,
    }
}

fn reduce_code(op: ReduceOp) -> i32 {
    match op {
        ReduceOp::Sum => 0,
        ReduceOp::Mean => 1,
        ReduceOp::Max => 2,
        ReduceOp::Min => 3,
    }
}

fn numel(dims: &[usize]) -> usize {
    dims.iter().product::<usize>().max(1)
}

fn product(dims: &[usize]) -> usize {
    dims.iter().product::<usize>()
}

/// Downcast a `DeviceBuffer` to this backend's concrete type.
fn as_gpu<'a>(buf: &'a dyn DeviceBuffer, what: &str) -> Result<&'a GpuBuffer> {
    buf.as_any().downcast_ref::<GpuBuffer>().ok_or_else(|| {
        Error::InvalidArgument(format!(
            "{what}: the buffer was not allocated by the CUDA backend (mixed backends are \
             not supported in one process)"
        ))
    })
}

impl GpuBackend {
    /// An empty backend (contexts are created on first use).
    pub fn new() -> GpuBackend {
        GpuBackend {
            contexts: Mutex::new(HashMap::new()),
        }
    }

    fn ctx(&self, device: Device) -> Result<Arc<CudaContext>> {
        let index = device
            .cuda_index()
            .ok_or_else(|| Error::InvalidArgument(format!("{device} is not a CUDA device")))?;
        let mut map = self
            .contexts
            .lock()
            .map_err(|_| Error::Cuda("GPU backend context table is poisoned".into()))?;
        if let Some(c) = map.get(&index) {
            return Ok(Arc::clone(c));
        }
        let c = Arc::new(CudaContext::new(index)?);
        map.insert(index, Arc::clone(&c));
        Ok(c)
    }

    fn alloc(&self, device: Device, elems: usize, zero: bool) -> Result<Arc<dyn DeviceBuffer>> {
        let ctx = self.ctx(device)?;
        let buf = CudaBuffer::alloc(&ctx, elems.max(1) * 4)?;
        if zero {
            buf.fill_f32(0.0)?;
        }
        Ok(Arc::new(GpuBuffer { buf }))
    }

    fn upload_i64(&self, device: Device, values: &[i64]) -> Result<Arc<dyn DeviceBuffer>> {
        let ctx = self.ctx(device)?;
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buf = CudaBuffer::alloc(&ctx, bytes.len().max(8))?;
        if !bytes.is_empty() {
            buf.copy_from_host(&bytes)?;
        }
        Ok(Arc::new(GpuBuffer { buf }))
    }

    /// A contiguous, zero-offset handle over `view`'s data (a shared
    /// allocation view when the layout already qualifies, a copy when it
    /// does not) — the form every launch wrapper takes.
    fn view_buffer(&self, view: &DeviceView<'_>, what: &str) -> Result<CudaBuffer> {
        let g = as_gpu(view.buf, what)?;
        if view.offset == 0 && view.is_contiguous() {
            return g.buf.sub(0, g.buf.len_bytes());
        }
        let copied = self.copy(view, view.dims)?;
        let g2 = as_gpu(copied.as_ref(), what)?;
        g2.buf.sub(0, g2.buf.len_bytes())
    }
}

impl DeviceBackend for GpuBackend {
    fn name(&self) -> &'static str {
        "t4-cuda"
    }

    fn is_available(&self, device: Device) -> bool {
        self.ctx(device).is_ok()
    }

    fn alloc_f32(&self, device: Device, elems: usize) -> Result<Arc<dyn DeviceBuffer>> {
        self.alloc(device, elems, true)
    }

    fn upload_f32(&self, device: Device, data: &[f32]) -> Result<Arc<dyn DeviceBuffer>> {
        let ctx = self.ctx(device)?;
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        let buf = CudaBuffer::alloc(&ctx, bytes.len().max(4))?;
        buf.copy_from_host(bytes)?;
        Ok(Arc::new(GpuBuffer { buf }))
    }

    fn fill_f32(&self, buf: &dyn DeviceBuffer, value: f32) -> Result<()> {
        as_gpu(buf, "fill_f32")?.buf.fill_f32(value)
    }

    fn binary(
        &self,
        op: BinaryOp,
        a: &DeviceView<'_>,
        b: &DeviceView<'_>,
        out_dims: &[usize],
    ) -> Result<Arc<dyn DeviceBuffer>> {
        let device = a.buf.device();
        let n = numel(out_dims);
        let out = self.alloc(device, n, false)?;
        let a_g = as_gpu(a.buf, "binary")?;
        let b_g = as_gpu(b.buf, "binary")?;
        let out_g = as_gpu(out.as_ref(), "binary")?;
        let ix = T4Broadcast::new(out_dims, a.strides, b.strides)?.with_offsets(a.offset, b.offset);
        crate::ew_binary_f32(&a_g.buf, &b_g.buf, &out_g.buf, n, &ix, op_code(op))?;
        Ok(out)
    }

    fn unary(
        &self,
        op: UnaryOp,
        a: &DeviceView<'_>,
        scalar: f64,
        lo: f64,
        hi: f64,
    ) -> Result<Arc<dyn DeviceBuffer>> {
        let device = a.buf.device();
        let n = numel(a.dims);
        let out = self.alloc(device, n, false)?;
        let a_g = as_gpu(a.buf, "unary")?;
        let out_g = as_gpu(out.as_ref(), "unary")?;
        let ix = T4Broadcast::new(a.dims, a.strides, &[])?.with_offsets(a.offset, 0);
        crate::ew_unary_f32(
            &a_g.buf,
            &out_g.buf,
            n,
            &ix,
            unary_code(op),
            scalar as f32,
            lo as f32,
            hi as f32,
        )?;
        Ok(out)
    }

    fn copy(&self, a: &DeviceView<'_>, out_dims: &[usize]) -> Result<Arc<dyn DeviceBuffer>> {
        let device = a.buf.device();
        let n = numel(out_dims);
        let out = self.alloc(device, n, false)?;
        let a_g = as_gpu(a.buf, "copy")?;
        let out_g = as_gpu(out.as_ref(), "copy")?;
        let ix = T4Broadcast::new(out_dims, a.strides, &[])?.with_offsets(a.offset, 0);
        crate::copy_strided_f32(&a_g.buf, &out_g.buf, n, &ix)?;
        Ok(out)
    }

    fn reduce(
        &self,
        op: ReduceOp,
        a: &DeviceView<'_>,
        axis: Option<usize>,
    ) -> Result<Arc<dyn DeviceBuffer>> {
        let device = a.buf.device();
        let src = self.view_buffer(a, "reduce")?;
        match axis {
            None => {
                let out = self.alloc(device, 1, false)?;
                let out_g = as_gpu(out.as_ref(), "reduce")?;
                // Identity element for the atomics.
                let identity = match op {
                    ReduceOp::Max => f32::NEG_INFINITY,
                    ReduceOp::Min => f32::INFINITY,
                    _ => 0.0,
                };
                out_g.buf.fill_f32(identity)?;
                let n = numel(a.dims);
                crate::reduce_all_f32(&src, &out_g.buf, n, reduce_code(op))?;
                if op == ReduceOp::Mean {
                    let view = DeviceView::new(out.as_ref(), 0, &[1], &[1]);
                    return self.unary(UnaryOp::DivScalar, &view, n as f64, 0.0, 0.0);
                }
                Ok(out)
            }
            Some(axis) => {
                let dims = a.dims;
                let outer = product(&dims[..axis]);
                let mid = dims[axis];
                let inner = product(&dims[axis + 1..]);
                let out = self.alloc(device, outer * inner, false)?;
                let out_g = as_gpu(out.as_ref(), "reduce")?;
                crate::reduce_axis_f32(&src, &out_g.buf, outer, mid, inner, reduce_code(op))?;
                Ok(out)
            }
        }
    }

    fn matmul(
        &self,
        a: &DeviceView<'_>,
        b: &DeviceView<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Arc<dyn DeviceBuffer>> {
        let device = a.buf.device();
        let a_buf = self.view_buffer(a, "matmul")?;
        let b_buf = self.view_buffer(b, "matmul")?;
        let out = self.alloc(device, m * n, false)?;
        let out_g = as_gpu(out.as_ref(), "matmul")?;
        crate::matmul_f32(&a_buf, &b_buf, &out_g.buf, m, k, n)?;
        Ok(out)
    }

    fn batched_matmul(
        &self,
        a: &DeviceView<'_>,
        b: &DeviceView<'_>,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Arc<dyn DeviceBuffer>> {
        let device = a.buf.device();
        let a_buf = self.view_buffer(a, "batched_matmul")?;
        let b_buf = self.view_buffer(b, "batched_matmul")?;
        let out = self.alloc(device, batch * m * n, false)?;
        let out_g = as_gpu(out.as_ref(), "batched_matmul")?;
        // One GEMM per batch element; the slices are allocation views, so
        // no data moves between launches.
        for i in 0..batch {
            let a_slice = a_buf.sub(i * m * k * 4, m * k * 4)?;
            let b_slice = b_buf.sub(i * k * n * 4, k * n * 4)?;
            let c_slice = out_g.buf.sub(i * m * n * 4, m * n * 4)?;
            crate::matmul_f32(&a_slice, &b_slice, &c_slice, m, k, n)?;
        }
        Ok(out)
    }

    fn softmax(
        &self,
        a: &DeviceView<'_>,
        rows: usize,
        dim: usize,
    ) -> Result<Arc<dyn DeviceBuffer>> {
        let device = a.buf.device();
        let src = self.view_buffer(a, "softmax")?;
        let out = self.alloc(device, rows * dim, false)?;
        let out_g = as_gpu(out.as_ref(), "softmax")?;
        crate::softmax_f32(&src, &out_g.buf, rows, dim)?;
        Ok(out)
    }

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
    ) -> Result<Arc<dyn DeviceBuffer>> {
        let device = a.buf.device();
        let src = self.view_buffer(a, "rope")?;
        let pos_values: Vec<i64> = if positions.len() == batch * seq {
            positions.to_vec()
        } else if positions.len() == seq {
            (0..batch).flat_map(|_| positions.iter().copied()).collect()
        } else {
            return Err(Error::InvalidArgument(format!(
                "rope: expected {seq} or {} positions, got {}",
                batch * seq,
                positions.len()
            )));
        };
        let pos = self.upload_i64(device, &pos_values)?;
        let pos_g = as_gpu(pos.as_ref(), "rope")?;
        let out = self.alloc(device, batch * heads * seq * dim, false)?;
        let out_g = as_gpu(out.as_ref(), "rope")?;
        crate::rope_pos_f32(
            &src,
            &out_g.buf,
            &pos_g.buf,
            batch,
            heads,
            seq,
            dim,
            theta as f32,
        )?;
        Ok(out)
    }

    fn tile_axis(
        &self,
        a: &DeviceView<'_>,
        axis: usize,
        times: usize,
    ) -> Result<Arc<dyn DeviceBuffer>> {
        let device = a.buf.device();
        let src = self.view_buffer(a, "tile_axis")?;
        let dims = a.dims;
        let outer = product(&dims[..axis]);
        let dim = dims[axis];
        let inner = product(&dims[axis + 1..]);
        let out = self.alloc(device, outer * dim * times * inner, false)?;
        let out_g = as_gpu(out.as_ref(), "tile_axis")?;
        crate::tile_axis_f32(&src, &out_g.buf, outer, dim, inner, times)?;
        Ok(out)
    }

    fn gather_rows(
        &self,
        w: &DeviceView<'_>,
        ids: &[i64],
        dim: usize,
    ) -> Result<Arc<dyn DeviceBuffer>> {
        let device = w.buf.device();
        let src = self.view_buffer(w, "gather_rows")?;
        let ids_buf = self.upload_i64(device, ids)?;
        let ids_g = as_gpu(ids_buf.as_ref(), "gather_rows")?;
        let out = self.alloc(device, ids.len() * dim, false)?;
        let out_g = as_gpu(out.as_ref(), "gather_rows")?;
        crate::gather_rows_f32(&src, &ids_g.buf, &out_g.buf, ids.len(), dim)?;
        Ok(out)
    }

    fn scatter_add_rows(
        &self,
        g: &DeviceView<'_>,
        ids: &[i64],
        vocab: usize,
        dim: usize,
    ) -> Result<Arc<dyn DeviceBuffer>> {
        let device = g.buf.device();
        let src = self.view_buffer(g, "scatter_add_rows")?;
        let ids_buf = self.upload_i64(device, ids)?;
        let ids_g = as_gpu(ids_buf.as_ref(), "scatter_add_rows")?;
        let out = self.alloc(device, vocab * dim, true)?;
        let out_g = as_gpu(out.as_ref(), "scatter_add_rows")?;
        crate::scatter_add_rows_f32(&out_g.buf, &ids_g.buf, &src, ids.len(), dim)?;
        Ok(out)
    }

    fn cross_entropy(
        &self,
        logits: &DeviceView<'_>,
        targets: &[i64],
        rows: usize,
        vocab: usize,
        ignore: Option<i64>,
    ) -> Result<(Arc<dyn DeviceBuffer>, usize)> {
        let device = logits.buf.device();
        let src = self.view_buffer(logits, "cross_entropy")?;
        let tbuf = self.upload_i64(device, targets)?;
        let t_g = as_gpu(tbuf.as_ref(), "cross_entropy")?;
        let out = self.alloc(device, rows, false)?;
        let out_g = as_gpu(out.as_ref(), "cross_entropy")?;
        let kept = targets.iter().filter(|&&t| Some(t) != ignore).count();
        crate::cross_entropy_f32(&src, &t_g.buf, &out_g.buf, rows, vocab, ignore)?;
        Ok((out, kept))
    }

    fn cross_entropy_backward(
        &self,
        logits: &DeviceView<'_>,
        targets: &[i64],
        rows: usize,
        vocab: usize,
        ignore: Option<i64>,
        scale: f64,
    ) -> Result<Arc<dyn DeviceBuffer>> {
        let device = logits.buf.device();
        let src = self.view_buffer(logits, "cross_entropy_backward")?;
        let tbuf = self.upload_i64(device, targets)?;
        let t_g = as_gpu(tbuf.as_ref(), "cross_entropy_backward")?;
        let out = self.alloc(device, rows * vocab, false)?;
        let out_g = as_gpu(out.as_ref(), "cross_entropy_backward")?;
        crate::cross_entropy_bwd_f32(
            &src,
            &t_g.buf,
            &out_g.buf,
            rows,
            vocab,
            ignore,
            scale as f32,
        )?;
        Ok(out)
    }

    fn dropout(&self, a: &DeviceView<'_>, p: f64, seed: u64) -> Result<Arc<dyn DeviceBuffer>> {
        let device = a.buf.device();
        let n = numel(a.dims);
        let out = self.alloc(device, n, false)?;
        let out_g = as_gpu(out.as_ref(), "dropout")?;
        crate::dropout_mask_f32(&out_g.buf, n, seed, p as f32)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn dequant_nf4(
        &self,
        device: Device,
        payload: &[u8],
        scales: &[f32],
        rows: usize,
        cols: usize,
        group_size: usize,
    ) -> Result<Arc<dyn DeviceBuffer>> {
        let ctx = self.ctx(device)?;
        let payload_buf = CudaBuffer::alloc(&ctx, payload.len().max(4))?;
        payload_buf.copy_from_host(payload)?;
        let scale_bytes = unsafe {
            std::slice::from_raw_parts(scales.as_ptr() as *const u8, std::mem::size_of_val(scales))
        };
        let scales_buf = CudaBuffer::alloc(&ctx, scale_bytes.len().max(4))?;
        scales_buf.copy_from_host(scale_bytes)?;
        let out = self.alloc(device, rows * cols, false)?;
        let out_g = as_gpu(out.as_ref(), "dequant_nf4")?;
        crate::dequant_nf4_f32(
            &payload_buf,
            &scales_buf,
            &out_g.buf,
            rows,
            cols,
            group_size,
        )?;
        Ok(out)
    }

    fn adamw(
        &self,
        p: &DeviceView<'_>,
        g: &DeviceView<'_>,
        m: &dyn DeviceBuffer,
        v: &dyn DeviceBuffer,
        hp: &AdamwParams,
        n: usize,
    ) -> Result<Arc<dyn DeviceBuffer>> {
        let device = p.buf.device();
        let p_buf = self.view_buffer(p, "adamw")?;
        let g_buf = self.view_buffer(g, "adamw")?;
        let m_g = as_gpu(m, "adamw")?;
        let v_g = as_gpu(v, "adamw")?;
        // Copy the parameter so the update stays functional (the caller
        // installs the returned buffer as the new parameter data).
        let out = self.alloc(device, n, false)?;
        let out_g = as_gpu(out.as_ref(), "adamw")?;
        out_g.buf.copy_from_device(&p_buf)?;
        crate::adamw_f32(
            &out_g.buf,
            &g_buf,
            &m_g.buf,
            &v_g.buf,
            hp.lr,
            hp.beta1,
            hp.beta2,
            hp.eps,
            hp.weight_decay,
            hp.step,
            n,
        )?;
        Ok(out)
    }
}

static INSTALL: OnceLock<()> = OnceLock::new();

/// Install the CUDA backend into the tensor engine (idempotent).
///
/// Call this once before moving tensors to `Device::Cuda`. On a machine
/// without a driver the install itself succeeds (contexts are created
/// lazily); the first device operation then reports the driver error.
pub fn install_gpu_backend() -> Result<()> {
    if INSTALL.get().is_some() {
        return Ok(());
    }
    match t4_tensor::set_device_backend(Arc::new(GpuBackend::new())) {
        Ok(()) => {
            let _ = INSTALL.set(());
            Ok(())
        }
        Err(e) => {
            if t4_tensor::device_backend_installed() {
                let _ = INSTALL.set(());
                Ok(())
            } else {
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn op_codes_are_stable() {
        assert_eq!(op_code(BinaryOp::Add), 0);
        assert_eq!(op_code(BinaryOp::Div), 3);
        assert_eq!(unary_code(UnaryOp::Neg), 0);
        assert_eq!(unary_code(UnaryOp::LogSigmoid), 15);
        assert_eq!(reduce_code(ReduceOp::Sum), 0);
        assert_eq!(reduce_code(ReduceOp::Min), 3);
    }

    #[test]
    fn install_is_idempotent() {
        install_gpu_backend().unwrap();
        install_gpu_backend().unwrap();
        assert!(t4_tensor::device_backend_installed());
    }

    #[test]
    fn foreign_buffers_are_rejected() {
        struct Foreign;
        impl DeviceBuffer for Foreign {
            fn len(&self) -> usize {
                1
            }
            fn dtype(&self) -> DType {
                DType::F32
            }
            fn device(&self) -> Device {
                Device::Cuda { index: 0 }
            }
            fn download_f32(&self) -> Result<Vec<f32>> {
                Ok(vec![0.0])
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
        }
        let err = as_gpu(&Foreign, "test").unwrap_err();
        assert!(err
            .to_string()
            .contains("not allocated by the CUDA backend"));
    }
}
