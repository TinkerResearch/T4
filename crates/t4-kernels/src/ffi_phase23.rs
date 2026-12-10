//! Phase 23 launch wrappers: the kernels the device tensor engine needs.
//!
//! Same contract as the Phase 3-8 wrappers in `lib.rs`: without the
//! `cuda-kernels` feature every function returns the honest
//! `NotImplemented` error with the rebuild instructions; with it they call
//! the compiled library and synchronize so launch errors surface at the
//! call site.

use t4_core::Result;

/// Maximum tensor rank the strided elementwise/copy kernels accept.
pub const MAX_RANK: usize = 8;

/// Broadcast descriptor shared with `kernels/common/elementwise.cu`
/// (identical `repr(C)` layout).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct T4Broadcast {
    pub ndim: i32,
    pub shape: [i64; MAX_RANK],
    pub a_stride: [i64; MAX_RANK],
    pub b_stride: [i64; MAX_RANK],
    pub a_offset: i64,
    pub b_offset: i64,
}

impl T4Broadcast {
    /// Build a descriptor from the output shape and per-operand strides.
    pub fn new(shape: &[usize], a_stride: &[usize], b_stride: &[usize]) -> Result<T4Broadcast> {
        if shape.len() > MAX_RANK {
            return Err(t4_core::Error::InvalidArgument(format!(
                "device kernel supports at most {MAX_RANK} dims, got {}",
                shape.len()
            )));
        }
        let mut ix = T4Broadcast {
            ndim: shape.len() as i32,
            shape: [1; MAX_RANK],
            a_stride: [0; MAX_RANK],
            b_stride: [0; MAX_RANK],
            a_offset: 0,
            b_offset: 0,
        };
        for (i, &d) in shape.iter().enumerate() {
            ix.shape[i] = d as i64;
        }
        for (i, &s) in a_stride.iter().enumerate().take(MAX_RANK) {
            ix.a_stride[i] = s as i64;
        }
        for (i, &s) in b_stride.iter().enumerate().take(MAX_RANK) {
            ix.b_stride[i] = s as i64;
        }
        Ok(ix)
    }

    /// Set the operands' view offsets (element units).
    pub fn with_offsets(mut self, a_offset: usize, b_offset: usize) -> T4Broadcast {
        self.a_offset = a_offset as i64;
        self.b_offset = b_offset as i64;
        self
    }
}

#[cfg(feature = "cuda-kernels")]
mod imp {
    use t4_core::{Error, Result};
    use t4_cuda::CudaBuffer;

    use super::T4Broadcast;

    extern "C" {
        fn t4_ew_binary_f32(
            a: *const f32,
            b: *const f32,
            out: *mut f32,
            n: i64,
            ix: T4Broadcast,
            op: i32,
            stream: usize,
        );
        fn t4_ew_unary_f32(
            x: *const f32,
            out: *mut f32,
            n: i64,
            ix: T4Broadcast,
            op: i32,
            s: f32,
            lo: f32,
            hi: f32,
            stream: usize,
        );
        fn t4_copy_strided_f32(
            x: *const f32,
            out: *mut f32,
            n: i64,
            ix: T4Broadcast,
            stream: usize,
        );
        fn t4_dropout_f32(out: *mut f32, n: i64, seed: u64, p: f32, stream: usize);
        fn t4_reduce_axis_f32(
            x: *const f32,
            out: *mut f32,
            outer: i64,
            mid: i64,
            inner: i64,
            op: i32,
            stream: usize,
        );
        fn t4_reduce_all_f32(x: *const f32, out: *mut f32, n: i64, op: i32, stream: usize);
        fn t4_gather_rows_f32(
            w: *const f32,
            ids: *const i64,
            out: *mut f32,
            rows: i64,
            dim: i64,
            stream: usize,
        );
        fn t4_scatter_add_rows_f32(
            dw: *mut f32,
            ids: *const i64,
            g: *const f32,
            rows: i64,
            dim: i64,
            stream: usize,
        );
        fn t4_tile_axis_f32(
            x: *const f32,
            out: *mut f32,
            outer: i64,
            dim: i64,
            inner: i64,
            times: i64,
            stream: usize,
        );
        fn t4_rope_pos_f32(
            x: *const f32,
            out: *mut f32,
            pos: *const i64,
            batch: i64,
            heads: i64,
            seq: i64,
            dim: i64,
            theta: f32,
            stream: usize,
        );
        fn t4_cross_entropy_f32(
            logits: *const f32,
            targets: *const i64,
            out: *mut f32,
            rows: i64,
            vocab: i64,
            has_ignore: i32,
            ignore: i64,
            stream: usize,
        );
        fn t4_cross_entropy_bwd_f32(
            logits: *const f32,
            targets: *const i64,
            dlogits: *mut f32,
            rows: i64,
            vocab: i64,
            has_ignore: i32,
            ignore: i64,
            scale: f32,
            stream: usize,
        );
    }

    fn need_f32(name: &str, buf: &CudaBuffer, elems: usize) -> Result<()> {
        if buf.len_bytes() < elems.saturating_mul(4) {
            return Err(Error::InvalidArgument(format!(
                "{name}: buffer holds {} bytes, needs {} f32 elements",
                buf.len_bytes(),
                elems
            )));
        }
        Ok(())
    }

    fn need_i64(name: &str, buf: &CudaBuffer, elems: usize) -> Result<()> {
        if buf.len_bytes() < elems.saturating_mul(8) {
            return Err(Error::InvalidArgument(format!(
                "{name}: id buffer holds {} bytes, needs {elems} i64 entries",
                buf.len_bytes()
            )));
        }
        Ok(())
    }

    fn product(dims: &[usize]) -> usize {
        dims.iter().product::<usize>().max(1)
    }

    pub fn ew_binary_f32(
        a: &CudaBuffer,
        b: &CudaBuffer,
        out: &CudaBuffer,
        n: usize,
        ix: &T4Broadcast,
        op: i32,
    ) -> Result<()> {
        need_f32("ew_binary_f32", a, 1)?;
        need_f32("ew_binary_f32", b, 1)?;
        need_f32("ew_binary_f32", out, n)?;
        unsafe {
            t4_ew_binary_f32(
                a.ptr() as *const f32,
                b.ptr() as *const f32,
                out.ptr() as *mut f32,
                n as i64,
                *ix,
                op,
                0,
            );
        }
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ew_unary_f32(
        x: &CudaBuffer,
        out: &CudaBuffer,
        n: usize,
        ix: &T4Broadcast,
        op: i32,
        scalar: f32,
        lo: f32,
        hi: f32,
    ) -> Result<()> {
        need_f32("ew_unary_f32", x, 1)?;
        need_f32("ew_unary_f32", out, n)?;
        unsafe {
            t4_ew_unary_f32(
                x.ptr() as *const f32,
                out.ptr() as *mut f32,
                n as i64,
                *ix,
                op,
                scalar,
                lo,
                hi,
                0,
            );
        }
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    pub fn copy_strided_f32(
        x: &CudaBuffer,
        out: &CudaBuffer,
        n: usize,
        ix: &T4Broadcast,
    ) -> Result<()> {
        need_f32("copy_strided_f32", out, n)?;
        unsafe {
            t4_copy_strided_f32(
                x.ptr() as *const f32,
                out.ptr() as *mut f32,
                n as i64,
                *ix,
                0,
            );
        }
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    pub fn dropout_mask_f32(out: &CudaBuffer, n: usize, seed: u64, p: f32) -> Result<()> {
        need_f32("dropout_f32", out, n)?;
        unsafe {
            t4_dropout_f32(out.ptr() as *mut f32, n as i64, seed, p, 0);
        }
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    pub fn reduce_axis_f32(
        x: &CudaBuffer,
        out: &CudaBuffer,
        outer: usize,
        mid: usize,
        inner: usize,
        op: i32,
    ) -> Result<()> {
        need_f32("reduce_axis_f32", x, outer * mid * inner)?;
        need_f32("reduce_axis_f32", out, outer * inner)?;
        unsafe {
            t4_reduce_axis_f32(
                x.ptr() as *const f32,
                out.ptr() as *mut f32,
                outer as i64,
                mid as i64,
                inner as i64,
                op,
                0,
            );
        }
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    pub fn reduce_all_f32(x: &CudaBuffer, out: &CudaBuffer, n: usize, op: i32) -> Result<()> {
        need_f32("reduce_all_f32", x, n)?;
        need_f32("reduce_all_f32", out, 1)?;
        unsafe {
            t4_reduce_all_f32(
                x.ptr() as *const f32,
                out.ptr() as *mut f32,
                n as i64,
                op,
                0,
            );
        }
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    pub fn gather_rows_f32(
        w: &CudaBuffer,
        ids: &CudaBuffer,
        out: &CudaBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        need_i64("gather_rows_f32", ids, rows)?;
        need_f32("gather_rows_f32", out, rows * dim)?;
        unsafe {
            t4_gather_rows_f32(
                w.ptr() as *const f32,
                ids.ptr() as *const i64,
                out.ptr() as *mut f32,
                rows as i64,
                dim as i64,
                0,
            );
        }
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    pub fn scatter_add_rows_f32(
        dw: &CudaBuffer,
        ids: &CudaBuffer,
        g: &CudaBuffer,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        need_i64("scatter_add_rows_f32", ids, rows)?;
        need_f32("scatter_add_rows_f32", g, rows * dim)?;
        unsafe {
            t4_scatter_add_rows_f32(
                dw.ptr() as *mut f32,
                ids.ptr() as *const i64,
                g.ptr() as *const f32,
                rows as i64,
                dim as i64,
                0,
            );
        }
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    pub fn tile_axis_f32(
        x: &CudaBuffer,
        out: &CudaBuffer,
        outer: usize,
        dim: usize,
        inner: usize,
        times: usize,
    ) -> Result<()> {
        need_f32("tile_axis_f32", x, outer * dim * inner)?;
        need_f32("tile_axis_f32", out, outer * dim * times * inner)?;
        unsafe {
            t4_tile_axis_f32(
                x.ptr() as *const f32,
                out.ptr() as *mut f32,
                outer as i64,
                dim as i64,
                inner as i64,
                times as i64,
                0,
            );
        }
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_pos_f32(
        x: &CudaBuffer,
        out: &CudaBuffer,
        pos: &CudaBuffer,
        batch: usize,
        heads: usize,
        seq: usize,
        dim: usize,
        theta: f32,
    ) -> Result<()> {
        need_i64("rope_pos_f32", pos, batch * seq)?;
        need_f32("rope_pos_f32", x, batch * heads * seq * dim)?;
        need_f32("rope_pos_f32", out, batch * heads * seq * dim)?;
        unsafe {
            t4_rope_pos_f32(
                x.ptr() as *const f32,
                out.ptr() as *mut f32,
                pos.ptr() as *const i64,
                batch as i64,
                heads as i64,
                seq as i64,
                dim as i64,
                theta,
                0,
            );
        }
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_f32(
        logits: &CudaBuffer,
        targets: &CudaBuffer,
        out: &CudaBuffer,
        rows: usize,
        vocab: usize,
        ignore: Option<i64>,
    ) -> Result<()> {
        need_f32("cross_entropy_f32", logits, rows * vocab)?;
        need_i64("cross_entropy_f32", targets, rows)?;
        need_f32("cross_entropy_f32", out, rows)?;
        let (has_ignore, ignore) = match ignore {
            Some(i) => (1, i),
            None => (0, 0),
        };
        unsafe {
            t4_cross_entropy_f32(
                logits.ptr() as *const f32,
                targets.ptr() as *const i64,
                out.ptr() as *mut f32,
                rows as i64,
                vocab as i64,
                has_ignore,
                ignore,
                0,
            );
        }
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_bwd_f32(
        logits: &CudaBuffer,
        targets: &CudaBuffer,
        dlogits: &CudaBuffer,
        rows: usize,
        vocab: usize,
        ignore: Option<i64>,
        scale: f32,
    ) -> Result<()> {
        need_f32("cross_entropy_bwd_f32", logits, rows * vocab)?;
        need_i64("cross_entropy_bwd_f32", targets, rows)?;
        need_f32("cross_entropy_bwd_f32", dlogits, rows * vocab)?;
        let (has_ignore, ignore) = match ignore {
            Some(i) => (1, i),
            None => (0, 0),
        };
        unsafe {
            t4_cross_entropy_bwd_f32(
                logits.ptr() as *const f32,
                targets.ptr() as *const i64,
                dlogits.ptr() as *mut f32,
                rows as i64,
                vocab as i64,
                has_ignore,
                ignore,
                scale,
                0,
            );
        }
        t4_cuda::synchronize_current()?;
        Ok(())
    }

    #[allow(dead_code)]
    fn _unused(dims: &[usize]) -> usize {
        product(dims)
    }
}

#[cfg(not(feature = "cuda-kernels"))]
mod imp {
    use t4_core::{Error, Result};
    use t4_cuda::CudaBuffer;

    use super::T4Broadcast;

    fn not_compiled() -> Error {
        Error::NotImplemented(crate::NOT_COMPILED_MSG.into())
    }

    pub fn ew_binary_f32(
        _a: &CudaBuffer,
        _b: &CudaBuffer,
        _out: &CudaBuffer,
        _n: usize,
        _ix: &T4Broadcast,
        _op: i32,
    ) -> Result<()> {
        Err(not_compiled())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ew_unary_f32(
        _x: &CudaBuffer,
        _out: &CudaBuffer,
        _n: usize,
        _ix: &T4Broadcast,
        _op: i32,
        _scalar: f32,
        _lo: f32,
        _hi: f32,
    ) -> Result<()> {
        Err(not_compiled())
    }

    pub fn copy_strided_f32(
        _x: &CudaBuffer,
        _out: &CudaBuffer,
        _n: usize,
        _ix: &T4Broadcast,
    ) -> Result<()> {
        Err(not_compiled())
    }

    pub fn dropout_mask_f32(_out: &CudaBuffer, _n: usize, _seed: u64, _p: f32) -> Result<()> {
        Err(not_compiled())
    }

    pub fn reduce_axis_f32(
        _x: &CudaBuffer,
        _out: &CudaBuffer,
        _outer: usize,
        _mid: usize,
        _inner: usize,
        _op: i32,
    ) -> Result<()> {
        Err(not_compiled())
    }

    pub fn reduce_all_f32(_x: &CudaBuffer, _out: &CudaBuffer, _n: usize, _op: i32) -> Result<()> {
        Err(not_compiled())
    }

    pub fn gather_rows_f32(
        _w: &CudaBuffer,
        _ids: &CudaBuffer,
        _out: &CudaBuffer,
        _rows: usize,
        _dim: usize,
    ) -> Result<()> {
        Err(not_compiled())
    }

    pub fn scatter_add_rows_f32(
        _dw: &CudaBuffer,
        _ids: &CudaBuffer,
        _g: &CudaBuffer,
        _rows: usize,
        _dim: usize,
    ) -> Result<()> {
        Err(not_compiled())
    }

    pub fn tile_axis_f32(
        _x: &CudaBuffer,
        _out: &CudaBuffer,
        _outer: usize,
        _dim: usize,
        _inner: usize,
        _times: usize,
    ) -> Result<()> {
        Err(not_compiled())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_pos_f32(
        _x: &CudaBuffer,
        _out: &CudaBuffer,
        _pos: &CudaBuffer,
        _batch: usize,
        _heads: usize,
        _seq: usize,
        _dim: usize,
        _theta: f32,
    ) -> Result<()> {
        Err(not_compiled())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_f32(
        _logits: &CudaBuffer,
        _targets: &CudaBuffer,
        _out: &CudaBuffer,
        _rows: usize,
        _vocab: usize,
        _ignore: Option<i64>,
    ) -> Result<()> {
        Err(not_compiled())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_bwd_f32(
        _logits: &CudaBuffer,
        _targets: &CudaBuffer,
        _dlogits: &CudaBuffer,
        _rows: usize,
        _vocab: usize,
        _ignore: Option<i64>,
        _scale: f32,
    ) -> Result<()> {
        Err(not_compiled())
    }
}

pub use imp::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcast_descriptor_layout() {
        let ix = T4Broadcast::new(&[2, 3], &[3, 1], &[0, 1]).unwrap();
        assert_eq!(ix.ndim, 2);
        assert_eq!(&ix.shape[..2], &[2, 3]);
        assert_eq!(&ix.a_stride[..2], &[3, 1]);
        assert_eq!(&ix.b_stride[..2], &[0, 1]);
        // repr(C) size: 4 bytes ndim + padding + 3 * 8 * 8 bytes + 2 * 8.
        assert_eq!(std::mem::size_of::<T4Broadcast>(), 8 + 3 * 8 * 8 + 16);
    }

    #[test]
    fn rank_limit_is_explicit() {
        let err = T4Broadcast::new(&[1; MAX_RANK + 1], &[1], &[1]).unwrap_err();
        assert!(err.to_string().contains("at most"), "{err}");
    }
}
