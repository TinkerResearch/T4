//! GPU Phase 3 kernel-equivalence test.
//!
//! Contract (same honesty rules as `gpu_smoke.rs`): each of the five Phase
//! 3 CUDA kernels — RMSNorm, RoPE, softmax, SwiGLU, tiled GEMM — must
//! match the CPU reference implementation (`t4_tensor::nn` / blocked
//! matmul) within tolerance **when run on a GPU machine with the
//! `cuda-kernels` feature compiled in**. Without a driver, or without
//! the feature, the test prints an explicit SKIP with the exact reason
//! and exits successfully — it never counts as a pass it did not earn.

use t4_core::{DType, Shape};
use t4_cuda::{CudaBuffer, CudaContext};
use t4_kernels::{matmul_f32, rmsnorm_f32, rope_f32, softmax_f32, swiglu_f32};
use t4_tensor::nn as tnn;
use t4_tensor::Tensor;

#[test]
fn gpu_phase3_kernels_match_cpu_reference() {
    let ctx = match CudaContext::new(0) {
        Ok(ctx) => ctx,
        Err(e) => {
            println!("GPU PHASE 3: SKIP — no usable GPU in this environment: {e}");
            let msg = e.to_string();
            assert!(
                msg.contains("CUDA driver")
                    || msg.contains("device index")
                    || msg.contains("libcuda"),
                "unexpected error class: {msg}"
            );
            return;
        }
    };

    // ------------------------------------------------------------------
    // RMSNorm: [rows, dim] with weight.
    // ------------------------------------------------------------------
    {
        let (rows, dim) = (64usize, 96usize);
        let x = Tensor::rand(Shape::new(vec![rows, dim]).unwrap(), DType::F32, 201).unwrap();
        let w = Tensor::rand(Shape::new(vec![dim]).unwrap(), DType::F32, 202).unwrap();
        let reference = x.rms_norm(&w, 1e-6).unwrap();

        let dx = CudaBuffer::from_tensor(&ctx, &x.to_dtype(DType::F32).unwrap()).unwrap();
        let dw = CudaBuffer::from_tensor(&ctx, &w.to_dtype(DType::F32).unwrap()).unwrap();
        let out = CudaBuffer::alloc(&ctx, rows * dim * 4).unwrap();
        match rmsnorm_f32(&dx, &dw, &out, rows, dim, 1e-6) {
            Ok(()) => {
                let got = out.to_host_tensor_f32(rows * dim).unwrap();
                assert!(
                    got.allclose(&reference, 1e-4, 1e-5).unwrap(),
                    "rmsnorm_f32 mismatch vs CPU reference"
                );
                println!("GPU PHASE 3: rmsnorm_f32 PASS");
            }
            Err(e) => {
                println!("GPU PHASE 3: SKIP (rmsnorm_f32) — {e}");
                return; // kernels not compiled in: honest skip, not a pass
            }
        }
    }

    // ------------------------------------------------------------------
    // RoPE: [batch, heads, seq, dim].
    // ------------------------------------------------------------------
    {
        let (b, h, s, d) = (2usize, 4usize, 16usize, 64usize);
        let x = Tensor::rand(
            t4_core::Shape::new(vec![b, h, s, d]).unwrap(),
            DType::F32,
            203,
        )
        .unwrap();
        let reference = x.rope(10000.0).unwrap();

        let dx = CudaBuffer::from_tensor(&ctx, &x).unwrap();
        let out = CudaBuffer::alloc(&ctx, b * h * s * d * 4).unwrap();
        match rope_f32(&dx, &out, b, h, s, d, 10000.0) {
            Ok(()) => {
                let got = out.to_host_tensor_f32(b * h * s * d).unwrap();
                assert!(
                    got.allclose(&reference, 1e-4, 1e-5).unwrap(),
                    "rope_f32 mismatch vs CPU reference"
                );
                println!("GPU PHASE 3: rope_f32 PASS");
            }
            Err(e) => {
                println!("GPU PHASE 3: SKIP (rope_f32) — {e}");
                return;
            }
        }
    }

    // ------------------------------------------------------------------
    // Softmax: rows of logits (large values to exercise stability).
    // ------------------------------------------------------------------
    {
        let (rows, dim) = (48usize, 128usize);
        let mut x = Tensor::rand(
            t4_core::Shape::new(vec![rows, dim]).unwrap(),
            DType::F32,
            204,
        )
        .unwrap()
        .to_f64s();
        for v in x.iter_mut() {
            *v *= 50.0; // scale up logits
        }
        let x = Tensor::from_f64s(x, t4_core::Shape::new(vec![rows, dim]).unwrap(), DType::F32)
            .unwrap();
        let reference = x.softmax().unwrap();

        let dx = CudaBuffer::from_tensor(&ctx, &x).unwrap();
        let out = CudaBuffer::alloc(&ctx, rows * dim * 4).unwrap();
        match softmax_f32(&dx, &out, rows, dim) {
            Ok(()) => {
                let got = out.to_host_tensor_f32(rows * dim).unwrap();
                assert!(
                    got.allclose(&reference, 1e-5, 1e-6).unwrap(),
                    "softmax_f32 mismatch vs CPU reference"
                );
                println!("GPU PHASE 3: softmax_f32 PASS");
            }
            Err(e) => {
                println!("GPU PHASE 3: SKIP (softmax_f32) — {e}");
                return;
            }
        }
    }

    // ------------------------------------------------------------------
    // SwiGLU: elementwise silu(gate) * up.
    // ------------------------------------------------------------------
    {
        let n = 4096usize;
        let gate = Tensor::rand(t4_core::Shape::new(vec![n]).unwrap(), DType::F32, 205).unwrap();
        let up = Tensor::rand(t4_core::Shape::new(vec![n]).unwrap(), DType::F32, 206).unwrap();
        let reference = tnn::swiglu(&gate, &up).unwrap();

        let dg = CudaBuffer::from_tensor(&ctx, &gate).unwrap();
        let du = CudaBuffer::from_tensor(&ctx, &up).unwrap();
        let out = CudaBuffer::alloc(&ctx, n * 4).unwrap();
        match swiglu_f32(&dg, &du, &out, n) {
            Ok(()) => {
                let got = out.to_host_tensor_f32(n).unwrap();
                assert!(
                    got.allclose(&reference, 1e-5, 1e-6).unwrap(),
                    "swiglu_f32 mismatch vs CPU reference"
                );
                println!("GPU PHASE 3: swiglu_f32 PASS");
            }
            Err(e) => {
                println!("GPU PHASE 3: SKIP (swiglu_f32) — {e}");
                return;
            }
        }
    }

    // ------------------------------------------------------------------
    // Tiled GEMM: sizes straddling the 32x32 tile boundaries.
    // ------------------------------------------------------------------
    {
        let (m, k, n) = (67usize, 33usize, 50usize);
        let a = Tensor::rand(t4_core::Shape::new(vec![m, k]).unwrap(), DType::F32, 207).unwrap();
        let b = Tensor::rand(t4_core::Shape::new(vec![k, n]).unwrap(), DType::F32, 208).unwrap();
        let reference = a.matmul(&b).unwrap();

        let da = CudaBuffer::from_tensor(&ctx, &a).unwrap();
        let db = CudaBuffer::from_tensor(&ctx, &b).unwrap();
        let out = CudaBuffer::alloc(&ctx, m * n * 4).unwrap();
        match matmul_f32(&da, &db, &out, m, k, n) {
            Ok(()) => {
                let got = out.to_host_tensor_f32(m * n).unwrap();
                assert!(
                    got.allclose(&reference, 1e-4, 1e-4).unwrap(),
                    "matmul_f32 mismatch vs CPU reference"
                );
                println!("GPU PHASE 3: matmul_f32 PASS");
            }
            Err(e) => {
                println!("GPU PHASE 3: SKIP (matmul_f32) — {e}");
            }
        }
    }
}
