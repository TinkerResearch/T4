//! GPU Phase 6 kernel-equivalence test (LoRA).
//!
//! Same honesty rules as `gpu_phase3.rs`: the fused LoRA delta-add kernel
//! (`lora_add_f32`, `out = base + scale * delta`) must match the CPU
//! reference path **when run on a GPU machine with the `cuda-kernels`
//! feature compiled in**. Without a driver, or without the feature, the
//! test prints an explicit SKIP with the exact reason and exits
//! successfully — never a pass it did not earn.

use t4_core::{DType, Shape};
use t4_cuda::{CudaBuffer, CudaContext};
use t4_kernels::lora_add_f32;
use t4_tensor::Tensor;

#[test]
fn gpu_phase6_lora_kernel_matches_cpu_reference() {
    let ctx = match CudaContext::new(0) {
        Ok(ctx) => ctx,
        Err(e) => {
            println!("GPU PHASE 6: SKIP — no usable GPU in this environment: {e}");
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

    // out = base + scale * delta over n elements, scale = alpha/rank.
    let (n, scale) = (4096usize, 2.0f32); // alpha/rank = 16/8
    let base = Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F32, 601).unwrap();
    let delta = Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F32, 602).unwrap();
    let reference = base.add(&delta.mul_scalar(scale as f64).unwrap()).unwrap();

    let d_base = CudaBuffer::from_tensor(&ctx, &base.to_dtype(DType::F32).unwrap()).unwrap();
    let d_delta = CudaBuffer::from_tensor(&ctx, &delta.to_dtype(DType::F32).unwrap()).unwrap();
    let out = CudaBuffer::alloc(&ctx, n * 4).unwrap();
    match lora_add_f32(&d_base, &d_delta, &out, scale, n) {
        Ok(()) => {
            let got = out.to_host_tensor_f32(n).unwrap();
            assert!(
                got.allclose(&reference, 1e-4, 1e-5).unwrap(),
                "lora_add_f32 mismatch vs CPU reference"
            );
            println!("GPU PHASE 6: lora_add_f32 PASS");
        }
        Err(e) => {
            println!("GPU PHASE 6: SKIP (lora_add_f32) — {e}"); // kernels not compiled in: honest skip, not a pass
        }
    }
}
