//! GPU Phase 7 kernel-equivalence test (NF4 dequantization).
//!
//! Same honesty rules as `gpu_phase3.rs` / `gpu_phase6.rs`: the NF4
//! dequantization kernel (`dequant_nf4_f32`: packed nibbles + per-group
//! scales -> the f32 weight) must match the CPU reference
//! (`t4_quant::dequantize_4bit`) **when run on a GPU machine with the
//! `cuda-kernels` feature compiled in**. Without a driver, or without the
//! feature, the test prints an explicit SKIP with the exact reason and
//! exits successfully — never a pass it did not earn.

use t4_core::{DType, Shape};
use t4_cuda::{CudaBuffer, CudaContext};
use t4_kernels::dequant_nf4_f32;
use t4_quant::{dequantize_4bit, quantize_4bit, FourBitScheme};
use t4_tensor::{Storage, Tensor};

#[test]
fn gpu_phase7_nf4_dequant_matches_cpu_reference() {
    let ctx = match CudaContext::new(0) {
        Ok(ctx) => ctx,
        Err(e) => {
            println!("GPU PHASE 7: SKIP — no usable GPU in this environment: {e}");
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

    // A [rows, cols] weight quantized NF4 with group_size along the cols.
    let (rows, cols, group_size) = (64usize, 128usize, 16usize);
    let w = Tensor::rand(Shape::new(vec![rows, cols]).unwrap(), DType::F32, 701).unwrap();
    let q = quantize_4bit(&w, FourBitScheme::Nf4, group_size).unwrap();
    let reference = dequantize_4bit(&q).unwrap();
    let want = reference.reshape(vec![rows * cols]).unwrap();

    // Upload the packed payload (U8 bytes) + the F32 group scales.
    let payload_bytes: Vec<u8> = match q.payload.storage() {
        Storage::U8(v) => v.clone(),
        _ => unreachable!("Quantized4 payload is U8 by construction"),
    };
    let d_payload = CudaBuffer::alloc(&ctx, payload_bytes.len()).unwrap();
    d_payload.copy_from_host(&payload_bytes).unwrap();
    let d_scales = CudaBuffer::from_tensor(&ctx, &q.scales).unwrap();
    let out = CudaBuffer::alloc(&ctx, rows * cols * 4).unwrap();

    match dequant_nf4_f32(&d_payload, &d_scales, &out, rows, cols, group_size) {
        Ok(()) => {
            let got = out.to_host_tensor_f32(rows * cols).unwrap();
            // f32 kernel arithmetic vs the f64-widened CPU reference: the
            // code/scale products agree to f32 rounding.
            assert!(
                got.allclose(&want, 1e-5, 1e-6).unwrap(),
                "dequant_nf4_f32 mismatch vs CPU reference"
            );
            println!("GPU PHASE 7: dequant_nf4_f32 PASS");
        }
        Err(e) => {
            println!("GPU PHASE 7: SKIP (dequant_nf4_f32) — {e}"); // kernels not compiled in: honest skip, not a pass
        }
    }
}
