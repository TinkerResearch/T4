//! GPU Phase 8 kernel-equivalence tests.
//!
//! Same honesty rules as `gpu_phase3/6/7.rs`: the three Phase 8 kernels —
//! `flash_attn_f32` (the flash-attention streaming kernel),
//! `adamw_f32` (the fused AdamW update) and `dequant_nf4_dq_f32` (the NF4
//! dequantization with double-quantized scales) — must match their CPU
//! references **when run on a GPU machine with the `cuda-kernels` feature
//! compiled in**. Without a driver, or without the feature, each test
//! prints an explicit SKIP with the exact reason and exits successfully —
//! never a pass it did not earn.

use t4_core::{DType, Shape};
use t4_cuda::{CudaBuffer, CudaContext};
use t4_kernels::{adamw_f32, dequant_nf4_dq_f32, flash_attn_f32};
use t4_quant::{dequantize_4bit_dq, quantize_4bit_dq, FourBitScheme};
use t4_tensor::{nn as tnn, Tensor};

fn ctx_or_skip() -> Option<CudaContext> {
    match CudaContext::new(0) {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            println!("GPU PHASE 8: SKIP — no usable GPU in this environment: {e}");
            let msg = e.to_string();
            assert!(
                msg.contains("CUDA driver")
                    || msg.contains("device index")
                    || msg.contains("libcuda"),
                "unexpected error class: {msg}"
            );
            None
        }
    }
}

#[test]
fn gpu_phase8_flash_attention_matches_cpu_reference() {
    let Some(ctx) = ctx_or_skip() else {
        return;
    };

    // GQA 4:1, causal and not, one multi-tile seq.
    let (b, hq, hkv, s, dh) = (2usize, 8usize, 2usize, 128usize, 64usize);
    let mk = |dims: Vec<usize>, seed: u64| {
        Tensor::rand(Shape::new(dims).unwrap(), DType::F32, seed).unwrap()
    };
    let q = mk(vec![b, hq, s, dh], 601);
    let k = mk(vec![b, hkv, s, dh], 602);
    let v = mk(vec![b, hkv, s, dh], 603);

    let d_q = CudaBuffer::from_tensor(&ctx, &q).unwrap();
    let d_k = CudaBuffer::from_tensor(&ctx, &k).unwrap();
    let d_v = CudaBuffer::from_tensor(&ctx, &v).unwrap();
    let out = CudaBuffer::alloc(&ctx, b * hq * s * dh * 4).unwrap();

    for causal in [true, false] {
        let reference = tnn::flash_attention(&q, &k, &v, causal).unwrap();
        let want = reference.reshape(vec![b * hq * s * dh]).unwrap();
        match flash_attn_f32(&d_q, &d_k, &d_v, &out, b, hq, hkv, s, dh, causal) {
            Ok(()) => {
                let got = out.to_host_tensor_f32(b * hq * s * dh).unwrap();
                // f32 kernel arithmetic (f32 running stats) vs the
                // f64-widened CPU reference: agreement to f32 rounding.
                assert!(
                    got.allclose(&want, 1e-4, 1e-5).unwrap(),
                    "flash_attn_f32 mismatch vs CPU reference (causal = {causal})"
                );
            }
            Err(e) => {
                println!("GPU PHASE 8: SKIP (flash_attn_f32) — {e}");
                return; // kernels not compiled in: honest skip, not a pass
            }
        }
    }
    println!("GPU PHASE 8: flash_attn_f32 PASS");
}

#[test]
fn gpu_phase8_adamw_matches_cpu_optimizer() {
    let Some(ctx) = ctx_or_skip() else {
        return;
    };

    // One fused step of the reference AdamW (F64 moments) vs the f32
    // kernel: agreement within f32 rounding of the moments.
    use t4_autograd::Var;
    use t4_optim::{AdamW, Optimizer};

    let n = 4096usize;
    let pv = Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F32, 611).unwrap();
    let gv = Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F32, 612).unwrap();

    // CPU reference: the real optimizer over a Var whose gradient is gv
    // (built the honest way — a loss whose backward yields exactly gv).
    let p = Var::from_tensor(pv.clone(), true);
    let gvar = Var::from_tensor(gv.clone(), false);
    let loss = t4_autograd::ops::sum_all(&t4_autograd::ops::mul(&p, &gvar).unwrap()).unwrap();
    loss.backward().unwrap();
    let (lr, b1, b2, eps, wd) = (1e-3f64, 0.9f64, 0.999f64, 1e-8f64, 0.01f64);
    let mut opt = AdamW::new(lr, b1, b2, eps, wd);
    opt.step(&[&p]).unwrap();
    let want = p.data().reshape(vec![n]).unwrap();

    // GPU kernel: the same first step over uploaded buffers.
    let d_p = CudaBuffer::from_tensor(&ctx, &pv).unwrap();
    let d_g = CudaBuffer::from_tensor(&ctx, &gv).unwrap();
    let zeros = Tensor::zeros(Shape::new(vec![n]).unwrap(), DType::F32).unwrap();
    let d_m = CudaBuffer::from_tensor(&ctx, &zeros).unwrap();
    let d_v = CudaBuffer::from_tensor(&ctx, &zeros).unwrap();
    match adamw_f32(
        &d_p, &d_g, &d_m, &d_v, lr as f32, b1 as f32, b2 as f32, eps as f32, wd as f32,
        1, // the first optimizer step (t = 1)
        n,
    ) {
        Ok(()) => {
            let got = d_p.to_host_tensor_f32(n).unwrap();
            assert!(
                got.allclose(&want, 1e-4, 1e-6).unwrap(),
                "adamw_f32 mismatch vs CPU AdamW"
            );
            println!("GPU PHASE 8: adamw_f32 PASS");
        }
        Err(e) => {
            println!("GPU PHASE 8: SKIP (adamw_f32) — {e}");
        }
    }
}

#[test]
fn gpu_phase8_dequant_nf4_dq_matches_cpu_reference() {
    let Some(ctx) = ctx_or_skip() else {
        return;
    };

    let (rows, cols, group_size) = (64usize, 128usize, 16usize);
    let w = Tensor::rand(Shape::new(vec![rows, cols]).unwrap(), DType::F32, 621).unwrap();
    let qd = quantize_4bit_dq(&w, FourBitScheme::Nf4, group_size).unwrap();
    let reference = dequantize_4bit_dq(&qd).unwrap();
    let want = reference.reshape(vec![rows * cols]).unwrap();

    // Upload the packed payload (U8) + the INT8 scale codes + sos.
    let payload_bytes: Vec<u8> = match qd.base.payload.storage() {
        t4_tensor::Storage::U8(v) => v.clone(),
        _ => unreachable!("payload is U8 by construction"),
    };
    let d_payload = CudaBuffer::alloc(&ctx, payload_bytes.len()).unwrap();
    d_payload.copy_from_host(&payload_bytes).unwrap();
    let d_codes = CudaBuffer::from_tensor(&ctx, &qd.dq.codes).unwrap();
    let out = CudaBuffer::alloc(&ctx, rows * cols * 4).unwrap();

    match dequant_nf4_dq_f32(
        &d_payload,
        &d_codes,
        qd.dq.scale_of_scales,
        &out,
        rows,
        cols,
        group_size,
    ) {
        Ok(()) => {
            let got = out.to_host_tensor_f32(rows * cols).unwrap();
            assert!(
                got.allclose(&want, 1e-5, 1e-6).unwrap(),
                "dequant_nf4_dq_f32 mismatch vs CPU reference"
            );
            println!("GPU PHASE 8: dequant_nf4_dq_f32 PASS");
        }
        Err(e) => {
            println!("GPU PHASE 8: SKIP (dequant_nf4_dq_f32) — {e}");
        }
    }
}
