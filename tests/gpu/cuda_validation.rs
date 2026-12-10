//! Phase 14 — centralized CUDA runtime validation.
//!
//! Every kernel in `kernels/` is compiled (when the `cuda-kernels` feature
//! is on), executed on a real GPU, compared against the CPU reference,
//! and checked at edge dimensions. Invalid shapes must return
//! `Error::InvalidArgument`, never launch.
//!
//! **These tests are `#[ignore]`d.** They require an NVIDIA GPU, a CUDA
//! driver and the `cuda-kernels` feature. Run them explicitly on a GPU
//! machine:
//!
//! ```bash
//! cargo test -p t4-testsuite --test cuda_validation --features \
//!   t4-kernels/cuda-kernels -- --ignored --nocapture
//! ```
//!
//! A skipped GPU test is never counted as a pass: without `--ignored` it
//! is reported as ignored, not ok.

use std::sync::{Mutex, MutexGuard};

use t4_core::{DType, Error, Shape};
use t4_cuda::{memory_stats, reset_memory_stats, CudaBuffer, CudaContext, CudaEvent, CudaStream};
use t4_kernels::{
    adamw_f32, dequant_nf4_dq_f32, dequant_nf4_f32, fill_f32, flash_attn_f32, lora_add_f32,
    matmul_f32, rmsnorm_f32, rope_f32, softmax_f32, sum_f32, swiglu_f32,
};
use t4_quant::{
    dequantize_4bit, dequantize_4bit_dq, quantize_4bit, quantize_4bit_dq, FourBitScheme,
};
use t4_tensor::nn as tnn;
use t4_tensor::Tensor;
use t4_testsuite::gpu::assert_flat_matches;

fn gpu() -> CudaContext {
    CudaContext::new(0)
        .expect("an NVIDIA GPU with a usable CUDA driver is required for --ignored GPU tests")
}

/// The tests in this binary share one GPU and one process-wide allocation
/// counter. `repeated_allocations_do_not_leak` needs a quiescent allocator
/// (its baseline is a hard zero), so the suite is serialized here instead of
/// relying on the harness's thread count: `cargo test -- --ignored` must be
/// safe on its own, without `--test-threads=1`.
static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

fn gpu_lock() -> MutexGuard<'static, ()> {
    GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn up(ctx: &CudaContext, t: &Tensor) -> CudaBuffer {
    CudaBuffer::from_tensor(ctx, &t.to_dtype(DType::F32).unwrap()).expect("upload")
}

fn f32s(data: Vec<f64>, shape: Vec<usize>) -> Tensor {
    Tensor::from_f64s(data, Shape::new(shape).unwrap(), DType::F32).unwrap()
}

#[test]
#[ignore = "requires NVIDIA GPU + cuda-kernels feature"]
fn fill_and_sum_match_cpu() {
    let _serial = gpu_lock();
    let ctx = gpu();
    let n = 1000usize;
    let buf = CudaBuffer::full_f32(&ctx, n, 1.25).unwrap();
    let got = buf.to_host_tensor_f32(n).unwrap();
    assert!(got.to_f64s().iter().all(|v| (v - 1.25).abs() < 1e-6));

    let out = CudaBuffer::alloc(&ctx, 4).unwrap();
    fill_f32(&out, 0.0).unwrap();
    sum_f32(&buf, &out).unwrap();
    let s = out.to_host_tensor_f32(1).unwrap().item_f64().unwrap();
    assert!((s - 1.25 * n as f64).abs() < 1e-2, "sum {s}");
    println!("PASS fill/sum (n={n}, sum={s})");
}

#[test]
#[ignore = "requires NVIDIA GPU + cuda-kernels feature"]
fn rmsnorm_matches_cpu_at_edge_dims() {
    let _serial = gpu_lock();
    let ctx = gpu();
    for (rows, dim) in [(1usize, 1usize), (1, 7), (3, 33), (17, 64)] {
        let x = Tensor::rand(
            Shape::new(vec![rows, dim]).unwrap(),
            DType::F32,
            rows as u64 + dim as u64,
        )
        .unwrap();
        let w = Tensor::ones(Shape::new(vec![dim]).unwrap(), DType::F32).unwrap();
        let reference = x.rms_norm(&w, 1e-6).unwrap();
        let dx = up(&ctx, &x);
        let dw = up(&ctx, &w);
        let out = CudaBuffer::alloc(&ctx, rows * dim * 4).unwrap();
        rmsnorm_f32(&dx, &dw, &out, rows, dim, 1e-6).unwrap();
        let got = out.to_host_tensor_f32(rows * dim).unwrap();
        assert_flat_matches(&got, &reference, 1e-4, 1e-5, "rmsnorm");
    }
    println!("PASS rmsnorm edge dims");
}

#[test]
#[ignore = "requires NVIDIA GPU + cuda-kernels feature"]
fn rope_and_softmax_match_cpu() {
    let _serial = gpu_lock();
    let ctx = gpu();
    let (b, h, s, d) = (2usize, 4usize, 7usize, 32usize);
    let x = Tensor::rand(Shape::new(vec![b, h, s, d]).unwrap(), DType::F32, 5).unwrap();
    let reference = x.rope(10000.0).unwrap();
    let dx = up(&ctx, &x);
    let out = CudaBuffer::alloc(&ctx, b * h * s * d * 4).unwrap();
    rope_f32(&dx, &out, b, h, s, d, 10000.0).unwrap();
    let got = out.to_host_tensor_f32(b * h * s * d).unwrap();
    assert_flat_matches(&got, &reference, 1e-4, 1e-5, "rope");

    let (rows, dim) = (5usize, 17usize);
    let x = Tensor::rand(Shape::new(vec![rows, dim]).unwrap(), DType::F32, 6).unwrap();
    let reference = x.softmax().unwrap();
    let dx = up(&ctx, &x);
    let out = CudaBuffer::alloc(&ctx, rows * dim * 4).unwrap();
    softmax_f32(&dx, &out, rows, dim).unwrap();
    let got = out.to_host_tensor_f32(rows * dim).unwrap();
    assert_flat_matches(&got, &reference, 1e-4, 1e-5, "softmax");
    println!("PASS rope/softmax");
}

#[test]
#[ignore = "requires NVIDIA GPU + cuda-kernels feature"]
fn swiglu_lora_and_matmul_match_cpu() {
    let _serial = gpu_lock();
    let ctx = gpu();
    let n = 65usize;
    let gate = Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F32, 7).unwrap();
    let up_t = Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F32, 8).unwrap();
    let reference = tnn::swiglu(&gate, &up_t).unwrap();
    let dg = up(&ctx, &gate);
    let du = up(&ctx, &up_t);
    let out = CudaBuffer::alloc(&ctx, n * 4).unwrap();
    swiglu_f32(&dg, &du, &out, n).unwrap();
    let got = out.to_host_tensor_f32(n).unwrap();
    assert_flat_matches(&got, &reference, 1e-4, 1e-5, "swiglu");

    let base = f32s((0..n).map(|i| i as f64 / 10.0).collect(), vec![n]);
    let delta = f32s((0..n).map(|i| (i % 7) as f64).collect(), vec![n]);
    let reference = base.add(&delta.mul_scalar(0.5).unwrap()).unwrap();
    let db = up(&ctx, &base);
    let dd = up(&ctx, &delta);
    let out = CudaBuffer::alloc(&ctx, n * 4).unwrap();
    lora_add_f32(&db, &dd, &out, 0.5, n).unwrap();
    let got = out.to_host_tensor_f32(n).unwrap();
    assert_flat_matches(&got, &reference, 1e-4, 1e-5, "lora_add");

    for (m, k, n) in [(1usize, 1usize, 1usize), (3, 5, 7), (33, 17, 65)] {
        let a = Tensor::rand(Shape::new(vec![m, k]).unwrap(), DType::F32, 11).unwrap();
        let b = Tensor::rand(Shape::new(vec![k, n]).unwrap(), DType::F32, 12).unwrap();
        let reference = a.matmul(&b).unwrap();
        let da = up(&ctx, &a);
        let db = up(&ctx, &b);
        let dc = CudaBuffer::alloc(&ctx, m * n * 4).unwrap();
        matmul_f32(&da, &db, &dc, m, k, n).unwrap();
        let got = dc.to_host_tensor_f32(m * n).unwrap();
        assert_flat_matches(
            &got,
            &reference,
            1e-3,
            1e-4,
            &format!("matmul at ({m},{k},{n})"),
        );
    }
    println!("PASS swiglu/lora/matmul");
}

#[test]
#[ignore = "requires NVIDIA GPU + cuda-kernels feature"]
fn nf4_and_double_quant_dequant_match_cpu() {
    let _serial = gpu_lock();
    let ctx = gpu();
    for (rows, cols, group) in [(1usize, 1usize, 1usize), (4, 7, 3), (8, 64, 16)] {
        let w = Tensor::rand(Shape::new(vec![rows, cols]).unwrap(), DType::F32, 21).unwrap();
        let q = quantize_4bit(&w, FourBitScheme::Nf4, group).unwrap();
        let reference = dequantize_4bit(&q).unwrap();
        let payload = CudaBuffer::from_tensor(&ctx, &q.payload).unwrap();
        let scales = up(&ctx, &q.scales);
        let out = CudaBuffer::alloc(&ctx, rows * cols * 4).unwrap();
        dequant_nf4_f32(&payload, &scales, &out, rows, cols, group).unwrap();
        let got = out.to_host_tensor_f32(rows * cols).unwrap();
        assert_flat_matches(
            &got,
            &reference,
            1e-4,
            1e-5,
            &format!("nf4 dequant at ({rows},{cols},{group})"),
        );

        let qd = quantize_4bit_dq(&w, FourBitScheme::Nf4, group).unwrap();
        let reference = dequantize_4bit_dq(&qd).unwrap();
        let payload = CudaBuffer::from_tensor(&ctx, &qd.base.payload).unwrap();
        let codes = CudaBuffer::from_tensor(&ctx, &qd.dq.codes).unwrap();
        let out = CudaBuffer::alloc(&ctx, rows * cols * 4).unwrap();
        dequant_nf4_dq_f32(
            &payload,
            &codes,
            qd.dq.scale_of_scales,
            &out,
            rows,
            cols,
            group,
        )
        .unwrap();
        let got = out.to_host_tensor_f32(rows * cols).unwrap();
        assert_flat_matches(
            &got,
            &reference,
            1e-3,
            1e-4,
            &format!("dq dequant at ({rows},{cols},{group})"),
        );
    }
    println!("PASS nf4/DQ dequant");
}

#[test]
#[ignore = "requires NVIDIA GPU + cuda-kernels feature"]
fn flash_attention_matches_composite_and_gqa() {
    let _serial = gpu_lock();
    let ctx = gpu();
    for (b, hq, hkv, s, dh) in [
        (1usize, 1usize, 1usize, 1usize, 8usize),
        (2, 4, 2, 7, 32),
        (1, 8, 8, 17, 64),
    ] {
        let q = Tensor::rand(Shape::new(vec![b, hq, s, dh]).unwrap(), DType::F32, 31).unwrap();
        let k = Tensor::rand(Shape::new(vec![b, hkv, s, dh]).unwrap(), DType::F32, 32).unwrap();
        let v = Tensor::rand(Shape::new(vec![b, hkv, s, dh]).unwrap(), DType::F32, 33).unwrap();
        let reference = tnn::flash_attention(&q, &k, &v, true).unwrap();
        let dq = up(&ctx, &q);
        let dk = up(&ctx, &k);
        let dv = up(&ctx, &v);
        let out = CudaBuffer::alloc(&ctx, b * hq * s * dh * 4).unwrap();
        flash_attn_f32(&dq, &dk, &dv, &out, b, hq, hkv, s, dh, true).unwrap();
        let got = out.to_host_tensor_f32(b * hq * s * dh).unwrap();
        assert_flat_matches(
            &got,
            &reference,
            1e-3,
            1e-4,
            &format!("flash attention at b={b} hq={hq} hkv={hkv} s={s} dh={dh}"),
        );
    }
    println!("PASS flash attention");
}

#[test]
#[ignore = "requires NVIDIA GPU + cuda-kernels feature"]
fn adamw_matches_cpu_update() {
    let _serial = gpu_lock();
    let ctx = gpu();
    let n = 257usize;
    let p0 = Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F32, 41).unwrap();
    let g = Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F32, 42).unwrap();
    let dp = up(&ctx, &p0);
    let dg = up(&ctx, &g);
    let dm = CudaBuffer::full_f32(&ctx, n, 0.0).unwrap();
    let dv = CudaBuffer::full_f32(&ctx, n, 0.0).unwrap();
    let (lr, b1, b2, eps, wd, t) = (1e-3f32, 0.9f32, 0.999f32, 1e-8f32, 0.01f32, 1i64);
    adamw_f32(&dp, &dg, &dm, &dv, lr, b1, b2, eps, wd, t as u64, n).unwrap();
    let got = dp.to_host_tensor_f32(n).unwrap();

    let pv = p0.to_f64s();
    let gv = g.to_f64s();
    let mut want = Vec::with_capacity(n);
    for i in 0..n {
        let m = (1.0 - b1 as f64) * gv[i];
        let v = (1.0 - b2 as f64) * gv[i] * gv[i];
        let mh = m / (1.0 - (b1 as f64).powi(t as i32));
        let vh = v / (1.0 - (b2 as f64).powi(t as i32));
        let upd = mh / (vh.sqrt() + eps as f64) + wd as f64 * pv[i];
        want.push(pv[i] - lr as f64 * upd);
    }
    let want = f32s(want, vec![n]);
    assert!(got.allclose(&want, 1e-4, 1e-5).unwrap(), "adamw mismatch");
    println!("PASS adamw");
}

#[test]
#[ignore = "requires NVIDIA GPU + cuda-kernels feature"]
fn invalid_inputs_return_errors_without_launching() {
    let _serial = gpu_lock();
    let ctx = gpu();
    let small = CudaBuffer::alloc(&ctx, 4).unwrap();
    // rmsnorm with a buffer too small for rows x dim.
    let err = rmsnorm_f32(&small, &small, &small, 4, 4, 1e-6).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(_)), "{err}");
    // rope with odd head dim.
    let x = CudaBuffer::alloc(&ctx, 16).unwrap();
    let out = CudaBuffer::alloc(&ctx, 16).unwrap();
    let err = rope_f32(&x, &out, 1, 1, 2, 3, 10000.0).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(_)), "{err}");
    // flash attention with non-divisible GQA.
    let q = CudaBuffer::alloc(&ctx, 4 * 4 * 8 * 4).unwrap();
    let k = CudaBuffer::alloc(&ctx, 4 * 3 * 8 * 4).unwrap();
    let o = CudaBuffer::alloc(&ctx, 4 * 4 * 8 * 4).unwrap();
    let err = flash_attn_f32(&q, &k, &k, &o, 1, 4, 3, 8, 8, true).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(_)), "{err}");
    println!("PASS invalid-input guards");
}

#[test]
#[ignore = "requires NVIDIA GPU + cuda-kernels feature"]
fn repeated_allocations_do_not_leak() {
    let _serial = gpu_lock();
    let ctx = gpu();
    // A counter baseline needs a quiescent allocator: the serialization
    // guard above guarantees no other test in this binary holds a buffer.
    reset_memory_stats().expect("quiescent CUDA allocator baseline");
    {
        let mut keep = Vec::new();
        for i in 0..200 {
            keep.push(CudaBuffer::alloc(&ctx, 1024 + i % 7).unwrap());
            if keep.len() > 8 {
                keep.remove(0);
            }
        }
    }
    ctx.synchronize().unwrap();
    let stats = memory_stats();
    assert_eq!(
        stats.live_buffers, 0,
        "live CUDA buffers after drop: {stats:?}"
    );
    assert_eq!(
        stats.allocated_bytes, 0,
        "allocated bytes after drop: {stats:?}"
    );
    assert_eq!(stats.total_allocations, 200);
    assert_eq!(
        stats.total_frees, 200,
        "every recorded allocation must be freed once: {stats:?}"
    );
    assert_eq!(
        stats.accounting_errors, 0,
        "unbalanced free (underflow / failed cuMemFree): {stats:?}"
    );
    assert!(stats.peak_bytes > 0, "peak was never sampled: {stats:?}");
    assert!(
        stats.is_balanced(),
        "memory accounting did not return to zero: {stats:?}"
    );
    println!(
        "PASS allocation leak probe (peak {} bytes, {} allocations, {} frees)",
        stats.peak_bytes, stats.total_allocations, stats.total_frees
    );
}

#[test]
#[ignore = "requires NVIDIA GPU + cuda-kernels feature"]
fn kernel_timing_report() {
    let _serial = gpu_lock();
    let ctx = gpu();
    let stream = CudaStream::new(&ctx).unwrap();
    let (m, k, n) = (256usize, 256usize, 256usize);
    let a = Tensor::rand(Shape::new(vec![m, k]).unwrap(), DType::F32, 1).unwrap();
    let b = Tensor::rand(Shape::new(vec![k, n]).unwrap(), DType::F32, 2).unwrap();
    let da = up(&ctx, &a);
    let db = up(&ctx, &b);
    let dc = CudaBuffer::alloc(&ctx, m * n * 4).unwrap();
    let start = CudaEvent::new(&ctx).unwrap();
    let end = CudaEvent::new(&ctx).unwrap();
    start.record(&stream).unwrap();
    for _ in 0..10 {
        matmul_f32(&da, &db, &dc, m, k, n).unwrap();
    }
    end.record(&stream).unwrap();
    end.synchronize().unwrap();
    let ms = start.elapsed_ms(&end).unwrap();
    println!("matmul {m}x{k}x{n}: {ms:.3} ms for 10 launches");
    assert!(ms >= 0.0);
}
