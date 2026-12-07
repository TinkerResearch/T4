//! Phase 8 demo: GPU optimization — the CPU-validated side, live.
//!
//! Runs the whole Phase 8 stack in one binary:
//!
//! 1. **Flash attention** — the online-softmax streaming attention vs the
//!    reference composite (values match; the `[S, S]` matrix never
//!    materializes), plus the tile-recompute backward's gradients vs the
//!    composite's;
//! 2. **Activation checkpointing** — recompute-in-backward around a deep
//!    chain: gradients match the un-checkpointed graph, and the tape
//!    collapses (`graph_size` before/after);
//! 3. **Fused kernels** — one-pass SwiGLU / residual-RMSNorm / LoRA-linear
//!    vs their composites, with wall-clock timings (the honest numbers
//!    `t4-bench` measures in full);
//! 4. **Double quantization** — the per-group F32 scales quantized to
//!    INT8 plus one scale-of-scales: error bound, storage, and the
//!    fused `linear_4bit_dq` kernel matching the dequantized matmul;
//! 5. the **CUDA kernel surface** — the three Phase 8 kernels
//!    (`flash_attn.cu`, `adamw_f32.cu`, `dequant_nf4_dq.cu`) registered in
//!    `t4-kernels`, their launch wrappers returning the honest
//!    `NotImplemented` without the `cuda-kernels` feature (and
//!    equivalence asserted by `tests/gpu/gpu_phase8.rs` on GPU machines).
//!
//! Run: `cargo run -p t4-examples --bin gpu_optimization`

use std::time::Instant;

use t4_autograd::nn as ann;
use t4_autograd::ops;
use t4_autograd::{checkpoint, graph_size, Var};
use t4_core::{DType, Result, Shape};
use t4_kernels::registry;
use t4_quant::{
    dequantize_4bit_dq, linear_4bit, linear_4bit_dq, quantize_4bit, quantize_4bit_dq,
    roundtrip_error_4bit, roundtrip_error_4bit_dq, FourBitScheme,
};
use t4_tensor::nn as tnn;
use t4_tensor::Tensor;

fn section(title: &str) {
    println!("\n{}", "=".repeat(70));
    println!("{title}");
    println!("{}", "=".repeat(70));
}

fn main() -> Result<()> {
    println!("T4 Phase 8 — GPU optimization (CPU-validated paths)");
    println!("Compute doctrine: f64-widened, reference-oracle-checked.");

    // ------------------------------------------------------------------
    section("1. Flash attention: online softmax vs the reference composite");

    // GQA 4:1, causal, a multi-tile sequence.
    let (b, hq, hkv, s, dh) = (2usize, 8usize, 2usize, 192usize, 64usize);
    let q = Tensor::rand(Shape::new(vec![b, hq, s, dh]).unwrap(), DType::F32, 21)?;
    let k = Tensor::rand(Shape::new(vec![b, hkv, s, dh]).unwrap(), DType::F32, 22)?;
    let v = Tensor::rand(Shape::new(vec![b, hkv, s, dh]).unwrap(), DType::F32, 23)?;

    let t0 = Instant::now();
    let reference = tnn::attention(&q, &k, &v, true)?;
    let t_ref = t0.elapsed();
    let t1 = Instant::now();
    let flash = tnn::flash_attention(&q, &k, &v, true)?;
    let t_flash = t1.elapsed();
    println!(
        "  seq {s} x {dh}, GQA {hq}:{hkv}: reference {:?} vs flash {:?} ({:.2}x)",
        t_ref,
        t_flash,
        t_ref.as_secs_f64() / t_flash.as_secs_f64()
    );
    println!(
        "  values agree: {} (the [S, S] score matrix never materialized)",
        if flash.allclose(&reference, 1e-5, 1e-6)? {
            "yes"
        } else {
            "MISMATCH"
        }
    );

    // The backward: flash's tile-recompute gradients vs the composite's.
    let mk_var = |t: &Tensor| Var::from_tensor(t.clone(), true);
    let (q1, k1, v1) = (mk_var(&q), mk_var(&k), mk_var(&v));
    let (q2, k2, v2) = (mk_var(&q), mk_var(&k), mk_var(&v));
    let want = ann::attention(&q1, &k1, &v1, true)?;
    let got = ann::flash_attention(&q2, &k2, &v2, true)?;
    let wgt = Var::from_tensor(
        Tensor::rand(Shape::new(vec![b, hq, s, dh]).unwrap(), DType::F32, 24)?,
        false,
    );
    let l1 = ops::sum_all(&ops::mul(&want, &wgt)?)?;
    l1.backward()?;
    let l2 = ops::sum_all(&ops::mul(&got, &wgt)?)?;
    l2.backward()?;
    let max_diff = [
        ("dq", q1.grad().unwrap(), q2.grad().unwrap()),
        ("dk", k1.grad().unwrap(), k2.grad().unwrap()),
        ("dv", v1.grad().unwrap(), v2.grad().unwrap()),
    ]
    .iter()
    .map(|(name, a, e)| {
        let d = a
            .to_f64s()
            .iter()
            .zip(e.to_f64s().iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        println!("  max |{name}_composite - {name}_flash| = {d:.2e}");
        d
    })
    .fold(0.0f64, f64::max);
    println!("  gradient agreement within {max_diff:.2e} (f32 rounding)");

    // ------------------------------------------------------------------
    section("2. Activation checkpointing: recompute-in-backward");

    let mk = |seed: u64| -> Var {
        Var::from_tensor(
            Tensor::rand(Shape::new(vec![8, 8]).unwrap(), DType::F64, seed).unwrap(),
            true,
        )
    };
    let x = mk(31);
    let w = mk(32);
    let wcp = w.clone();
    let chain = move |inp: &Var| -> Result<Var> {
        let mut y = inp.clone();
        for _ in 0..10 {
            y = ops::tanh(&ops::matmul(&y, &wcp)?)?;
        }
        Ok(y)
    };

    // Direct tape.
    let x_d = mk(31);
    let w_d = mk(32);
    let wdc = w_d.clone();
    let chain_d = move |inp: &Var| -> Result<Var> {
        let mut y = inp.clone();
        for _ in 0..10 {
            y = ops::tanh(&ops::matmul(&y, &wdc)?)?;
        }
        Ok(y)
    };
    let loss_d = ops::sum_all(&chain_d(&x_d)?)?;
    let direct_nodes = graph_size(&loss_d);
    loss_d.backward()?;
    let g_direct = x_d.grad().unwrap().to_f64s();

    // Checkpointed tape: 10 ops collapse into 1 node.
    let cp = checkpoint(chain.clone(), &x)?;
    let loss_c = ops::sum_all(&cp)?;
    let ckpt_nodes = graph_size(&loss_c);
    loss_c.backward()?;
    let g_ckpt = x.grad().unwrap().to_f64s();
    let gmax = g_direct
        .iter()
        .zip(g_ckpt.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    println!("  10-op chain: direct tape {direct_nodes} nodes, checkpointed {ckpt_nodes} node(s)");
    println!("  gradient match: max diff {gmax:.2e} (the recompute is exact, not approximate)");
    println!("  trade: the function runs twice (forward + recompute-in-backward)");

    // ------------------------------------------------------------------
    section("3. Fused kernels: one pass vs the composite chains");

    let n = 1usize << 20;
    let gate = Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F32, 41)?;
    let up = Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F32, 42)?;
    let (t_c, t_f) = (
        timed(|| tnn::swiglu(&gate, &up)),
        timed(|| tnn::swiglu_fused(&gate, &up)),
    );
    let eq = tnn::swiglu_fused(&gate, &up)?.allclose(&tnn::swiglu(&gate, &up)?, 1e-5, 1e-7)?;
    println!(
        "  swiglu          {n} elems: composite {t_c:.2?} vs fused {t_f:.2?} ({:.2}x, agree: {eq})",
        t_c.as_secs_f64() / t_f.as_secs_f64()
    );

    let x = Tensor::rand(Shape::new(vec![256, 1024]).unwrap(), DType::F32, 43)?;
    let w = Tensor::rand(Shape::new(vec![1024]).unwrap(), DType::F32, 44)?;
    let (t_c, t_f) = (
        timed(|| x.rms_norm(&w, 1e-6).map(|y| y.add(&x)).unwrap()),
        timed(|| tnn::rmsnorm_residual(&x, &w, 1e-6)),
    );
    println!(
        "  rmsnorm+res     256x1024:  composite {t_c:.2?} vs fused {t_f:.2?} ({:.2}x)",
        t_c.as_secs_f64() / t_f.as_secs_f64()
    );

    let (nn_, din, dout, rank) = (256usize, 512usize, 512usize, 8usize);
    let xa = Tensor::rand(Shape::new(vec![nn_, din]).unwrap(), DType::F32, 45)?;
    let wa = Tensor::rand(Shape::new(vec![dout, din]).unwrap(), DType::F32, 46)?;
    let aa = Tensor::rand(Shape::new(vec![rank, din]).unwrap(), DType::F32, 47)?;
    let ba = Tensor::rand(Shape::new(vec![dout, rank]).unwrap(), DType::F32, 48)?;
    let composite = || {
        let base = xa.matmul(&wa.t().unwrap()).unwrap();
        let t = xa.matmul(&aa.t().unwrap()).unwrap();
        let delta = t.matmul(&ba.t().unwrap()).unwrap().mul_scalar(0.5).unwrap();
        base.add(&delta).unwrap()
    };
    let (t_c, t_f) = (
        timed(composite),
        timed(|| tnn::lora_linear_fused(&xa, &wa, &aa, &ba, 0.5)),
    );
    println!(
        "  lora linear     {nn_}x{din}x{dout} r{rank}: composite {t_c:.2?} vs fused {t_f:.2?} ({:.2}x; the delta tensor never materializes)",
        t_c.as_secs_f64() / t_f.as_secs_f64()
    );

    // ------------------------------------------------------------------
    section("4. Double quantization: the scales, quantized");

    let wq = Tensor::rand(Shape::new(vec![64, 256]).unwrap(), DType::F32, 51)?;
    let group = 64usize;
    let plain_err = roundtrip_error_4bit(&wq, FourBitScheme::Nf4, group)?;
    let dq_err = roundtrip_error_4bit_dq(&wq, FourBitScheme::Nf4, group)?;
    let qd = quantize_4bit_dq(&wq, FourBitScheme::Nf4, group)?;
    let q = quantize_4bit(&wq, FourBitScheme::Nf4, group)?;
    let sos = qd.dq.scale_of_scales as f64;
    println!(
        "  NF4 g{group}: 4-bit error {plain_err:.2e}; + DQ error {dq_err:.2e} (bound adds ~|code|·sos/2 = {:.2e})",
        1.0 * sos * 0.5
    );
    println!(
        "  scales storage: F32 {} bytes vs DQ {} bytes (INT8 codes + one f32)",
        4 * qd.dq.rows * qd.dq.groups,
        t4_quant::dq_storage_bytes(&qd.dq)
    );
    // The fused kernels: both matching the dequantized matmuls they encode.
    let x = Tensor::rand(Shape::new(vec![8, 256]).unwrap(), DType::F32, 52)?;
    let want_dq = x
        .to_dtype(DType::F64)?
        .matmul(&dequantize_4bit_dq(&qd)?.to_dtype(DType::F64)?.t()?)?;
    let got_dq = linear_4bit_dq(&x, &qd)?.to_dtype(DType::F64)?;
    println!(
        "  linear_4bit_dq == x @ dequant_dq(W)^T: {}",
        if got_dq.allclose(&want_dq, 1e-6, 1e-7)? {
            "yes"
        } else {
            "MISMATCH"
        }
    );
    // How far DQ moved the kernel vs the plain 4-bit one, against the
    // honest bound (scale perturbation x the row L1 norms).
    let got_plain = linear_4bit(&x, &q)?.to_dtype(DType::F64)?;
    let max_dev = got_dq
        .to_f64s()
        .iter()
        .zip(got_plain.to_f64s().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    let row_l1: f64 = (0..8)
        .map(|i| (0..256).map(|c| x.to_f64s()[i * 256 + c].abs()).sum())
        .fold(0.0f64, f64::max);
    let bound = 1.0 * sos * 0.5 * row_l1;
    println!(
        "  vs the plain 4-bit kernel: max deviation {max_dev:.2e} <= bound {bound:.2e}: {}",
        if max_dev <= bound + 1e-9 { "yes" } else { "NO" }
    );

    // ------------------------------------------------------------------
    section("5. The CUDA kernel surface (Phase 8)");

    for spec in registry() {
        if spec.phase == 8 {
            println!("  {:<20} {} [{}]", spec.name, spec.description, spec.source);
        }
    }
    println!("  Launch wrappers without the `cuda-kernels` feature return the honest");
    println!("  NotImplemented error; with the feature + a GPU, tests/gpu/gpu_phase8.rs");
    println!("  asserts each kernel against the CPU reference above.");
    println!("\nPhase 8 demo complete.");

    Ok(())
}

fn timed<F: FnMut() -> R, R>(mut f: F) -> std::time::Duration {
    let t = Instant::now();
    f();
    t.elapsed()
}
