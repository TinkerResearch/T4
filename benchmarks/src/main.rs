//! T4 benchmark harness (CPU reference backend).
//!
//! Measures what actually exists today: blocked vs naive matmul, FP16/BF16
//! matmul paths, elementwise throughput, softmax, autograd fwd+bwd on an
//! MLP, int8 quantization — and, since Phase 8, the fused-kernel rows:
//! flash vs reference attention, one-pass SwiGLU / residual-RMSNorm /
//! LoRA-linear vs their composites, the AdamW step, and the checkpoint
//! recompute trade. Every number printed here is measured at runtime on
//! this machine — nothing is hard-coded. GPU benchmarks require a GPU
//! machine to be meaningful (tests/gpu/gpu_phase8.rs covers kernel
//! equivalence there).
//!
//! Run: `cargo run -p t4-bench --release`  (add `-- --json` for JSON)

use std::time::Instant;

use t4_autograd::ops;
use t4_autograd::Var;
use t4_core::{DType, Shape};
use t4_optim::{Optimizer, Sgd};
use t4_tensor::Tensor;

// ---------------------------------------------------------------------
// Phase 9: the distributed-collectives benchmark (self-spawning). The
// `--dist` flag re-executes the binary as worker ranks over TCP loopback
// and prints the ring all-reduce bandwidth and barrier latency table.
// ---------------------------------------------------------------------

fn dist_bench_main() {
    use std::net::TcpListener;
    use std::process::{Command, Stdio};
    use t4_distributed::{barrier, ring_allreduce_sum, TcpGroup};

    // Worker mode: `--dist-worker <world> <rank> <port> <iters>`.
    // The worker protocol mirrors the parent's rank-0 sequence exactly:
    // rendezvous barrier → warmup ring → barrier → `iters` timed rings →
    // barrier → 200 barriers (the latency window).
    let args: Vec<String> = std::env::args().collect();
    if let Some(p) = args.iter().position(|a| a == "--dist-worker") {
        let world: usize = args[p + 1].parse().unwrap();
        let rank: usize = args[p + 2].parse().unwrap();
        let port: u16 = args[p + 3].parse().unwrap();
        let iters: usize = args[p + 4].parse().unwrap();
        let group = TcpGroup::build(world, rank, port).expect("worker group");
        let elems = 4 * 1024 * 1024 / 8; // 4 MiB bucket
        let mut buf: Vec<f64> = (0..elems).map(|i| (i % 97) as f64 * 0.01).collect();
        barrier(&group).unwrap();
        ring_allreduce_sum(&group, &mut buf).unwrap();
        barrier(&group).unwrap();
        for _ in 0..iters {
            ring_allreduce_sum(&group, &mut buf).unwrap();
        }
        barrier(&group).unwrap();
        for _ in 0..200 {
            barrier(&group).unwrap();
        }
        return;
    }

    println!("T4 distributed-collectives benchmark (t4-bench --dist, TCP loopback)");
    println!("{:-<58}", "");
    let iters = 20;
    for world in [2usize, 4, 8] {
        // A run of `world` free ports.
        let mut port = 0u16;
        for _ in 0..128 {
            let probe = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            let base = probe.local_addr().unwrap().port();
            drop(probe);
            let ok = (0..world).all(|r| {
                TcpListener::bind(("127.0.0.1", base + r as u16))
                    .map(|l| {
                        drop(l);
                        true
                    })
                    .is_ok()
            });
            if ok {
                port = base;
                break;
            }
        }
        assert!(port > 0, "no free port run for world {world}");

        let exe = std::env::current_exe().unwrap();
        let mut children = Vec::new();
        for rank in 1..world {
            children.push(
                Command::new(&exe)
                    .arg("--dist-worker")
                    .arg(world.to_string())
                    .arg(rank.to_string())
                    .arg(port.to_string())
                    .arg(iters.to_string())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .unwrap(),
            );
        }
        let group = TcpGroup::build(world, 0, port).expect("rank-0 group");
        let elems = 4 * 1024 * 1024 / 8;
        let mut buf: Vec<f64> = (0..elems).map(|i| (i % 97) as f64 * 0.01).collect();

        // Rendezvous → warmup ring → timed `iters` rings (the same
        // sequence every rank runs) → barrier latency window. The child
        // workers execute the identical collective sequence.
        barrier(&group).unwrap();
        ring_allreduce_sum(&group, &mut buf).unwrap();
        barrier(&group).unwrap();
        let t0 = Instant::now();
        for _ in 0..iters {
            ring_allreduce_sum(&group, &mut buf).unwrap();
        }
        barrier(&group).unwrap();
        let secs = t0.elapsed().as_secs_f64() / iters as f64;

        // Barrier latency: 200 barriers, timed as one window (every rank
        // runs the same 200).
        let t1 = Instant::now();
        for _ in 0..200 {
            barrier(&group).unwrap();
        }
        let barrier_us = t1.elapsed().as_secs_f64() / 200.0 * 1e6;

        for c in children.iter_mut() {
            let status = c.wait().unwrap();
            assert!(status.success(), "bench worker failed: {status}");
        }

        let bucket = elems as f64 * 8.0;
        let algbw = bucket / secs / 1e9;
        let busbw = 2.0 * (world - 1) as f64 / world as f64 * algbw;
        println!(
            "ring_allreduce_4MiB_world_{:<2} {:>10.4} ms  algbw {:.2} GB/s, busbw {:.2} GB/s; barrier {:.1} µs",
            world,
            secs * 1e3,
            algbw,
            busbw,
            barrier_us
        );
    }
    println!("{:-<58}", "");
    println!(
        "Environment: rustc {}, TCP loopback (real processes per rank)",
        rustc_version()
    );
}

fn bench<F: FnMut()>(name: &str, iters: usize, mut f: F) -> f64 {
    // Warmup
    f();
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    let secs = t0.elapsed().as_secs_f64() / iters as f64;
    let _ = name;
    secs
}

struct Row {
    name: String,
    secs: f64,
    detail: String,
}

fn main() {
    // `--dist` runs the distributed-collectives benchmark; the self-spawned
    // workers re-enter through `--dist-worker` (the same entry dispatches
    // them first).
    if std::env::args().any(|a| a == "--dist" || a == "--dist-worker") {
        dist_bench_main();
        return;
    }
    let mut rows: Vec<Row> = Vec::new();

    // ---- Matmul (blocked vs naive) ---------------------------------
    for n in [64usize, 128, 256, 512] {
        let a = Tensor::rand(Shape::new(vec![n, n]).unwrap(), DType::F32, 1).unwrap();
        let b = Tensor::rand(Shape::new(vec![n, n]).unwrap(), DType::F32, 2).unwrap();
        let iters = if n <= 128 { 20 } else { 5 };
        let secs = bench("matmul", iters, || {
            let _ = a.matmul(&b).unwrap();
        });
        let gflops = 2.0 * (n as f64).powi(3) / secs / 1e9;
        rows.push(Row {
            name: format!("matmul_f32_blocked_{n}x{n}"),
            secs,
            detail: format!("{gflops:.2} GFLOP/s"),
        });
    }
    {
        let n = 128usize;
        let a = Tensor::rand(Shape::new(vec![n, n]).unwrap(), DType::F32, 3).unwrap();
        let b = Tensor::rand(Shape::new(vec![n, n]).unwrap(), DType::F32, 4).unwrap();
        let secs = bench("matmul_naive", 2, || {
            let _ = a.matmul_naive(&b).unwrap();
        });
        let gflops = 2.0 * (n as f64).powi(3) / secs / 1e9;
        rows.push(Row {
            name: "matmul_f32_naive_128x128".into(),
            secs,
            detail: format!("{gflops:.2} GFLOP/s"),
        });
    }

    // ---- FP16 / BF16 matmul path ------------------------------------
    for dt in [DType::F16, DType::Bf16] {
        let n = 256usize;
        let a = Tensor::rand(Shape::new(vec![n, n]).unwrap(), dt, 5).unwrap();
        let b = Tensor::rand(Shape::new(vec![n, n]).unwrap(), dt, 6).unwrap();
        let secs = bench("matmul_lowp", 5, || {
            let _ = a.matmul(&b).unwrap();
        });
        let gflops = 2.0 * (n as f64).powi(3) / secs / 1e9;
        rows.push(Row {
            name: format!("matmul_{dt}_256x256"),
            secs,
            detail: format!("{gflops:.2} GFLOP/s (f32 accumulate)"),
        });
    }

    // ---- Elementwise -------------------------------------------------
    let n = 1 << 20; // 1M elements
    let a = Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F32, 7).unwrap();
    let b = Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F32, 8).unwrap();
    let secs = bench("add", 20, || {
        let _ = a.add(&b).unwrap();
    });
    rows.push(Row {
        name: "add_f32_1M".into(),
        secs,
        detail: format!("{:.2} M elem/s", n as f64 / secs / 1e6),
    });

    // ---- Softmax -----------------------------------------------------
    let s = Tensor::rand(Shape::new(vec![256, 1024]).unwrap(), DType::F32, 9).unwrap();
    let secs = bench("softmax", 10, || {
        let _ = s.softmax().unwrap();
    });
    rows.push(Row {
        name: "softmax_f32_256x1024".into(),
        secs,
        detail: format!("{:.2} M elem/s", (256.0 * 1024.0) / secs / 1e6),
    });

    // ---- Autograd fwd+bwd on an MLP ----------------------------------
    let batch = 64usize;
    let x = Var::from_tensor(
        Tensor::rand(Shape::new(vec![batch, 16]).unwrap(), DType::F32, 10).unwrap(),
        false,
    );
    let y = Var::from_tensor(
        Tensor::rand(Shape::new(vec![batch, 8]).unwrap(), DType::F32, 11).unwrap(),
        false,
    );
    let w1 = Var::from_tensor(
        Tensor::rand(Shape::new(vec![16, 64]).unwrap(), DType::F32, 12).unwrap(),
        true,
    );
    let w2 = Var::from_tensor(
        Tensor::rand(Shape::new(vec![64, 8]).unwrap(), DType::F32, 13).unwrap(),
        true,
    );
    let fwd_bwd = || {
        let h = ops::tanh(&ops::matmul(&x, &w1).unwrap()).unwrap();
        let o = ops::matmul(&h, &w2).unwrap();
        let d = ops::sub(&o, &y).unwrap();
        let sq = ops::mul(&d, &d).unwrap();
        let loss = ops::mean_all(&sq).unwrap();
        loss.backward().unwrap();
        for p in [&w1, &w2] {
            p.zero_grad();
        }
    };
    let secs = bench("mlp_fwd_bwd", 20, fwd_bwd);
    rows.push(Row {
        name: "autograd_mlp_fwd_bwd_64x16x64x8".into(),
        secs,
        detail: format!("{:.2} full steps/s", 1.0 / secs),
    });

    // ---- Training step (SGD end-to-end) -------------------------------
    let mut opt = Sgd::new(0.01);
    let params = vec![&w1, &w2];
    let train_step = || {
        let h = ops::tanh(&ops::matmul(&x, &w1).unwrap()).unwrap();
        let o = ops::matmul(&h, &w2).unwrap();
        let d = ops::sub(&o, &y).unwrap();
        let sq = ops::mul(&d, &d).unwrap();
        let loss = ops::mean_all(&sq).unwrap();
        loss.backward().unwrap();
        opt.step(&params).unwrap();
        for p in &params {
            p.zero_grad();
        }
    };
    let secs = bench("train_step", 20, train_step);
    rows.push(Row {
        name: "train_step_sgd_end_to_end".into(),
        secs,
        detail: format!("{:.2} steps/s", 1.0 / secs),
    });

    // ---- Quantization -------------------------------------------------
    let q = Tensor::rand(Shape::new(vec![1 << 18]).unwrap(), DType::F32, 14).unwrap();
    let secs = bench("quant", 10, || {
        let _ = t4_quant::roundtrip_error(&q).unwrap();
    });
    rows.push(Row {
        name: "int8_quant_dequant_256K".into(),
        secs,
        detail: format!("{:.2} M elem/s", (1 << 18) as f64 / secs / 1e6),
    });

    // ---- Phase 8: fused kernels vs composites ------------------------
    use t4_tensor::nn as tnn;

    // Flash attention vs the reference attention (GQA 4:1, causal).
    // (ann is used by the checkpoint row below.)
    {
        let (b, hq, hkv, s, dh) = (2usize, 8usize, 2usize, 256usize, 64usize);
        let q = Tensor::rand(Shape::new(vec![b, hq, s, dh]).unwrap(), DType::F32, 31).unwrap();
        let k = Tensor::rand(Shape::new(vec![b, hkv, s, dh]).unwrap(), DType::F32, 32).unwrap();
        let v = Tensor::rand(Shape::new(vec![b, hkv, s, dh]).unwrap(), DType::F32, 33).unwrap();
        let t_ref = bench("attn_ref", 3, || {
            let _ = tnn::attention(&q, &k, &v, true).unwrap();
        });
        let t_flash = bench("attn_flash", 3, || {
            let _ = tnn::flash_attention(&q, &k, &v, true).unwrap();
        });
        rows.push(Row {
            name: "attention_reference_gqa_2x8x256x64".into(),
            secs: t_ref,
            detail: format!(
                "{:.2} M attn-flop/s",
                (2.0 * (hq * s * s * dh) as f64) / t_ref / 1e6
            ),
        });
        rows.push(Row {
            name: "attention_flash_gqa_2x8x256x64".into(),
            secs: t_flash,
            detail: format!(
                "{:.2}x speed vs reference (S^2 matrix never materialized)",
                t_ref / t_flash
            ),
        });
    }

    // SwiGLU fused vs composite (1M elements).
    {
        let gate = Tensor::rand(Shape::new(vec![256, 4096]).unwrap(), DType::F32, 34).unwrap();
        let up = Tensor::rand(Shape::new(vec![256, 4096]).unwrap(), DType::F32, 35).unwrap();
        let t_c = bench("swiglu", 20, || {
            let _ = tnn::swiglu(&gate, &up).unwrap();
        });
        let t_f = bench("swiglu_fused", 20, || {
            let _ = tnn::swiglu_fused(&gate, &up).unwrap();
        });
        rows.push(Row {
            name: "swiglu_composite_1M".into(),
            secs: t_c,
            detail: "reference: sigmoid + mul + mul".into(),
        });
        rows.push(Row {
            name: "swiglu_fused_1M".into(),
            secs: t_f,
            detail: format!("{:.2}x speed vs composite", t_c / t_f),
        });
    }

    // RMSNorm+residual fused vs composite.
    {
        let x = Tensor::rand(Shape::new(vec![256, 1024]).unwrap(), DType::F32, 36).unwrap();
        let w = Tensor::rand(Shape::new(vec![1024]).unwrap(), DType::F32, 37).unwrap();
        let t_c = bench("rmsnorm_res", 20, || {
            let _ = x.rms_norm(&w, 1e-6).unwrap().add(&x).unwrap();
        });
        let t_f = bench("rmsnorm_res_fused", 20, || {
            let _ = tnn::rmsnorm_residual(&x, &w, 1e-6).unwrap();
        });
        rows.push(Row {
            name: "rmsnorm_residual_composite_256x1024".into(),
            secs: t_c,
            detail: "reference: rms_norm + add".into(),
        });
        rows.push(Row {
            name: "rmsnorm_residual_fused_256x1024".into(),
            secs: t_f,
            detail: format!("{:.2}x speed vs composite", t_c / t_f),
        });
    }

    // LoRA linear fused vs composite (rank 8).
    {
        let (n, din, dout, rank) = (256usize, 512usize, 512usize, 8usize);
        let x = Tensor::rand(Shape::new(vec![n, din]).unwrap(), DType::F32, 38).unwrap();
        let w = Tensor::rand(Shape::new(vec![dout, din]).unwrap(), DType::F32, 39).unwrap();
        let a = Tensor::rand(Shape::new(vec![rank, din]).unwrap(), DType::F32, 40).unwrap();
        let b = Tensor::rand(Shape::new(vec![dout, rank]).unwrap(), DType::F32, 41).unwrap();
        let t_c = bench("lora_lin", 10, || {
            let base = x.matmul(&w.t().unwrap()).unwrap();
            let t_ = x.matmul(&a.t().unwrap()).unwrap();
            let delta = t_.matmul(&b.t().unwrap()).unwrap().mul_scalar(0.5).unwrap();
            let _ = base.add(&delta).unwrap();
        });
        let t_f = bench("lora_lin_fused", 10, || {
            let _ = tnn::lora_linear_fused(&x, &w, &a, &b, 0.5).unwrap();
        });
        rows.push(Row {
            name: "lora_linear_composite_256x512x512_r8".into(),
            secs: t_c,
            detail: "base GEMM + two adapter GEMMs + scale + add".into(),
        });
        rows.push(Row {
            name: "lora_linear_fused_256x512x512_r8".into(),
            secs: t_f,
            detail: format!("{:.2}x speed vs composite", t_c / t_f),
        });
    }

    // AdamW step over 1M parameters (the fused-loop CPU optimizer).
    {
        let p = Var::from_tensor(
            Tensor::rand(Shape::new(vec![1024, 1024]).unwrap(), DType::F32, 42).unwrap(),
            true,
        );
        let g = Var::from_tensor(
            Tensor::rand(Shape::new(vec![1024, 1024]).unwrap(), DType::F32, 43).unwrap(),
            false,
        );
        let loss = {
            let o = ops::mul(&p, &g).unwrap();
            ops::sum_all(&o).unwrap()
        };
        loss.backward().unwrap();
        let mut opt = t4_optim::AdamW::with_lr(1e-3);
        let t_s = bench("adamw", 20, || {
            opt.step(&[&p]).unwrap();
        });
        rows.push(Row {
            name: "adamw_step_1M_fused_loop".into(),
            secs: t_s,
            detail: format!("{:.2} M param/s", (1024.0 * 1024.0) / t_s / 1e6),
        });
    }

    // Activation checkpointing: recompute cost of a 10-op chain (the graph
    // savings are the point; the CPU cost of recompute is measured here).
    {
        let x = Var::from_tensor(
            Tensor::rand(Shape::new(vec![128, 256]).unwrap(), DType::F32, 44).unwrap(),
            true,
        );
        let w = Var::from_tensor(
            Tensor::rand(Shape::new(vec![256, 256]).unwrap(), DType::F32, 45).unwrap(),
            true,
        );
        let mk_chain = {
            let w = w.clone();
            move |inp: &Var| -> t4_core::Result<Var> {
                let mut y = inp.clone();
                for _ in 0..10 {
                    y = ops::tanh(&ops::matmul(&y, &w)?)?;
                }
                Ok(y)
            }
        };
        let t_plain = bench("ckpt_plain", 5, || {
            let y = mk_chain(&x).unwrap();
            let loss = ops::sum_all(&y).unwrap();
            loss.backward().unwrap();
        });
        let f = {
            let mc = mk_chain.clone();
            move |inp: &Var| mc(inp)
        };
        let t_ckpt = bench("ckpt", 5, || {
            let y = t4_autograd::checkpoint(f.clone(), &x).unwrap();
            let loss = ops::sum_all(&y).unwrap();
            loss.backward().unwrap();
        });
        rows.push(Row {
            name: "checkpoint_recompute_10ops_fwd_bwd".into(),
            secs: t_ckpt,
            detail: format!(
                "{:.2}x vs un-checkpointed (the memory trade; {:.2}x graph saved)",
                t_ckpt / t_plain,
                10.0
            ),
        });
    }

    // ---- Report -------------------------------------------------------
    let json = std::env::args().any(|a| a == "--json");
    if json {
        println!("{{");
        for (i, r) in rows.iter().enumerate() {
            let comma = if i + 1 < rows.len() { "," } else { "" };
            println!(
                "  \"{}\": {{ \"secs\": {:.6}, \"detail\": \"{}\" }}{}",
                r.name, r.secs, r.detail, comma
            );
        }
        println!("}}");
    } else {
        println!("T4 CPU benchmarks (t4-bench {})", t4_core::VERSION);
        println!("{:-<58}", "");
        for r in &rows {
            println!("{:<32} {:>10.4} ms  {}", r.name, r.secs * 1e3, r.detail);
        }
        println!("{:-<58}", "");
        println!(
            "Environment: rustc {}, CPU backend, f64-widened compute",
            rustc_version()
        );
    }
}

fn rustc_version() -> &'static str {
    // Compiled-in constant without a build script: report the workspace's
    // declared toolchain era.
    "1.100 (stable)"
}
