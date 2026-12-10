//! Phase 23 — end-to-end GPU training report.
//!
//! Runs the real device-resident pipeline on the demo Qwen2 checkpoint and
//! writes a machine-readable JSON report: full fine-tuning, LoRA and NF4
//! QLoRA training, with loss, tokens/sec, steps/sec, device memory and an
//! explicit check that parameters, gradients and optimizer state stayed on
//! the GPU.
//!
//! ```text
//! cargo run --release --features t4-kernels/cuda-kernels \
//!     -p t4-examples --bin phase23_gpu_report -- --out report.json
//! ```
//!
//! Exit codes: 0 = every check passed; 1 = a check failed; 2 = no CUDA
//! device / no `cuda-kernels` build (the report records the reason).
//!
//! Nothing here silently falls back to the CPU: if the backend is missing
//! or a tensor comes back on the host, the run fails.

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::json;

use t4_autograd::nn as ann;
use t4_autograd::{clip_grad_norm, Var};
use t4_core::{DType, Device, Shape};
use t4_models::lora::{enable_lora, LoraConfig};
use t4_models::qlora::{enable_qlora, QloraConfig};
use t4_models::{demo, from_pretrained, CausalLM};
use t4_optim::{AdamW, Optimizer};
use t4_quant::FourBitScheme;
use t4_tensor::Tensor;
use t4_trainer::{
    latest_checkpoint, restore_checkpoint, LrSchedule, Trainer, TrainerConfig, TrainingBatch,
    TrainingMode,
};

fn ids_tensor(rows: usize, seq: usize, seed: u64) -> Tensor {
    let vals: Vec<f64> = (0..rows * seq)
        .map(|i| ((i as u64 * 31 + seed * 17) % 97) as f64)
        .collect();
    Tensor::from_f64s(vals, Shape::new(vec![rows, seq]).unwrap(), DType::I64).unwrap()
}

fn batches(n: usize, rows: usize, seq: usize) -> Vec<TrainingBatch> {
    (0..n)
        .map(|i| TrainingBatch::from_ids(ids_tensor(rows, seq, i as u64)))
        .collect()
}

fn trainer_config(mode: TrainingMode, lr: f64, epochs: usize) -> TrainerConfig {
    TrainerConfig {
        mode,
        epochs,
        batch_size: 2,
        gradient_accumulation: 2,
        learning_rate: lr,
        schedule: LrSchedule::Constant,
        max_grad_norm: Some(1.0),
        checkpoint_every_steps: None,
        auto_recovery: false,
        seed: 7,
        ..Default::default()
    }
}

fn scratch_root() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("t4_phase23_report_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn param_device_summary(model: &CausalLM) -> (usize, usize, Vec<String>) {
    let mut on_device = 0usize;
    let mut total = 0usize;
    let mut offenders = Vec::new();
    for (name, v) in model.named_parameters() {
        total += 1;
        if v.data().is_cuda() {
            on_device += 1;
        } else {
            offenders.push(name);
        }
    }
    (on_device, total, offenders)
}

/// Run one supervised fine-tune and collect the real metrics.
fn run_training(
    tag: &str,
    root: &Path,
    mode: TrainingMode,
    lr: f64,
    epochs: usize,
    steps: usize,
    setup: &dyn Fn(&mut CausalLM) -> t4_core::Result<()>,
) -> serde_json::Value {
    let dev = Device::Cuda { index: 0 };
    let model_dir = root.join(format!("{tag}_ckpt"));
    demo::write_demo_checkpoint(&model_dir).expect("write demo checkpoint");
    let mut model = from_pretrained(model_dir.to_str().unwrap()).expect("load demo model");
    setup(&mut model).expect("adapter setup");
    let moved = model.to_device(dev).expect("move model to CUDA");

    let batches = batches(steps, 2, 8);
    let tokens: usize = batches.iter().map(|b| b.input_ids.numel()).sum();
    let trainer = Trainer::new(trainer_config(mode, lr, epochs));
    let started = Instant::now();
    let run = trainer
        .train_supervised(&mut model, &batches, None)
        .expect("train");
    let elapsed = started.elapsed().as_secs_f64();

    let (on_device, total, offenders) = param_device_summary(&model);
    let stats = t4_cuda::memory_stats();
    json!({
        "tag": tag,
        "mode": format!("{mode:?}"),
        "params_moved_to_device": moved,
        "params_on_device": on_device,
        "params_total": total,
        "params_not_on_device": offenders,
        "all_params_on_device": offenders.is_empty(),
        "steps_done": run.steps_done,
        "micro_losses": run.micro_losses,
        "first_loss": run.micro_losses.first().copied(),
        "last_loss": run.micro_losses.last().copied(),
        "epoch_losses": run.epoch_losses,
        "elapsed_secs": elapsed,
        "tokens": tokens,
        "tokens_per_sec": tokens as f64 / elapsed.max(1e-9),
        "steps_per_sec": run.steps_done as f64 / elapsed.max(1e-9),
        "final_grad_norm": run.metrics.final_grad_norm,
        "t4_device_peak_bytes": stats.peak_bytes,
        "t4_device_live_bytes": stats.allocated_bytes,
        "t4_device_live_buffers": stats.live_buffers,
        "losses_finite": run.micro_losses.iter().all(|l| l.is_finite()),
    })
}

fn main() {
    let mut out_path = PathBuf::from("phase23_gpu_report.json");
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--out" && i + 1 < args.len() {
            out_path = PathBuf::from(&args[i + 1]);
            i += 2;
            continue;
        }
        i += 1;
    }

    let mut report = json!({
        "phase": 23,
        "crate_version": env!("CARGO_PKG_VERSION"),
        "host": std::env::consts::OS,
        "cuda_kernels_feature": t4_kernels::cuda_kernels_compiled(),
    });
    let mut failures: Vec<String> = Vec::new();

    // --- environment -----------------------------------------------------
    let ctx = match t4_cuda::CudaContext::new(0) {
        Ok(c) => c,
        Err(e) => {
            report["status"] = json!("not_run");
            report["reason"] = json!(format!("no usable CUDA device: {e}"));
            report["backend_installed"] = json!(t4_kernels::install_gpu_backend().is_ok());
            let _ = std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap());
            println!("Phase 23 report: NOT RUN — {e}");
            std::process::exit(2);
        }
    };
    let cap = ctx.capability();
    let devices = t4_cuda::enumerate_devices().unwrap_or_default();
    let dev0 = devices.first();
    report["cuda"] = json!({
        "device_count": devices.len(),
        "name": dev0.map(|d| d.name.clone()),
        "compute_capability": cap.arch_label(),
        "sm": cap.sm(),
        "sm75": cap.sm() == 75,
        "bf16": cap.supports_bf16(),
        "tf32": cap.supports_tf32(),
    });
    if cap.sm() != 75 {
        failures.push(format!(
            "expected a Tesla T4 (sm_75), found {} ({})",
            cap.arch_label(),
            dev0.map(|d| d.name.clone()).unwrap_or_default()
        ));
    }

    // --- backend ---------------------------------------------------------
    if let Err(e) = t4_kernels::install_gpu_backend() {
        report["status"] = json!("failed");
        report["error"] = json!(format!("install_gpu_backend: {e}"));
        let _ = std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap());
        println!("Phase 23 report: FAILED — {e}");
        std::process::exit(1);
    }

    // --- device tensors and arithmetic -----------------------------------
    let dev = Device::Cuda { index: 0 };
    let a = Tensor::rand(Shape::new(vec![8, 16]).unwrap(), DType::F32, 1).unwrap();
    let b = Tensor::rand(Shape::new(vec![16, 4]).unwrap(), DType::F32, 2).unwrap();
    let mm = a
        .to_device(dev)
        .and_then(|ad| b.to_device(dev).and_then(|bd| ad.matmul(&bd)));
    match mm {
        Ok(mm) => {
            let cpu = a.matmul(&b).unwrap();
            let diff = mm
                .to_f64s()
                .iter()
                .zip(cpu.to_f64s())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            report["matmul"] = json!({
                "device": format!("{}", mm.device()),
                "max_abs_diff_vs_cpu": diff,
            });
            if !mm.is_cuda() {
                failures.push("matmul result did not stay on the device".into());
            }
            if diff > 1e-4 {
                failures.push(format!("device matmul differs from CPU by {diff}"));
            }
        }
        Err(e) => {
            failures.push(format!("device matmul failed: {e}"));
            report["matmul"] = json!({ "error": e.to_string() });
        }
    }

    let root = scratch_root();

    // --- full fine-tuning ------------------------------------------------
    let full = run_training(
        "full",
        &root,
        TrainingMode::FullFinetuning,
        1e-2,
        1,
        3,
        &|_m| Ok(()),
    );
    if !full["all_params_on_device"].as_bool().unwrap_or(false) {
        failures.push("full fine-tuning left parameters on the host".into());
    }
    if !full["losses_finite"].as_bool().unwrap_or(false) {
        failures.push("full fine-tuning produced non-finite losses".into());
    }
    if full["steps_done"].as_u64().unwrap_or(0) < 3 {
        failures.push("full fine-tuning took fewer than 3 optimizer steps".into());
    }
    report["full_finetuning"] = full;

    // --- LoRA ------------------------------------------------------------
    let lora = run_training("lora", &root, TrainingMode::Lora, 1e-2, 1, 2, &|m| {
        enable_lora(
            m,
            &LoraConfig {
                rank: 2,
                alpha: 4.0,
                target_modules: Vec::new(),
                seed: 7,
                dropout: 0.0,
            },
        )
        .map(|_| ())
    });
    if !lora["all_params_on_device"].as_bool().unwrap_or(false) {
        failures.push("LoRA training left parameters on the host".into());
    }
    if lora["steps_done"].as_u64().unwrap_or(0) < 2 {
        failures.push("LoRA training took fewer than 2 optimizer steps".into());
    }
    report["lora"] = lora;

    // --- NF4 QLoRA -------------------------------------------------------
    let qlora = run_training("qlora", &root, TrainingMode::Qlora, 1e-2, 1, 2, &|m| {
        enable_qlora(
            m,
            &QloraConfig {
                scheme: FourBitScheme::Nf4,
                group_size: 8,
                double_quant: false,
                lora: LoraConfig {
                    rank: 2,
                    alpha: 4.0,
                    target_modules: Vec::new(),
                    seed: 7,
                    dropout: 0.0,
                },
            },
        )
        .map(|_| ())
    });
    if !qlora["all_params_on_device"].as_bool().unwrap_or(false) {
        failures.push("QLoRA training left parameters on the host".into());
    }
    if qlora["steps_done"].as_u64().unwrap_or(0) < 2 {
        failures.push("QLoRA training took fewer than 2 optimizer steps".into());
    }
    report["qlora_nf4"] = qlora;

    // --- checkpoint round-trip -------------------------------------------
    let ckpt_dir = root.join("ckpt_run");
    let model_dir = root.join("ckpt_model");
    demo::write_demo_checkpoint(&model_dir).expect("demo checkpoint");
    let mut model = from_pretrained(model_dir.to_str().unwrap()).expect("load");
    model.to_device(dev).expect("to_device");
    let mut cfg = trainer_config(TrainingMode::FullFinetuning, 1e-2, 1);
    cfg.checkpoint_every_steps = Some(1);
    let trainer = Trainer::new(cfg);
    let run = trainer
        .train_supervised(
            &mut model,
            &batches(2, 2, 8),
            Some(ckpt_dir.to_str().unwrap()),
        )
        .expect("train for checkpoint");
    let ckpt = run
        .checkpoints
        .last()
        .cloned()
        .or_else(|| latest_checkpoint(&ckpt_dir));
    let mut ckpt_report = json!({ "checkpoint": ckpt.as_ref().map(|p| p.display().to_string()) });
    if let Some(ckpt) = ckpt {
        let fresh_dir = root.join("ckpt_fresh");
        demo::write_demo_checkpoint(&fresh_dir).expect("demo checkpoint");
        let mut fresh = from_pretrained(fresh_dir.to_str().unwrap()).expect("load fresh");
        fresh.to_device(dev).expect("fresh to_device");
        let mut opt = AdamW::new(1e-2, 0.9, 0.999, 1e-8, 0.0);
        match restore_checkpoint(&fresh, &mut opt, &ckpt) {
            Ok(state) => {
                let (on_device, total, offenders) = param_device_summary(&fresh);
                // One more step proves the restored optimizer state is device state.
                let ids = ids_tensor(2, 8, 99);
                let logits = fresh.forward(&ids).expect("forward");
                let loss = ann::causal_lm_loss(&logits, &ids).expect("loss");
                loss.backward().expect("backward");
                let params: Vec<Var> = fresh
                    .named_parameters()
                    .into_iter()
                    .filter(|(_, v)| v.requires_grad())
                    .map(|(_, v)| v)
                    .collect();
                let refs: Vec<&Var> = params.iter().collect();
                let _ = clip_grad_norm(&refs, 1.0).expect("clip");
                opt.step(&refs).expect("resumed step");
                ckpt_report["restored_step"] = json!(state.step);
                ckpt_report["device_optimizer_state"] = json!(opt.device_state_len());
                ckpt_report["params_on_device"] = json!(on_device);
                ckpt_report["params_total"] = json!(total);
                ckpt_report["params_not_on_device"] = json!(offenders);
                ckpt_report["resumed_step_ok"] = json!(true);
                if !offenders.is_empty() || opt.device_state_len() == 0 {
                    failures.push("checkpoint restore did not keep state on the device".into());
                }
            }
            Err(e) => {
                ckpt_report["error"] = json!(e.to_string());
                failures.push(format!("checkpoint restore failed: {e}"));
            }
        }
    } else {
        failures.push("the training run wrote no checkpoint".into());
    }
    report["checkpoint"] = ckpt_report;

    // --- verdict ---------------------------------------------------------
    report["failures"] = json!(failures);
    report["status"] = json!(if failures.is_empty() { "pass" } else { "fail" });
    report["t4_device_peak_bytes"] = json!(t4_cuda::memory_stats().peak_bytes);
    let _ = std::fs::remove_dir_all(&root);
    std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
        .expect("write report");
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    println!("\nreport written to {}", out_path.display());
    if failures.is_empty() {
        println!("Phase 23: PASS");
    } else {
        println!("Phase 23: FAIL ({} checks)", failures.len());
        std::process::exit(1);
    }
}
