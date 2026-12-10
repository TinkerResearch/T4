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

// The synthetic workload. `batch_size` rows per batch, `gradient_accumulation`
// micro-batches per optimizer step, so `min_steps * GRAD_ACCUM` batches are
// the minimum for `min_steps` updates. An optimizer step only happens on a
// full window or on the epoch-end flush of a partial one; sizing the workload
// by micro-batches (the Phase 23.1 report fed 3 batches for 3 "steps") is what
// left full fine-tuning at 2 updates and the adapters at 1.
const BATCH_ROWS: usize = 2;
const SEQ_LEN: usize = 8;
const GRAD_ACCUM: usize = 2;
/// Optimizer updates the report demands of each mode (never lowered).
const FULL_MIN_STEPS: usize = 3;
const ADAPTER_MIN_STEPS: usize = 2;

/// Batch count for `min_steps` optimizer updates, plus `extra` micro-batches.
fn batch_plan(min_steps: usize, extra: usize) -> usize {
    min_steps * GRAD_ACCUM + extra
}

fn trainer_config(mode: TrainingMode, lr: f64, epochs: usize) -> TrainerConfig {
    TrainerConfig {
        mode,
        epochs,
        batch_size: BATCH_ROWS,
        gradient_accumulation: GRAD_ACCUM,
        learning_rate: lr,
        schedule: LrSchedule::Constant,
        max_grad_norm: Some(1.0),
        checkpoint_every_steps: None,
        auto_recovery: false,
        seed: 7,
        ..Default::default()
    }
}

/// FNV-1a over the bits of every parameter the mode actually trains, read
/// through the host-facing path. Two equal fingerprints mean the optimizer
/// never moved a weight. Adapter modes train `lora_parameters()`; their base
/// weights are frozen and must not be what the check measures.
fn weights_fingerprint(model: &CausalLM, mode: TrainingMode) -> u64 {
    let params = match mode {
        TrainingMode::Lora | TrainingMode::Qlora => model.lora_parameters(),
        _ => model.named_parameters(),
    };
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for (_, v) in params {
        for x in v.data().to_f64s() {
            hash ^= x.to_bits();
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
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
///
/// `n_batches` is the number of training batches; `required_steps` is the
/// optimizer-update floor the mode has to reach (recorded, not assumed).
#[allow(clippy::too_many_arguments)] // one call per mode, explicit beats a builder
fn run_training(
    tag: &str,
    root: &Path,
    mode: TrainingMode,
    lr: f64,
    epochs: usize,
    n_batches: usize,
    required_steps: usize,
    setup: &dyn Fn(&mut CausalLM) -> t4_core::Result<()>,
) -> serde_json::Value {
    let dev = Device::Cuda { index: 0 };
    let model_dir = root.join(format!("{tag}_ckpt"));
    demo::write_demo_checkpoint(&model_dir).expect("write demo checkpoint");
    let mut model = from_pretrained(model_dir.to_str().unwrap()).expect("load demo model");
    setup(&mut model).expect("adapter setup");
    let moved = model.to_device(dev).expect("move model to CUDA");

    let batches = batches(n_batches, BATCH_ROWS, SEQ_LEN);
    let tokens: usize = batches.iter().map(|b| b.input_ids.numel()).sum();
    let trainer = Trainer::new(trainer_config(mode, lr, epochs));
    let before = weights_fingerprint(&model, mode);
    let started = Instant::now();
    let run = trainer
        .train_supervised(&mut model, &batches, None)
        .expect("train");
    let elapsed = started.elapsed().as_secs_f64();
    let after = weights_fingerprint(&model, mode);

    let (on_device, total, offenders) = param_device_summary(&model);
    let stats = t4_cuda::memory_stats();
    let final_grad_norm = run.metrics.final_grad_norm;
    json!({
        "tag": tag,
        "mode": format!("{mode:?}"),
        "epochs": epochs,
        "batch_size": BATCH_ROWS,
        "gradient_accumulation": GRAD_ACCUM,
        "batches": n_batches,
        "micro_batches": run.metrics.micro_batches,
        "optimizer_steps": run.steps_done,
        "required_optimizer_steps": required_steps,
        "global_step": run.global_step,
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
        "final_grad_norm": final_grad_norm,
        "grad_norm_finite": final_grad_norm.is_some_and(f64::is_finite),
        "weights_fingerprint_before": before,
        "weights_fingerprint_after": after,
        "weights_changed": before != after,
        "t4_device_peak_bytes": stats.peak_bytes,
        "t4_device_live_bytes": stats.allocated_bytes,
        "t4_device_live_buffers": stats.live_buffers,
        "losses_finite": run.micro_losses.iter().all(|l| l.is_finite()),
    })
}

/// The per-mode acceptance checks. Every one is a hard failure: no mode is
/// allowed to reach the report with a missing optimizer update, a non-finite
/// loss or gradient, or an unchanged weight vector.
fn check_run(what: &str, run: &serde_json::Value, failures: &mut Vec<String>) {
    let u = |key: &str| run[key].as_u64().unwrap_or(0);
    let flag = |key: &str| run[key].as_bool().unwrap_or(false);

    if !flag("all_params_on_device") {
        failures.push(format!("{what} left parameters on the host"));
    }
    if !flag("losses_finite") {
        failures.push(format!("{what} produced non-finite losses"));
    }
    if !flag("grad_norm_finite") {
        failures.push(format!(
            "{what} produced a missing or non-finite gradient norm ({})",
            run["final_grad_norm"]
        ));
    }
    if !flag("weights_changed") {
        failures.push(format!(
            "{what} finished with unchanged weights — the optimizer never updated"
        ));
    }
    let (steps, required) = (u("optimizer_steps"), u("required_optimizer_steps"));
    if steps < required {
        failures.push(format!(
            "{what} took {steps} optimizer steps, {required} required"
        ));
    }
    if u("micro_batches") != u("batches") {
        failures.push(format!(
            "{what} consumed {} micro-batches from {} batches",
            u("micro_batches"),
            u("batches")
        ));
    }
    if u("global_step") != steps {
        failures.push(format!(
            "{what} reports global_step {} for {steps} optimizer steps",
            u("global_step")
        ));
    }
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
    // Device memory baseline after the setup allocations above: every
    // training buffer is dropped before the post-run leak check.
    let memory_baseline = t4_cuda::memory_stats();

    // --- full fine-tuning ------------------------------------------------
    let full_batches = batch_plan(FULL_MIN_STEPS, 1);
    let full = run_training(
        "full",
        &root,
        TrainingMode::FullFinetuning,
        1e-2,
        1,
        full_batches,
        FULL_MIN_STEPS,
        &|_m| Ok(()),
    );
    check_run("full fine-tuning", &full, &mut failures);
    report["full_finetuning"] = full;

    // --- LoRA ------------------------------------------------------------
    let lora_batches = batch_plan(ADAPTER_MIN_STEPS, 0);
    let lora = run_training(
        "lora",
        &root,
        TrainingMode::Lora,
        1e-2,
        1,
        lora_batches,
        ADAPTER_MIN_STEPS,
        &|m| {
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
        },
    );
    check_run("LoRA training", &lora, &mut failures);
    report["lora"] = lora;

    // --- NF4 QLoRA -------------------------------------------------------
    let qlora_batches = batch_plan(ADAPTER_MIN_STEPS, 0);
    let qlora = run_training(
        "qlora",
        &root,
        TrainingMode::Qlora,
        1e-2,
        1,
        qlora_batches,
        ADAPTER_MIN_STEPS,
        &|m| {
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
        },
    );
    check_run("NF4 QLoRA training", &qlora, &mut failures);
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
            &batches(ADAPTER_MIN_STEPS * GRAD_ACCUM, BATCH_ROWS, SEQ_LEN),
            Some(ckpt_dir.to_str().unwrap()),
        )
        .expect("train for checkpoint");
    if run.checkpoints.len() < 2 {
        failures.push(format!(
            "checkpoint_every_steps = 1 wrote {} checkpoint(s) for {} optimizer steps",
            run.checkpoints.len(),
            run.steps_done
        ));
    }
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

    // --- memory after cleanup --------------------------------------------
    // Every model (and its device buffers) is dropped here; the counters must
    // be back where they started, with no unbalanced free.
    drop(model);
    let after_cleanup = t4_cuda::memory_stats();
    report["memory_after_cleanup"] = json!({
        "baseline_live_buffers": memory_baseline.live_buffers,
        "baseline_allocated_bytes": memory_baseline.allocated_bytes,
        "live_buffers": after_cleanup.live_buffers,
        "allocated_bytes": after_cleanup.allocated_bytes,
        "total_allocations": after_cleanup.total_allocations,
        "total_frees": after_cleanup.total_frees,
        "accounting_errors": after_cleanup.accounting_errors,
        "returned_to_baseline": after_cleanup.live_buffers == memory_baseline.live_buffers
            && after_cleanup.allocated_bytes == memory_baseline.allocated_bytes,
    });
    if after_cleanup.live_buffers != memory_baseline.live_buffers
        || after_cleanup.allocated_bytes != memory_baseline.allocated_bytes
    {
        failures.push(format!(
            "device memory did not return to its baseline: {} live buffer(s) / {} bytes, \
             baseline {} / {}",
            after_cleanup.live_buffers,
            after_cleanup.allocated_bytes,
            memory_baseline.live_buffers,
            memory_baseline.allocated_bytes
        ));
    }
    if after_cleanup.accounting_errors != 0 {
        failures.push(format!(
            "{} unbalanced CUDA free(s) (accounting_errors)",
            after_cleanup.accounting_errors
        ));
    }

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
