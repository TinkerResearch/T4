//! Phase 23 — end-to-end GPU training integration (acceptance tests).
//!
//! These tests exercise the **device-resident** execution path:
//! `Tensor -> Autograd -> Model -> LoRA/QLoRA -> Loss -> Optimizer ->
//! Trainer`, asserting at every step that the data really is on the GPU
//! (`tensor.device()`), that gradients exist there, and that parameters
//! actually change.
//!
//! They need a real CUDA device **and** a build with `cuda-kernels`
//! (`cargo test --features cuda-kernels -p t4-testsuite --test gpu_phase23`).
//! Without either, every test prints a SKIP line with the reason and
//! returns — never a silent pass. There is no CPU fallback inside these
//! tests: a "GPU" run that silently executes on the host would fail the
//! device assertions.

use std::path::PathBuf;

use t4_autograd::nn as ann;
use t4_autograd::ops as aops;
use t4_autograd::Var;
use t4_core::{DType, Device, Shape};
use t4_models::lora::{enable_lora, LoraConfig};
use t4_models::qlora::{enable_qlora, QloraConfig};
use t4_models::{demo, from_pretrained, CausalLM};
use t4_optim::{AdamW, Optimizer};
use t4_quant::FourBitScheme;
use t4_tensor::{Storage, Tensor};
use t4_trainer::{
    latest_checkpoint, restore_checkpoint, LrSchedule, Trainer, TrainerConfig, TrainingBatch,
    TrainingMode,
};

/// `T4_REQUIRE_GPU=1` turns a skip into a hard failure (the Colab
/// validation sets it, so a broken build can never look like a pass).
fn require_gpu() -> bool {
    matches!(std::env::var("T4_REQUIRE_GPU"), Ok(v) if v != "0")
}

fn skip(reason: String) {
    if require_gpu() {
        panic!("GPU PHASE 23: REQUIRED but unavailable — {reason}");
    }
    println!("GPU PHASE 23: SKIP — {reason}");
}

/// The CUDA device, or `None` when this machine cannot run the path.
fn gpu_device() -> Option<Device> {
    // Installs the CUDA backend into the tensor engine (idempotent).
    if let Err(e) = t4_kernels::install_gpu_backend() {
        skip(format!("backend install failed: {e}"));
        return None;
    }
    if let Err(e) = t4_cuda::CudaContext::new(0) {
        skip(format!("no usable CUDA device: {e}"));
        return None;
    }
    let dev = Device::Cuda { index: 0 };
    // A real allocation proves the backend end to end (driver + kernels).
    match Tensor::zeros_on(dev, Shape::new(vec![1]).unwrap(), DType::F32) {
        Ok(_) => Some(dev),
        Err(e) => {
            skip(format!("device allocation failed: {e}"));
            None
        }
    }
}

macro_rules! gpu_or_skip {
    () => {
        match gpu_device() {
            Some(d) => d,
            None => return,
        }
    };
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    let dir = std::env::temp_dir()
        .join(format!("t4_phase23_{}", std::process::id()))
        .join(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    Scratch(dir)
}

/// A fresh copy of the demo checkpoint (independent Vars, host-side).
fn demo_model(tag: &str) -> (Scratch, CausalLM) {
    let dir = scratch(tag);
    demo::write_demo_checkpoint(&dir.0).expect("write demo checkpoint");
    let model = from_pretrained(dir.0.to_str().unwrap()).expect("load demo model");
    (dir, model)
}

fn ids_tensor(rows: usize, seq: usize, seed: u64) -> Tensor {
    let n = rows * seq;
    let vals: Vec<f64> = (0..n)
        .map(|i| ((i as u64 * 31 + seed * 17) % 97) as f64)
        .collect();
    Tensor::from_f64s(vals, Shape::new(vec![rows, seq]).unwrap(), DType::I64).unwrap()
}

fn batches(n: usize) -> Vec<TrainingBatch> {
    (0..n)
        .map(|i| TrainingBatch::from_ids(ids_tensor(2, 8, i as u64)))
        .collect()
}

fn full_ft_config(lr: f64, epochs: usize) -> TrainerConfig {
    TrainerConfig {
        mode: TrainingMode::FullFinetuning,
        epochs,
        batch_size: 2,
        gradient_accumulation: 1,
        learning_rate: lr,
        schedule: LrSchedule::Constant,
        max_grad_norm: Some(1.0),
        checkpoint_every_steps: None,
        auto_recovery: false,
        seed: 7,
        ..Default::default()
    }
}

fn params_snapshot(model: &CausalLM) -> Vec<(String, Vec<f64>)> {
    model
        .named_parameters()
        .iter()
        .map(|(n, v)| (n.clone(), v.data().to_f64s()))
        .collect()
}

fn assert_all_params_on(model: &CausalLM, device: Device, what: &str) {
    for (name, v) in model.named_parameters() {
        assert_eq!(
            v.data().device(),
            device,
            "{what}: parameter '{name}' is not on {device}"
        );
    }
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "compared tensors have different sizes");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

// ---------------------------------------------------------------------------
// 1. CUDA tensor allocation and arithmetic
// ---------------------------------------------------------------------------

#[test]
fn gpu_tensor_alloc_and_arithmetic_match_cpu() {
    let dev = gpu_or_skip!();

    // Allocation: zeros/ones/full are real device buffers.
    let z = Tensor::zeros_on(dev, Shape::new(vec![4, 5]).unwrap(), DType::F32).unwrap();
    assert_eq!(z.device(), dev);
    assert!(z.is_cuda());
    assert!(z.to_f64s().iter().all(|&v| v == 0.0));
    let o = Tensor::ones_on(dev, Shape::new(vec![3]).unwrap(), DType::F32).unwrap();
    assert_eq!(o.device(), dev);
    assert_eq!(o.to_f64s(), vec![1.0, 1.0, 1.0]);

    // Elementwise + broadcast + matmul + reduce + softmax, against the CPU.
    let a_host = Tensor::rand(Shape::new(vec![4, 5]).unwrap(), DType::F32, 3).unwrap();
    let b_host = Tensor::rand(Shape::new(vec![5, 6]).unwrap(), DType::F32, 4).unwrap();
    let bias_host = Tensor::rand(Shape::new(vec![6]).unwrap(), DType::F32, 5).unwrap();
    let a = a_host.to_device(dev).unwrap();
    let b = b_host.to_device(dev).unwrap();
    let bias = bias_host.to_device(dev).unwrap();

    let mm_gpu = a.matmul(&b).unwrap().add(&bias).unwrap();
    assert_eq!(mm_gpu.device(), dev);
    let mm_cpu = a_host.matmul(&b_host).unwrap().add(&bias_host).unwrap();
    let d = max_abs_diff(&mm_gpu.to_f64s(), &mm_cpu.to_f64s());
    assert!(d < 1e-5, "matmul+bias differs from CPU by {d}");

    let t_gpu = a.transpose(0, 1).unwrap().mul_scalar(2.0).unwrap();
    assert_eq!(t_gpu.device(), dev);
    let t_cpu = a_host.transpose(0, 1).unwrap().mul_scalar(2.0).unwrap();
    assert!(max_abs_diff(&t_gpu.to_f64s(), &t_cpu.to_f64s()) < 1e-6);

    let s_gpu = mm_gpu.sum_all().unwrap();
    assert_eq!(s_gpu.device(), dev);
    assert!(
        (s_gpu.item_f64().unwrap() - mm_cpu.sum_all().unwrap().item_f64().unwrap()).abs() < 1e-3
    );

    let sm_gpu = mm_gpu.softmax().unwrap();
    assert_eq!(sm_gpu.device(), dev);
    let sm_cpu = mm_cpu.softmax().unwrap();
    assert!(
        max_abs_diff(&sm_gpu.to_f64s(), &sm_cpu.to_f64s()) < 1e-6,
        "softmax differs from CPU"
    );

    // A strided view (transpose) is handled by the strided copy kernel.
    let view = mm_gpu.transpose(0, 1).unwrap();
    assert_eq!(view.dims(), vec![6, 4]);
    assert_eq!(view.device(), dev);
    let view_cpu = mm_cpu.transpose(0, 1).unwrap();
    assert!(max_abs_diff(&view.to_f64s(), &view_cpu.to_f64s()) < 1e-5);
}

// ---------------------------------------------------------------------------
// 2. GPU-resident transformer forward pass
// ---------------------------------------------------------------------------

#[test]
fn gpu_transformer_forward_is_device_resident() {
    let dev = gpu_or_skip!();
    let (_dir, mut model) = demo_model("forward");
    let moved = model.to_device(dev).unwrap();
    assert!(moved > 0, "no parameter moved to the device");
    assert_all_params_on(&model, dev, "forward");

    let ids = ids_tensor(2, 8, 11);
    let logits = model.forward(&ids).unwrap();
    assert_eq!(
        logits.data().device(),
        dev,
        "logits must stay on the device"
    );
    assert_eq!(logits.dims(), vec![2, 8, 97]);
    let vals = logits.data().to_f64s();
    assert!(
        vals.iter().all(|v| v.is_finite()),
        "logits contain non-finite values"
    );

    // Same weights, host path: the device forward must agree numerically.
    let (_dir2, cpu_model) = demo_model("forward_cpu");
    let cpu_logits = cpu_model.forward(&ids).unwrap();
    assert_eq!(cpu_logits.data().device(), Device::Cpu);
    let d = max_abs_diff(&vals, &cpu_logits.data().to_f64s());
    assert!(
        d < 1e-3,
        "device forward differs from the CPU reference by {d}"
    );
}

// ---------------------------------------------------------------------------
// 3. Causal LM loss
// ---------------------------------------------------------------------------

#[test]
fn gpu_causal_lm_loss_matches_cpu() {
    let dev = gpu_or_skip!();
    let (_dir, mut model) = demo_model("loss");
    model.to_device(dev).unwrap();
    let ids = ids_tensor(2, 8, 21);
    let logits = model.forward(&ids).unwrap();
    let loss = ann::causal_lm_loss(&logits, &ids).unwrap();
    assert_eq!(
        loss.data().device(),
        dev,
        "the loss must be computed on the device"
    );
    assert_eq!(loss.data().numel(), 1);
    let gpu_loss = loss.data().item_f64().unwrap();
    assert!(gpu_loss.is_finite() && gpu_loss > 0.0, "loss {gpu_loss}");

    let (_dir2, cpu_model) = demo_model("loss_cpu");
    let cpu_logits = cpu_model.forward(&ids).unwrap();
    let cpu_loss = ann::causal_lm_loss(&cpu_logits, &ids)
        .unwrap()
        .data()
        .item_f64()
        .unwrap();
    assert!(
        (gpu_loss - cpu_loss).abs() < 1e-3,
        "device loss {gpu_loss} vs CPU {cpu_loss}"
    );

    // Masked variant (assistant-only labels) takes the same fused path.
    let labels = Tensor::from_f64s(
        (0..16)
            .map(|i| if i % 3 == 0 { -100.0 } else { (i % 97) as f64 })
            .collect(),
        Shape::new(vec![2, 8]).unwrap(),
        DType::I64,
    )
    .unwrap();
    let masked = ann::causal_lm_loss_masked(&logits, &labels, -100).unwrap();
    assert_eq!(masked.data().device(), dev);
    assert!(masked.data().item_f64().unwrap().is_finite());
}

// ---------------------------------------------------------------------------
// 4. Backpropagation
// ---------------------------------------------------------------------------

#[test]
fn gpu_backward_produces_device_gradients() {
    let dev = gpu_or_skip!();
    let (_dir, mut model) = demo_model("backward");
    model.to_device(dev).unwrap();
    let ids = ids_tensor(2, 8, 31);
    let logits = model.forward(&ids).unwrap();
    let loss = ann::causal_lm_loss(&logits, &ids).unwrap();
    loss.backward().unwrap();

    let mut checked = 0usize;
    for (name, v) in model.named_parameters() {
        if !v.requires_grad() {
            continue;
        }
        let g = v
            .grad()
            .unwrap_or_else(|| panic!("no gradient for '{name}'"));
        assert_eq!(g.device(), dev, "gradient of '{name}' left the device");
        assert_eq!(g.dims(), v.dims(), "gradient shape for '{name}'");
        let vals = g.to_f64s();
        assert!(
            vals.iter().all(|x| x.is_finite()),
            "gradient of '{name}' not finite"
        );
        assert!(
            vals.iter().any(|&x| x != 0.0),
            "gradient of '{name}' is all zeros — the graph is detached"
        );
        checked += 1;
    }
    assert!(checked > 0, "no trainable parameter received a gradient");
}

// ---------------------------------------------------------------------------
// 5. Parameter updates (AdamW on the device)
// ---------------------------------------------------------------------------

#[test]
fn gpu_adamw_updates_parameters_in_place_on_device() {
    let dev = gpu_or_skip!();
    let (_dir, mut model) = demo_model("update");
    model.to_device(dev).unwrap();

    // One manual step: forward -> backward -> clip -> AdamW.
    let ids = ids_tensor(2, 8, 41);
    let logits = model.forward(&ids).unwrap();
    let loss = ann::causal_lm_loss(&logits, &ids).unwrap();
    loss.backward().unwrap();
    let params: Vec<Var> = model
        .named_parameters()
        .into_iter()
        .filter(|(_, v)| v.requires_grad())
        .map(|(_, v)| v)
        .collect();
    let refs: Vec<&Var> = params.iter().collect();
    let norm = t4_autograd::clip_grad_norm(&refs, 1.0).unwrap();
    assert!(norm.is_finite());

    let before = params_snapshot(&model);
    let mut opt = AdamW::new(1e-2, 0.9, 0.999, 1e-8, 0.0);
    opt.step(&refs).unwrap();
    let after = params_snapshot(&model);

    let mut changed = 0usize;
    for ((name, b), (_, a)) in before.iter().zip(after.iter()) {
        assert_eq!(a.len(), b.len());
        let d = max_abs_diff(a, b);
        if d > 0.0 {
            changed += 1;
        }
        assert!(d.is_finite(), "parameter '{name}' became non-finite");
    }
    assert!(changed > 0, "AdamW did not change a single parameter");
    // The update itself must stay on the device.
    assert_all_params_on(&model, dev, "after AdamW");
    // Optimizer state lives on the device too.
    assert!(
        opt.device_state_len() > 0,
        "no device optimizer state was created"
    );
}

// ---------------------------------------------------------------------------
// 6. Multiple consecutive training steps
// ---------------------------------------------------------------------------

#[test]
fn gpu_trainer_runs_multiple_steps_and_keeps_state_on_device() {
    let dev = gpu_or_skip!();
    let (_dir, mut model) = demo_model("steps");
    model.to_device(dev).unwrap();
    let before = params_snapshot(&model);
    let batches = batches(3);
    let trainer = Trainer::new(full_ft_config(1e-2, 1));
    let run = trainer
        .train_supervised(&mut model, &batches, None)
        .unwrap();

    assert!(
        run.steps_done >= 3,
        "expected >= 3 optimizer steps, got {}",
        run.steps_done
    );
    assert_eq!(run.micro_losses.len(), 3, "one loss per micro-batch");
    for (i, l) in run.micro_losses.iter().enumerate() {
        assert!(l.is_finite(), "loss {i} is not finite: {l}");
    }
    let after = params_snapshot(&model);
    let changed = before
        .iter()
        .zip(after.iter())
        .filter(|((_, b), (_, a))| max_abs_diff(a, b) > 0.0)
        .count();
    assert!(changed > 0, "the trainer did not update any parameter");
    assert_all_params_on(&model, dev, "after training");
}

// ---------------------------------------------------------------------------
// 7. LoRA training on the device
// ---------------------------------------------------------------------------

#[test]
fn gpu_lora_training_updates_only_adapters() {
    let dev = gpu_or_skip!();
    let (_dir, mut model) = demo_model("lora");
    enable_lora(
        &mut model,
        &LoraConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: Vec::new(),
            seed: 7,
            dropout: 0.0,
        },
    )
    .unwrap();
    model.to_device(dev).unwrap();
    assert_all_params_on(&model, dev, "lora base");
    for (name, v) in model.lora_parameters() {
        assert_eq!(
            v.data().device(),
            dev,
            "adapter '{name}' is not on the device"
        );
    }

    let base_before: Vec<Vec<f64>> = model
        .named_parameters()
        .iter()
        .map(|(_, v)| v.data().to_f64s())
        .collect();
    let adapter_before: Vec<Vec<f64>> = model
        .lora_parameters()
        .iter()
        .map(|(_, v)| v.data().to_f64s())
        .collect();

    let mut cfg = full_ft_config(1e-2, 1);
    cfg.mode = TrainingMode::Lora;
    let trainer = Trainer::new(cfg);
    let run = trainer
        .train_supervised(&mut model, &batches(2), None)
        .unwrap();
    assert!(run.steps_done >= 2);
    assert!(run.micro_losses.iter().all(|l| l.is_finite()));

    let base_after: Vec<Vec<f64>> = model
        .named_parameters()
        .iter()
        .map(|(_, v)| v.data().to_f64s())
        .collect();
    for (i, (b, a)) in base_before.iter().zip(base_after.iter()).enumerate() {
        assert_eq!(
            b, a,
            "frozen base parameter {i} changed during LoRA training"
        );
    }
    let adapter_after: Vec<Vec<f64>> = model
        .lora_parameters()
        .iter()
        .map(|(_, v)| v.data().to_f64s())
        .collect();
    let changed = adapter_before
        .iter()
        .zip(adapter_after.iter())
        .filter(|(b, a)| max_abs_diff(a, b) > 0.0)
        .count();
    assert!(
        changed > 0,
        "no adapter weight changed during LoRA training"
    );
    assert_all_params_on(&model, dev, "after LoRA training");
}

// ---------------------------------------------------------------------------
// 8. NF4 QLoRA training on the device
// ---------------------------------------------------------------------------

#[test]
fn gpu_qlora_nf4_training_runs_on_device() {
    let dev = gpu_or_skip!();
    let (_dir, mut model) = demo_model("qlora");
    enable_qlora(
        &mut model,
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
    .unwrap();
    model.to_device(dev).unwrap();
    assert!(model.has_qlora());
    assert_all_params_on(&model, dev, "qlora base");

    // The device path dequantizes the packed payload with the CUDA kernel;
    // the CPU path decodes it in `t4_quant::linear_4bit`. Same checkpoint,
    // same payload: the logits must agree.
    let (_cpu_dir, mut cpu_model) = demo_model("qlora_cpu");
    enable_qlora(
        &mut cpu_model,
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
    .unwrap();
    let ids = ids_tensor(2, 8, 46);
    let gpu_logits = model.forward(&ids).unwrap();
    let cpu_logits = cpu_model.forward(&ids).unwrap();
    assert_eq!(gpu_logits.data().device(), dev);
    let qdiff = max_abs_diff(&gpu_logits.data().to_f64s(), &cpu_logits.data().to_f64s());
    assert!(
        qdiff < 2e-3,
        "device NF4 forward differs from CPU by {qdiff}"
    );
    let dequant_before: Vec<Vec<f64>> = model
        .named_parameters()
        .iter()
        .map(|(_, v)| v.data().to_f64s())
        .collect();
    let adapter_before: Vec<Vec<f64>> = model
        .lora_parameters()
        .iter()
        .map(|(_, v)| v.data().to_f64s())
        .collect();

    let mut cfg = full_ft_config(1e-2, 1);
    cfg.mode = TrainingMode::Qlora;
    let trainer = Trainer::new(cfg);
    let run = trainer
        .train_supervised(&mut model, &batches(2), None)
        .unwrap();
    assert!(
        run.steps_done >= 2,
        "QLoRA run took {} steps",
        run.steps_done
    );
    assert!(run.micro_losses.iter().all(|l| l.is_finite()));

    // The dequantized NF4 base is frozen bit-for-bit; the adapters moved.
    let dequant_after: Vec<Vec<f64>> = model
        .named_parameters()
        .iter()
        .map(|(_, v)| v.data().to_f64s())
        .collect();
    for (i, (b, a)) in dequant_before.iter().zip(dequant_after.iter()).enumerate() {
        assert_eq!(
            b, a,
            "quantized base parameter {i} changed during QLoRA training"
        );
    }
    let adapter_after: Vec<Vec<f64>> = model
        .lora_parameters()
        .iter()
        .map(|(_, v)| v.data().to_f64s())
        .collect();
    let changed = adapter_before
        .iter()
        .zip(adapter_after.iter())
        .filter(|(b, a)| max_abs_diff(a, b) > 0.0)
        .count();
    assert!(
        changed > 0,
        "no adapter weight changed during QLoRA training"
    );
    assert_all_params_on(&model, dev, "after QLoRA training");
}

// ---------------------------------------------------------------------------
// 9. Checkpoint round-trip
// ---------------------------------------------------------------------------

#[test]
fn gpu_checkpoint_round_trip_restores_device_state() {
    let dev = gpu_or_skip!();
    let dir = scratch("checkpoint");
    let (_model_dir, mut model) = demo_model("checkpoint_src");
    model.to_device(dev).unwrap();
    let out = dir.0.join("run");
    let mut cfg = full_ft_config(1e-2, 1);
    cfg.checkpoint_every_steps = Some(1);
    let trainer = Trainer::new(cfg);
    let run = trainer
        .train_supervised(&mut model, &batches(2), Some(out.to_str().unwrap()))
        .unwrap();
    assert!(run.steps_done >= 2);
    let trained = params_snapshot(&model);
    let ckpt = run
        .checkpoints
        .last()
        .cloned()
        .or_else(|| latest_checkpoint(&out))
        .expect("the run wrote no checkpoint");

    // Fresh host-side model, moved to the device, then restored.
    let (_fresh_dir, mut fresh) = demo_model("checkpoint_dst");
    fresh.to_device(dev).unwrap();
    let mut opt = AdamW::new(1e-2, 0.9, 0.999, 1e-8, 0.0);
    let state = restore_checkpoint(&fresh, &mut opt, &ckpt).unwrap();
    assert!(state.step >= 2, "restored step {}", state.step);
    assert_all_params_on(&fresh, dev, "after restore");

    let restored = params_snapshot(&fresh);
    for ((name, a), (_, b)) in trained.iter().zip(restored.iter()) {
        assert!(
            max_abs_diff(a, b) == 0.0,
            "restored parameter '{name}' is not bit-identical to the trained one"
        );
    }
    // The optimizer state came back as device state: one more step must
    // run entirely on the GPU.
    assert!(
        opt.device_state_len() > 0,
        "restored optimizer state is not on the device"
    );
    let ids = ids_tensor(2, 8, 91);
    let logits = fresh.forward(&ids).unwrap();
    let loss = ann::causal_lm_loss(&logits, &ids).unwrap();
    loss.backward().unwrap();
    let params: Vec<Var> = fresh
        .named_parameters()
        .into_iter()
        .filter(|(_, v)| v.requires_grad())
        .map(|(_, v)| v)
        .collect();
    let refs: Vec<&Var> = params.iter().collect();
    opt.step(&refs).unwrap();
    assert_all_params_on(&fresh, dev, "after resumed step");
}

// ---------------------------------------------------------------------------
// 9b. Checkpoint serialization: device tensors, dtypes, multi-step saves
// ---------------------------------------------------------------------------

#[test]
fn gpu_checkpoint_serializes_cuda_f32_tensor() {
    let dev = gpu_or_skip!();
    let dir = scratch("tensor_ckpt");
    let path = dir.0.join("tensor.safetensors");

    let host = Tensor::rand(Shape::new(vec![4, 3]).unwrap(), DType::F32, 77).unwrap();
    let on_device = host.to_device(dev).unwrap();
    assert_eq!(on_device.device(), dev);
    let expected = host.to_f64s();

    t4_export::safetensors::write_file(
        path.to_str().unwrap(),
        &[("w".to_string(), on_device)],
        None,
    )
    .unwrap();

    let file = t4_export::safetensors::read_file(path.to_str().unwrap()).unwrap();
    let (name, saved) = &file.tensors[0];
    assert_eq!(name, "w");
    assert_eq!(
        saved.dtype(),
        DType::F32,
        "the checkpoint must keep the tensor's F32 dtype"
    );
    assert_eq!(saved.dims(), &[4, 3], "shape changed on save");
    assert_eq!(saved.device(), Device::Cpu, "checkpoints are host files");
    assert_eq!(
        saved.to_f64s(),
        expected,
        "CUDA f32 payload changed on save"
    );

    // Restoring to CUDA is explicit and keeps values, shape and dtype.
    let restored = saved.to_device(dev).unwrap();
    assert_eq!(restored.device(), dev);
    assert_eq!(restored.dtype(), DType::F32);
    assert_eq!(restored.dims(), &[4, 3]);
    assert_eq!(restored.to_f64s(), expected);

    // A strided device view serializes its logical order.
    let view_src = Tensor::rand(Shape::new(vec![2, 3]).unwrap(), DType::F32, 78)
        .unwrap()
        .to_device(dev)
        .unwrap();
    let view = view_src.transpose(0, 1).unwrap();
    assert_eq!(view.device(), dev);
    let view_path = dir.0.join("view.safetensors");
    t4_export::safetensors::write_file(
        view_path.to_str().unwrap(),
        &[("v".to_string(), view.clone())],
        None,
    )
    .unwrap();
    let file = t4_export::safetensors::read_file(view_path.to_str().unwrap()).unwrap();
    assert_eq!(file.tensors[0].1.dims(), &[3, 2]);
    assert_eq!(file.tensors[0].1.to_f64s(), view.to_f64s());
}

#[test]
fn gpu_checkpoint_dtype_coverage_and_explicit_unsupported_errors() {
    let dev = gpu_or_skip!();
    let dir = scratch("dtype_ckpt");

    // The device engine is F32-only. F64/I64 uploads must be refused with a
    // clear error, never silently narrowed to f32.
    let f64_host =
        Tensor::from_f64s(vec![1.5, -2.25], Shape::new(vec![2]).unwrap(), DType::F64).unwrap();
    let err = f64_host
        .to_device(dev)
        .expect_err("F64 CUDA storage is unsupported; to_device must refuse it");
    assert!(
        err.to_string().contains("F32"),
        "the F64-on-CUDA error must name the supported dtype: {err}"
    );
    let i64_host =
        Tensor::from_storage(Storage::I64(vec![1, 2]), Shape::new(vec![2]).unwrap()).unwrap();
    assert!(
        i64_host.to_device(dev).is_err(),
        "I64 CUDA storage is unsupported; to_device must refuse it"
    );

    // Those dtypes still round-trip through the checkpoint writer with
    // their own width (F64 optimizer moments, I64 step counters).
    let f64_vals = vec![0.1, -0.1, 1.0 / 3.0];
    let i64_vals = vec![i64::MAX, (1i64 << 53) + 1, -1];
    let f64_t = Tensor::from_f64s(
        f64_vals.clone(),
        Shape::new(vec![f64_vals.len()]).unwrap(),
        DType::F64,
    )
    .unwrap();
    let i64_t = Tensor::from_storage(
        Storage::I64(i64_vals.clone()),
        Shape::new(vec![i64_vals.len()]).unwrap(),
    )
    .unwrap();
    let path = dir.0.join("dtypes.safetensors");
    t4_export::safetensors::write_file(
        path.to_str().unwrap(),
        &[("f64".to_string(), f64_t), ("i64".to_string(), i64_t)],
        None,
    )
    .unwrap();
    let file = t4_export::safetensors::read_file(path.to_str().unwrap()).unwrap();
    let by_name: std::collections::HashMap<&str, &Tensor> =
        file.tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let got_f64 = by_name.get("f64").expect("f64 tensor missing");
    assert_eq!(got_f64.dtype(), DType::F64);
    assert_eq!(got_f64.to_f64s(), f64_vals);
    let got_i64 = by_name.get("i64").expect("i64 tensor missing");
    assert_eq!(got_i64.dtype(), DType::I64);
    assert_eq!(
        got_i64.to_i64s(),
        i64_vals,
        "i64 values above 2^53 must keep every bit"
    );
}

#[test]
fn gpu_checkpoint_after_multiple_optimizer_steps_round_trips() {
    let dev = gpu_or_skip!();
    let dir = scratch("multi_step_ckpt");
    let (_model_dir, mut model) = demo_model("multi_step_src");
    model.to_device(dev).unwrap();
    let out = dir.0.join("run");
    let mut cfg = full_ft_config(1e-2, 2);
    cfg.checkpoint_every_steps = Some(1);
    let trainer = Trainer::new(cfg);
    let run = trainer
        .train_supervised(&mut model, &batches(3), Some(out.to_str().unwrap()))
        .unwrap();
    assert!(
        run.steps_done >= 4,
        "the multi-step run took only {} steps",
        run.steps_done
    );
    assert_eq!(
        run.checkpoints.len(),
        run.steps_done,
        "checkpoint_every_steps=1 must write one checkpoint per optimizer step"
    );
    let trained = params_snapshot(&model);
    let last = run
        .checkpoints
        .last()
        .cloned()
        .expect("the run wrote no checkpoint");

    let (_fresh_dir, mut fresh) = demo_model("multi_step_dst");
    fresh.to_device(dev).unwrap();
    let mut opt = AdamW::new(1e-2, 0.9, 0.999, 1e-8, 0.0);
    let state = restore_checkpoint(&fresh, &mut opt, &last).unwrap();
    assert_eq!(
        state.step, run.global_step,
        "restored step counter does not match the saved one"
    );
    assert_all_params_on(&fresh, dev, "after multi-step restore");
    assert!(
        opt.device_state_len() > 0,
        "optimizer state did not restore onto the device"
    );
    let restored = params_snapshot(&fresh);
    for ((name, a), (_, b)) in trained.iter().zip(restored.iter()) {
        assert_eq!(a, b, "parameter '{name}' changed across the checkpoint");
    }

    // A resumed optimizer step must stay on the device and move the weights.
    let ids = ids_tensor(2, 8, 123);
    let loss = ann::causal_lm_loss(&fresh.forward(&ids).unwrap(), &ids).unwrap();
    loss.backward().unwrap();
    let params: Vec<Var> = fresh
        .named_parameters()
        .into_iter()
        .filter(|(_, v)| v.requires_grad())
        .map(|(_, v)| v)
        .collect();
    let refs: Vec<&Var> = params.iter().collect();
    opt.step(&refs).unwrap();
    assert_all_params_on(&fresh, dev, "after resumed multi-step");
    let after = params_snapshot(&fresh);
    assert!(
        after
            .iter()
            .zip(restored.iter())
            .any(|((_, a), (_, b))| max_abs_diff(a, b) > 0.0),
        "the resumed step changed no parameter"
    );
}

// ---------------------------------------------------------------------------
// 10. Numerical correctness against the CPU reference
// ---------------------------------------------------------------------------

#[test]
fn gpu_matches_cpu_reference_for_forward_loss_grads_and_one_step() {
    let dev = gpu_or_skip!();
    let (_dir, mut gpu_model) = demo_model("numerics_gpu");
    let (_dir2, cpu_model) = demo_model("numerics_cpu");
    gpu_model.to_device(dev).unwrap();
    assert_eq!(cpu_model.device(), Device::Cpu);

    let ids = ids_tensor(2, 8, 5);
    let labels = Tensor::from_f64s(
        (0..16).map(|i| (i * 7 % 97) as f64).collect(),
        Shape::new(vec![2, 8]).unwrap(),
        DType::I64,
    )
    .unwrap();

    // Forward + loss.
    let g_logits = gpu_model.forward(&ids).unwrap();
    let c_logits = cpu_model.forward(&ids).unwrap();
    let fwd = max_abs_diff(&g_logits.data().to_f64s(), &c_logits.data().to_f64s());
    assert!(fwd < 1e-3, "forward logits differ by {fwd}");

    let g_loss = ann::causal_lm_loss(&g_logits, &labels).unwrap();
    let c_loss = ann::causal_lm_loss(&c_logits, &labels).unwrap();
    let gl = g_loss.data().item_f64().unwrap();
    let cl = c_loss.data().item_f64().unwrap();
    assert!((gl - cl).abs() < 1e-4, "loss {gl} vs CPU {cl}");

    // Gradients of every parameter.
    g_loss.backward().unwrap();
    c_loss.backward().unwrap();
    let mut worst = 0.0f64;
    let mut worst_name = String::new();
    for ((name, gv), (_, cv)) in gpu_model
        .named_parameters()
        .iter()
        .zip(cpu_model.named_parameters().iter())
    {
        let g = gv
            .grad()
            .unwrap_or_else(|| panic!("no GPU grad for '{name}'"));
        let c = cv
            .grad()
            .unwrap_or_else(|| panic!("no CPU grad for '{name}'"));
        let d = max_abs_diff(&g.to_f64s(), &c.to_f64s());
        if d > worst {
            worst = d;
            worst_name = name.clone();
        }
    }
    assert!(
        worst < 5e-4,
        "gradient '{worst_name}' differs from CPU by {worst}"
    );

    // One AdamW step with identical hyperparameters.
    let g_params: Vec<Var> = gpu_model
        .named_parameters()
        .into_iter()
        .filter(|(_, v)| v.requires_grad())
        .map(|(_, v)| v)
        .collect();
    let c_params: Vec<Var> = cpu_model
        .named_parameters()
        .into_iter()
        .filter(|(_, v)| v.requires_grad())
        .map(|(_, v)| v)
        .collect();
    let grefs: Vec<&Var> = g_params.iter().collect();
    let crefs: Vec<&Var> = c_params.iter().collect();
    let mut gopt = AdamW::new(1e-3, 0.9, 0.999, 1e-8, 0.01);
    let mut copt = AdamW::new(1e-3, 0.9, 0.999, 1e-8, 0.01);
    gopt.step(&grefs).unwrap();
    copt.step(&crefs).unwrap();

    let mut worst_step = 0.0f64;
    let mut worst_step_name = String::new();
    for ((name, gv), (_, cv)) in gpu_model
        .named_parameters()
        .iter()
        .zip(cpu_model.named_parameters().iter())
    {
        let d = max_abs_diff(&gv.data().to_f64s(), &cv.data().to_f64s());
        if d > worst_step {
            worst_step = d;
            worst_step_name = name.clone();
        }
    }
    // The device path runs AdamW in F32 while the CPU reference keeps F64
    // moments; a few ulp per element is expected, divergence is not.
    assert!(
        worst_step < 2e-5,
        "parameter '{worst_step_name}' after one step differs from CPU by {worst_step}"
    );
}

// ---------------------------------------------------------------------------
// 11. Regression: division preserves the operand device
// ---------------------------------------------------------------------------

#[test]
fn gpu_division_preserves_device_and_mismatch_still_errors() {
    let dev = gpu_or_skip!();
    let a_host = Tensor::rand(Shape::new(vec![2, 3]).unwrap(), DType::F32, 101).unwrap();
    let b_host = Tensor::rand(Shape::new(vec![2, 3]).unwrap(), DType::F32, 102)
        .unwrap()
        .add_scalar(2.0)
        .unwrap();
    let a = a_host.to_device(dev).unwrap();
    let b = b_host.to_device(dev).unwrap();

    // CUDA tensor / scalar.
    let q_gpu = a.div_scalar(2.5).unwrap();
    assert_eq!(q_gpu.device(), dev);
    let q_cpu = a_host.div_scalar(2.5).unwrap();
    assert!(max_abs_diff(&q_gpu.to_f64s(), &q_cpu.to_f64s()) < 1e-6);

    // Scalar / CUDA tensor (the scalar constant is allocated on the device).
    let three = Tensor::full_on(dev, Shape::scalar(), DType::F32, 3.0).unwrap();
    let r_gpu = three.div(&a).unwrap();
    assert_eq!(r_gpu.device(), dev);
    let three_cpu = Tensor::full(Shape::scalar(), DType::F32, 3.0).unwrap();
    let r_cpu = three_cpu.div(&a_host).unwrap();
    assert!(max_abs_diff(&r_gpu.to_f64s(), &r_cpu.to_f64s()) < 1e-6);

    // CUDA tensor / CUDA tensor.
    let d_gpu = a.div(&b).unwrap();
    assert_eq!(d_gpu.device(), dev);
    let d_cpu = a_host.div(&b_host).unwrap();
    assert!(max_abs_diff(&d_gpu.to_f64s(), &d_cpu.to_f64s()) < 1e-6);

    // A genuinely mixed pair is still rejected explicitly, never moved.
    let err = a_host.div(&a).unwrap_err().to_string();
    assert!(
        err.contains("different devices"),
        "expected an explicit device-mismatch error, got: {err}"
    );
}

#[test]
fn gpu_division_forward_and_backward_stay_on_device() {
    let dev = gpu_or_skip!();
    let a_host = Tensor::rand(Shape::new(vec![2, 3]).unwrap(), DType::F32, 111).unwrap();
    let b_host = Tensor::rand(Shape::new(vec![2, 3]).unwrap(), DType::F32, 112)
        .unwrap()
        .add_scalar(2.0)
        .unwrap();

    let a = Var::from_tensor(a_host.to_device(dev).unwrap(), true);
    let b = Var::from_tensor(b_host.to_device(dev).unwrap(), true);
    let y = aops::div(&a, &b).unwrap();
    assert_eq!(y.data().device(), dev);
    let loss = aops::sum_all(&y).unwrap();
    loss.backward().unwrap();

    let ga = a.grad().unwrap();
    let gb = b.grad().unwrap();
    assert_eq!(
        ga.device(),
        dev,
        "gradient of the numerator left the device"
    );
    assert_eq!(
        gb.device(),
        dev,
        "gradient of the denominator left the device"
    );
    let (av, bv) = (a_host.to_f64s(), b_host.to_f64s());
    let ga_want: Vec<f64> = bv.iter().map(|v| 1.0 / v).collect();
    let gb_want: Vec<f64> = av
        .iter()
        .zip(bv.iter())
        .map(|(x, y)| -x / (y * y))
        .collect();
    assert!(max_abs_diff(&ga.to_f64s(), &ga_want) < 1e-6);
    assert!(max_abs_diff(&gb.to_f64s(), &gb_want) < 1e-6);

    // Scalar division backward: d(x / v)/dx = 1 / v, still on the device.
    let c = Var::from_tensor(a_host.to_device(dev).unwrap(), true);
    let z = aops::div_scalar(&c, 4.0).unwrap();
    aops::sum_all(&z).unwrap().backward().unwrap();
    let gc = c.grad().unwrap();
    assert_eq!(gc.device(), dev);
    assert!(gc.to_f64s().iter().all(|v| (v - 0.25).abs() < 1e-6));
}

// ---------------------------------------------------------------------------
// 12. Regression: normalization constants and autograd closure tensors
// ---------------------------------------------------------------------------

#[test]
fn gpu_normalization_constants_and_backward_stay_on_device() {
    let dev = gpu_or_skip!();
    let x_host = Tensor::rand(Shape::new(vec![2, 4]).unwrap(), DType::F32, 121).unwrap();
    let w_host = Tensor::rand(Shape::new(vec![4]).unwrap(), DType::F32, 122)
        .unwrap()
        .add_scalar(1.5)
        .unwrap();
    let b_host = Tensor::rand(Shape::new(vec![4]).unwrap(), DType::F32, 123).unwrap();

    let x = x_host.to_device(dev).unwrap();
    let w = w_host.to_device(dev).unwrap();
    let b = b_host.to_device(dev).unwrap();

    // Tensor-level forward: this is the path that used to build a CPU
    // `ones` tensor and divide it by a CUDA denominator.
    let y = x.rms_norm(&w, 1e-6).unwrap();
    assert_eq!(y.device(), dev, "rms_norm output left the device");
    let y_cpu = x_host.rms_norm(&w_host, 1e-6).unwrap();
    assert!(max_abs_diff(&y.to_f64s(), &y_cpu.to_f64s()) < 1e-5);

    let ln = x.layer_norm(&w, &b, 1e-5).unwrap();
    assert_eq!(ln.device(), dev, "layer_norm output left the device");
    let ln_cpu = x_host.layer_norm(&w_host, &b_host, 1e-5).unwrap();
    assert!(max_abs_diff(&ln.to_f64s(), &ln_cpu.to_f64s()) < 1e-5);

    // Autograd: the backward closure creates its `ones` / scalar constants
    // from the gradient's device, so both gradients must stay resident.
    let xv = Var::from_tensor(x, true);
    let wv = Var::from_tensor(w, true);
    let bv = Var::from_tensor(b, true);
    let out = aops::add(
        &ann::rms_norm(&xv, &wv, 1e-6).unwrap(),
        &ann::layer_norm(&xv, &wv, &bv, 1e-5).unwrap(),
    )
    .unwrap();
    assert_eq!(out.data().device(), dev);
    aops::sum_all(&out).unwrap().backward().unwrap();

    for (name, g) in [
        ("rms_norm dx", xv.grad().unwrap()),
        ("rms_norm dw", wv.grad().unwrap()),
        ("layer_norm db", bv.grad().unwrap()),
    ] {
        assert_eq!(g.device(), dev, "{name} left the device");
        assert!(
            g.to_f64s().iter().all(|v| v.is_finite()),
            "{name} is not finite"
        );
    }
}

#[test]
fn gpu_narrow_backward_scatters_on_device() {
    let dev = gpu_or_skip!();
    let x_host = Tensor::rand(Shape::new(vec![2, 5, 3]).unwrap(), DType::F32, 131).unwrap();
    let x = Var::from_tensor(x_host.to_device(dev).unwrap(), true);

    let window = aops::narrow(&x, 1, 1, 3).unwrap();
    assert_eq!(window.data().device(), dev);
    aops::sum_all(&window).unwrap().backward().unwrap();

    let g = x.grad().unwrap();
    assert_eq!(g.device(), dev, "narrow backward gradient left the device");
    let want: Vec<f64> = (0..2 * 5 * 3)
        .map(|i| {
            let step = (i / 3) % 5;
            if (1..4).contains(&step) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    assert!(max_abs_diff(&g.to_f64s(), &want) < 1e-9);
}
