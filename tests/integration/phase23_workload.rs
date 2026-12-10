//! Phase 23.2 — the GPU report's training workload, verified on the CPU.
//!
//! `examples/src/bin/phase23_gpu_report.rs` sizes its workload from
//! **optimizer updates**, not batches:
//! `batches = required_steps * gradient_accumulation` (plus one leftover for
//! full fine-tuning, which exercises the epoch-end flush). The Phase 23.1
//! report fed one batch per required step and landed on 2/1/1 updates instead
//! of 3/2/2.
//!
//! That arithmetic is invisible without a GPU, so the same plan runs here on
//! the CPU reference path over the demo Qwen2 checkpoint: full fine-tuning
//! must make at least 3 optimizer updates, LoRA and NF4 QLoRA at least 2, every
//! loss must be finite, and every mode must move a weight. Same batch shape,
//! same accumulation, same floors as the report.

use std::path::PathBuf;

use t4_core::{DType, Shape};
use t4_models::lora::{enable_lora, LoraConfig};
use t4_models::qlora::{enable_qlora, QloraConfig};
use t4_models::{demo, from_pretrained, CausalLM};
use t4_quant::FourBitScheme;
use t4_tensor::Tensor;
use t4_trainer::{LrSchedule, Trainer, TrainerConfig, TrainingBatch, TrainingMode};

const BATCH_ROWS: usize = 2;
const SEQ_LEN: usize = 8;
const GRAD_ACCUM: usize = 2;
const FULL_MIN_STEPS: usize = 3;
const ADAPTER_MIN_STEPS: usize = 2;

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    let dir = std::env::temp_dir()
        .join(format!("t4_phase23_workload_{}", std::process::id()))
        .join(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    Scratch(dir)
}

fn batches(n: usize) -> Vec<TrainingBatch> {
    (0..n)
        .map(|i| {
            let vals: Vec<f64> = (0..BATCH_ROWS * SEQ_LEN)
                .map(|j| ((j as u64 * 31 + i as u64 * 17) % 97) as f64)
                .collect();
            let ids = Tensor::from_f64s(
                vals,
                Shape::new(vec![BATCH_ROWS, SEQ_LEN]).unwrap(),
                DType::I64,
            )
            .unwrap();
            TrainingBatch::from_ids(ids)
        })
        .collect()
}

fn config(mode: TrainingMode) -> TrainerConfig {
    TrainerConfig {
        mode,
        epochs: 1,
        batch_size: BATCH_ROWS,
        gradient_accumulation: GRAD_ACCUM,
        learning_rate: 1e-2,
        schedule: LrSchedule::Constant,
        max_grad_norm: Some(1.0),
        checkpoint_every_steps: None,
        auto_recovery: false,
        seed: 7,
        ..Default::default()
    }
}

fn fingerprint(model: &CausalLM, mode: TrainingMode) -> u64 {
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

/// Train `n_batches` batches in `mode` and return `(optimizer steps, all
/// losses finite, weights changed)`.
fn run(
    tag: &str,
    mode: TrainingMode,
    n_batches: usize,
    setup: &dyn Fn(&mut CausalLM),
) -> (usize, bool, bool) {
    let dir = scratch(tag);
    let model_dir = dir.0.join("model");
    demo::write_demo_checkpoint(&model_dir).expect("write demo checkpoint");
    let mut model = from_pretrained(model_dir.to_str().unwrap()).expect("load demo model");
    setup(&mut model);
    let before = fingerprint(&model, mode);
    let run = Trainer::new(config(mode))
        .train_supervised(&mut model, &batches(n_batches), None)
        .expect("train");
    let after = fingerprint(&model, mode);
    (
        run.steps_done,
        run.micro_losses.iter().all(|l| l.is_finite()),
        before != after,
    )
}

#[test]
fn report_workload_meets_its_optimizer_step_floors() {
    // Full fine-tuning: 3 required updates * accumulation 2 + 1 leftover
    // micro-batch => 3 full windows + one epoch-end flush.
    let (steps, finite, changed) = run(
        "full",
        TrainingMode::FullFinetuning,
        FULL_MIN_STEPS * GRAD_ACCUM + 1,
        &|_m| {},
    );
    assert!(
        steps >= FULL_MIN_STEPS,
        "full fine-tuning made {steps} optimizer updates, {FULL_MIN_STEPS} required"
    );
    assert_eq!(steps, 4, "3 windows + 1 epoch-end flush");
    assert!(finite, "full fine-tuning produced a non-finite loss");
    assert!(changed, "full fine-tuning did not move a weight");
}

#[test]
fn report_workload_meets_its_adapter_step_floors() {
    let (steps, finite, changed) = run(
        "lora",
        TrainingMode::Lora,
        ADAPTER_MIN_STEPS * GRAD_ACCUM,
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
            .expect("enable lora");
        },
    );
    assert_eq!(steps, ADAPTER_MIN_STEPS, "LoRA optimizer updates");
    assert!(finite, "LoRA produced a non-finite loss");
    assert!(changed, "LoRA did not move an adapter weight");

    let (steps, finite, changed) = run(
        "qlora",
        TrainingMode::Qlora,
        ADAPTER_MIN_STEPS * GRAD_ACCUM,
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
            .expect("enable qlora");
        },
    );
    assert_eq!(steps, ADAPTER_MIN_STEPS, "NF4 QLoRA optimizer updates");
    assert!(finite, "NF4 QLoRA produced a non-finite loss");
    assert!(changed, "NF4 QLoRA did not move an adapter weight");
}
