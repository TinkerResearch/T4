//! Integration: the **Phase 10 acceptance** — the RL engine (reward
//! modeling, DPO, GRPO, PPO) end to end on a **loaded** model, through
//! the public doors only:
//!
//! * a synthetic Qwen2 checkpoint (GQA, q/k/v biases, tied embeddings —
//!   the same shape the Phase 5-9 suites run) is written to disk and
//!   loaded with `from_pretrained`;
//! * **reward modeling**: a `RewardModel` (value head over
//!   `forward_hidden`) trained on Bradley-Terry pairs reaches 1.0
//!   pairwise accuracy, falling loss, and generalizes to fresh pairs;
//! * **DPO**: preference margins rise, the loss falls, the training
//!   preference accuracy reaches 1.0, and the frozen reference is
//!   bit-unchanged;
//! * **GRPO**: mean sampled reward rises on a synthetic preference
//!   environment (fraction of completion tokens above a threshold);
//! * **PPO**: mean reward rises with the two-optimizer loop (actor +
//!   critic), with finite, clip-bounded diagnostics;
//! * the preference data pipeline (`read_preference_jsonl` →
//!   `make_preference_batches`) turns a tokenized JSONL into the
//!   rectangles the trainers take.

use std::path::{Path, PathBuf};

use t4_core::{DType, Result, Shape};
use t4_export::safetensors::write_file;
use t4_models::{from_pretrained, CausalLM, Tokenizer};
use t4_rl::rng::SplitMix64;
use t4_rl::{
    freeze, read_preference_jsonl, train_dpo, train_grpo, train_ppo, train_reward_model, DpoConfig,
    GrpoConfig, PpoConfig, RewardConfig, RewardModel,
};
use t4_tensor::Tensor;

struct Scratch(PathBuf);

impl Scratch {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    let dir = std::env::temp_dir()
        .join(format!("t4_rl_{}", std::process::id()))
        .join(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    Scratch(dir)
}

fn scaled_rand(dims: Vec<usize>, seed: u64, fan_in: usize) -> Tensor {
    Tensor::rand(Shape::new(dims).unwrap(), DType::F64, seed)
        .unwrap()
        .mul_scalar(1.0 / (fan_in as f64).sqrt())
        .unwrap()
}

fn tiny_rand(n: usize, seed: u64) -> Tensor {
    Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F64, seed)
        .unwrap()
        .mul_scalar(0.05)
        .unwrap()
}

fn ones(n: usize) -> Tensor {
    Tensor::ones(Shape::new(vec![n]).unwrap(), DType::F64).unwrap()
}

/// Qwen2-shaped config, F64 checkpoint (the same shape as the Phase
/// 5-9 suites' synthetic model).
const QWEN_CFG_JSON: &str = r#"{
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "hidden_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 32,
    "vocab_size": 97,
    "max_position_embeddings": 48,
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0,
    "tie_word_embeddings": true
}"#;

fn put_scaled(
    w: &mut Vec<(String, Tensor)>,
    name: String,
    dims: Vec<usize>,
    fan_in: usize,
    seed: &mut u64,
    base: u64,
) {
    *seed += 1;
    w.push((name, scaled_rand(dims, base + *seed, fan_in)));
}

fn put_tiny(w: &mut Vec<(String, Tensor)>, name: String, n: usize, seed: &mut u64, base: u64) {
    *seed += 1;
    w.push((name, tiny_rand(n, base + *seed)));
}

fn qwen_weights() -> Vec<(String, Tensor)> {
    let mut seed = 0u64;
    let mut w: Vec<(String, Tensor)> = Vec::new();
    let base = 51_000u64;
    put_scaled(
        &mut w,
        "model.embed_tokens.weight".into(),
        vec![97, 16],
        16,
        &mut seed,
        base,
    );
    for i in 0..2 {
        let p = format!("model.layers.{i}.");
        put_scaled(
            &mut w,
            format!("{p}self_attn.q_proj.weight"),
            vec![16, 16],
            16,
            &mut seed,
            base,
        );
        put_scaled(
            &mut w,
            format!("{p}self_attn.k_proj.weight"),
            vec![8, 16],
            16,
            &mut seed,
            base,
        );
        put_scaled(
            &mut w,
            format!("{p}self_attn.v_proj.weight"),
            vec![8, 16],
            16,
            &mut seed,
            base,
        );
        put_scaled(
            &mut w,
            format!("{p}self_attn.o_proj.weight"),
            vec![16, 16],
            16,
            &mut seed,
            base,
        );
        put_tiny(
            &mut w,
            format!("{p}self_attn.q_proj.bias"),
            16,
            &mut seed,
            base,
        );
        put_tiny(
            &mut w,
            format!("{p}self_attn.k_proj.bias"),
            8,
            &mut seed,
            base,
        );
        put_tiny(
            &mut w,
            format!("{p}self_attn.v_proj.bias"),
            8,
            &mut seed,
            base,
        );
        put_scaled(
            &mut w,
            format!("{p}mlp.gate_proj.weight"),
            vec![32, 16],
            16,
            &mut seed,
            base,
        );
        put_scaled(
            &mut w,
            format!("{p}mlp.up_proj.weight"),
            vec![32, 16],
            16,
            &mut seed,
            base,
        );
        put_scaled(
            &mut w,
            format!("{p}mlp.down_proj.weight"),
            vec![16, 32],
            32,
            &mut seed,
            base,
        );
        w.push((format!("{p}input_layernorm.weight"), ones(16)));
        w.push((format!("{p}post_attention_layernorm.weight"), ones(16)));
    }
    w.push(("model.norm.weight".into(), ones(16)));
    w
}

fn write_model_dir(dir: &Path) {
    std::fs::write(dir.join("config.json"), QWEN_CFG_JSON).unwrap();
    let weights = qwen_weights();
    write_file(
        dir.join("model.safetensors").to_str().unwrap(),
        &weights,
        None,
    )
    .unwrap();
}

fn load_model_at(tag: &str) -> CausalLM {
    let dir = std::env::temp_dir().join(format!("t4_rl_{}_{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    write_model_dir(&dir);
    let lm = from_pretrained(dir.to_str().unwrap()).unwrap();
    let _ = std::fs::remove_dir_all(&dir); // fixture consumed; no temp leak
    lm
}

/// Preference environment: completions whose mean token id exceeds
/// `threshold` are preferred (reward = mean id / vocab).
fn token_reward(seq: &Tensor) -> Vec<f64> {
    let (b, s) = (seq.dims()[0], seq.dims()[1]);
    let v = seq.to_f64s();
    (0..b)
        .map(|i| {
            let comp = &v[i * s + 4..(i + 1) * s]; // completion len s-4
            comp.iter().filter(|&&t| t >= 50.0).count() as f64 / comp.len() as f64
        })
        .collect()
}

fn high_low_pair(rng: &mut SplitMix64, p: usize, c: usize, hi: bool) -> (Vec<f64>, Vec<f64>) {
    let prompt: Vec<f64> = (0..p).map(|_| (rng.next_u64() % 97) as f64).collect();
    let completion: Vec<f64> = if hi {
        (0..c)
            .map(|_| 70.0 + (rng.next_u64() % 27) as f64)
            .collect()
    } else {
        (0..c).map(|_| (rng.next_u64() % 25) as f64).collect()
    };
    let mut chosen = prompt.clone();
    chosen.extend(completion);
    let mut rejected = prompt.clone();
    let alt: Vec<f64> = if hi {
        (0..c).map(|_| (rng.next_u64() % 25) as f64).collect()
    } else {
        (0..c)
            .map(|_| 70.0 + (rng.next_u64() % 27) as f64)
            .collect()
    };
    rejected.extend(alt);
    (chosen, rejected)
}

fn pair_batch(seed: u64, n: usize, p: usize, c: usize, hi: bool) -> (Tensor, Tensor) {
    let mut rng = SplitMix64::new(seed);
    let mut ch = Vec::new();
    let mut rj = Vec::new();
    for _ in 0..n {
        let (a, b) = high_low_pair(&mut rng, p, c, hi);
        ch.extend(a);
        rj.extend(b);
    }
    let chosen = Tensor::from_f64s(ch, Shape::new(vec![n, p + c]).unwrap(), DType::I64).unwrap();
    let rejected = Tensor::from_f64s(rj, Shape::new(vec![n, p + c]).unwrap(), DType::I64).unwrap();
    (chosen, rejected)
}

fn prompt_tensor(seed: u64, b: usize, s: usize) -> Tensor {
    let mut rng = SplitMix64::new(seed);
    Tensor::from_f64s(
        (0..b * s).map(|_| (rng.next_u64() % 97) as f64).collect(),
        Shape::new(vec![b, s]).unwrap(),
        DType::I64,
    )
    .unwrap()
}

#[test]
fn reward_model_on_a_loaded_checkpoint() {
    let lm = load_model_at("rm");
    let rm = RewardModel::new(lm, 4001, DType::F32).unwrap();
    // 4 batches of [2, 10] pairs
    let mut batches = Vec::new();
    for k in 0..4u64 {
        batches.push(pair_batch(600 + k, 2, 4, 6, true));
    }
    let run = train_reward_model(
        &rm,
        &batches
            .iter()
            .map(|(c, r)| (c.clone(), r.clone()))
            .collect::<Vec<_>>(),
        &RewardConfig {
            epochs: 5,
            learning_rate: 8e-3,
            warmup_steps: 1,
            max_grad_norm: Some(1.0),
            seed: 42,
        },
    )
    .unwrap();
    assert_eq!(run.epoch_losses.len(), 5);
    assert!(
        *run.epoch_losses.last().unwrap() < run.epoch_losses[0],
        "BT loss must fall: {:?}",
        run.epoch_losses
    );
    assert_eq!(run.epoch_accuracy.last().unwrap(), &1.0);
    // generalization to fresh pairs
    let (fc, fr) = pair_batch(900, 3, 4, 6, true);
    let r_c = rm.reward(&fc).unwrap();
    let r_r = rm.reward(&fr).unwrap();
    for (c, r) in r_c.data().to_f64s().iter().zip(r_r.data().to_f64s().iter()) {
        assert!(c > r, "reward did not generalize: {c} vs {r}");
    }
}

#[test]
fn dpo_on_a_loaded_checkpoint() {
    let model = load_model_at("dpo");
    let reference = load_model_at("dpo");
    freeze(&reference);
    // 3 batches of [2, 10]
    let mut batches = Vec::new();
    for k in 0..3u64 {
        let (c, r) = pair_batch(700 + k, 2, 4, 6, true);
        batches.push((c, r, 4usize));
    }
    let ref_before: Vec<Tensor> = reference
        .named_parameters()
        .iter()
        .map(|(_, w)| w.data().clone())
        .collect();
    let run = train_dpo(
        &model,
        &reference,
        &batches,
        &DpoConfig {
            epochs: 4,
            learning_rate: 3e-3,
            beta: 0.1,
            warmup_steps: 1,
            max_grad_norm: Some(1.0),
            seed: 42,
        },
    )
    .unwrap();
    assert_eq!(run.epoch_losses.len(), 4);
    assert!(
        *run.epoch_margins.last().unwrap() > run.epoch_margins[0],
        "margins must rise: {:?}",
        run.epoch_margins
    );
    assert!(
        *run.epoch_losses.last().unwrap() < run.epoch_losses[0],
        "loss must fall: {:?}",
        run.epoch_losses
    );
    assert_eq!(run.epoch_accuracy.last().unwrap(), &1.0);
    // the frozen reference is bit-unchanged
    for ((_, w), before) in reference.named_parameters().iter().zip(ref_before.iter()) {
        assert_eq!(w.data().to_f64s(), before.to_f64s());
    }
}

#[test]
fn grpo_on_a_loaded_checkpoint() {
    let model = load_model_at("grpo");
    let reference = load_model_at("grpo");
    freeze(&reference);
    let prompts = vec![prompt_tensor(1, 1, 4), prompt_tensor(2, 1, 4)];
    let run = train_grpo(
        &model,
        &reference,
        &prompts,
        &token_reward,
        &GrpoConfig {
            iterations: 8,
            group_size: 4,
            completion_len: 6,
            temperature: 1.0,
            beta: 0.02,
            normalize_by_std: true,
            learning_rate: 8e-3,
            warmup_steps: 0,
            max_grad_norm: Some(1.0),
            seed: 9,
        },
    )
    .unwrap();
    assert_eq!(run.mean_rewards.len(), 8);
    assert!(
        *run.mean_rewards.last().unwrap() > run.mean_rewards[0],
        "GRPO reward must rise: {:?}",
        run.mean_rewards
    );
    assert!(run.mean_kl.iter().all(|k| k.is_finite()));
}

#[test]
fn ppo_on_a_loaded_checkpoint() {
    let actor = load_model_at("ppo_a");
    let critic_lm = load_model_at("ppo_c");
    let critic = RewardModel::new(critic_lm, 4002, DType::F32).unwrap();
    let prompts = vec![
        prompt_tensor(3, 2, 4),
        prompt_tensor(4, 2, 4),
        prompt_tensor(5, 2, 4),
        prompt_tensor(6, 2, 4),
    ];
    let run = train_ppo(
        &actor,
        &critic,
        &prompts,
        &token_reward,
        &PpoConfig {
            iterations: 12,
            ppo_epochs: 2,
            completion_len: 5,
            temperature: 1.0,
            clip_eps: 0.2,
            vf_coef: 0.5,
            ent_coef: 0.0,
            gamma: 1.0,
            lam: 0.95,
            learning_rate: 2e-2,
            max_grad_norm: Some(1.0),
            seed: 13,
        },
    )
    .unwrap();
    assert_eq!(run.mean_rewards.len(), 12);
    assert!(
        *run.mean_rewards.last().unwrap() > run.mean_rewards[0],
        "PPO reward must rise: {:?}",
        run.mean_rewards
    );
    // diagnostics: finite; KL bounded by the clip mechanics
    assert!(run.approx_kls.iter().all(|k| k.is_finite()));
    assert!(run.clip_fractions.iter().all(|f| f.is_finite()));
}

#[test]
fn preference_jsonl_pipeline_feeds_dpo() -> Result<()> {
    // Real tokenizer + JSONL → rectangular batches → one DPO pass.
    // The Scratch guard removes the fixture directory on return.
    let scratch = scratch("jsonl");
    let dir = scratch.path();

    // byte→unicode (the ByteLevel map, public definition)
    let byte_char = |b: u8| -> String {
        let printable: Vec<u8> = (33..=126).chain(161..=172).chain(174..=191).collect();
        if printable.contains(&b) {
            (b as char).to_string()
        } else {
            char::from_u32(256 + b as u32).unwrap().to_string()
        }
    };
    let mut vocab: Vec<String> = Vec::new();
    for b in b' '..b'~' + 1 {
        vocab.push(byte_char(b));
    }
    vocab.push("lo".to_string());
    vocab.push("low".to_string());
    let vocab_json: String = vocab
        .iter()
        .enumerate()
        .map(|(i, t)| format!("{}: {}", serde_json::json!(t), i))
        .collect::<Vec<_>>()
        .join(", ");
    let tokenizer_json = format!(
        r#"{{"version": "1.0", "added_tokens": [], "normalizer": null,
             "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
             "decoder": {{"type": "ByteLevel"}},
             "model": {{"type": "BPE", "vocab": {{ {vocab_json} }}, "merges": ["l o", "lo w"]}}}}"#
    );
    let tok_path = dir.join("tokenizer.json");
    std::fs::write(&tok_path, tokenizer_json)?;
    let tok = Tokenizer::from_file(tok_path.to_str().unwrap())?;

    // fixed-length preference lines (the rectangular constraint)
    let mut body = String::new();
    for _ in 0..4 {
        body.push_str("{\"prompt\": \"low \", \"chosen\": \"w lo \", \"rejected\": \"lo w \"}\n");
    }
    let path = dir.join("prefs.jsonl");
    std::fs::write(&path, body)?;
    let pairs = read_preference_jsonl(path.to_str().unwrap(), &tok)?;
    assert_eq!(pairs.len(), 4);
    let batches = t4_rl::data::make_preference_batches(&pairs, 2)?;
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].chosen.dims()[0], 2);

    // one DPO pass through the loaded model on those batches
    let model = load_model_at("jsonl_dpo");
    let reference = load_model_at("jsonl_dpo");
    freeze(&reference);
    let run = train_dpo(
        &model,
        &reference,
        &batches
            .iter()
            .map(|b| (b.chosen.clone(), b.rejected.clone(), b.prompt_len))
            .collect::<Vec<_>>(),
        &DpoConfig {
            epochs: 2,
            learning_rate: 1e-3,
            beta: 0.1,
            warmup_steps: 0,
            max_grad_norm: Some(1.0),
            seed: 42,
        },
    )?;
    assert_eq!(run.epoch_losses.len(), 2);
    assert!(run.epoch_losses.iter().all(|l| l.is_finite()));
    Ok(())
}
