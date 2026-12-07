//! Demo: **Phase 9 — data-parallel training across real processes.**
//!
//! The launcher (this binary, no arguments) writes the synthetic Qwen2
//! fixture, then spawns `--world` copies of *itself* as worker ranks over
//! TCP on loopback (the parent participates as rank 0). Every rank trains
//! its own replica over its own shard; the gradient sync at every
//! optimizer step keeps the replicas **bit-identical**; the distributed
//! checkpoint is sharded across the ranks.
//!
//! The single-process reference (accumulation scaled by the world size —
//! the mean-of-means identity) runs first, so the demo ends with the
//! equivalence check. The honest caveat printed at the end: on a toy this
//! small the transport dominates the wall-clock — the *correctness* and
//! the protocol are the story, not toy speedup numbers.
//!
//! Run: `cargo run -p t4-examples --bin distributed_dataparallel`
//! (or `-- --world 4 --epochs 3`).

use std::net::TcpListener;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use t4_core::{DType, Result, Shape};
use t4_data::{make_batches, pack_blocks, read_jsonl, tokenize_records};
use t4_distributed::{shard_batches, sync_bytes_moved, Group, TcpGroup};
use t4_export::safetensors::write_file;
use t4_models::{from_pretrained, CausalLM, Tokenizer};
use t4_tensor::Tensor;
use t4_trainer::{LrSchedule, Trainer, TrainerConfig, TrainingMode};

fn scaled_rand(dims: Vec<usize>, seed: u64, fan_in: usize) -> Tensor {
    Tensor::rand(Shape::new(dims).unwrap(), DType::F32, seed)
        .unwrap()
        .mul_scalar(1.0 / (fan_in as f64).sqrt())
        .unwrap()
}

fn tiny_rand(n: usize, seed: u64) -> Tensor {
    Tensor::rand(Shape::new(vec![n]).unwrap(), DType::F32, seed)
        .unwrap()
        .mul_scalar(0.05)
        .unwrap()
}

const QWEN_CFG_JSON: &str = r#"{
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "hidden_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 32,
    "vocab_size": 97,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0,
    "tie_word_embeddings": true
}"#;

fn qwen_weights() -> Vec<(String, Tensor)> {
    let mut seed = 0u64;
    let mut w: Vec<(String, Tensor)> = Vec::new();
    let base = 30_000u64;
    macro_rules! put_scaled {
        ($name:expr, $dims:expr, $fan:expr) => {{
            seed += 1;
            w.push(($name.to_string(), scaled_rand($dims, base + seed, $fan)));
        }};
    }
    macro_rules! put_tiny {
        ($name:expr, $n:expr) => {{
            seed += 1;
            w.push(($name.to_string(), tiny_rand($n, base + seed)));
        }};
    }
    put_scaled!("model.embed_tokens.weight", vec![97, 16], 16);
    for i in 0..2 {
        let p = format!("model.layers.{i}.");
        put_scaled!(format!("{p}self_attn.q_proj.weight"), vec![16, 16], 16);
        put_scaled!(format!("{p}self_attn.k_proj.weight"), vec![8, 16], 16);
        put_scaled!(format!("{p}self_attn.v_proj.weight"), vec![8, 16], 16);
        put_scaled!(format!("{p}self_attn.o_proj.weight"), vec![16, 16], 16);
        put_tiny!(format!("{p}self_attn.q_proj.bias"), 16);
        put_tiny!(format!("{p}self_attn.k_proj.bias"), 8);
        put_tiny!(format!("{p}self_attn.v_proj.bias"), 8);
        put_scaled!(format!("{p}mlp.gate_proj.weight"), vec![32, 16], 16);
        put_scaled!(format!("{p}mlp.up_proj.weight"), vec![32, 16], 16);
        put_scaled!(format!("{p}mlp.down_proj.weight"), vec![16, 32], 32);
        put_tiny!(format!("{p}input_layernorm.weight"), 16);
        put_tiny!(format!("{p}post_attention_layernorm.weight"), 16);
    }
    put_tiny!("model.norm.weight", 16);
    w
}

fn byte_char(b: u8) -> String {
    let printable: Vec<u8> = (33..=126).chain(161..=172).chain(174..=191).collect();
    if printable.contains(&b) {
        (b as char).to_string()
    } else {
        char::from_u32(256 + b as u32).unwrap().to_string()
    }
}

fn write_fixtures(dir: &Path) -> Tokenizer {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), QWEN_CFG_JSON).unwrap();
    write_file(
        dir.join("model.safetensors").to_str().unwrap(),
        &qwen_weights(),
        None,
    )
    .unwrap();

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
        r#"{{
          "version": "1.0",
          "added_tokens": [],
          "normalizer": null,
          "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
          "decoder": {{"type": "ByteLevel"}},
          "model": {{"type": "BPE", "vocab": {{ {vocab_json} }}, "merges": ["l o", "lo w"]}}
        }}"#
    );
    let tok_path = dir.join("tokenizer.json");
    std::fs::write(&tok_path, tokenizer_json).unwrap();

    // A tiny repetitive corpus over the tokenizer's vocab.
    let texts = ["low lo w", "lo w", "low w", "lo lo w", "low lo w", "w lo w"];
    let mut body = String::new();
    for _round in 0..16 {
        for t in texts {
            body.push_str(&format!("{{\"text\": \"{t}\"}}\n"));
        }
    }
    std::fs::write(dir.join("dataset.jsonl"), body).unwrap();
    Tokenizer::from_file(tok_path.to_str().unwrap()).unwrap()
}

fn batches_for(work: &str, tok: &Tokenizer) -> Vec<Tensor> {
    let records = read_jsonl(&format!("{work}/dataset.jsonl")).unwrap();
    let seqs = tokenize_records(&records, tok).unwrap();
    let packed = pack_blocks(&seqs, 16, Some(tok.token_to_id("Ġ").unwrap())).unwrap();
    let batches = make_batches(&packed, 2, 7).unwrap();
    batches.into_iter().take(8).collect()
}

fn config(epochs: usize, accum: usize) -> TrainerConfig {
    TrainerConfig {
        mode: TrainingMode::FullFinetuning,
        epochs,
        batch_size: 2,
        gradient_accumulation: accum,
        learning_rate: 1e-2,
        schedule: LrSchedule::LinearWarmup,
        warmup_steps: 2,
        max_grad_norm: Some(1.0),
        auto_recovery: false,
        seed: 7,
        ..Default::default()
    }
}

fn digest(model: &CausalLM) -> u64 {
    let mut z = 0x1234_5678_9abc_def0u64;
    for (_, v) in model.named_parameters() {
        for x in v.data().to_f64s() {
            z ^= x.to_bits();
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        }
    }
    z
}

fn max_diff(a: &CausalLM, b: &CausalLM) -> f64 {
    let mut max = 0.0f64;
    for ((_, va), (_, vb)) in a.named_parameters().iter().zip(b.named_parameters().iter()) {
        for (x, y) in va.data().to_f64s().iter().zip(vb.data().to_f64s().iter()) {
            max = max.max((x - y).abs());
        }
    }
    max
}

fn find_port_run(world: usize) -> u16 {
    for _ in 0..128 {
        let probe = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let base = probe.local_addr().unwrap().port();
        drop(probe);
        let mut ok = true;
        for r in 0..world {
            match TcpListener::bind(("127.0.0.1", base + r as u16)) {
                Ok(l) => drop(l),
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            return base;
        }
    }
    panic!("no free port run of {world}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    // ---- worker mode: this binary re-executed by the launcher ----------
    if let Some(pos) = args.iter().position(|a| a == "--worker") {
        let world: usize = args[pos + 1].parse().unwrap();
        let rank: usize = args[pos + 2].parse().unwrap();
        let port: u16 = args[pos + 3].parse().unwrap();
        let work = args[pos + 4].clone();
        let out = args[pos + 5].clone();
        let epochs: usize = args[pos + 6].parse().unwrap();
        if let Err(e) = worker(world, rank, port, &work, &out, epochs) {
            eprintln!("rank {rank} failed: {e}");
            std::process::exit(1);
        }
        return;
    }

    // ---- launcher -------------------------------------------------------
    let world: usize = flag(&args, "--world", 4);
    let epochs: usize = flag(&args, "--epochs", 3);
    assert!(world >= 1);

    let scratch = std::env::temp_dir().join(format!("t4_ddp_demo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch);
    std::fs::create_dir_all(&scratch).unwrap();
    let work = scratch.join("model");
    let out = scratch.join("out");
    std::fs::create_dir_all(&out).unwrap();
    let tok = write_fixtures(&work);
    let batches = batches_for(work.to_str().unwrap(), &tok);
    println!("T4 Phase 9 — data-parallel training over {world} real processes (TCP loopback)");
    println!("{:-<74}", "");
    println!(
        "model: synthetic Qwen2 (GQA, tied embeddings, {} parameters) · 8 batches of [2, 16] · {} epochs",
        from_pretrained(work.to_str().unwrap()).unwrap().num_parameters(),
        epochs
    );

    // The single-process reference: accumulation scaled by the world size
    // — the mean-of-means identity (per optimizer step, the global mean
    // gradient over accum·world micro-batches either way).
    let t0 = Instant::now();
    let reference = from_pretrained(work.to_str().unwrap()).unwrap();
    let ref_run = Trainer::new(config(epochs, 2 * world))
        .train(&reference, &batches, None)
        .unwrap();
    let t_ref = t0.elapsed().as_secs_f64();
    println!(
        "\nsingle-process reference (accum = 2×{world}): {} optimizer steps, epoch losses {}",
        ref_run.steps_done,
        ref_run
            .epoch_losses
            .iter()
            .map(|x| format!("{x:.4}"))
            .collect::<Vec<_>>()
            .join(" → ")
    );

    // The distributed run: this process is rank 0; world−1 workers spawn.
    let port = find_port_run(world);
    let t1 = Instant::now();
    let mut children = Vec::new();
    let exe = std::env::current_exe().unwrap();
    for rank in 1..world {
        let child = Command::new(&exe)
            .arg("--worker")
            .arg(world.to_string())
            .arg(rank.to_string())
            .arg(port.to_string())
            .arg(work.to_str().unwrap())
            .arg(out.to_str().unwrap())
            .arg(epochs.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        children.push(child);
    }
    let r = worker(
        world,
        0,
        port,
        work.to_str().unwrap(),
        out.to_str().unwrap(),
        epochs,
    );
    for c in children.iter_mut() {
        let status = c.wait().unwrap();
        assert!(status.success(), "a worker failed: {status}");
    }
    r.unwrap();
    let t_ddp = t1.elapsed().as_secs_f64();

    // Replica digests: all ranks must be bit-identical.
    let mut digests = Vec::new();
    for rank in 0..world {
        let d: u64 = std::fs::read_to_string(out.join(format!("digest-r{rank}")))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        digests.push(d);
    }
    let identical = digests.windows(2).all(|w| w[0] == w[1]);

    let ddp_model = from_pretrained(work.to_str().unwrap()).unwrap();
    let latest = t4_trainer::latest_checkpoint(&out).unwrap();
    let mut opt = t4_optim::AdamW::with_lr(1e-2);
    let state = t4_trainer::restore_distributed_checkpoint(&ddp_model, &mut opt, &latest).unwrap();
    let diff = max_diff(&ddp_model, &reference);

    // What the sync moved: per-rank ring bytes × steps.
    let params = ddp_model.named_parameters();
    let elems: usize = params.iter().map(|(_, v)| v.numel()).sum();
    let bytes_per_sync =
        sync_bytes_moved(&params.iter().map(|(_, v)| v).collect::<Vec<_>>(), world);

    println!("\nDDP over {world} processes finished in {t_ddp:.2}s (reference: {t_ref:.2}s)");
    println!(
        "  replicas bit-identical across ranks: {identical} (digest {:#x})",
        digests[0]
    );
    println!("  DDP ≡ single-process reference: max |Δw| = {diff:.2e} (summation-order rounding)",);
    println!(
        "  distributed checkpoint: {} shards + manifest + weights (restored: step {}, {} entries)",
        world,
        state.step,
        state.micro_losses.len()
    );
    println!(
        "  gradient sync: {} bytes/rank/sync × {} steps (ring: 2·(world−1)/world of the {} KB bucket)",
        bytes_per_sync,
        state.step,
        elems * 8 / 1024
    );
    println!(
        "\nHonest numbers: on a toy this small the transport dominates — the correctness\n\
         (bit-identical replicas, the accum×world equivalence, the sharded checkpoint\n\
         round-trip) is the story here, not toy speedup. Real multi-GPU transport is\n\
         the pending-GPU NCCL surface (t4_distributed::init_nccl errors explicitly)."
    );

    let _ = std::fs::remove_dir_all(&scratch);
}

fn flag(args: &[String], name: &str, default: usize) -> usize {
    args.iter()
        .position(|a| a == name)
        .and_then(|p| args.get(p + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// One training rank: build the mesh, shard the stream, train with the
/// gradient sync at every optimizer-step boundary, write the digest.
fn worker(
    world: usize,
    rank: usize,
    port: u16,
    work: &str,
    out: &str,
    epochs: usize,
) -> Result<()> {
    let group = TcpGroup::build(world, rank, port)?;
    let model = from_pretrained(work)?;
    let tok = Tokenizer::from_file(&format!("{work}/tokenizer.json"))?;
    let batches = batches_for(work, &tok);
    let shard = shard_batches(&batches, world, rank)?;
    let trainer = Trainer::new(config(epochs, 2));
    let run = trainer.train_distributed(&model, &shard, Some(out), &group)?;
    std::fs::write(
        Path::new(out).join(format!("digest-r{rank}")),
        format!("{}", digest(&model)),
    )?;
    if group.rank() == 0 {
        let curve: Vec<String> = run.epoch_losses.iter().map(|x| format!("{x:.4}")).collect();
        println!(
            "rank 0 epoch losses: {} ({} optimizer steps)",
            curve.join(" → "),
            run.steps_done
        );
    }
    Ok(())
}
