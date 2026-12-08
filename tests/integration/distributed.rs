//! Integration: the **Phase 9 acceptance** — real multi-process
//! data-parallel training over TCP on loopback.
//!
//! The suite is self-spawning: the parent test process participates as
//! **rank 0** and re-executes the test binary itself as the worker ranks
//! (the `ddp_worker_entry` test dispatches on environment variables, and
//! is a no-op when run as part of the normal suite). Every worker is a
//! real OS process holding a real framed TCP mesh (`TcpGroup`).
//!
//! What is validated, layer by layer:
//!
//! * **Collectives over the wire** — barrier, broadcast and the ring
//!   all-reduce between 4 processes, every result checked against the
//!   locally computable naive sum, and every rank checked bit-identical
//!   to rank 0's reduction;
//! * **Data-parallel training** (full-parameter) — 4 replicas over 4
//!   shards: every replica converges **bit-identically to every other
//!   replica** (the DDP invariant: the all-reduced mean gradient is
//!   bit-identical across ranks and the optimizer is deterministic);
//!   rank 0's trajectory ≈ the single-process run over the union of the
//!   shards (the mean-of-means identity — to f64 summation-order
//!   rounding, the ring and the sequential accumulation adding in
//!   different orders); the epoch loss decreases strictly;
//! * **Distributed checkpoints** — the sharded layout (model + shards +
//!   `distributed.json` manifest) written by the group restores into a
//!   fresh single-process model **exactly** (weights bit-identical to
//!   rank 0's final state, moments re-keyed, counters restored);
//! * **LoRA data parallel** — adapter-only training across ranks: the
//!   base stays bit-unchanged, the adapters train, replicas agree
//!   bit-identically, and the adapter checkpoint is sharded too;
//! * **Crash recovery** — a distributed run interrupted after epoch 1
//!   auto-resumes (every rank restoring from the same sharded files) and
//!   finishes **bit-identically** to the uninterrupted longer run.
//!
//! Plus the honest-error surfaces: `shard_batches` refuses uneven splits
//! with the fix named; NCCL is the explicit pending-GPU error.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use t4_core::{DType, Result, Shape};
use t4_data::{make_batches, pack_blocks, read_jsonl, tokenize_records};
use t4_distributed::{
    barrier, broadcast, ring_allreduce_sum, seed_for_rank, shard_batches, Group, TcpGroup,
};
use t4_export::safetensors::write_file;
use t4_models::lora::{enable_lora, LoraConfig};
use t4_models::{from_pretrained, CausalLM, Tokenizer};
use t4_optim::AdamW;
use t4_tensor::Tensor;
use t4_trainer::{
    restore_distributed_checkpoint, LrSchedule, Trainer, TrainerConfig, TrainingMode,
};

// ---------------------------------------------------------------------
// Scratch + the synthetic model fixtures (the Phase 4-8 test shape)
// ---------------------------------------------------------------------

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch(tag: &str) -> Scratch {
    let dir = std::env::temp_dir()
        .join(format!("t4_dist_{}", std::process::id()))
        .join(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    Scratch(dir)
}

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

/// Write the synthetic Qwen2 model dir + dataset; returns (work_dir,
/// tokenizer) — the dataset path is `{work}/dataset.jsonl`.
fn write_fixtures(dir: &Path) -> (String, Tokenizer) {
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
    let tok = Tokenizer::from_file(tok_path.to_str().unwrap()).unwrap();

    let texts = ["low lo w", "lo w", "low w", "lo lo w", "low lo w", "w lo w"];
    let mut body = String::new();
    for _round in 0..16 {
        for t in texts {
            body.push_str(&format!("{{\"text\": \"{t}\"}}\n"));
        }
    }
    std::fs::write(dir.join("dataset.jsonl"), body).unwrap();
    (dir.to_str().unwrap().to_string(), tok)
}

/// The deterministic batch stream every rank rebuilds from disk.
fn global_batches(work: &str, tok: &Tokenizer) -> Vec<Tensor> {
    let records = read_jsonl(&format!("{work}/dataset.jsonl")).unwrap();
    let seqs = tokenize_records(&records, tok).unwrap();
    let packed = pack_blocks(&seqs, 16, Some(tok.token_to_id("Ġ").unwrap())).unwrap();
    let batches = make_batches(&packed, 2, 7).unwrap();
    assert!(
        batches.len() >= 8,
        "want >= 8 batches, got {}",
        batches.len()
    );
    batches
}

fn ddp_config(mode: TrainingMode, epochs: usize) -> TrainerConfig {
    TrainerConfig {
        mode,
        epochs,
        batch_size: 2,
        gradient_accumulation: 2,
        learning_rate: 1e-2,
        schedule: LrSchedule::LinearWarmup,
        warmup_steps: 2,
        max_grad_norm: Some(1.0),
        checkpoint_every_steps: None,
        auto_recovery: true,
        seed: 7,
        ..Default::default()
    }
}

/// A stable digest of a model's parameter values (order = the trainer's
/// deterministic `named_parameters()` walk): all f64 materialized,
/// splitmix-folded.
fn weights_digest(model: &CausalLM) -> u64 {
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

fn lora_digest(model: &CausalLM) -> u64 {
    let mut z = 0x0fed_cba9_8765_4321u64;
    for (_, v) in model.lora_parameters() {
        for x in v.data().to_f64s() {
            z ^= x.to_bits();
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        }
    }
    z
}

fn write_digest(dir: &Path, name: &str, digest: u64) {
    std::fs::write(dir.join(name), format!("{digest}")).unwrap();
}

fn read_digest(dir: &Path, name: &str) -> u64 {
    std::fs::read_to_string(dir.join(name))
        .unwrap()
        .trim()
        .parse()
        .unwrap()
}

fn max_param_diff(a: &CausalLM, b: &CausalLM) -> f64 {
    let aw = a.named_parameters();
    let bw = b.named_parameters();
    assert_eq!(aw.len(), bw.len());
    let mut max = 0.0f64;
    for ((_, va), (_, vb)) in aw.iter().zip(bw.iter()) {
        for (x, y) in va.data().to_f64s().iter().zip(vb.data().to_f64s().iter()) {
            max = max.max((x - y).abs());
        }
    }
    max
}

// ---------------------------------------------------------------------
// Process plumbing: free ports, self-spawn, bounded waits
// ---------------------------------------------------------------------

/// A run of `world` consecutive free ports (probed by binding and
/// dropping; retried so parallel test binaries coexist).
fn find_port_run(world: usize) -> u16 {
    for _attempt in 0..128 {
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
    panic!("no free port run of {world} found after 128 attempts");
}

/// Everything a worker rank needs — passed to children as environment
/// variables, held by the parent explicitly (no ambient env reads, so
/// the suite's tests can run in parallel without stepping on each other).
struct WorkerCtx {
    case: &'static str,
    world: usize,
    rank: usize,
    port: u16,
    work: String,
    out: String,
    epochs: usize,
}

impl WorkerCtx {
    fn group(&self) -> Result<TcpGroup> {
        TcpGroup::build(self.world, self.rank, self.port)
    }
}

fn spawn_worker(ctx: &WorkerCtx) -> Child {
    let exe = std::env::current_exe().expect("current test binary");
    Command::new(exe)
        .args(["--exact", "ddp_worker_entry", "--test-threads=1"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .env("T4_TEST_DDP", "1")
        .env("T4_DDP_WORLD", ctx.world.to_string())
        .env("T4_DDP_RANK", ctx.rank.to_string())
        .env("T4_DDP_PORT", ctx.port.to_string())
        .env("T4_TEST_DDP_CASE", ctx.case)
        .env("T4_TEST_WORK", &ctx.work)
        .env("T4_TEST_OUT", &ctx.out)
        .env("T4_TEST_EPOCHS", ctx.epochs.to_string())
        .spawn()
        .expect("spawn worker process")
}

/// The parent-side driver: spawn workers 1..world, run the same worker
/// logic as **rank 0** in-process, then wait (bounded) for the children.
fn run_distributed_case(case: &'static str, world: usize, work: &str, out: &str, epochs: usize) {
    let port = find_port_run(world);
    let mut children: Vec<Child> = Vec::new();
    for rank in 1..world {
        let ctx = WorkerCtx {
            case,
            world,
            rank,
            port,
            work: work.to_string(),
            out: out.to_string(),
            epochs,
        };
        children.push(spawn_worker(&ctx));
    }
    let ctx = WorkerCtx {
        case,
        world,
        rank: 0,
        port,
        work: work.to_string(),
        out: out.to_string(),
        epochs,
    };
    let result = run_worker(&ctx);
    if let Err(e) = result {
        for c in children.iter_mut() {
            let _ = c.kill();
        }
        panic!("rank-0 run of case {case} failed: {e}");
    }
    wait_with_deadline(&mut children, 240);
}

fn wait_with_deadline(children: &mut [Child], secs: u64) {
    let deadline = Instant::now() + Duration::from_secs(secs);
    loop {
        if Instant::now() > deadline {
            for c in children.iter_mut() {
                let _ = c.kill();
            }
            panic!("ddp workers did not finish within {secs}s — protocol deadlock?");
        }
        let any_alive = children
            .iter_mut()
            .any(|c| c.try_wait().map(|s| s.is_none()).unwrap_or(false));
        if !any_alive {
            for c in children.iter_mut() {
                let status = c.wait().unwrap();
                assert!(status.success(), "a worker exited with {status}");
            }
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

// ---------------------------------------------------------------------
// The worker entry (rank 1..world run this as a #[test])
// ---------------------------------------------------------------------

#[test]
fn ddp_worker_entry() {
    if std::env::var("T4_TEST_DDP").is_err() {
        return; // plain suite run: nothing to do
    }
    let case: &'static str = Box::leak(std::env::var("T4_TEST_DDP_CASE").unwrap().into_boxed_str());
    let ctx = WorkerCtx {
        case,
        world: std::env::var("T4_DDP_WORLD").unwrap().parse().unwrap(),
        rank: std::env::var("T4_DDP_RANK").unwrap().parse().unwrap(),
        port: std::env::var("T4_DDP_PORT").unwrap().parse().unwrap(),
        work: std::env::var("T4_TEST_WORK").unwrap(),
        out: std::env::var("T4_TEST_OUT").unwrap(),
        epochs: std::env::var("T4_TEST_EPOCHS").unwrap().parse().unwrap(),
    };
    if let Err(e) = run_worker(&ctx) {
        panic!("ddp worker rank {} failed: {e}", ctx.rank);
    }
}

/// One rank of a distributed case: build the mesh, run the protocol.
fn run_worker(ctx: &WorkerCtx) -> Result<()> {
    let group = ctx.group()?;
    let rank = group.rank();
    let world = group.world_size();
    let work = ctx.work.clone();
    let out_dir = PathBuf::from(ctx.out.clone());
    std::fs::create_dir_all(&out_dir).ok();

    match ctx.case {
        // ---- collectives: barrier + ring all-reduce + broadcast ------
        "collectives" => {
            let mut v: Vec<f64> = (0..257usize)
                .map(|i| ((i as u64 * 7919 + rank as u64 * 104729) % 10007) as f64 / 97.0 - 3.0)
                .collect();
            // Every rank can compute the expected naive sum itself.
            let mut expected = vec![0.0f64; 257];
            for r in 0..world {
                for (i, x) in expected.iter_mut().enumerate() {
                    *x += ((i as u64 * 7919 + r as u64 * 104729) % 10007) as f64 / 97.0 - 3.0;
                }
            }
            barrier(&group)?;
            ring_allreduce_sum(&group, &mut v)?;
            for (i, x) in v.iter().enumerate() {
                assert!(
                    (x - expected[i]).abs() <= 1e-9 * expected[i].abs().max(1.0),
                    "rank {rank} element {i}: {x} vs {}",
                    expected[i]
                );
            }
            // Everyone ends bit-identical to rank 0's reduction.
            let r0 = broadcast(&group, 0, f64s_to_le(&v))?;
            let r0v = le_to_f64s(&r0);
            assert_eq!(v, r0v, "rank {rank} differs from rank 0's reduction");
            barrier(&group)?;
            Ok(())
        }

        // ---- full-parameter data-parallel training --------------------
        "full" => {
            let model = from_pretrained(&work)?;
            let tok = Tokenizer::from_file(&format!("{work}/tokenizer.json"))?;
            let batches = global_batches(&work, &tok);
            let batches: Vec<Tensor> = batches.into_iter().take(8).collect();
            let shard = shard_batches(&batches, world, rank)?;
            let trainer = Trainer::new(ddp_config(TrainingMode::FullFinetuning, ctx.epochs));
            let run = trainer.train_distributed(&model, &shard, Some(&ctx.out), &group)?;
            write_digest(&out_dir, &format!("digest-r{rank}"), weights_digest(&model));
            if rank == 0 {
                let curve: Vec<String> =
                    run.epoch_losses.iter().map(|x| format!("{x:.6}")).collect();
                std::fs::write(out_dir.join("curve-r0"), curve.join(" ")).unwrap();
            }
            Ok(())
        }

        // ---- adapter-only (LoRA) data-parallel training ---------------
        "lora" => {
            let mut model = from_pretrained(&work)?;
            let cfg = LoraConfig {
                rank: 2,
                alpha: 4.0,
                target_modules: Vec::new(), // all seven projections
                seed: 7,
                dropout: 0.0,
            };
            enable_lora(&mut model, &cfg)?;
            let tok = Tokenizer::from_file(&format!("{work}/tokenizer.json"))?;
            let batches = global_batches(&work, &tok);
            let batches: Vec<Tensor> = batches.into_iter().take(8).collect();
            let shard = shard_batches(&batches, world, rank)?;
            let trainer = Trainer::new(ddp_config(TrainingMode::Lora, ctx.epochs));
            trainer.train_distributed(&model, &shard, Some(&ctx.out), &group)?;
            write_digest(&out_dir, &format!("digest-r{rank}"), lora_digest(&model));
            write_digest(&out_dir, &format!("base-r{rank}"), weights_digest(&model));
            Ok(())
        }

        // ---- crash recovery: epoch 1, then resume to a 2-epoch horizon --
        "resume1" | "resume2" => {
            let epochs = if ctx.case == "resume1" { 1 } else { 2 };
            let model = from_pretrained(&work)?;
            let tok = Tokenizer::from_file(&format!("{work}/tokenizer.json"))?;
            let batches = global_batches(&work, &tok);
            let batches: Vec<Tensor> = batches.into_iter().take(8).collect();
            let shard = shard_batches(&batches, world, rank)?;
            let trainer = Trainer::new(ddp_config(TrainingMode::FullFinetuning, epochs));
            trainer.train_distributed(&model, &shard, Some(&ctx.out), &group)?;
            write_digest(&out_dir, &format!("digest-r{rank}"), weights_digest(&model));
            Ok(())
        }

        other => Err(t4_core::Error::InvalidArgument(format!(
            "unknown ddp worker case {other}"
        ))),
    }
}

fn f64s_to_le(v: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn le_to_f64s(b: &[u8]) -> Vec<f64> {
    b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

// ---------------------------------------------------------------------
// The parent-side tests (the parent IS rank 0)
// ---------------------------------------------------------------------

#[test]
fn tcp_collectives_multiproc() {
    let out = scratch("collectives");
    run_distributed_case("collectives", 4, "", out.0.to_str().unwrap(), 0);
}

#[test]
fn ddp_full_training_matches_single_process() {
    let dir = scratch("full");
    let (work, tok) = write_fixtures(&dir.0);
    let batches: Vec<Tensor> = global_batches(&work, &tok).into_iter().take(8).collect();

    // ---- the single-process reference over the union of the shards ----
    // The equivalence being asserted: DDP over world W with per-rank
    // accumulation A computes, per optimizer step, the **global mean
    // gradient** over A·W micro-batches — exactly what one process computes
    // with accumulation A·W. Same steps, same gradients (to summation
    // order), so the trajectories must agree.
    let reference_model = from_pretrained(&work).unwrap();
    let mut ref_cfg = ddp_config(TrainingMode::FullFinetuning, 3);
    ref_cfg.gradient_accumulation = 2 * 4; // per-rank accum × world
    let ref_run = Trainer::new(ref_cfg)
        .train(&reference_model, &batches, None)
        .unwrap();
    assert_eq!(ref_run.epoch_losses.len(), 3);

    // ---- the 4-process DDP run -----------------------------------------
    let out = scratch("full_ddp");
    run_distributed_case("full", 4, &work, out.0.to_str().unwrap(), 3);

    // (a) replicas bit-identical — the DDP invariant.
    let digests: Vec<u64> = (0..4)
        .map(|r| read_digest(&out.0, &format!("digest-r{r}")))
        .collect();
    assert!(
        digests.windows(2).all(|w| w[0] == w[1]),
        "replica digests differ: {digests:?}"
    );

    // (b) rank 0's epoch loss strictly decreasing.
    let curve: Vec<f64> = std::fs::read_to_string(out.0.join("curve-r0"))
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(curve.len(), 3);
    for w in curve.windows(2) {
        assert!(w[0] > w[1], "epoch loss not strictly decreasing: {curve:?}");
    }

    // (c) the sharded checkpoint restores into a fresh single-process
    // model exactly: weights bit-identical to rank 0's final state
    // (same digest), counters right.
    let ddp_model = from_pretrained(&work).unwrap();
    let latest = t4_trainer::latest_checkpoint(&out.0).expect("final checkpoint");
    let mut optimizer = AdamW::with_lr(1e-2);
    let state = restore_distributed_checkpoint(&ddp_model, &mut optimizer, &latest).unwrap();
    assert_eq!(
        weights_digest(&ddp_model),
        digests[0],
        "restore is not bit-identical to rank 0"
    );
    // 8 batches / 4 ranks = 2 shard batches per rank per epoch; accum 2 →
    // one optimizer step per epoch → 3 steps over 3 epochs (and the
    // reference, at accum 8, took the same 3).
    assert_eq!(state.step, 3);
    // The mean-of-means identity: DDP rank 0 ≡ the single-process run at
    // accum × world over the union (to summation-order rounding — f32
    // leaves, f64 reduction).
    let diff = max_param_diff(&ddp_model, &reference_model);
    assert!(diff < 5e-4, "DDP vs single-process max param diff {diff}");

    // (d) the sharded layout is on disk: manifest + 4 shards + weights.
    assert!(latest.join("distributed.json").exists());
    for r in 0..4 {
        assert!(latest
            .join(format!("optimizer-shard-r{r}.safetensors"))
            .exists());
    }
    assert!(latest.join("model.safetensors").exists());
}

#[test]
fn ddp_lora_training_adapters_only() {
    let dir = scratch("lora");
    let (work, _tok) = write_fixtures(&dir.0);

    // The base digest before training (same for every fresh load — the
    // injection's forward no-op is bit-identical by construction).
    let mut fresh = from_pretrained(&work).unwrap();
    enable_lora(
        &mut fresh,
        &LoraConfig {
            rank: 2,
            alpha: 4.0,
            target_modules: Vec::new(),
            seed: 7,
            dropout: 0.0,
        },
    )
    .unwrap();
    let base_before = weights_digest(&fresh);

    let out = scratch("lora_ddp");
    run_distributed_case("lora", 2, &work, out.0.to_str().unwrap(), 3);

    // Every rank trained the same adapters (bit-identical) and left the
    // base bit-unchanged.
    let adapters: Vec<u64> = (0..2)
        .map(|r| read_digest(&out.0, &format!("digest-r{r}")))
        .collect();
    assert_eq!(
        adapters[0], adapters[1],
        "LoRA adapters differ across ranks"
    );
    for r in 0..2 {
        let base = read_digest(&out.0, &format!("base-r{r}"));
        assert_eq!(
            base, base_before,
            "rank {r}: base weights changed under LoRA DDP"
        );
    }

    // Adapter-mode sharded checkpoint on disk.
    let latest = t4_trainer::latest_checkpoint(&out.0).expect("adapter checkpoint");
    assert!(latest.join("adapter_model.safetensors").exists());
    assert!(latest.join("adapter_config.json").exists());
    assert!(latest.join("distributed.json").exists());
    for r in 0..2 {
        assert!(latest
            .join(format!("optimizer-shard-r{r}.safetensors"))
            .exists());
    }
}

#[test]
fn ddp_crash_recovery_bit_identical() {
    let dir = scratch("resume");
    let (work, _tok) = write_fixtures(&dir.0);

    // Uninterrupted 2-epoch DDP reference.
    let whole = scratch("resume_whole");
    run_distributed_case("full", 2, &work, whole.0.to_str().unwrap(), 2);

    // Interrupted: 1 epoch (auto-saved final checkpoint), then re-run with
    // the 2-epoch horizon → every rank auto-resumes from the same sharded
    // files and finishes.
    let split = scratch("resume_split");
    run_distributed_case("resume1", 2, &work, split.0.to_str().unwrap(), 1);
    run_distributed_case("resume2", 2, &work, split.0.to_str().unwrap(), 2);

    for r in 0..2 {
        let a = read_digest(&whole.0, &format!("digest-r{r}"));
        let b = read_digest(&split.0, &format!("digest-r{r}"));
        assert_eq!(
            a, b,
            "rank {r}: the resumed run is not bit-identical to the uninterrupted one"
        );
    }
}

// ---------------------------------------------------------------------
// Honest surfaces (no processes needed)
// ---------------------------------------------------------------------

#[test]
fn shard_and_seed_surfaces() {
    // Uneven splits refuse loudly, with the fix named.
    let mk =
        || Tensor::from_f64s(vec![0.0; 4], Shape::new(vec![2, 2]).unwrap(), DType::I64).unwrap();
    let batches: Vec<Tensor> = (0..5).map(|_| mk()).collect();
    let err = shard_batches(&batches, 2, 0).err().unwrap().to_string();
    assert!(err.contains("divide evenly"), "{err}");
    // Rank out of range refuses.
    assert!(shard_batches(&batches, 2, 2).is_err());
    assert!(shard_batches(&batches, 5, 5).is_err());

    // Per-rank seeds are distinct and deterministic.
    assert_ne!(seed_for_rank(7, 0), seed_for_rank(7, 1));
    assert_eq!(seed_for_rank(7, 1), seed_for_rank(7, 1));
}

#[test]
fn nccl_is_a_pending_gpu_error() {
    let err = t4_distributed::init_nccl().err().unwrap().to_string();
    assert!(err.contains("Phase 9"), "{err}");
    assert!(err.contains("GPU"), "{err}");
}
