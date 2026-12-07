// Phase 12 memory-safety audit: leak probe. Builds and drops thousands of
// autograd graphs + optimizer steps + tensor allocations, sampling RSS at
// intervals — if the Rc graph or the host pool leaked, RSS would grow
// monotonically. A stable RSS across the settle phase = no leak detected.
//
// Run: cargo run -p t4-examples --release --bin leak_probe

use t4_autograd::ops as aops;
use t4_autograd::Var;
use t4_core::{DType, Shape};
use t4_models::{Architecture, CausalLM, LlamaCausalLM, ModelConfig};
use t4_optim::{AdamW, Optimizer};
use t4_tensor::Tensor;

fn rss_mb() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: f64 = rest.trim().trim_end_matches(" kB").parse().unwrap();
            return kb / 1024.0;
        }
    }
    -1.0
}

fn main() {
    let cfg = ModelConfig {
        architecture: Architecture::Llama,
        hidden_size: 16,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        intermediate_size: 32,
        vocab_size: 48,
        max_position_embeddings: 32,
        rms_norm_eps: 1e-6,
        rope_theta: Some(10_000.0),
        head_dim_override: None,
        tie_word_embeddings: true,
        sliding_window: None,
        layer_norm_eps: None,
    };
    let model = CausalLM::Llama(LlamaCausalLM::new(&cfg, 3, DType::F64).unwrap());
    let params: Vec<Var> = model
        .named_parameters()
        .iter()
        .map(|(_, w)| w.clone())
        .collect();
    let mut opt = AdamW::with_lr(1e-3);

    let ids = Tensor::from_f64s(
        (0..2 * 12).map(|i| ((i * 7) % 48) as f64).collect(),
        Shape::new(vec![2, 12]).unwrap(),
        DType::I64,
    )
    .unwrap();

    let step = |opt: &mut AdamW| {
        for p in &params {
            p.zero_grad();
        }
        let logits = model.forward(&ids).unwrap();
        let sq = aops::mul(&logits, &logits).unwrap();
        let loss = aops::mean_all(&sq).unwrap();
        loss.backward().unwrap();
        let refs: Vec<&Var> = params.iter().collect();
        opt.step(&refs).unwrap();
    };

    println!("phase,step,rss_mb");
    // Phase A: 1500 forward+backward+step cycles (graph build/drop churn)
    for i in 0..1500 {
        step(&mut opt);
        if i % 250 == 0 {
            println!("graph,{i},{:.1}", rss_mb());
        }
    }
    // Phase B: 1500 more — if graphs leaked, RSS would keep climbing
    for i in 0..1500 {
        step(&mut opt);
        if i % 250 == 0 {
            println!("settle,{i},{:.1}", rss_mb());
        }
    }
    // Phase C: tensor churn through the memory pool (3000 alloc/matmul/drop)
    for i in 0..3000 {
        let t = Tensor::rand(Shape::new(vec![64, 64]).unwrap(), DType::F32, i as u64).unwrap();
        let out = t.matmul(&t).unwrap();
        drop(out);
    }
    println!("pool,3000,{:.1}", rss_mb());
    println!("DONE");
}
