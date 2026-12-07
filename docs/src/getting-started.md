# Getting Started

## Rust

```bash
git clone <repo> T4 && cd T4
cargo test --workspace          # full suite
cargo run -p t4-examples --bin autograd_mlp
```

A first Rust program using T4:

```rust
use t4_core::{DType, Shape};
use t4_tensor::Tensor;

fn main() -> t4_core::Result<()> {
    let a = Tensor::rand(Shape::new(vec![8, 16])?, DType::F32, 1)?;
    let w = Tensor::rand(Shape::new(vec![16, 8])?, DType::F32, 2)?;
    let h = a.matmul(&w)?.tanh()?;
    let s = h.softmax()?;
    println!("{}", s.sum_axis(1, false)?);
    Ok(())
}
```

Training with autograd + SGD (see `examples/src/bin/autograd_mlp.rs`
for the full loop):

```rust
let x = Var::from_tensor(x_tensor, false);
let w = Var::from_tensor(w_tensor, true);
let loss = mean_all(&mul(&sub(&matmul(&x, &w)?, &y)?, ...))?;
loss.backward()?;
opt.step(&[&w])?;   // Sgd from t4-optim
w.zero_grad();
```

## Loading a Hugging Face checkpoint (Phase 4)

Give `from_pretrained` a **local** model directory holding
`config.json` + `model.safetensors` (or the sharded
`model.safetensors.index.json` layout) — an optional `tokenizer.json`
is picked up via `Tokenizer::from_file`. Remote repo ids are refused
honestly (download/resolution is Phase 11 work).

```rust
use t4_models::{from_pretrained, supported_architectures, Tokenizer};

let model = from_pretrained("/models/Qwen2.5-0.5B-Instruct")?; // CausalLM
println!("{:?}", supported_architectures()); // [Gpt, Llama, Mistral, Qwen]

let tok = Tokenizer::from_file("/models/Qwen2.5-0.5B-Instruct/tokenizer.json")?;
let ids = tok.encode("hello")?;

let logits = model.forward(&ids_tensor)?;   // [batch, seq, vocab], differentiable
let out = model.generate_greedy(&ids_tensor, 8)?;
print!("{}", tok.decode(&out_ids, true)?);
```

Families that load and run today (validated against independent
reference implementations — see `docs/src/model-matrix.md`):
GPT-2, Llama, Mistral, Qwen. Gemma and Qwen3 configs are refused with
the reason in the error text. The full runnable walkthrough:
`cargo run -p t4-examples --bin model_loading`.

## Fine-tuning a loaded model (Phase 5)

A JSONL dataset of `{"text": ...}` records, the model's tokenizer, and
the Trainer — that is the whole recipe (`docs/src/training.md` has the
full guide; `cargo run -p t4-examples --bin finetune` runs it live,
including a simulated crash and bit-identical recovery):

```rust
use t4_data::{read_jsonl, tokenize_records, pack_blocks, make_batches};
use t4_trainer::{Trainer, TrainerConfig, TrainingMode, LrSchedule};

let records = read_jsonl("dataset.jsonl")?;
let seqs = tokenize_records(&records, &tok)?;
let packed = pack_blocks(&seqs, block_len, Some(sep_token))?;
let batches = make_batches(&packed, batch_size, seed)?;

let mut cfg = TrainerConfig::default();
cfg.mode = TrainingMode::FullFinetuning;     // or Pretraining / ContinuedPretraining
let run = Trainer::new(cfg).train(&model, &batches, Some("./output"))?;
// run.epoch_losses: strictly decreasing on the acceptance suite
```

Every parameter of the loaded model is trained with AdamW under an LR
schedule, with gradient accumulation, clipping, checkpoints
(`model.safetensors` + `optimizer.safetensors` + `trainer_state.json`)
and auto-recovery that resumes a crashed run **bit-identically**.

## Python

```bash
cd python && pip install maturin && maturin develop --release
# or: cargo build -p t4-python --release &&
#     cp target/release/libt4_native.so python/t4/t4_native.abi3.so
```

```python
import t4
x = t4.Var([[0.5, -1.0, 2.0]], requires_grad=True)
w = t4.Tensor.rand([3, 3], seed=1)
loss = t4.sum(t4.softmax(t4.matmul(x, w)))
loss.backward()
print(x.grad.tolist())
```

## Google Colab

See `examples/colab/T4_Getting_Started.ipynb` (builds from source in the
notebook; GPU features auto-detect the Colab runtime's driver).
