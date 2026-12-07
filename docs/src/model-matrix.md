# Model Compatibility Matrix

T4 advertises **only architectures that actually run**. Since Phase 4,
`t4_models::supported_architectures()` returns exactly the families that
have been loaded and validated end to end (forward matched against an
independent f64 reference implementation): **GPT-2, Llama, Mistral,
Qwen**. The Python `T4Model.from_pretrained` wrapper is still the honest
stub — the model API is exercised from Rust today (see
IMPLEMENTATION_STATUS.md).

| Family | Config parse | Block fwd/bwd (random init) | Weights load | Full model fwd/bwd | Fine-tune (LoRA) |
| --- | --- | --- | --- | --- | --- |
| GPT-2 | HF `config.json` ✅ | **✅ Phase 4** (learned positions, LayerNorm, gelu_new) | **✅ Phase 4** (single + sharded; `transformer.`-prefixed and bare names) | **✅ Phase 4** (reference-matched; tied head) | Phase 6 ❌ |
| Qwen (GQA) | HF `config.json` ✅ | **✅ Phase 3** | **✅ Phase 4** (q/k/v biases included; tied head) | **✅ Phase 4** (reference-matched) | Phase 6 ❌ |
| Llama | HF `config.json` ✅ | **✅ Phase 3** | **✅ Phase 4** (tied/untied) | **✅ Phase 4** (reference-matched) | Phase 6 ❌ |
| Mistral | HF `config.json` ✅ | **✅ Phase 3** | **✅ Phase 4** (`sliding_window` honored as a seq-length limit) | **✅ Phase 4** (reference-matched) | Phase 6 ❌ |
| Gemma | provisional schema ✅ | block math shared | ❌ refused — embedding scaling (×√hidden) and (Gemma-2+) softcapping need a Gemma-specific forward | ❌ | ❌ |
| Qwen3 | — | — | ❌ refused — QK-norm on top of the Qwen2 layout | ❌ | ❌ |

Validation standard (Phase 4, `tests/integration/model_loading.rs`):
tiny synthetic checkpoints are written to disk in the real HF layout
(`config.json` + `model.safetensors` [+ shard index] +
`tokenizer.json`), loaded through `from_pretrained`, and their logits
are compared against **independent reference implementations** — plain
f64 loops that share no code with the engine. Measured: max logit diff
8.9e-9 (Qwen F32), 6.9e-9 (GPT-2 F32), 4.8e-9 (F16 checkpoint
converted on load), bit-exact for an F64 load; greedy decoding matches
the reference's argmax continuation; sharded layout loads identically;
backward leaves finite grads on every named parameter.

Remote repo ids (`"Qwen/Qwen2.5-1.5B-Instruct"`) are refused honestly —
download/resolution is Phase 11; pass a local model directory.
