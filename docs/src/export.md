# Export: GGUF and safetensors

Phase 11's export story, end to end. Two doors, both round-trip-proven in
`tests/integration/export.rs`:

| Door | What lands on disk | Round-trip proof |
| --- | --- | --- |
| `t4_models::export::to_safetensors(model, dir)` / `T4Model.save_pretrained(dir)` | a HF directory: `config.json` + `model.safetensors` | reloads through `from_pretrained` **bit-identically** |
| `t4_models::export::to_gguf(model, path, name, f16)` / `T4Model.to_gguf(path)` | a GGUF v3 file, llama.cpp's `llama` tensor-name scheme + architecture metadata | reads back through `t4_export::gguf::read_file` + `export::from_gguf` with **bit-identical logits** (F32) |

The CLI wraps both: `t4 export --model DIR [--adapter DIR] --out PATH
--format gguf|safetensors`.

## The GGUF engine (`t4-export::gguf`)

Implemented from the public file-format specification, the same way the
Phase 4 safetensors engine was: no external dependency, byte-level golden
tests (against an independent hand encoder in the test suite), full
round-trip tests over every metadata value type (the twelve scalar kinds
plus arrays) and both tensor formats.

* **v3 little-endian container**, 32-byte tensor alignment, zero padding.
* **Typed metadata** — `GgufValue::{U8..F64, Str, Bool, Array}`; the
  writer emits all kinds, the reader accepts all kinds, and a corrupt
  file (bad magic, v2, truncated, misaligned offset, unknown GGML type)
  is a named error — never a panic.
* **Tensors as F32/F16** — the two GGML float formats T4's exporter
  produces; the quantized GGML block formats (Q4_0/Q4_K/...) are rejected
  explicitly on read.
* **Dims are written fastest-first** (`ne[0]` = row length), the reverse
  of a row-major shape — the writer reverses, the reader reverses back.

## The model-level glue (`t4-models::export`)

`to_gguf` writes the **canonical llama.cpp name scheme** —
`token_embd.weight`, `blk.N.attn_q.weight`, `ffn_gate.weight`,
`output_norm.weight`, ... — with the `llama.*` metadata vocabulary
(`llama.context_length`, `llama.block_count`, `llama.attention.head_count`,
`llama.attention.head_count_kv`, `llama.attention.key_length`,
`llama.attention.layer_norm_rms_epsilon`, `llama.vocab_size`, ...).
`gguf_name_to_hf` reverses the same table; `from_gguf` reads the file,
rebuilds the config from the metadata, maps names back to HF form, and
reloads through the strict `from_weights` door the safetensors path uses.

Honest boundaries, stated by the code (each one is a tested error):

* **GPT-2 → GGUF is refused**: llama.cpp's gpt2 tensor-name scheme is not
  one T4 has verified against a reference, and an unverified name map is
  a silently-wrong model. Export GPT-2 to safetensors instead.
* **The GGUF file carries no tokenizer**: llama.cpp additionally expects
  its GGML token-embedding table + tokenizer metadata inside the
  container; T4 writes the weight tensors and architecture metadata
  only. That interop layer is future work on this engine.
* **Adapter-injected models are refused** — merge (`merge_lora` /
  `merge_qlora`) or reload first; an exporter must not silently drop the
  trained deltas it was handed.
* Tied embeddings write one copy (`token_embd.weight`) — exactly the
  canonical HF/llama.cpp form of tied checkpoints.
* `--f16` / `f16: true` halves the payload; the F16 round trip stays
  within quantization noise (bounded and asserted in the test).

## HF directory export (`to_safetensors`)

The inverse of the Phase 4 loader: `ModelConfig::to_hf_json` writes the
`config.json` vocabulary (`model_type`, `hidden_size`, ... for Llama
families; `n_embd`/`n_inner`/... for GPT-2), and the weights go through
the existing safetensors writer in F32 under their HF names. The
integration proof: **export → `from_pretrained` → identical logits,
bit for bit** (both families).

## The HF hub cache (offline repo resolution)

`from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")` resolves against the local
Hugging Face hub cache — the directory `huggingface-cli download` (or any
`HF_HOME`-convention tool) populates:

```text
$HF_HUB_CACHE (or $HF_HOME/hub, or ~/.cache/huggingface/hub)/
    models--Qwen--Qwen2.5-0.5B-Instruct/
        refs/main            -> "<commit sha>"
        snapshots/<sha>/     -> config.json, model.safetensors, tokenizer.json
```

T4 deliberately does **not** implement HTTPS (the zero-dependency
doctrine extends to refusing a hand-rolled TLS client). A repo that is
not cached is an explicit, actionable error — it names the exact command
(`huggingface-cli download <repo>`), the expected cache path, and what
*is* cached. The resolution itself (refs → snapshot, completeness
checks) is tested against a real on-disk layout in the integration
suite, and it feeds `from_pretrained` end to end.

## The VLM checkpoint layout

The Phase 10 vision-language model loads from disk since Phase 11:

```text
vlm-dir/
  config.json          the LM's HF config (the Phase 4 reader)
  model.safetensors    the LM's weights
  vision_config.json   VisionConfig (the tower's own schema)
  vision.safetensors   vision.* tower tensors + vlm.projector.weight
  tokenizer.json       optional
```

`Vlm::from_pretrained_dir` reads it with the strict-loader doctrine
(missing or leftover tensors are named errors), and
`Vlm::save_vision_checkpoint` writes the inverse — the round trip is
bit-identical (tested in `tests/integration/vlm.rs`).
