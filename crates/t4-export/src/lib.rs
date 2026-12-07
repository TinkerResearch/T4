//! `t4-export` — model and adapter export.
//!
//! Phase 4 delivered the **safetensors format engine** (reader + writer,
//! zero external dependencies, byte-level golden + round-trip tests in
//! [`safetensors`]). Phase 6's adapter serialization + merging is built on
//! it and lives with the model types it needs: see
//! `t4_models::lora::{save_lora_adapter, load_lora_adapter, merge_lora}`.
//!
//! **Phase 11 delivered the GGUF container engine** ([`gguf`]): a
//! from-spec reader + writer for llama.cpp's model container — typed
//! metadata (all twelve scalar kinds + arrays), F32/F16 tensors with
//! 32-byte alignment, byte-level golden tests against an independent
//! hand encoder and full round-trip proofs. Model-level export (a loaded
//! `CausalLM` → GGUF or a HF safetensors directory) is the glue on top:
//! `t4_models::export::{to_gguf, to_safetensors}`.
//!
//! The one honest boundary: ONNX/other runtimes are not implemented (an
//! explicit error names them as future work, not a silent no-op).

pub mod gguf;
pub mod safetensors;

pub use gguf::{
    read_bytes as gguf_read_bytes, read_file as gguf_read_file, GgufFile, GgufValue, GgufValueType,
    GgufWriter, ALIGNMENT as GGUF_ALIGNMENT, MAGIC as GGUF_MAGIC, VERSION as GGUF_VERSION,
};
pub use safetensors::{read_bytes, read_file, write_bytes, write_file, SafetensorsFile};

use t4_core::{Error, Result};
use t4_tensor::Tensor;

/// Export target format (model-level surfaces live in `t4_models::export`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    /// Hugging Face safetensors (`.safetensors`) — implemented
    /// ([`safetensors`]; model glue `t4_models::export::to_safetensors`).
    Safetensors,
    /// llama.cpp GGUF — implemented ([`gguf`]; model glue with the
    /// llama.cpp tensor-name scheme `t4_models::export::to_gguf`).
    Gguf,
}

/// Write a tensor collection to a GGUF file with metadata — the
/// format-level front door (the model-level exporter
/// `t4_models::export::to_gguf` adds the llama.cpp name scheme and
/// architecture metadata on top of this).
///
/// Tensors must be F32 or F16 (the GGML float formats); everything else
/// is an explicit error.
pub fn export_gguf(
    path: &str,
    tensors: &[(String, Tensor)],
    metadata: &[(String, GgufValue)],
) -> Result<()> {
    let mut w = GgufWriter::new();
    for (k, v) in metadata {
        w.add_metadata(k, v.clone())?;
    }
    for (name, t) in tensors {
        w.add_tensor(name, t)?;
    }
    w.write_file(path)
}

/// ONNX and other inference runtimes: explicitly not implemented (the
/// GGUF and safetensors engines above are the implemented surfaces).
pub fn export_onnx(_path: &str) -> Result<()> {
    Err(Error::NotImplemented(
        "ONNX export is not implemented (Phase 11 shipped the GGUF + safetensors engines; \
         ONNX is future ecosystem work)"
            .into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onnx_stub_says_honest_reason() {
        let msg = export_onnx("out").unwrap_err().to_string();
        assert!(msg.contains("not implemented"), "got: {msg}");
        assert!(msg.contains("GGUF"), "got: {msg}");
    }

    #[test]
    fn export_gguf_front_door_writes_a_readable_file() {
        let t = Tensor::from_f64s(
            vec![1.0, 2.0],
            t4_core::Shape::new(vec![2]).unwrap(),
            t4_core::DType::F32,
        )
        .unwrap();
        let dir = std::env::temp_dir().join(format!("t4-exp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("front.gguf");
        export_gguf(
            path.to_str().unwrap(),
            &[("w".to_string(), t)],
            &[(
                "general.architecture".to_string(),
                GgufValue::Str("llama".into()),
            )],
        )
        .unwrap();
        let f = gguf::read_file(path.to_str().unwrap()).unwrap();
        assert_eq!(f.tensors.len(), 1);
        assert_eq!(f.tensors[0].0, "w");
        assert_eq!(
            f.metadata.get("general.architecture"),
            Some(&GgufValue::Str("llama".into()))
        );
        let _ = std::fs::remove_file(&path);
    }
}
