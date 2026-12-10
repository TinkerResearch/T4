//! `t4 export` — GGUF / HF-safetensors export of a local checkpoint.

use t4_core::{Error, Result};

use crate::flags::Flags;

pub fn run(args: &[String]) -> Result<()> {
    let flags = Flags::parse(
        args,
        "export",
        &["f16"],
        &["model", "input", "adapter", "out", "format", "name"],
    )
    .map_err(Error::InvalidArgument)?;
    let model_dir = flags
        .get("model")
        .or_else(|| flags.get("input"))
        .ok_or_else(|| {
            Error::InvalidArgument("missing required flag --model (or --input)".into())
        })?;
    let out = flags.req("out").map_err(Error::InvalidArgument)?;
    let format = flags.get("format").unwrap_or("gguf");
    let name = flags.get("name").unwrap_or("t4-model");
    let f16 = flags.flag("f16");

    let mut model = t4_models::from_pretrained(model_dir)?;
    println!("loaded {model_dir}: {} parameters", model.num_parameters());

    // Optional adapter merge first (the trained deltas fold into the base
    // before anything is exported).
    if let Some(adapter_dir) = flags.get("adapter") {
        // QLoRA adapter directories carry quant_config.json; plain LoRA
        // ones do not.
        let is_qlora = std::path::Path::new(adapter_dir)
            .join("quant_config.json")
            .exists();
        if is_qlora {
            t4_models::qlora::load_qlora_adapter(&mut model, adapter_dir)?;
            let r = t4_models::qlora::merge_qlora(&mut model)?;
            println!(
                "merged {} quantized adapters from {adapter_dir}",
                r.targets_merged
            );
        } else {
            t4_models::lora::load_lora_adapter(&mut model, adapter_dir)?;
            let r = t4_models::lora::merge_lora(&mut model)?;
            println!("merged {} adapters from {adapter_dir}", r.targets_merged);
        }
    }

    match format {
        "gguf" => {
            let r = t4_models::export::to_gguf(&model, out, name, f16)?;
            println!(
                "exported {out}: {} tensors, {} parameters, {} tensor bytes, {} metadata \
                 entries (gguf v3, llama.cpp llama name scheme{}; reloadable through \
                 t4_models::export::from_gguf)",
                r.tensors,
                r.parameters,
                r.tensor_bytes,
                r.metadata_entries,
                if f16 { ", f16" } else { ", f32" }
            );
            Ok(())
        }
        "safetensors" | "hf" => {
            let r = t4_models::export::to_safetensors(&model, out)?;
            let tok = t4_models::export::copy_tokenizer(model_dir, out)?;
            println!(
                "exported {out}: {} tensors, {} parameters, {} tensor bytes, config.json \
                 written{} (a HF directory; reloads through t4_models::from_pretrained)",
                r.tensors,
                r.parameters,
                r.tensor_bytes,
                if tok { " + tokenizer.json" } else { "" }
            );
            Ok(())
        }
        other => Err(Error::InvalidArgument(format!(
            "unknown --format '{other}' (gguf | safetensors | hf)"
        ))),
    }
}
