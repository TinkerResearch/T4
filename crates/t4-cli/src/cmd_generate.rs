//! `t4 generate` — greedy generation through a local checkpoint.

use t4_core::{DType, Result, Shape};
use t4_tensor::Tensor;

use crate::flags::Flags;

pub fn run(args: &[String]) -> Result<()> {
    let flags = Flags::parse(
        args,
        "generate",
        &[],
        &["model", "text", "ids", "max-new-tokens"],
    )
    .map_err(t4_core::Error::InvalidArgument)?;
    let model_dir = flags
        .req("model")
        .map_err(t4_core::Error::InvalidArgument)?;
    let max_new = flags
        .usize_or("max-new-tokens", 16)
        .map_err(t4_core::Error::InvalidArgument)?;

    let model = t4_models::from_pretrained(model_dir)?;
    let cfg = model.config();
    println!(
        "loaded {} ({} parameters, {} layers, hidden {})",
        model_dir,
        model.num_parameters(),
        cfg.num_hidden_layers,
        cfg.hidden_size
    );

    let ids: Vec<i64> = if let Some(text) = flags.get("text") {
        let tok_path = std::path::Path::new(model_dir).join("tokenizer.json");
        let tok = t4_models::Tokenizer::from_file(&tok_path.to_string_lossy())?;
        tok.encode(text)?
    } else if let Some(raw) = flags.get("ids") {
        raw.split(',')
            .map(|s| s.trim().parse::<i64>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| {
                t4_core::Error::InvalidArgument(format!(
                    "--ids expects comma-separated integers, got '{raw}'"
                ))
            })?
    } else {
        return Err(t4_core::Error::InvalidArgument(
            "generate needs --text (with the model's tokenizer.json) or --ids 1,2,3".into(),
        ));
    };
    if ids.is_empty() {
        return Err(t4_core::Error::InvalidArgument(
            "--ids/--text is empty".into(),
        ));
    }
    let prompt_len = ids.len();
    let input = Tensor::from_f64s(
        ids.iter().map(|&i| i as f64).collect(),
        Shape::new(vec![1, prompt_len])?,
        DType::I64,
    )?;
    let out = model.generate_greedy(&input, max_new)?;
    let out_ids: Vec<i64> = out.to_f64s().iter().map(|&x| x as i64).collect();
    let new_ids = &out_ids[prompt_len..];

    // Decode the continuation if a tokenizer exists; always print the ids.
    let tok_path = std::path::Path::new(model_dir).join("tokenizer.json");
    if tok_path.exists() {
        let tok = t4_models::Tokenizer::from_file(&tok_path.to_string_lossy())?;
        let text = tok.decode(new_ids, true)?;
        println!("continuation tokens: {new_ids:?}");
        println!("continuation text:    {text:?}");
    } else {
        println!("continuation tokens: {new_ids:?}");
        println!("(no tokenizer.json in {model_dir} — pass --text once one is present)");
    }
    Ok(())
}
