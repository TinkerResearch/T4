//! `t4 info` — the environment report.

use t4_core::Result;

pub fn run(_args: &[String]) -> Result<()> {
    println!(
        "t4 {} (rust engine, CPU reference backend)",
        t4_core::VERSION
    );
    println!();
    // GPU probes — the same honest surface the Python bindings expose.
    let devices = match t4_cuda::enumerate_devices() {
        Ok(d) if !d.is_empty() => d,
        _ => {
            println!("CUDA: not available on this machine (CPU backend active)");
            println!(
                "      the CUDA layer is real (runtime driver loading, contexts, buffers); the runtime \
                 kernels skip honestly without a driver — see docs/src/gpu-support-matrix.md"
            );
            Vec::new()
        }
    };
    for d in &devices {
        println!(
            "cuda:{} {} — {}, {} MiB",
            d.index,
            d.name,
            d.capability().describe(),
            d.total_memory / 1024 / 1024
        );
    }
    println!();
    let archs: Vec<String> = t4_models::supported_architectures()
        .iter()
        .map(|a| format!("{a:?}").to_lowercase())
        .collect();
    println!(
        "supported architectures (validated end to end): {}",
        archs.join(", ")
    );
    println!(
        "python: native extension t4_native (Tensor, Var, T4Model, Trainer) — \
         `import t4` after `maturin develop`"
    );
    println!("export: GGUF (llama family) + HF safetensors — `t4 export --help`");
    Ok(())
}
