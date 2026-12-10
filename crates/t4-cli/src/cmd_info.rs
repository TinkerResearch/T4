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
    if !devices.is_empty() {
        let stats = t4_cuda::memory_stats();
        println!(
            "cuda allocations: {} live, {} bytes (peak {} bytes, {} alloc / {} free, {} \
             accounting errors)",
            stats.live_buffers,
            stats.allocated_bytes,
            stats.peak_bytes,
            stats.total_allocations,
            stats.total_frees,
            stats.accounting_errors
        );
    }
    #[cfg(feature = "cuda-kernels")]
    println!("cuda kernels: compiled into this build");
    #[cfg(not(feature = "cuda-kernels"))]
    println!("cuda kernels: not compiled (build with --features cuda-kernels)");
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
    if let Some(rss) = t4_trainer::process_rss_bytes() {
        println!("process RSS: {:.1} MiB", rss as f64 / 1_048_576.0);
    }
    println!("export: GGUF (llama family) + HF safetensors — `t4 export --help`");
    Ok(())
}
