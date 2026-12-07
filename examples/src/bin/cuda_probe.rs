//! CUDA probing: enumerate GPUs when present; print the honest status
//! (including the capability matrix per device) otherwise.
//!
//! Run: `cargo run -p t4-examples --bin cuda_probe`

fn main() {
    println!("== T4 CUDA probe ==");
    match t4_cuda::enumerate_devices() {
        Ok(devices) if !devices.is_empty() => {
            println!("CUDA driver loaded; {} device(s):", devices.len());
            for d in &devices {
                println!(
                    "  [{}] {} — {}, {} MiB total",
                    d.index,
                    d.name,
                    d.capability().describe(),
                    d.total_memory / 1024 / 1024
                );
            }
            // A real allocation roundtrip.
            match t4_cuda::CudaContext::new(0) {
                Ok(ctx) => match t4_cuda::CudaBuffer::full_f32(&ctx, 1024, 1.25) {
                    Ok(buf) => match buf.to_host_tensor_f32(1024) {
                        Ok(t) => println!("alloc/fill/readback: {}", t.to_f64s()[0]),
                        Err(e) => println!("readback failed: {e}"),
                    },
                    Err(e) => println!("alloc failed: {e}"),
                },
                Err(e) => println!("context failed: {e}"),
            }
        }
        _ => {
            println!("No usable NVIDIA CUDA driver on this machine.");
            println!("This is an explicit, non-fatal status: T4's CPU backend is fully usable.");
            match t4_cuda::CudaContext::new(0) {
                Err(e) => println!("Reason: {e}"),
                Ok(_) => unreachable!(),
            }
        }
    }
}
