//! Build script for the CUDA kernel library (t4-kernels).
//!
//! Only runs when the `cuda-kernels` feature is enabled. Finds nvcc via
//! CUDA_HOME / /usr/local/cuda / PATH, compiles `kernels/common/*.cu`
//! into a static archive in OUT_DIR, and links it (plus cudart).
//! Missing nvcc is a hard, explicit error — never a silent CPU fallback
//! masquerading as GPU support.

fn main() {
    println!("cargo:rerun-if-changed=../../kernels/");

    if !enabled("cuda-kernels") {
        // CPU-only build: nothing to do.
        return;
    }

    let nvcc = find_nvcc().unwrap_or_else(|| {
        panic!(
            "the `cuda-kernels` feature requires nvcc: set CUDA_HOME or add \
             nvcc to PATH (install the NVIDIA CUDA Toolkit); alternatively \
             build CPU-only without the feature"
        )
    });

    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR set by cargo");
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir");
    let kernels = std::path::Path::new(&manifest).join("../../kernels");

    let sources = [
        "common/fill.cu",
        "common/reduce.cu",
        "common/elementwise.cu",
        "common/reduce_axis.cu",
        "normalization/rmsnorm.cu",
        "attention/rope.cu",
        "attention/softmax.cu",
        "attention/flash_attn.cu",
        "attention/rope_positions.cu",
        "matmul/swiglu.cu",
        "matmul/matmul.cu",
        "lora/lora_add.cu",
        "quantization/dequant_nf4.cu",
        "quantization/dequant_nf4_dq.cu",
        "optimizers/adamw_f32.cu",
        "index/gather.cu",
        "loss/cross_entropy.cu",
    ];
    let mut objects = Vec::new();
    for src in sources {
        let path = kernels.join(src);
        if !path.exists() {
            panic!("kernel source missing: {}", path.display());
        }
        let obj = std::path::Path::new(&out_dir).join(src.replace('/', "_") + ".o");
        let arch = std::env::var("T4_CUDA_ARCH").unwrap_or_else(|_| "sm_75".into());
        let status = std::process::Command::new(&nvcc)
            .arg("-O3")
            .arg(format!("-arch={arch}"))
            .arg("-c")
            .arg(&path)
            .arg("-o")
            .arg(&obj)
            .status()
            .expect("failed to spawn nvcc");
        if !status.success() {
            panic!("nvcc failed to compile {}", path.display());
        }
        objects.push(obj);
    }

    // Archive objects into libt4kernels.a
    let lib = std::path::Path::new(&out_dir).join("libt4kernels.a");
    let ar = "ar";
    let mut cmd = std::process::Command::new(ar);
    cmd.arg("crs").arg(&lib);
    for obj in &objects {
        cmd.arg(obj);
    }
    let status = cmd.status().expect("failed to spawn ar");
    if !status.success() {
        panic!("ar failed to create {}", lib.display());
    }

    println!("cargo:rustc-link-search=native={}", out_dir);
    println!("cargo:rustc-link-lib=static=t4kernels");
    // cudart lives next to nvcc (CUDA_HOME/lib64).
    if let Some(parent) = std::path::Path::new(&nvcc)
        .parent()
        .and_then(|p| p.parent())
    {
        println!(
            "cargo:rustc-link-search=native={}",
            parent.join("lib64").display()
        );
    }
    println!("cargo:rustc-link-lib=dylib=cudart");

    // nvcc compiles the host side of every kernel with the C++ compiler, so
    // the archive references the C++ runtime (`__cxa_guard_*`,
    // `__gxx_personality_v0`). Emit it as link metadata so every downstream
    // test executable and binary links it too. Windows uses the MSVC runtime
    // and macOS the system libc++, so only Linux needs libstdc++.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}

fn enabled(feature: &str) -> bool {
    std::env::var(format!(
        "CARGO_FEATURE_{}",
        feature.to_uppercase().replace('-', "_")
    ))
    .map(|v| v == "1")
    .unwrap_or(false)
}

fn find_nvcc() -> Option<std::path::PathBuf> {
    if let Ok(cuda_home) = std::env::var("CUDA_HOME") {
        let p = std::path::Path::new(&cuda_home).join("bin/nvcc");
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(cuda_home) = std::env::var("CUDA_PATH") {
        let p = std::path::Path::new(&cuda_home).join("bin/nvcc");
        if p.exists() {
            return Some(p);
        }
    }
    let local = std::path::PathBuf::from("/usr/local/cuda/bin/nvcc");
    if local.exists() {
        return Some(local);
    }
    if let Ok(path) = std::env::var("PATH") {
        for dir in path.split(':') {
            let p = std::path::Path::new(dir).join("nvcc");
            if p.exists() {
                return Some(p);
            }
        }
    }
    None
}
