//! `t4 bench` — quick CPU engine timings (matmul, the blocked kernel).

use std::time::Instant;

use t4_core::{DType, Result, Shape};
use t4_tensor::Tensor;

use crate::flags::Flags;

pub fn run(args: &[String]) -> Result<()> {
    let flags =
        Flags::parse(args, "bench", &[], &["sizes"]).map_err(t4_core::Error::InvalidArgument)?;
    let sizes: Vec<usize> = match flags.get("sizes") {
        None => vec![256, 512],
        Some(s) => s
            .split(',')
            .map(|x| x.trim().parse::<usize>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| {
                t4_core::Error::InvalidArgument(format!(
                    "--sizes expects comma-separated integers, got '{s}'"
                ))
            })?,
    };
    println!("t4 bench — CPU matmul (blocked kernel), 3 reps per size");
    for n in sizes {
        if n == 0 || n > 4096 {
            return Err(t4_core::Error::InvalidArgument(format!(
                "size {n} out of the sensible bench range (1..=4096)"
            )));
        }
        let a = Tensor::rand(Shape::new(vec![n, n])?, DType::F32, 3)?;
        let b = Tensor::rand(Shape::new(vec![n, n])?, DType::F32, 4)?;
        // Warmup + timed reps.
        let _ = a.matmul(&b)?;
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let t = Instant::now();
            let _ = a.matmul(&b)?;
            let dt = t.elapsed().as_secs_f64();
            best = best.min(dt);
        }
        let flops = 2.0 * (n as f64) * (n as f64) * (n as f64);
        println!(
            "  matmul [{n}x{n}x{n}]: {:>8.2} ms  ({:>7.1} MFLOP/s)",
            best * 1e3,
            flops / best / 1e6
        );
    }
    println!("(full benchmark methodology + the kernel-level tables: BENCHMARKS.md / t4-bench)");
    Ok(())
}
