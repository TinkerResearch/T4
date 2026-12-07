//! Tensor basics: creation, views, broadcasting, matmul, softmax, dtypes.
//!
//! Run: `cargo run -p t4-examples --bin tensor_basics`

use t4_core::{DType, Shape};
use t4_tensor::Tensor;

fn main() -> t4_core::Result<()> {
    println!("== T4 tensor engine demo ==");

    let a = Tensor::rand(Shape::new(vec![4, 8])?, DType::F32, 42)?;
    let b = Tensor::rand(Shape::new(vec![8, 4])?, DType::F32, 43)?;
    println!("a: {}", a);
    println!("b: {}", b);

    // Views are zero-copy.
    let at = a.t()?;
    println!("a^T: {}", at);

    // Broadcasting.
    let bias = Tensor::ones(Shape::new(vec![4])?, DType::F32)?;
    let c = at.add(&bias)?; // [8,4] + [4]
    println!("a^T + 1: {}", c);

    // Matmul.
    let mm = a.matmul(&b)?;
    println!("a @ b: {}", mm);
    let naive = a.matmul_naive(&b)?;
    println!(
        "matches naive reference: {}",
        mm.allclose(&naive, 1e-4, 1e-4)?
    );

    // Softmax + reductions.
    let s = mm.softmax()?;
    let row_sums = s.sum_axis(1, false)?;
    println!(
        "softmax rows sum to 1: {}",
        row_sums.to_f64s().iter().all(|x| (x - 1.0).abs() < 1e-5)
    );

    // Half precision round-trips.
    for dt in [DType::F16, DType::Bf16] {
        let low = a.to_dtype(dt)?;
        let back = low.to_dtype(DType::F32)?;
        println!("{dt} roundtrip close: {}", a.allclose(&back, 5e-3, 5e-3)?);
    }

    Ok(())
}
