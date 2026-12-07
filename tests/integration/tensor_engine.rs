//! Integration: the tensor engine end-to-end (creation -> views ->
//! broadcast ops -> matmul -> reductions -> dtype round-trips).

use t4_core::{DType, Shape};
use t4_tensor::Tensor;

fn approx(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b}");
}

#[test]
fn tensor_engine_end_to_end() {
    // 1. Build a batch of "tokens".
    let x = Tensor::rand(Shape::new(vec![8, 16]).unwrap(), DType::F32, 1).unwrap();
    let w = Tensor::rand(Shape::new(vec![16, 32]).unwrap(), DType::F32, 2).unwrap();

    // 2. Project through matmul.
    let h = x.matmul(&w).unwrap();
    assert_eq!(h.dims(), &[8, 32]);

    // 3. Non-linear + normalize via softmax.
    let s = h.tanh().unwrap().softmax().unwrap();
    let rows = s.sum_axis(1, false).unwrap();
    for r in rows.to_f64s() {
        approx(r, 1.0, 1e-5);
    }

    // 4. Views and reductions stay consistent.
    let st = s.transpose(0, 1).unwrap();
    assert_eq!(st.dims(), &[32, 8]);
    let col = st.sum_axis(1, false).unwrap();
    let col2 = s.sum_axis(0, false).unwrap();
    assert!(col.allclose(&col2, 1e-5, 1e-5).unwrap());

    // 5. Half precision round-trips through the engine.
    let x16 = x.to_dtype(DType::F16).unwrap();
    let back = x16.to_dtype(DType::F32).unwrap();
    assert!(x.allclose(&back, 5e-3, 5e-3).unwrap());
    let xb = x
        .to_dtype(DType::Bf16)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    assert!(x.allclose(&xb, 2e-2, 2e-2).unwrap());

    // 6. Blocked matmul agrees with the naive reference.
    let a = Tensor::rand(Shape::new(vec![33, 17]).unwrap(), DType::F32, 3).unwrap();
    let b = Tensor::rand(Shape::new(vec![17, 29]).unwrap(), DType::F32, 4).unwrap();
    let fast = a.matmul(&b).unwrap();
    let naive = a.matmul_naive(&b).unwrap();
    assert!(fast.allclose(&naive, 1e-4, 1e-4).unwrap());

    // 7. int8 quantization error bound holds on real data.
    let err = t4_quant::roundtrip_error(&a).unwrap();
    let q = t4_quant::quantize_per_tensor_i8(&a).unwrap();
    assert!(err <= q.scale * 0.5 + 1e-6);
}

#[test]
fn broadcasting_semantics_match_reference_rules() {
    // [4, 3, 2] + [2] -> [4, 3, 2]; [4, 1, 2] + [3, 1] -> [4, 3, 2].
    let a = Tensor::arange(0.0, 24.0, 1.0, DType::F64)
        .unwrap()
        .reshape(vec![4, 3, 2])
        .unwrap();
    let b =
        Tensor::from_f64s(vec![100.0, 200.0], Shape::new(vec![2]).unwrap(), DType::F64).unwrap();
    let c = a.add(&b).unwrap();
    assert_eq!(c.dims(), &[4, 3, 2]);
    approx(c.at(&[3, 2, 1]).unwrap(), 23.0 + 200.0, 1e-12);

    let m = Tensor::from_f64s(
        (0..12).map(|i| (i + 1) as f64 * 10.0).collect(),
        Shape::new(vec![4, 3, 1]).unwrap(),
        DType::F64,
    )
    .unwrap();
    let n = Tensor::from_f64s(vec![1.0, 2.0], Shape::new(vec![2]).unwrap(), DType::F64).unwrap();
    // [4,3,1] + [2] -> [4,3,2]
    let o = m.add(&n).unwrap();
    assert_eq!(o.dims(), &[4, 3, 2]);
    // m[1,2,0] is flat index 1*3+2=5 -> value (5+1)*10 = 60.
    approx(o.at(&[1, 2, 0]).unwrap(), 61.0, 1e-12);
    approx(o.at(&[1, 2, 1]).unwrap(), 62.0, 1e-12);
}

#[test]
fn strided_view_pipeline() {
    // slice -> transpose -> reshape produces the right elements.
    let t = Tensor::arange(0.0, 60.0, 1.0, DType::F32)
        .unwrap()
        .reshape(vec![3, 4, 5])
        .unwrap();
    let mid = t.slice(1, 1, 3).unwrap(); // [3, 2, 5]
    assert_eq!(mid.dims(), &[3, 2, 5]);
    let tt = mid.transpose(0, 2).unwrap(); // [5, 2, 3]
    let flat = tt.flatten().unwrap();
    // spot check against logical indexing
    approx(flat.to_f64s()[0], mid.at(&[0, 0, 0]).unwrap(), 1e-6);
    let rebuilt = mid.reshape(vec![30]).unwrap();
    approx(rebuilt.to_f64s()[5], mid.at(&[0, 1, 0]).unwrap(), 1e-6);
}
