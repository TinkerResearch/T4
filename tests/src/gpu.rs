//! Shared comparison helpers for the GPU kernel-equivalence tests.
//!
//! Every CUDA launch wrapper documents its output as a **flat, contiguous
//! f32 buffer** (`rows * cols` elements for a `[rows, cols]` logical
//! tensor); the CPU reference keeps the logical shape. Comparing the two
//! therefore has to go through the shape, not around it: element counts
//! must agree and the flat buffer is reinterpreted with the reference's
//! documented logical shape before the numerical check. A genuine shape or
//! element-count error still fails — nothing is silently truncated,
//! padded or reshaped away.

use t4_tensor::Tensor;

/// Compare a flat CUDA kernel output against a CPU reference tensor.
///
/// `rtol`/`atol` follow [`Tensor::allclose`]'s argument order.
pub fn assert_flat_matches(got: &Tensor, reference: &Tensor, rtol: f64, atol: f64, what: &str) {
    assert_eq!(
        got.dims().to_vec(),
        vec![got.numel()],
        "{what}: kernel output must be the documented flat buffer"
    );
    assert_eq!(
        got.numel(),
        reference.numel(),
        "{what}: element counts differ (got {:?}, reference {:?})",
        got.dims(),
        reference.dims()
    );
    let logical = got.reshape(reference.dims().to_vec()).unwrap_or_else(|e| {
        panic!(
            "{what}: flat output cannot take the reference shape {:?}: {e}",
            reference.dims()
        )
    });
    assert!(
        logical.allclose(reference, rtol, atol).unwrap(),
        "{what}: values differ beyond rtol={rtol}, atol={atol} \
         (got {:?}, reference {:?})",
        logical.dims(),
        reference.dims()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use t4_core::{DType, Shape};

    fn t(values: Vec<f64>, dims: Vec<usize>) -> Tensor {
        Tensor::from_f64s(values, Shape::new(dims).unwrap(), DType::F32).unwrap()
    }

    #[test]
    fn flat_kernel_output_matches_logical_reference() {
        let got = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![6]);
        let reference = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        assert_flat_matches(&got, &reference, 1e-4, 1e-5, "reshaped");
    }

    #[test]
    fn within_tolerance_passes() {
        let got = t(vec![1.0, 2.0], vec![2]);
        assert_flat_matches(&got, &t(vec![1.00005, 2.0], vec![1, 2]), 1e-4, 1e-4, "ok");
    }

    #[test]
    #[should_panic(expected = "values differ")]
    fn beyond_tolerance_fails() {
        assert_flat_matches(
            &t(vec![1.0, 2.0], vec![2]),
            &t(vec![1.1, 2.0], vec![1, 2]),
            1e-4,
            1e-4,
            "bad",
        );
    }

    #[test]
    #[should_panic(expected = "element counts differ")]
    fn element_count_mismatch_fails() {
        assert_flat_matches(
            &t(vec![1.0; 5], vec![5]),
            &t(vec![1.0; 6], vec![2, 3]),
            1e-4,
            1e-4,
            "n",
        );
    }

    #[test]
    #[should_panic(expected = "documented flat buffer")]
    fn non_flat_kernel_output_fails() {
        let shaped = t(vec![1.0; 6], vec![2, 3]);
        assert_flat_matches(&shaped, &t(vec![1.0; 6], vec![2, 3]), 1e-4, 1e-4, "shape");
    }
}
