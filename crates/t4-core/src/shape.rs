//! Shapes, strides and the broadcasting rules of the tensor engine.

use std::fmt;

use crate::error::{Error, Result};

/// A tensor shape. Rank-0 (empty dims) is the scalar shape with numel 1.
///
/// All dimensions must be >= 1 — T4 does not model empty tensors in v0.1
/// (an explicit design choice that keeps indexing and reduction logic
/// branch-free; zero-sized tensors have not been needed by any phase so far).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape(pub Vec<usize>);

impl Shape {
    /// Build a shape, validating that every dim is >= 1.
    pub fn new(dims: Vec<usize>) -> Result<Shape> {
        if let Some(&zero) = dims.iter().find(|&&d| d == 0) {
            return Err(Error::InvalidArgument(format!(
                "shape dims must be >= 1, found {zero} in {dims:?}"
            )));
        }
        Ok(Shape(dims))
    }

    /// The scalar shape `[]`.
    pub fn scalar() -> Shape {
        Shape(Vec::new())
    }

    /// Dimensions as a slice.
    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    /// Rank (number of dims).
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// True for the rank-0 shape.
    pub fn is_scalar(&self) -> bool {
        self.0.is_empty()
    }

    /// Number of elements (1 for scalars).
    pub fn numel(&self) -> usize {
        self.0.iter().product::<usize>().max(1)
    }

    /// Row-major (C-contiguous) strides, in *elements* (not bytes).
    pub fn contig_strides(&self) -> Vec<usize> {
        let mut strides = vec![0usize; self.0.len()];
        let mut acc = 1usize;
        for i in (0..self.0.len()).rev() {
            strides[i] = acc;
            acc *= self.0[i];
        }
        strides
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        for (i, d) in self.0.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{d}")?;
        }
        write!(f, "]")
    }
}

/// Broadcast two shapes (NumPy semantics, right-aligned).
///
/// ```
/// use t4_core::broadcast_shapes;
/// assert_eq!(broadcast_shapes(&[2, 1], &[1, 3]).unwrap(), vec![2, 3]);
/// ```
pub fn broadcast_shapes(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let la = a.len();
    let lb = b.len();
    let l = la.max(lb);
    let mut out = Vec::with_capacity(l);
    for i in 0..l {
        let da = if i + la >= l { a[i + la - l] } else { 1 };
        let db = if i + lb >= l { b[i + lb - l] } else { 1 };
        if da == db {
            out.push(da);
        } else if da == 1 {
            out.push(db);
        } else if db == 1 {
            out.push(da);
        } else {
            return Err(Error::BroadcastIncompatible {
                a: a.to_vec(),
                b: b.to_vec(),
            });
        }
    }
    Ok(out)
}

/// Strides (in elements) that let a **contiguous** tensor of `shape` be
/// indexed as if it were expanded to `out`.
///
/// The returned vector has one entry per output dim: 0 for broadcast dims
/// (size-1 or missing), the tensor's own contiguous stride otherwise.
/// Scalars (`shape` = `[]`) broadcast to anything with all-zero strides.
pub fn bcast_strides(shape: &[usize], out: &[usize]) -> Result<Vec<usize>> {
    let n_out = out.len();
    let n_in = shape.len();
    if n_out < n_in {
        return Err(Error::InvalidArgument(format!(
            "cannot broadcast {shape:?} to smaller-rank {out:?}"
        )));
    }
    let cs = Shape(shape.to_vec()).contig_strides();
    let mut st = vec![0usize; n_out];
    for i in 0..n_in {
        let od = out[n_out - n_in + i];
        let sd = shape[i];
        if sd == od {
            st[n_out - n_in + i] = cs[i];
        } else if sd == 1 {
            // broadcast dim: stride stays 0
        } else {
            return Err(Error::BroadcastIncompatible {
                a: shape.to_vec(),
                b: out.to_vec(),
            });
        }
    }
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numel_and_strides() {
        let s = Shape::new(vec![2, 3, 4]).unwrap();
        assert_eq!(s.numel(), 24);
        assert_eq!(s.rank(), 3);
        assert_eq!(s.contig_strides(), vec![12, 4, 1]);
        assert_eq!(Shape::scalar().numel(), 1);
        assert_eq!(Shape::scalar().contig_strides(), Vec::<usize>::new());
        assert_eq!(Shape::new(vec![5]).unwrap().contig_strides(), vec![1]);
    }

    #[test]
    fn zero_dims_rejected() {
        assert!(Shape::new(vec![2, 0]).is_err());
    }

    #[test]
    fn broadcast_shapes_cases() {
        assert_eq!(broadcast_shapes(&[2, 3], &[3]).unwrap(), vec![2, 3]);
        assert_eq!(broadcast_shapes(&[2, 1], &[1, 3]).unwrap(), vec![2, 3]);
        assert_eq!(
            broadcast_shapes(&[5, 1, 4], &[3, 1]).unwrap(),
            vec![5, 3, 4]
        );
        assert_eq!(broadcast_shapes(&[], &[2, 3]).unwrap(), vec![2, 3]);
        assert_eq!(broadcast_shapes(&[2, 3], &[]).unwrap(), vec![2, 3]);
        assert!(broadcast_shapes(&[2], &[3]).is_err());
        assert!(broadcast_shapes(&[2, 3], &[4]).is_err());
    }

    #[test]
    fn bcast_strides_cases() {
        // [3] broadcast into [2, 3] -> strides [0, 1]
        assert_eq!(bcast_strides(&[3], &[2, 3]).unwrap(), vec![0, 1]);
        // [2, 1] broadcast into [2, 3] -> strides [1, 0]: dim 0 is contiguous
        // (size 1 in dim 1 gives stride 1), dim 1 is broadcast.
        assert_eq!(bcast_strides(&[2, 1], &[2, 3]).unwrap(), vec![1, 0]);
        // Scalar into anything.
        assert_eq!(bcast_strides(&[], &[2, 3]).unwrap(), vec![0, 0]);
        // No broadcast.
        assert_eq!(bcast_strides(&[2, 3], &[2, 3]).unwrap(), vec![3, 1]);
        // Incompatible.
        assert!(bcast_strides(&[2, 4], &[2, 3]).is_err());
    }
}
