//! The `Var` type: a differentiable tensor node.

use std::cell::{Cell, Ref, RefCell};
use std::fmt;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use t4_core::{DType, Error, Result, Shape};
use t4_tensor::Tensor;

use crate::grad::unbroadcast;

/// Backward closure: receives the gradient of the *output* of the op and
/// returns one `Option<Tensor>` per parent (aligned with `History::parents`),
/// already reduced ("unbroadcast") to each parent's shape.
pub(crate) type BackwardFn = Box<dyn Fn(&Tensor) -> Result<Vec<Option<Tensor>>>>;

/// One node of the backward graph.
pub(crate) struct History {
    pub(crate) parents: Vec<Var>,
    pub(crate) backward: BackwardFn,
}

impl fmt::Debug for History {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "History(parents={})", self.parents.len())
    }
}

/// The node payload.
pub(crate) struct VarInner {
    pub(crate) id: usize,
    pub(crate) data: RefCell<Tensor>,
    pub(crate) grad: RefCell<Option<Tensor>>,
    /// Interior-mutable so [`Var::set_requires_grad`] can freeze/unfreeze
    /// a node that is aliased across the graph (the LoRA workflow freezes
    /// every base weight of a loaded model in place, then unfreezes after
    /// merging).
    pub(crate) requires_grad: Cell<bool>,
    pub(crate) history: RefCell<Option<History>>,
}

/// A differentiable tensor: data + gradient slot + backward history.
///
/// Clone is cheap (shared node). Ops in [`crate::ops`] build new `Var`s that
/// record their parents, so any expression over `Var`s is differentiable
/// through [`Var::backward`].
/// A ones tensor on `t`'s own device (the gradient seed and every backward
/// closure must never fall back to a host tensor).
pub(crate) fn ones_like(t: &Tensor) -> Result<Tensor> {
    Tensor::ones_on(t.device(), t.shape().clone(), t.dtype())
}

pub struct Var {
    pub(crate) inner: Rc<VarInner>,
}

static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

fn next_id() -> usize {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

impl Clone for Var {
    fn clone(&self) -> Var {
        Var {
            inner: Rc::clone(&self.inner),
        }
    }
}

impl Var {
    /// Wrap a tensor as a (leaf) var.
    pub fn from_tensor(t: Tensor, requires_grad: bool) -> Var {
        Var::from_parts(t, requires_grad, None)
    }

    /// Full constructor (used by op builders to install the history).
    pub(crate) fn from_parts(t: Tensor, requires_grad: bool, history: Option<History>) -> Var {
        Var {
            inner: Rc::new(VarInner {
                id: next_id(),
                data: RefCell::new(t),
                grad: RefCell::new(None),
                requires_grad: Cell::new(requires_grad),
                history: RefCell::new(history),
            }),
        }
    }

    /// A zero leaf var.
    pub fn zeros(shape: Shape, dtype: DType, requires_grad: bool) -> Result<Var> {
        Ok(Var::from_tensor(
            Tensor::zeros(shape, dtype)?,
            requires_grad,
        ))
    }

    /// An f32 leaf var from a flat vector.
    pub fn from_f32s(data: Vec<f32>, shape: Shape, requires_grad: bool) -> Result<Var> {
        Ok(Var::from_tensor(
            Tensor::from_f32s(data, shape)?,
            requires_grad,
        ))
    }

    /// A deterministic random leaf var (see `Tensor::rand`).
    pub fn rand(shape: Shape, dtype: DType, seed: u64, requires_grad: bool) -> Result<Var> {
        Ok(Var::from_tensor(
            Tensor::rand(shape, dtype, seed)?,
            requires_grad,
        ))
    }

    /// Unique node id (stable within a process; used by optimizers and logs).
    pub fn id(&self) -> usize {
        self.inner.id
    }

    /// Borrow the underlying data tensor.
    pub fn data(&self) -> Ref<'_, Tensor> {
        self.inner.data.borrow()
    }

    /// The var's dtype.
    pub fn dtype(&self) -> DType {
        self.data().dtype()
    }

    /// The var's shape (cloned out to avoid holding a borrow).
    pub fn dims(&self) -> Vec<usize> {
        self.data().shape().dims().to_vec()
    }

    /// The var's numel.
    pub fn numel(&self) -> usize {
        self.data().numel()
    }

    /// Whether this var records gradients.
    pub fn requires_grad(&self) -> bool {
        self.inner.requires_grad.get()
    }

    /// Toggle gradient recording for this node — the freeze/unfreeze
    /// primitive of adapter training (Phase 6): a frozen node keeps its
    /// data in the graph but never accumulates gradients, so an
    /// adapter-only optimizer step provably leaves it untouched.
    ///
    /// Freezing also drops any gradient already accumulated; the flag
    /// affects every *future* `backward()` pass (nodes already consumed by
    /// one backward are rebuilt by the next forward anyway).
    pub fn set_requires_grad(&self, requires_grad: bool) {
        self.inner.requires_grad.set(requires_grad);
        if !requires_grad {
            *self.inner.grad.borrow_mut() = None;
        }
    }

    /// The accumulated gradient (if any).
    pub fn grad(&self) -> Option<Tensor> {
        self.inner.grad.borrow().clone()
    }

    /// Replace the gradient slot (Phase 9: the distributed data-parallel sync
    /// writes the all-reduced mean gradient back onto the leaf; clipping uses
    /// the same door internally). Shape must match the data tensor's.
    pub fn set_grad(&self, g: Tensor) -> Result<()> {
        if g.shape() != self.data().shape() {
            return Err(Error::ShapeMismatch {
                expected: self.dims(),
                actual: g.dims().to_vec(),
                context: "set_grad: gradient must match the var's shape".into(),
            });
        }
        *self.inner.grad.borrow_mut() = Some(g);
        Ok(())
    }

    /// Clear the gradient slot.
    pub fn zero_grad(&self) {
        *self.inner.grad.borrow_mut() = None;
    }

    /// Replace the data tensor (leaves only — e.g. optimizer updates).
    pub fn set_data(&self, t: Tensor) -> Result<()> {
        if self.inner.history.borrow().is_some() {
            return Err(Error::InvalidArgument(
                "set_data: only leaf vars (no history) can be updated; call detach() first".into(),
            ));
        }
        if t.shape() != self.data().shape() {
            return Err(Error::ShapeMismatch {
                expected: self.dims(),
                actual: t.dims().to_vec(),
                context: "set_data: shape cannot change".into(),
            });
        }
        *self.inner.data.borrow_mut() = t;
        Ok(())
    }

    /// A new leaf sharing this var's data, cut off from the graph.
    pub fn detach(&self) -> Var {
        Var::from_tensor(self.data().clone(), false)
    }

    /// Run reverse-mode autodiff from this (typically scalar-loss) var.
    ///
    /// * Seeds dL/dL = 1 (a tensor of ones shaped like this var's data).
    /// * Consumes the backward graph (a second `backward` on the same graph
    ///   errors out; build a new forward pass instead).
    /// * Leaf gradients accumulate across `backward()` calls; call
    ///   `zero_grad()` on leaves between optimizer steps.
    pub fn backward(&self) -> Result<()> {
        if !self.requires_grad() {
            return Err(Error::InvalidArgument(
                "backward: var does not require grad".into(),
            ));
        }
        // Seed the loss gradient with ones (allows non-scalar "loss" seeds,
        // e.g. vector-Jacobian products, not just scalar losses).
        let seed = ones_like(&self.data())?;
        self.backward_seeded(seed)
    }

    /// Reverse-mode autodiff seeded with an explicit output gradient (the
    /// vector-Jacobian product the recompute-in-backward of
    /// [`crate::checkpoint::checkpoint`] drives): accumulates `seed` into
    /// this var's gradient slot, then walks the same topological order
    /// [`Var::backward`] walks.
    pub(crate) fn backward_seeded(&self, seed: Tensor) -> Result<()> {
        if !self.requires_grad() {
            return Err(Error::InvalidArgument(
                "backward_seeded: var does not require grad".into(),
            ));
        }
        if seed.shape() != self.data().shape() {
            return Err(Error::ShapeMismatch {
                expected: self.dims(),
                actual: seed.dims().to_vec(),
                context: "backward_seeded: seed must match this var's shape".into(),
            });
        }
        {
            let mut slot = self.inner.grad.borrow_mut();
            *slot = Some(match slot.take() {
                Some(cur) => cur.add(&seed)?,
                None => seed,
            });
        }

        // Iterative DFS postorder = dependencies before dependents.
        let order = topo_order(self)?;

        for v in order.iter().rev() {
            let hist = v.inner.history.borrow_mut().take();
            let Some(hist) = hist else {
                continue; // leaf: gradient persists for the optimizer
            };
            let g = v.inner.grad.borrow_mut().take().ok_or_else(|| {
                Error::InvalidArgument(
                    "autograd: internal error: graph node lost its gradient before being \
                     processed (please report this as a bug)"
                        .into(),
                )
            })?;
            let grads = (hist.backward)(&g)?;
            for (p, pg) in hist.parents.iter().zip(grads) {
                if p.inner.requires_grad.get() {
                    if let Some(gi) = pg {
                        p.accumulate(gi)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Accumulate `g` into the gradient slot (internal).
    pub(crate) fn accumulate(&self, g: Tensor) -> Result<()> {
        let mut slot = self.inner.grad.borrow_mut();
        let cur = slot.take();
        *slot = Some(match cur {
            Some(c) => c.add(&g)?,
            None => g,
        });
        Ok(())
    }

    /// Overview stats for debugging graphs (does not touch gradients).
    pub fn stats(&self) -> VarStats {
        VarStats {
            id: self.inner.id,
            dims: self.dims(),
            dtype: self.dtype(),
            requires_grad: self.inner.requires_grad.get(),
            has_grad: self.inner.grad.borrow().is_some(),
        }
    }
}

/// Snapshot description of a [`Var`].
#[derive(Debug, Clone)]
pub struct VarStats {
    pub id: usize,
    pub dims: Vec<usize>,
    pub dtype: DType,
    pub requires_grad: bool,
    pub has_grad: bool,
}

/// Iterative DFS postorder from `loss` through history parents.
fn topo_order(loss: &Var) -> Result<Vec<Var>> {
    let mut visited = std::collections::HashSet::new();
    visited.insert(loss.inner.id);
    let mut stack: Vec<(Var, usize)> = vec![(loss.clone(), 0)];
    let mut order: Vec<Var> = Vec::new();

    while let Some((v, next_child)) = stack.last_mut() {
        let parents: Vec<Var> = v
            .inner
            .history
            .borrow()
            .as_ref()
            .map(|h| h.parents.clone())
            .unwrap_or_default();
        if *next_child < parents.len() {
            let p = parents[*next_child].clone();
            *next_child += 1;
            if visited.insert(p.inner.id) {
                stack.push((p, 0));
            }
        } else {
            let (done, _) = stack.pop().expect("stack non-empty");
            order.push(done);
        }
    }
    Ok(order)
}

/// Convenience used by tests and examples: unbroadcast helper re-export.
#[allow(dead_code)]
fn _assert_unbroadcast_wired(g: &Tensor, dims: &[usize]) -> Result<Tensor> {
    unbroadcast(g, dims)
}

impl fmt::Debug for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let st = self.stats();
        write!(
            f,
            "Var#{}(shape={:?}, dtype={}, requires_grad={}, has_grad={})",
            st.id, st.dims, st.dtype, st.requires_grad, st.has_grad
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaf_lifecycle() {
        let x = Var::from_f32s(vec![1.0, 2.0], Shape::new(vec![2]).unwrap(), true).unwrap();
        assert_eq!(x.dims(), vec![2]);
        assert!(x.grad().is_none());
        x.accumulate(Tensor::ones(Shape::new(vec![2]).unwrap(), DType::F32).unwrap())
            .unwrap();
        x.accumulate(Tensor::ones(Shape::new(vec![2]).unwrap(), DType::F32).unwrap())
            .unwrap();
        assert_eq!(x.grad().unwrap().to_f64s(), vec![2.0, 2.0]);
        x.zero_grad();
        assert!(x.grad().is_none());
    }

    #[test]
    fn backward_requires_grad_guard() {
        let x = Var::from_f32s(vec![1.0], Shape::new(vec![1]).unwrap(), false).unwrap();
        assert!(x.backward().is_err());
    }

    #[test]
    fn set_data_guards() {
        let x = Var::from_f32s(vec![1.0, 2.0], Shape::new(vec![2]).unwrap(), true).unwrap();
        let y = crate::ops::sum_all(&x).unwrap();
        let t = Tensor::from_f32s(vec![3.0, 4.0], Shape::new(vec![2]).unwrap()).unwrap();
        assert!(y.set_data(t.clone()).is_err()); // has history
        assert!(x.set_data(t.reshape(vec![1, 2]).unwrap()).is_err()); // shape change
        assert!(x.set_data(t).is_ok());
        assert_eq!(x.data().to_f64s(), vec![3.0, 4.0]);
    }

    #[test]
    fn ids_are_unique() {
        let a = Var::zeros(Shape::new(vec![1]).unwrap(), DType::F32, false).unwrap();
        let b = Var::zeros(Shape::new(vec![1]).unwrap(), DType::F32, false).unwrap();
        assert_ne!(a.id(), b.id());
    }

    #[test]
    fn set_grad_replaces_the_slot_with_shape_guard() {
        let x = Var::from_f32s(vec![1.0, 2.0], Shape::new(vec![2]).unwrap(), true).unwrap();
        let g = Tensor::from_f32s(vec![3.0, 4.0], Shape::new(vec![2]).unwrap()).unwrap();
        x.set_grad(g).unwrap();
        assert_eq!(x.grad().unwrap().to_f64s(), vec![3.0, 4.0]);
        let bad = Tensor::from_f32s(vec![1.0], Shape::new(vec![1]).unwrap()).unwrap();
        assert!(x.set_grad(bad).is_err());
        x.zero_grad();
        assert!(x.grad().is_none());
    }

    #[test]
    fn set_requires_grad_freezes_and_unfreezes() {
        // The Phase 6 freeze primitive: a frozen node stops accumulating
        // gradients; unfreezing restores training.
        let x = Var::from_f32s(vec![2.0, 3.0], Shape::new(vec![2]).unwrap(), true).unwrap();
        let w = Var::from_f32s(vec![1.0, 1.0], Shape::new(vec![2]).unwrap(), true).unwrap();
        let loss = crate::ops::sum_all(&crate::ops::mul(&x, &w).unwrap()).unwrap();
        loss.backward().unwrap();
        assert!(w.grad().is_some());

        // Freeze: a stale gradient is dropped and no new one arrives.
        w.set_requires_grad(false);
        assert!(!w.requires_grad());
        assert!(w.grad().is_none());
        let x2 = Var::from_f32s(vec![2.0, 3.0], Shape::new(vec![2]).unwrap(), true).unwrap();
        let w2 = Var::from_f32s(vec![1.0, 1.0], Shape::new(vec![2]).unwrap(), true).unwrap();
        w2.set_requires_grad(false);
        let loss2 = crate::ops::sum_all(&crate::ops::mul(&x2, &w2).unwrap()).unwrap();
        loss2.backward().unwrap();
        assert!(w2.grad().is_none(), "frozen node accumulated a gradient");
        assert!(x2.grad().is_some(), "unfrozen sibling lost its gradient");

        // Unfreeze: gradients accumulate again.
        w2.set_requires_grad(true);
        let x3 = Var::from_f32s(vec![2.0, 3.0], Shape::new(vec![2]).unwrap(), true).unwrap();
        let loss3 = crate::ops::sum_all(&crate::ops::mul(&x3, &w2).unwrap()).unwrap();
        loss3.backward().unwrap();
        assert!(w2.grad().is_some());
    }
}
