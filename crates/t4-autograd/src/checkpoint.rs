//! Activation checkpointing (recompute-in-backward) — Phase 8.
//!
//! [`checkpoint`] trades compute for memory: the wrapped function runs its
//! forward pass **without recording the graph** (the intermediate nodes die
//! immediately — the memory saving), and the backward pass *recomputes* the
//! sub-graph seeded with the incoming gradient, so gradients are exact
//! while only the function's inputs are kept alive between the two passes.
//!
//! Two properties make this more than a convention:
//!
//! * gradients that flow to Vars captured *inside* the closure (block
//!   weights, say) accumulate during the recompute — the same semantics the
//!   reference frameworks' checkpointing has;
//! * [`graph_size`] counts the history nodes reachable from a var, so the
//!   memory saved is a *measured* property, asserted in the tests (a
//!   10-op chain collapses from 11 nodes to 2).
//!
//! The trade is honest and measurable: the recompute runs the function a
//! second time during backward (the `t4-bench` Phase 8 rows quantify it).

use crate::var::Var;
use t4_core::Result;
use t4_tensor::Tensor;

/// Wrap `f` in recompute-in-backward activation checkpointing: the forward
/// output is computed under a non-recording leaf (intermediates are
/// reclaimable immediately), and `f` is re-run inside the backward pass —
/// seeded with the incoming output gradient — to route exact gradients to
/// `x` and to any Vars `f` captures.
///
/// `f` must be `Fn` + `Clone` (it is invoked once per forward and once per
/// backward). The recompute reads the parents' **current** data — within a
/// training step that is exactly the forward's data (optimizer updates
/// happen after `backward`).
///
/// A sub-function that does not depend on its input at all yields a zero
/// gradient (the mathematical answer), never an error.
pub fn checkpoint<F>(f: F, x: &Var) -> Result<Var>
where
    F: Fn(&Var) -> Result<Var> + Clone + 'static,
{
    // Forward under a non-recording leaf: no history is built, so every
    // intermediate of `f` is dropped as soon as the pass moves on.
    let x_plain = Var::from_tensor(x.data().to_contiguous()?, false);
    let y_plain = f(&x_plain)?;
    let data = y_plain.data().clone();
    if !x.requires_grad() {
        return Ok(Var::from_tensor(data, false));
    }

    let xc = x.clone();
    let fc = f.clone();
    let hist = crate::var::History {
        parents: vec![x.clone()],
        backward: Box::new(move |g| {
            // Recompute the sub-graph with a fresh recording leaf...
            let x2 = Var::from_tensor(xc.data().to_contiguous()?, true);
            let y2 = fc(&x2)?;
            // ...and drive it with the incoming output gradient (only when
            // the recomputed output actually carries a graph).
            let has_history = y2.inner.history.borrow().is_some();
            if has_history {
                y2.backward_seeded(g.clone())?;
            }
            // The input gradient that flowed through the recomputed graph
            // (zeros when f ignores its input — the mathematical answer).
            let gx = match x2.grad() {
                Some(t) => t,
                None => Tensor::zeros_on(
                    x2.data().device(),
                    x2.data().shape().clone(),
                    x2.data().dtype(),
                )?,
            };
            Ok(vec![Some(gx)])
        }),
    };
    Ok(Var::from_parts(data, true, Some(hist)))
}

/// Like [`checkpoint`], but records the recompute even when `x` itself
/// does not require grad.
///
/// This is the variant adapter training needs: the hidden state entering
/// the first block comes from a **frozen** embedding, but the LoRA
/// adapters inside the block are trainable. Plain [`checkpoint`] would
/// see `!x.requires_grad()` and skip the graph entirely, silently
/// freezing those adapters; `checkpoint_always` keeps the graph, routes
/// gradients to every captured trainable Var, and returns no gradient for
/// `x` (the mathematically correct answer for a frozen input).
pub fn checkpoint_always<F>(f: F, x: &Var) -> Result<Var>
where
    F: Fn(&Var) -> Result<Var> + Clone + 'static,
{
    let x_plain = Var::from_tensor(x.data().to_contiguous()?, false);
    let y_plain = f(&x_plain)?;
    let data = y_plain.data().clone();
    let xc = x.clone();
    let fc = f.clone();
    let x_needs_grad = x.requires_grad();
    let hist = crate::var::History {
        parents: vec![x.clone()],
        backward: Box::new(move |g| {
            let x2 = Var::from_tensor(xc.data().to_contiguous()?, true);
            let y2 = fc(&x2)?;
            let has_history = y2.inner.history.borrow().is_some();
            if has_history {
                y2.backward_seeded(g.clone())?;
            }
            if !x_needs_grad {
                return Ok(vec![None]);
            }
            let gx = match x2.grad() {
                Some(t) => t,
                None => Tensor::zeros_on(
                    x2.data().device(),
                    x2.data().shape().clone(),
                    x2.data().dtype(),
                )?,
            };
            Ok(vec![Some(gx)])
        }),
    };
    Ok(Var::from_parts(data, true, Some(hist)))
}

/// Number of distinct graph nodes (vars carrying backward history)
/// reachable from `v` — the memory footprint of the *tape*. Leaves do not
/// count (their data exists regardless of autograd); every counted node
/// holds an output tensor plus its parents and backward closure.
pub fn graph_size(v: &Var) -> usize {
    let mut visited = std::collections::HashSet::new();
    let mut stack = vec![v.clone()];
    let mut nodes = 0usize;
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur.id()) {
            continue;
        }
        let (has_history, parents) = {
            let h = cur.inner.history.borrow();
            match h.as_ref() {
                Some(hist) => (true, hist.parents.clone()),
                None => (false, Vec::new()),
            }
        };
        if has_history {
            nodes += 1;
        }
        stack.extend(parents);
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{matmul, mul, sum_all, tanh};
    use t4_core::{DType, Shape};

    fn var_f64(data: Vec<f64>, dims: Vec<usize>) -> Var {
        Var::from_tensor(
            Tensor::from_f64s(data, Shape::new(dims).unwrap(), DType::F64).unwrap(),
            true,
        )
    }

    fn chain10(y: &Var) -> Result<Var> {
        let mut y = y.clone();
        for _ in 0..10 {
            y = tanh(&y)?;
        }
        Ok(y)
    }

    #[test]
    fn checkpoint_gradients_match_direct() {
        // f(x) = sum((tanh(x @ W))^2 * b): gradients of x, W and b must
        // match the un-checkpointed graph exactly (same ops, arithmetic).
        let mk_x = || var_f64((1..=8).map(|i| i as f64).collect(), vec![2, 4]);
        let mk_w = || var_f64((1..=16).map(|i| i as f64 / 16.0).collect(), vec![4, 4]);
        let mk_b = || var_f64(vec![1.0, 2.0, 0.5, 1.5], vec![4]);

        // Direct graph.
        let (x, w, b) = (mk_x(), mk_w(), mk_b());
        let h = tanh(&matmul(&x, &w).unwrap()).unwrap();
        let loss = sum_all(&mul(&mul(&h, &h).unwrap(), &b).unwrap()).unwrap();
        loss.backward().unwrap();
        let (dx, dw, db) = (
            x.grad().unwrap().to_f64s(),
            w.grad().unwrap().to_f64s(),
            b.grad().unwrap().to_f64s(),
        );

        // Checkpointed: W and b are captured inside the closure, so their
        // gradients arrive through the recompute.
        let (x2, w2, b2) = (mk_x(), mk_w(), mk_b());
        let (wcap, bcap) = (w2.clone(), b2.clone());
        let f = move |inp: &Var| -> Result<Var> {
            let h = tanh(&matmul(inp, &wcap)?)?;
            mul(&mul(&h, &h)?, &bcap)
        };
        let cp = checkpoint(f, &x2).unwrap();
        let loss2 = sum_all(&cp).unwrap();
        loss2.backward().unwrap();
        let (dx2, dw2, db2) = (
            x2.grad().unwrap().to_f64s(),
            w2.grad().unwrap().to_f64s(),
            b2.grad().unwrap().to_f64s(),
        );

        for (a, e) in dx.iter().zip(dx2.iter()) {
            assert!((a - e).abs() < 1e-12, "dx {a} vs {e}");
        }
        for (a, e) in dw.iter().zip(dw2.iter()) {
            assert!((a - e).abs() < 1e-12, "dw {a} vs {e}");
        }
        for (a, e) in db.iter().zip(db2.iter()) {
            assert!((a - e).abs() < 1e-12, "db {a} vs {e}");
        }
    }

    #[test]
    fn checkpoint_forward_matches_direct() {
        let x = var_f64((1..=8).map(|i| i as f64).collect(), vec![2, 4]);
        let w = var_f64((1..=16).map(|i| i as f64 / 16.0).collect(), vec![4, 4]);
        let wcap = w.clone();
        let f = move |inp: &Var| -> Result<Var> { tanh(&matmul(inp, &wcap)?) };
        let direct = f(&x).unwrap();
        let cp = checkpoint(f, &x).unwrap();
        assert_eq!(
            direct.data().to_f64s(),
            cp.data().to_f64s(),
            "checkpointed forward changed the values"
        );
    }

    #[test]
    fn checkpoint_collapses_the_graph() {
        // A 10-op chain: the direct tape keeps 11 history nodes; the
        // checkpointed chain keeps 2 (the checkpoint node + the outer sum).
        let mk = || var_f64((1..=16).map(|i| i as f64 / 16.0).collect(), vec![4, 4]);

        let x_direct = mk();
        let loss_direct = sum_all(&chain10(&x_direct).unwrap()).unwrap();
        assert_eq!(graph_size(&loss_direct), 11);

        let x_cp = mk();
        let cp = checkpoint(chain10, &x_cp).unwrap();
        let loss_cp = sum_all(&cp).unwrap();
        assert_eq!(
            graph_size(&loss_cp),
            2,
            "checkpoint did not collapse the tape"
        );

        // ...and the gradients still match the direct chain.
        loss_direct.backward().unwrap();
        let g_direct = x_direct.grad().unwrap().to_f64s();
        loss_cp.backward().unwrap();
        let g_cp = x_cp.grad().unwrap().to_f64s();
        for (a, e) in g_direct.iter().zip(g_cp.iter()) {
            assert!((a - e).abs() < 1e-12, "grad {a} vs {e}");
        }
    }

    #[test]
    fn checkpoint_input_independent_function_gives_zero_grad() {
        // f ignores x entirely: dL/dx = 0 (zeros, not an error).
        let x = var_f64(vec![1.0, 2.0], vec![2]);
        let c = var_f64(vec![3.0, 4.0], vec![2]);
        let ccap = c.clone();
        let f = move |_inp: &Var| -> Result<Var> { Ok(ccap.clone()) };
        let cp = checkpoint(f, &x).unwrap();
        let loss = sum_all(&cp).unwrap();
        loss.backward().unwrap();
        assert_eq!(
            x.grad().unwrap().to_f64s(),
            vec![0.0, 0.0],
            "input-independent f must yield zero gradient"
        );
        // The captured constant has no gradient path (it is a plain leaf).
        assert!(c.grad().is_none());
    }

    #[test]
    fn checkpoint_works_across_training_steps() {
        // Two optimizer steps through the same checkpointed function: the
        // recompute runs per backward (not once and for all), gradients keep
        // arriving, and the loss falls.
        let mk = || var_f64(vec![0.5, -0.5, 1.0, -1.0], vec![2, 2]);
        let x = var_f64(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let w = mk();
        let mut losses = Vec::new();
        for _ in 0..3 {
            let wcap = w.clone();
            let f = move |inp: &Var| -> Result<Var> { mul(inp, &wcap) };
            let y = checkpoint(f, &x).unwrap();
            let loss = sum_all(&mul(&y, &y).unwrap()).unwrap();
            losses.push(loss.data().to_f64s()[0]);
            loss.backward().unwrap();
            // Plain SGD (5 lines; keeps this crate's tests self-contained).
            let gv = w.grad().unwrap().to_f64s();
            let pv = w.data().to_f64s();
            let next: Vec<f64> = pv
                .iter()
                .zip(gv.iter())
                .map(|(&a, &b)| a - 0.05 * b)
                .collect();
            let updated =
                Tensor::from_f64s(next, Shape::new(vec![2, 2]).unwrap(), DType::F64).unwrap();
            w.set_data(updated).unwrap();
            w.zero_grad();
        }
        assert!(
            losses[2] < losses[0],
            "checkpointed training did not decrease the loss: {:?}",
            losses
        );
    }

    #[test]
    fn checkpoint_nests() {
        // checkpoint(checkpoint(f)) — recomputes twice, still exact.
        let mk = || var_f64((1..=4).map(|i| i as f64).collect(), vec![2, 2]);
        let x_d = mk();
        let loss_d = sum_all(&chain10(&x_d).unwrap()).unwrap();
        loss_d.backward().unwrap();
        let g_d = x_d.grad().unwrap().to_f64s();

        let x_n = mk();
        let inner = |inp: &Var| -> Result<Var> { chain10(inp) };
        let outer = checkpoint(move |inp| checkpoint(inner, inp), &x_n).unwrap();
        let loss_n = sum_all(&outer).unwrap();
        // sum + the outer checkpoint node = 2: the *inner* checkpoint node
        // never exists in the outer tape (it materializes only inside the
        // recompute, then dies) — nesting compounds the savings.
        assert_eq!(graph_size(&loss_n), 2);
        loss_n.backward().unwrap();
        let g_n = x_n.grad().unwrap().to_f64s();
        for (a, e) in g_d.iter().zip(g_n.iter()) {
            assert!((a - e).abs() < 1e-12);
        }
    }
}
