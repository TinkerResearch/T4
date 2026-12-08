//! `t4-autograd` — T4's own reverse-mode automatic differentiation engine.
//!
//! Design (eager, Phase 2 of the roadmap):
//!
//! * A [`Var`] wraps a tensor plus a gradient slot and an optional
//!   [`History`] node (the parents it came from and a closure that maps the
//!   output gradient to parent gradients).
//! * `loss.backward()` runs an iterative topological walk from the loss to
//!   the leaves, accumulating gradients into every `requires_grad` var.
//! * The *tape is consumed* by `backward()` — dropping the loss frees the
//!   whole graph ("graph memory reclamation"). Leaf gradients persist and
//!   accumulate across calls until `zero_grad()`, matching PyTorch
//!   semantics.
//! * Gradient accumulation across consumers, mixed-precision gradients
//!   (grads carry the tensor's dtype), broadcasting-aware `unbroadcast`,
//!   and global-norm gradient clipping are implemented and tested.
//! * Single-threaded by design (`Rc`/`RefCell`); thread-safe execution
//!   arrives with the distributed engine (Phase 9).
//!
//! Activation checkpointing (recompute-in-backward) and graph compilation
//! are planned for Phase 8; eager mode is the foundation they compile from.

pub mod checkpoint;
pub mod grad;
pub mod nn;
pub mod ops;
pub mod quantized;
pub mod var;

pub use checkpoint::{checkpoint, checkpoint_always, graph_size};
pub use grad::{clip_grad_norm, unbroadcast};
pub use ops::{dropout, dropout_active, dropout_seed, set_dropout_active, set_dropout_seed};
pub use quantized::linear_4bit;
pub use var::{Var, VarStats};
