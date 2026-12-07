# T4 Book

**T4 — Train Smarter. Train Faster.** An independent LLM training
acceleration framework: Rust tensor engine, Rust autograd, own CUDA
kernel layer, native Python bindings.

This book documents the framework as it exists. Phase status is tracked
in the repository's `IMPLEMENTATION_STATUS.md`, which is the single
source of truth for what works.

Build the book: `cargo install mdbook && mdbook serve docs/` (or
`mdbook build docs/`).

Current milestone: **v0.1.0 — Phases 1-2** (foundation + tensor/autograd
engines, real training at MLP scale from Rust and Python).
