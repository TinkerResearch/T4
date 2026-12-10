# T4 Book

**T4 — Train Smarter. Train Faster.** An independent LLM training
acceleration framework: Rust tensor engine, Rust autograd, own CUDA
kernel layer, native Python bindings.

This book documents the framework as it exists. Phase status is tracked
in `IMPLEMENTATION_STATUS.md`, `docs/src/roadmap.md` and `AGENTS.md`,
which are the source of truth for what works.

Build the book: `cargo install mdbook && mdbook serve docs/` (or
`mdbook build docs/`).

Current milestone: **v1.0.4** — the full training engine (tensor,
autograd, CUDA, LoRA/QLoRA, export, RL, VLM), the Python bindings, the
`t4` CLI, and **T4 Studio**, a native desktop app for Windows, macOS and
Linux. v1.0.4 is the hardening release: strict CLI flag parsing, adapters
that follow `set_compute_dtype`, idempotent QLoRA compaction that keeps its
double-quant metadata, adapter-config validation on resume, NaN-safe
`allclose`, non-finite-safe `blocked_gemm`, and a maturin configuration
that makes the documented wheel build work. No architecture, API or
checkpoint-format change.
