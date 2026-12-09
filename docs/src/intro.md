# T4 Book

**T4 — Train Smarter. Train Faster.** An independent LLM training
acceleration framework: Rust tensor engine, Rust autograd, own CUDA
kernel layer, native Python bindings.

This book documents the framework as it exists. Phase status is tracked
in `IMPLEMENTATION_STATUS.md`, `docs/src/roadmap.md` and `AGENTS.md`,
which are the source of truth for what works.

Build the book: `cargo install mdbook && mdbook serve docs/` (or
`mdbook build docs/`).

Current milestone: **v1.0.3** — the full training engine (tensor,
autograd, CUDA, LoRA/QLoRA, export, RL, VLM), the Python bindings, the
`t4` CLI, and **T4 Studio**, a native desktop app for Windows, macOS and
Linux. v1.0.3 is the Studio UI/UX release: a design-token system, grouped
shell, dense engineering tables, contextual inspectors and an event-fed
training monitor.
