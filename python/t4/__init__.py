"""T4 — Train Smarter. Train Faster.

An independent LLM training acceleration framework implemented in Rust
(tensors, autograd, CUDA layer) with native Python bindings.

What actually works in this version (v1.0.3, Phases 1-21):
    * ``Tensor`` — CPU tensor engine (broadcasting, matmul, softmax,
      reductions, f16/bf16 round-trips).
    * ``Var`` — reverse-mode automatic differentiation with
      ``backward()``, gradient accumulation and clipping.
    * autograd ops as module functions: ``t4.matmul``, ``t4.add``, ...
    * ``sgd_step`` optimizer step, ``clip_grad_norm``.
    * ``cuda_available`` / ``device_info`` — honest GPU probing.
    * ``T4Model`` — load a local HF checkpoint (``from_pretrained``),
      forward / ``generate``, LoRA + QLoRA injection, adapter
      save/load/merge, and export (``save_pretrained`` HF directory,
      ``to_gguf`` llama.cpp container).
    * ``Tokenizer`` — ByteLevel-BPE interop (``encode`` / ``decode``).
    * ``Trainer`` — the full training engine over a JSONL dataset or a
      conversational list: mode full/lora/qlora, epochs, batch size,
      gradient accumulation, LR schedules, AdamW/8-bit, assistant-only
      loss, gradient checkpointing, evaluation, atomic checkpoints with
      integrity manifests and auto-recovery. The v1.0.2 target workflow is
      ``T4Model.from_pretrained(..., quantization="nf4")`` →
      ``enable_lora`` → ``Trainer(...).train()`` → ``save_model``.
    * ``RLTrainer`` — the Phase 10 RL engine: reward modeling
      (Bradley-Terry), DPO, GRPO and PPO over a ``T4Model``, with
      Python reward callables for GRPO/PPO.
    * ``VLM`` — the Phase 10 vision-language model: build over a
      ``T4Model``, multimodal training, image-conditioned generation,
      checkpoint save/reload.

What is explicitly NOT implemented (raises NotImplementedError, never a
silent no-op; see IMPLEMENTATION_STATUS.md and ROADMAP.md):
    * ONNX export, Adafactor, image-file (JPEG/PNG) decoding, NCCL/GPU
      transports — each errors loudly at its own door with the reason.
"""

__version__ = "1.0.3"
__rust_version__ = None  # filled after the native import below

try:
    from .t4_native import (  # type: ignore[attr-defined]
        Tensor,
        Var,
        Tokenizer,
        T4Model,
        Trainer,
        RLTrainer,
        VLM,
        add,
        clip_grad_norm,
        cuda_available,
        device_count,
        device_info,
        div,
        exp,
        matmul,
        mean,
        mul,
        neg,
        reshape,
        sgd_step,
        softmax,
        sub,
        sum,
        tanh,
        version,
    )
    __rust_version__ = version()
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "t4's native extension (t4_native) is not built. Build it with:\n"
        "  maturin develop --release       # inside a virtualenv, or\n"
        "  cargo build -p t4-python --release\n"
        "then copy target/release/libt4_native.so to python/t4/t4_native.abi3.so"
    ) from e

__all__ = [
    "Tensor",
    "Var",
    "T4Model",
    "Trainer",
    "Tokenizer",
    "RLTrainer",
    "VLM",
    # autograd ops
    "add", "sub", "mul", "div", "matmul",
    "sum", "mean", "tanh", "exp", "softmax", "neg", "reshape",
    # optim
    "sgd_step", "clip_grad_norm",
    # env
    "cuda_available", "device_count", "device_info", "version",
    "__version__", "__rust_version__",
]
