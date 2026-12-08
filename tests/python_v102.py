"""v1.0.2 Python workflow test: the target CELL-3-style API over a fixture.

Load with quantization, inject LoRA (dropout), train conversational data
with assistant-only loss + gradient checkpointing, evaluate, save the
adapter, reload it into a fresh quantized model and verify inference.
Exit code 0 = every check passed.
"""

import os
import sys
import tempfile

import t4


def check(name, ok):
    print(f"  ok: {name}" if ok else f"  FAIL: {name}")
    if not ok:
        raise SystemExit(f"FAILED: {name}")


def main(fixture: str) -> None:
    print(f"== v1.0.2 QLoRA workflow over {fixture} ==")
    model = t4.T4Model.from_pretrained(fixture, quantization="nf4", compute_dtype="float16")
    check("quantized load", model.num_parameters > 0)
    n = model.enable_lora(rank=4, alpha=8.0, dropout=0.05)
    check("enable_lora over quantized base", n > 0)

    data = [
        {"messages": [{"role": "user", "content": "low lo w"},
                      {"role": "assistant", "content": "lo w"}]},
        {"messages": [{"role": "user", "content": "lo w"},
                      {"role": "assistant", "content": "low"}]},
        {"messages": [{"role": "user", "content": "w lo w"},
                      {"role": "assistant", "content": "low lo"}]},
        {"messages": [{"role": "user", "content": "low"},
                      {"role": "assistant", "content": "w lo"}]},
    ]
    trainer = t4.Trainer(
        model=model,
        train_dataset=data,
        eval_dataset=data[:2],
        max_seq_length=32,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-2,
        num_train_epochs=2,
        gradient_checkpointing=True,
        assistant_only_loss=True,
        eval_steps=1,
    )
    run = trainer.train()
    check("epoch losses", len(run["epoch_losses"]) == 2)
    check("tokens processed", run["tokens_processed"] > 0)
    check("throughput reported", run["tokens_per_sec"] >= 0.0)
    check("eval losses reported", len(run["eval_losses"]) > 0)
    print(f"  epoch losses: {run['epoch_losses']}")
    print(f"  eval losses: {run['eval_losses']}")

    out_dir = os.path.join(fixture, "py-v102-adapter")
    trainer.save_model(out_dir)
    check("adapter written", os.path.isfile(os.path.join(out_dir, "adapter_model.safetensors")))
    check("quant config written", os.path.isfile(os.path.join(out_dir, "quant_config.json")))

    fresh = t4.T4Model.from_pretrained(fixture, quantization="nf4", compute_dtype="float16")
    fresh.enable_lora(rank=4, alpha=8.0)
    fresh.load_adapter(out_dir)
    prompt = [4, 5, 6, 7]
    check("inference after reload", len(fresh.generate(prompt, 2)) == len(prompt) + 2)
    print("\nALL PYTHON v1.0.2 WORKFLOW TESTS PASSED")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python_v102.py <fixture-dir>")
    main(sys.argv[1])
