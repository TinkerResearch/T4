"""Phase 11 Python API test: T4Model + Tokenizer + Trainer over a fixture
checkpoint built by tests/integration/python_api.rs (which spawns this
script with the fixture directory as argv[1]).

Exit code 0 = every check passed; any failure raises SystemExit with the
failed check's name.
"""

import sys
import os

import t4


def check(name, ok):
    print(f"  ok: {name}" if ok else f"  FAIL: {name}")
    if not ok:
        raise SystemExit(f"FAILED: {name}")


def main(fixture: str) -> None:
    print(f"== T4Model over the fixture ({fixture}) ==")
    model = t4.T4Model.from_pretrained(fixture)
    check("num_parameters > 0", model.num_parameters > 0)
    cfg = model.config()
    check("config dict fields", cfg["hidden_size"] == 16 and cfg["num_hidden_layers"] == 2)

    # ---- tokenizer ----
    tok = model.tokenizer()
    ids = tok.encode("low lo w")
    check("encode non-empty", len(ids) >= 3)
    text = tok.decode(ids, True)
    check("decode round-trips", text == "low lo w")
    check("vocab_size", tok.vocab_size > 90)

    # ---- forward ----
    logits = model.forward([ids])
    check("forward [1, S, V]", len(logits) == 1 and len(logits[0]) == len(ids)
          and len(logits[0][0]) == cfg["vocab_size"])
    check("forward finite", all(v == v and abs(v) < 1e6 for row in logits[0] for v in row[:8]))
    last = model.forward_last([ids])
    check("forward_last [1, V]", len(last) == 1 and len(last[0]) == cfg["vocab_size"])

    # ---- generate (deterministic) ----
    g1 = model.generate(ids, 4)
    g2 = model.generate(ids, 4)
    check("generate deterministic", g1 == g2)
    check("generate length", len(g1) == len(ids) + 4)

    # ---- LoRA: inject, train, save, reload, merge, export ----
    print("== LoRA through Trainer ==")
    n_adapters = model.enable_lora(rank=4, alpha=8.0, seed=7)
    check("enable_lora returns adapter count", n_adapters == 14)  # 7 projections x 2 blocks

    dataset = os.path.join(fixture, "dataset.jsonl")
    trainer = t4.Trainer(
        model,
        mode="lora",
        epochs=2,
        batch_size=2,
        gradient_accumulation=2,
        learning_rate=1e-2,
        seq_len=16,
        warmup_steps=2,
        max_grad_norm=1.0,
    )
    out_dir = os.path.join(fixture, "py-out")
    run = trainer.train(dataset, out_dir)
    check("train returns epoch losses", len(run["epoch_losses"]) == 2)
    check("loss falls across epochs", run["epoch_losses"][1] < run["epoch_losses"][0])
    check("steps done", run["steps_done"] > 0)

    adapter_dir = os.path.join(fixture, "py-adapter")
    model.save_lora_adapter(adapter_dir)
    check("adapter dir written", os.path.isfile(os.path.join(adapter_dir, "adapter_model.safetensors")))

    fresh = t4.T4Model.from_pretrained(fixture)
    fresh.load_lora_adapter(adapter_dir)
    check("reload logits identical", fresh.forward_last([ids]) == model.forward_last([ids]))

    merged = model.merge_lora()
    check("merge_lora count", merged == 14)

    # ---- export (Phase 11) ----
    print("== export ==")
    hf_dir = os.path.join(fixture, "py-hf")
    rep = model.save_pretrained(hf_dir)
    check("save_pretrained report", rep["format"] == "safetensors" and rep["tensors"] > 0)
    check("exported config.json", os.path.isfile(os.path.join(hf_dir, "config.json")))
    reloaded = t4.T4Model.from_pretrained(hf_dir)
    check("exported dir reloads bit-identically",
          reloaded.forward_last([ids]) == model.forward_last([ids]))

    gguf_path = os.path.join(fixture, "py-model.gguf")
    rep = model.to_gguf(gguf_path, name="py-toy")
    check("to_gguf report", rep["format"] == "gguf" and rep["tensors"] > 0)
    check("gguf file exists", os.path.isfile(gguf_path))
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
    check("gguf magic", magic == b"GGUF")

    # ---- honest errors ----
    print("== honest errors ==")
    try:
        t4.T4Model.from_pretrained("does/not/exist")
        raise AssertionError("should have raised")
    except NotImplementedError:
        check("repo-id resolution error", True)
    injected = t4.T4Model.from_pretrained(fixture)
    injected.enable_lora(rank=2, alpha=4.0, seed=1)
    try:
        injected.save_pretrained(os.path.join(fixture, "nope"))
        raise AssertionError("should have raised")
    except ValueError as e:
        check("export refuses injected adapters", "merge" in str(e))

    print(f"\nALL PYTHON MODEL-API TESTS PASSED (t4 {t4.__version__}, rust {t4.__rust_version__})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python_model_api.py <fixture-dir>")
    main(sys.argv[1])
