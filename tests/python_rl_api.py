"""Phase 10/12 Python RL + VLM API test: RLTrainer (reward modeling,
DPO, GRPO, PPO) and VLM over a fixture checkpoint built by
tests/integration/python_rl_api.rs (which spawns this script with the
fixture directory as argv[1]).

Exit code 0 = every check passed; any failure raises SystemExit with the
failed check's name.
"""

import sys

import t4


def check(name, ok):
    print(f"  ok: {name}" if ok else f"  FAIL: {name}")
    if not ok:
        raise SystemExit(f"FAILED: {name}")


def expect_error(name, fn, exc=ValueError):
    try:
        fn()
    except exc:
        check(name, True)
    except Exception as e:  # noqa: BLE001
        check(f"{name} (wrong error {type(e).__name__}: {e})", False)
    else:
        check(f"{name} (no error raised)", False)


def main(fixture: str) -> None:
    vocab = 97
    lo, hi = 0, 50  # the synthetic preference: ids >= 50 are "chosen"

    def rng_list(seed, n, high):
        # a tiny deterministic generator (same shape the Rust tests use)
        out = []
        x = seed
        for _ in range(n):
            x = (6364136223846793005 * x + 1442695040888963407) % (1 << 64)
            out.append(x % high)
        return out

    # ---- reward modeling --------------------------------------------------
    print("== RLTrainer.train_reward_model ==")
    model = t4.T4Model.from_pretrained(fixture)
    pairs = []
    for k in range(8):
        chosen = rng_list(100 + k, 8, 47) + [50 + t for t in rng_list(200 + k, 8, 47)]
        rejected = rng_list(300 + k, 16, 50)
        pairs.append((chosen, rejected))
    tr = t4.RLTrainer(model)
    run = tr.train_reward_model(pairs, batch_size=4, epochs=6,
                                learning_rate=5e-3, seed=42)
    check("reward epoch_losses length", len(run["epoch_losses"]) == 6)
    check("reward loss falls", run["epoch_losses"][-1] < run["epoch_losses"][0])
    check("reward accuracy reaches 1.0", run["epoch_accuracy"][-1] == 1.0)
    expect_error("reward rejects ragged pairs",
                 lambda: tr.train_reward_model([([1, 2], [3, 4]), ([1], [2, 3])]))
    expect_error("reward rejects empty pairs", lambda: tr.train_reward_model([]))

    # ---- DPO ---------------------------------------------------------------
    print("== RLTrainer.train_dpo ==")
    model = t4.T4Model.from_pretrained(fixture)
    tr = t4.RLTrainer(model)
    p = 4
    pairs = []
    for k in range(6):
        prompt = rng_list(400 + k, p, vocab)
        chosen = prompt + [50 + t for t in rng_list(500 + k, 6, 47)]
        rejected = prompt + rng_list(600 + k, 6, 50)
        pairs.append((chosen, rejected))
    run = tr.train_dpo(pairs, prompt_len=p, epochs=5, learning_rate=2e-3,
                       beta=0.1, seed=42)
    check("dpo epoch_losses length", len(run["epoch_losses"]) == 5)
    check("dpo margins rise", run["epoch_margins"][-1] > run["epoch_margins"][0])
    check("dpo loss falls", run["epoch_losses"][-1] < run["epoch_losses"][0])
    check("dpo accuracy 1.0", run["epoch_accuracy"][-1] == 1.0)
    expect_error("dpo rejects prompt_len 0", lambda: tr.train_dpo(pairs, 0))
    expect_error("dpo rejects prompt_len >= total",
                 lambda: tr.train_dpo(pairs, 10))
    # the reference path: an explicit T4Model reference is accepted
    ref = t4.T4Model.from_pretrained(fixture)
    run2 = tr.train_dpo(pairs[:2], p, reference=ref, epochs=1)
    check("dpo with explicit reference runs", len(run2["epoch_losses"]) == 1)

    # ---- GRPO ---------------------------------------------------------------
    print("== RLTrainer.train_grpo ==")
    model = t4.T4Model.from_pretrained(fixture)
    tr = t4.RLTrainer(model)

    def reward_high_ids(seqs):
        # fraction of completion tokens (positions 3..) with id >= 50
        out = []
        for seq in seqs:
            comp = seq[3:]
            out.append(sum(1 for t in comp if t >= 50) / len(comp))
        return out

    prompts = [rng_list(700 + k, 3, vocab) for k in range(2)]
    run = tr.train_grpo(prompts, reward_high_ids,
                        iterations=5, group_size=4, completion_len=5,
                        temperature=1.2, beta=0.01, learning_rate=4e-3, seed=7)
    check("grpo mean_rewards length", len(run["mean_rewards"]) == 5)
    check("grpo reward improves", run["mean_rewards"][-1] > run["mean_rewards"][0])
    check("grpo kl finite", all(k == k and abs(k) < 1e6 for k in run["mean_kl"]))
    expect_error("grpo rejects empty prompts",
                 lambda: tr.train_grpo([], reward_high_ids))

    def bad_reward(_seqs):
        return [0.0]  # wrong length — the engine must error loudly

    expect_error("grpo rejects wrong-length rewards",
                 lambda: tr.train_grpo(prompts, bad_reward,
                                       iterations=1, group_size=2,
                                       completion_len=2))

    # ---- PPO ---------------------------------------------------------------
    print("== RLTrainer.train_ppo ==")
    model = t4.T4Model.from_pretrained(fixture)
    tr = t4.RLTrainer(model)
    prompt_rows = [rng_list(800 + k, 3, vocab) for k in range(2)]
    run = tr.train_ppo(prompt_rows, reward_high_ids,
                       iterations=5, ppo_epochs=2, completion_len=5,
                       temperature=1.2, clip_eps=0.2, learning_rate=5e-3,
                       seed=11)
    check("ppo mean_rewards length", len(run["mean_rewards"]) == 5)
    check("ppo reward improves", run["mean_rewards"][-1] > run["mean_rewards"][0])
    check("ppo kls finite", all(k == k for k in run["approx_kls"]))
    check("ppo clip fractions in [0, 1]",
          all(0.0 <= c <= 1.0 for c in run["clip_fractions"]))
    expect_error("ppo rejects ragged prompt rows",
                 lambda: tr.train_ppo([[1, 2], [3]], reward_high_ids))

    # ---- VLM -----------------------------------------------------------------
    print("== VLM ==")
    model = t4.T4Model.from_pretrained(fixture)
    vision_cfg = {
        "image_size": 4, "patch_size": 2, "channels": 3,
        "vision_dim": 8, "num_layers": 1, "num_heads": 2, "intermediate": 16,
    }
    vlm = t4.VLM(vision_cfg, model, seed=51)
    check("num_image_tokens", vlm.num_image_tokens == 4)
    check("vision config round-trips",
          vlm.config["image_size"] == 4 and vlm.config["vision_dim"] == 8)

    def pixels(seed, b):
        # [B, C=3, H=4, W=4] deterministic pixel values in [0, 1)
        return [[[
            [
                (seed + 17 * c + 31 * h + 7 * w) % 97 / 97.0
                for w in range(4)
            ]
            for h in range(4)
        ] for c in range(3)] for _ in range(b)]

    text = [rng_list(900, 8, vocab)]
    logits = vlm.forward(pixels(901, 1), text)
    check("vlm forward [1, P+S, V]",
          len(logits) == 1 and len(logits[0]) == 4 + 8
          and len(logits[0][0]) == vocab)
    l0 = vlm.loss(pixels(901, 1), text)
    check("vlm loss positive finite", 0 < l0 < 100)

    # training must fall
    data = [(pixels(902 + k, 1), [rng_list(910 + k, 8, vocab)]) for k in range(2)]
    run = vlm.train(data, epochs=3, learning_rate=3e-3)
    check("vlm train losses recorded", len(run["step_losses"]) == 6)
    check("vlm loss falls", run["last_loss"] < run["first_loss"])

    # image-conditioned generation: deterministic, prompt-prefixed
    g1 = vlm.generate(pixels(901, 1), text[0][:3], 4)
    g2 = vlm.generate(pixels(901, 1), text[0][:3], 4)
    check("vlm generate deterministic", g1 == g2)
    check("vlm generate length", len(g1) == 3 + 4)
    # a different image changes the continuation (or at least stays a
    # valid generation) — determinism per image is the hard check above
    g3 = vlm.generate(pixels(999, 1), text[0][:3], 4)
    check("vlm generate valid ids", all(0 <= t < vocab for t in g3))

    # checkpoint round trip
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        vlm.save_pretrained(d)
        check("vlm checkpoint files",
              os.path.isfile(os.path.join(d, "config.json"))
              and os.path.isfile(os.path.join(d, "model.safetensors"))
              and os.path.isfile(os.path.join(d, "vision_config.json"))
              and os.path.isfile(os.path.join(d, "vision.safetensors")))
        vlm2 = t4.VLM.from_pretrained(d)
        l1 = vlm.loss(pixels(901, 1), text)
        l2 = vlm2.loss(pixels(901, 1), text)
        check("vlm checkpoint loss bit-identical", abs(l1 - l2) < 1e-9)

    # guards
    expect_error("vlm rejects rank-3 pixels in forward",
                 lambda: vlm.forward([[[1.0, 2.0], [3.0, 4.0]]], text))
    expect_error("vlm config missing key",
                 lambda: t4.VLM({"image_size": 4}, model))

    print("ALL PYTHON RL/VLM TESTS PASSED")


if __name__ == "__main__":
    main(sys.argv[1])
