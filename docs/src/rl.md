# RL: Reward Modeling, DPO, GRPO, PPO

**Phase 10 is delivered and validated — from Rust.** This page is the
guide to `t4-rl`, T4's RL-from-preference engine.

The one primitive every objective is built on is
`t4_autograd::nn::gather_log_softmax` — the **selective log-softmax**:
given `[..., V]` logits and integer targets it returns
`log π(a|s)` per position (the negative of cross-entropy's backward).
DPO contrasts it between chosen and rejected pairs, GRPO weights it by
group-relative advantage, PPO exponentiates its difference into the
importance ratio.

All four trainers run the same seams as Phase 5's trainer: an AdamW
loop with schedule, clipping and (where applicable) a **frozen
reference model** (`t4_rl::freeze` — the Phase 6 primitive).

## Reward modeling: what ships today

A [`ValueHead`] is one linear map `hidden → scalar` over the
`CausalLM::forward_hidden` seam (post-trunk hidden states, no LM head):

- `forward_last`: sequence rewards `[B,S,H] → [B]` (the InstructGPT
  form — last position);
- `forward`: token-level values `[B,S,H] → [B,S]` (PPO's critic).

A [`RewardModel`] pairs a `CausalLM` with the head and trains on
preference pairs with the Bradley-Terry likelihood:

```text
L = −mean log σ(r_chosen − r_rejected)
```

```rust
use t4_models::{from_pretrained, CausalLM};
use t4_core::DType;
use t4_rl::{RewardModel, RewardConfig, train_reward_model};

let lm: CausalLM = from_pretrained("path/to/model/dir")?;
let rm = RewardModel::new(lm, 0, DType::F32)?;   // the loader's compute dtype
let run = train_reward_model(&rm, &pairs, &RewardConfig {
    epochs: 3, learning_rate: 1e-3, warmup_steps: 0,
    max_grad_norm: Some(1.0), seed: 42,
})?;
// run.epoch_accuracy → pairwise accuracy per epoch
```

## DPO: what ships today

Direct Preference Optimization turns preference data into an RL problem
with no reward model and no sampling: the implicit reward
`β·(log π_θ − log π_ref)` is contrasted across pairs.

```rust
use t4_rl::{freeze, train_dpo, DpoConfig};

let model: CausalLM = from_pretrained("path/to/model/dir")?;
let mut reference = from_pretrained("path/to/model/dir")?;  // the SFT state
freeze(&mut reference);   // train_dpo refuses an unfrozen reference

let run = train_dpo(&model, &reference, &batches, &DpoConfig {
    epochs: 3, learning_rate: 5e-4, beta: 0.1,
    warmup_steps: 0, max_grad_norm: Some(1.0), seed: 42,
})?;
// run.epoch_margins rise, run.epoch_accuracy is the preference accuracy
```

A batch element is `(chosen_seq, rejected_seq, prompt_len)` — two
`[B, S]` integer rectangles (prompt + completion). The completion
log-probability sum every objective shares is `sequence_logprob` (public
and reusable).

## GRPO: what ships today

Group Relative Policy Optimization: prompts get **groups** of sampled
completions (one `sample` call per group, deterministic per seed), the
group's own reward statistics become the advantage — no value network:

```text
Â_i = (r_i − mean(r_group)) / (std + ε)      (std optional)
L   = −E[Â_i · log π(y_i|x_i)] + β·E[KL(π_θ ‖ π_ref)]   (detached k3)
```

```rust
use t4_rl::{freeze, train_grpo, GrpoConfig};

let policy: CausalLM = from_pretrained("path/to/model/dir")?;
let mut reference = from_pretrained("path/to/model/dir")?;
freeze(&mut reference);

let reward_fn = |seq: &t4_tensor::Tensor| -> Vec<f64> { /* one f64 per row */ };

let run = train_grpo(&policy, &reference, &prompts, &reward_fn,
    &GrpoConfig {
        iterations: 8, group_size: 4, completion_len: 6,
        temperature: 1.0, beta: 0.05, normalize_by_std: true,
        learning_rate: 8e-3, warmup_steps: 0,
        max_grad_norm: Some(1.0), seed: 42,
    })?;
// run.mean_rewards should rise on a learnable environment
```

## PPO: what ships today

The classic actor-critic loop: rollouts sampled from the actor with
per-token old log-probabilities recorded; the critic (a `RewardModel`)
values every state; GAE(λ) turns rewards + values into advantages and
returns; the update is the clipped surrogate + value loss + entropy,
one backward, two optimizers.

```rust
use t4_rl::{train_ppo, PpoConfig, RewardModel};

let actor: CausalLM = from_pretrained("path/to/model/dir")?;
let critic = RewardModel::new(critic_lm, 0, DType::F32)?;

let run = train_ppo(&actor, &critic, &prompts, &reward_fn, &PpoConfig {
    iterations: 12, ppo_epochs: 2, completion_len: 5,
    temperature: 1.0, clip_eps: 0.2, vf_coef: 0.5, ent_coef: 0.0,
    gamma: 1.0, lam: 0.95, learning_rate: 2e-2,
    max_grad_norm: Some(1.0), seed: 42,
})?;
// run.mean_rewards / approx_kls / clip_fractions
```

The elementwise `min` of the surrogate is composed from checked
primitives (`min(a,b) = (a+b−|a−b|)/2`), and the clip is the new
`clamp` op — nothing in PPO has an unverified kernel.

## Preference data

`t4_rl::data` reads JSONL of the shape
`{"prompt": "...", "chosen": "...", "rejected": "..."}` through the
Phase 4 tokenizer interop and batches it into the rectangles above.
T4's causal-LM forward takes rectangular batches (no padding, no
attention mask), so every sequence in one batch must share its length —
the reader errors loudly with the offending line number when the data
cannot satisfy it.

## Honest limits

- The drivers are single-process (Phase 9's `Group` seam hosts RLDP
  later); PPO's rollouts carry terminal-only sequence rewards (dense
  per-token shaping is a signature change, not implemented).
- Nothing here has run on a GPU — the validated path is the CPU one,
  like every prior phase.
- The Python surface is stubs that name the roadmap phase (the Rust
  paths above are the real ones).
