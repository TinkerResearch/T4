"""End-to-end Python smoke test for the T4 native bindings.

Run from the repo root:
    PYTHONPATH=python python3 tests/python_smoke.py

Covers: tensor creation/ops/matmul/softmax, dtype round-trips, autograd
backward with gradient checks, a real training loop (MLP on y=x^2 via
t4.sgd_step), and the honest NotImplementedError surface of T4Model/Trainer.
"""

import math

import t4


def check(name, cond):
    if not cond:
        raise SystemExit(f"FAIL: {name}")
    print(f"  ok: {name}")


# ---------------------------------------------------------------- tensors
print("== tensors ==")
x = t4.Tensor([[1.0, 2.0], [3.0, 4.0]])
check("shape", x.shape == [2, 2])
check("matmul", (x @ x.t()).tolist() == [[5.0, 11.0], [11.0, 25.0]])
check("broadcast add", (x + 1.0).tolist() == [[2.0, 3.0], [4.0, 5.0]])
check("rsub", (1.0 - x).tolist() == [[0.0, -1.0], [-2.0, -3.0]])
big = t4.Tensor([1000.0, 1001.0, 1002.0]).softmax()
check("softmax stable", abs(sum(big.tolist()) - 1.0) < 1e-5)
h16 = x.to_dtype("f16").to_dtype("f32")
check("f16 roundtrip", h16.allclose(x, 5e-3, 5e-3))
r = t4.Tensor.arange(0.0, 6.0, 1.0)
check("arange", r.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
z = t4.Tensor.zeros([2, 3], "bf16")
check("zeros dtype", z.dtype == "bf16" and z.shape == [2, 3])

# ---------------------------------------------------------------- autograd
print("== autograd ==")
a = t4.Var([[2.0]], requires_grad=True)
loss = t4.sum(t4.mul(a, a))  # loss = a^2
loss.backward()
check("d(a^2)/da = 2a", abs(a.grad.item() - 4.0) < 1e-6)

# gradient accumulation across two backward passes
a.zero_grad()
t4.sum(t4.mul(a, a)).backward()
t4.sum(t4.mul(a, a)).backward()
check("grad accumulates", abs(a.grad.item() - 8.0) < 1e-6)  # 2a twice

# a full gradient check: d/dx sum(softmax(x @ W)) vs finite differences
w = t4.Tensor.rand([3, 3], seed=11)
v = t4.Var([[0.3, -0.7, 1.2]], requires_grad=True)
t4.sum(t4.softmax(t4.matmul(v, w))).backward()
g = v.grad.tolist()[0]
h = 1e-3  # f32 needs a larger stencil than f64
num = []
for i in range(3):
    up = [[0.3, -0.7, 1.2]]
    up[0][i] += h
    dn = [[0.3, -0.7, 1.2]]
    dn[0][i] -= h
    fp = t4.sum(t4.softmax(t4.matmul(t4.Var(up), w))).data.item()
    fd = t4.sum(t4.softmax(t4.matmul(t4.Var(dn), w))).data.item()
    num.append((fp - fd) / (2 * h))
for i, (gi, ni) in enumerate(zip(g, num)):
    check(f"gradcheck[{i}]", abs(gi - ni) < 5e-3)  # f32 tolerance

# ---------------------------------------------------------------- training
print("== training loop (MLP on y=x^2) ==")
n = 64
xs = [[i / (n - 1) * 2.0 - 1.0] for i in range(n)]  # [-1, 1]
ys = [[row[0] ** 2] for row in xs]
data = t4.Var(xs)
target = t4.Var(ys)

w1 = t4.Var(t4.Tensor.rand([1, 32], seed=3).tolist(), requires_grad=True)
b1 = t4.Var(t4.Tensor.zeros([32]).tolist(), requires_grad=True)
w2 = t4.Var(t4.Tensor.rand([32, 1], seed=4).tolist(), requires_grad=True)
b2 = t4.Var(t4.Tensor.zeros([1]).tolist(), requires_grad=True)


def forward(xv):
    h = t4.tanh(t4.matmul(xv, w1) + b1)
    return t4.matmul(h, w2) + b2


params = [w1, b1, w2, b2]
loss0 = None
for step in range(600):
    pred = forward(data)
    diff = pred - target
    loss = t4.mean(t4.mul(diff, diff))
    if loss0 is None:
        loss0 = loss.data.item()
    loss.backward()
    t4.sgd_step(params, 0.05)
    for p in params:
        p.zero_grad()
final = forward(data)
err = t4.mean(t4.mul(final - target, final - target)).data.item()
check("loss fell 10x", err < loss0 / 10.0)
check("final loss small", err < 0.01)
print(f"  loss: {loss0:.5f} -> {err:.6f} after 600 SGD steps")

probe = t4.Var([[0.5]])
got = forward(probe).data.item()
check("f(0.5) ~ 0.25", abs(got - 0.25) < 0.05)

# ---------------------------------------------------------------- honest limits
print("== honest unsupported surface ==")
try:
    t4.T4Model.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    raise SystemExit("FAIL: from_pretrained should raise")
except NotImplementedError as e:
    check("from_pretrained raises", "huggingface-cli download" in str(e))
# RLTrainer / VLM are implemented surfaces now (Phase 12): constructing
# them wrongly is an honest TypeError (missing the model), not a stub.
try:
    t4.RLTrainer()
    raise SystemExit("FAIL: RLTrainer() without a model should raise")
except TypeError:
    check("RLTrainer needs a model (native class)", True)
try:
    t4.VLM()
    raise SystemExit("FAIL: VLM() without config+model should raise")
except TypeError:
    check("VLM needs config+model (native class)", True)

print(f"\nALL PYTHON SMOKE TESTS PASSED (t4 {t4.__version__}, rust core {t4.__rust_version__})")
