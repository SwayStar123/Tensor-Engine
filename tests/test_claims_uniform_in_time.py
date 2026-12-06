"""Area UniformInTime (tensor_engine/claims/uniform_in_time.py): the engine's μP SGD / Adam runs are the theorems'
network.

The Lean theorems are about MlpDefs' executed net: h1 = U x, h2 = W tanh(h1)/√n, f = (1/n) Σ v tanh(h2), U, W, v iid
N(0, 1), input x = (1, 0), squared loss (f − y)²/2, SGD with lr η n on every weight (`netStepU/W/V`, i.e. `step`).
This file checks that `derive_for(mlp(depth=2, tanh), SGD)` derives exactly this network (in its own gauge) and
calls no group lazy, which is what the claims' `used_by` (width exponents at every step; `Derivation.lazy`) rest on.
"""
from __future__ import annotations

import math

import torch

from tensor_engine import SGD, derive_for, parameterize, torch_ops
from tensor_engine.model_zoo.models import mlp
from tensor_engine.torch_optim import EngineOptimizer

from .adam_programs import BETAS, EPS0, ETA, groups
from tensor_engine import ADAM
import pytest

pytestmark = pytest.mark.on_change("tensor_engine/claims/uniform_in_time.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

D = torch.float64
X = torch.tensor([1.0, 0.0], dtype=D)


def _val(mono, n):
    return mono.value({"width": float(n)})


def _forward(U, W, v):
    """`netH1`, `netH2`, `netOut` at the input (1, 0), by `torch_ops.linear`."""
    n = v.shape[0]
    h1 = torch_ops.linear(X, U, 1, 1)
    h2 = torch_ops.linear(torch.tanh(h1), W, 1, 1, factor=1 / math.sqrt(n))
    f = torch_ops.linear(torch.tanh(h2), v.reshape(1, n), 1, 1, factor=1 / n)[0]
    return h1, h2, f


def _lean_step(U, W, v, eta, y):
    """`step η y`: `netStepU/W/V` with dl f = f − y and lr η n, from the explicit gradients `netGradU/W/V`."""
    n = v.shape[0]
    dact = lambda z: 1 - torch.tanh(z) ** 2
    h1, h2, f = _forward(U, W, v)
    delta2 = (f - y) * v * dact(h2)
    dx1 = torch_ops.linear(delta2, W, 1, 1, factor=1 / math.sqrt(n), transpose=True)
    gv = (f - y) * (1 / n) * torch.tanh(h2)
    gw = (1 / n) * torch.outer(delta2, torch.tanh(h1)) * (1 / math.sqrt(n))
    gu = (1 / n) * torch.outer(dx1 * dact(h1), X)
    return U - eta * n * gu, W - eta * n * gw, v - eta * n * gv


def test_engine_sgd_rules_are_the_theorems_network():
    """Engine rules for mlp(depth=2, tanh) under SGD (W_in: init Θ(1), lr ∝ n; W_h1: init n^-1/2, lr Θ(1); W_out:
    init 1/n, lr 1/n), rendered as w_in = U, w_h = W/√n, w_out = v/n with no multipliers, run the Lean `step`
    exactly, for several steps of the squared loss at the theorems' single input."""
    d = derive_for(mlp(depth=2, act="tanh", biases=False), SGD)
    rules = parameterize(d, SGD)
    n, eta, y, steps = 96, 0.5, 0.75, 4
    for name, init, lr in (("W_in", 0, 1), ("W_h1", -0.5, 0), ("W_out", -1, -1)):
        r = rules[name]
        assert math.isclose(_val(r.init_std, n), n ** init) and math.isclose(_val(r.lr, n), n ** lr)
        assert math.isclose(_val(r.multiplier, n), 1.0)
    gen = torch.Generator().manual_seed(7)
    U = torch.randn(n, 2, generator=gen, dtype=D)
    W = torch.randn(n, n, generator=gen, dtype=D)
    v = torch.randn(n, generator=gen, dtype=D)
    ref, cur = [], (U, W, v)
    for _ in range(steps + 1):
        ref.append(_forward(*cur)[2])
        cur = _lean_step(*cur, eta, y)
    assert abs(float(ref[-1] - ref[0])) > 1e-2   # training moves the output
    params = [U.clone().requires_grad_(True), (W / math.sqrt(n)).requires_grad_(True),
              (v / n).reshape(1, n).requires_grad_(True)]
    opt = EngineOptimizer([dict(optimizer=SGD, params=[p], lr=eta * _val(rules[k].lr, n), direction="sgd", betas=(0.0, 0.0))
                           for p, k in zip(params, ("W_in", "W_h1", "W_out"))])
    for t in range(steps + 1):
        h1 = torch_ops.linear(X, params[0], 1, 1)
        h2 = torch_ops.linear(torch.tanh(h1), params[1], 1, 1)
        f = torch_ops.linear(torch.tanh(h2), params[2], 1, 1)[0]
        assert torch.allclose(f.detach(), ref[t], rtol=1e-9, atol=1e-11), (t, float(f), float(ref[t]))
        if t == steps:
            break
        opt.zero_grad()
        ((f - y) ** 2 / 2).backward()
        opt.step()


def test_engine_calls_no_group_lazy():
    """The feature-learning claims back `Derivation.lazy`: under SGD the engine marks no tensor of this MLP lazy."""
    assert derive_for(mlp(depth=2, act="tanh", biases=False), SGD).lazy() == {}


def _upd(hist, eps=EPS0, betas=BETAS):
    """`UniformInTime.Adam.upd`: the π-weighted (bias-corrected) Adam ratio of the history g_0..g_t (stacked)."""
    t = hist.shape[0] - 1
    w = [torch.tensor([b ** (t - s) for s in range(t + 1)], dtype=D) for b in betas]
    w = [x / x.sum() for x in w]
    mom = torch.tensordot(w[0], hist, dims=1)
    return mom / (eps + torch.tensordot(w[1], hist ** 2, dims=1).sqrt())


def test_adam_claim_network_is_the_shipped_adam():
    """`adam_uniform_in_time`'s network: the shipped `EngineOptimizer` Adam (μP lr / eps, squared loss) moves the
    coordinates u = U·0, A = W/√n, a = v exactly by `IsTraj`'s recursion (`traj_isTraj`): a ← a − η upd(r z),
    u ← u − η upd(r c), A ← A − (η/n) upd(r p xᵀ)."""
    n, y, steps = 64, 0.75, 4
    gen = torch.Generator().manual_seed(11)
    params = [torch.randn(n, 2, generator=gen, dtype=D).requires_grad_(True),
              torch.randn(n, n, generator=gen, dtype=D).requires_grad_(True),
              torch.randn(n, generator=gen, dtype=D).requires_grad_(True)]
    opt = EngineOptimizer([dict(g, optimizer=ADAM, params=[p], direction="adam", betas=BETAS) for g, p in zip(groups(n), params)])
    hz, hc, hpx, fs = [], [], [], []
    for _ in range(steps):
        U, W, v = (p.detach().clone() for p in params)
        u, A, a = U[:, 0], W / math.sqrt(n), v
        x = torch.tanh(u)
        h = A @ x
        z, p = torch.tanh(h), a * (1 - torch.tanh(h) ** 2)
        r = float((a * z).mean()) - y
        hz.append(r * z)
        hc.append(r * (1 - x ** 2) * (A.T @ p))
        hpx.append(r * torch.outer(p, x))
        f = _forward(*params)[2]
        fs.append(float(f.detach()))
        opt.zero_grad()
        ((f - y) ** 2 / 2).backward()
        opt.step()
        a1, u1, A1 = params[2].detach(), params[0].detach()[:, 0], params[1].detach() / math.sqrt(n)
        assert torch.allclose(a1, a - ETA * _upd(torch.stack(hz)), rtol=1e-9, atol=1e-12)
        assert torch.allclose(u1, u - ETA * _upd(torch.stack(hc)), rtol=1e-9, atol=1e-12)
        assert torch.allclose(A1, A - ETA / n * _upd(torch.stack(hpx)), rtol=1e-9, atol=1e-12)
    assert abs(fs[-1] - fs[0]) > 1e-2   # training moves the output
