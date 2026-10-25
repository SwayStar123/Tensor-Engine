"""Area NormAdam (tensor_engine/claims/norm_adam.py): T executed muP Adam steps of the RMS-normalised MLP.

Network x -> <v, tanh(W x1/sqrt(n))>_n, x1 = gamma * RMSNorm(tanh(U x)) (`torch_ops.norm`, eps inside the root), logistic
loss, trained on x0 = (1, 0) by the shipped `EngineOptimizer` Adam with the muP groups of `adam_programs.groups`, float64.
Numerically tested: `norm_mlp_adam_t_steps_executed` only. The executed program (`Programs.NormAdamExec.Xexec`,
formal/TensorEngine/Proofs/NormAdam/Construction.lean, transcribed: G-vars of W_0 by the executed op, the events mu_t,
yF_t, f_t, yB_t, tau_t as exact averages over the n rows, the norm scale `NormNet.sN`) is the shipped optimizer's run with
torch autograd: f_t, h1_t, mu_t, x1_t, h2_t, v_t and the backward rows, which the program carries times n
(delta h2_t = n dL/dh2, delta x1_t = n dL/dx1, dA_t = n dL/d act(h1)). The placeholder instructions host moments only
and are not drawn. The limit claims are not tested numerically here.
"""
from __future__ import annotations

import math

import torch

from tensor_engine import torch_ops
from tensor_engine.torch_optim import EngineOptimizer

from .adam_programs import BETAS, ETA, adam_hist, groups, outer_avg, outer_avg_T

D = torch.float64
GAMMA, EPS_N, T = 1.3, 0.2, 2


def _fns():
    return torch.tanh, (lambda v: 1 - torch.tanh(v) ** 2), (lambda f: -1.0 / (1.0 + math.exp(f)))


def _s(mu):
    """`Programs.NormNet.sN ε`: the norm's scale 1/sqrt(max(μ, 0) + ε)."""
    return 1.0 / math.sqrt(max(mu, 0.0) + EPS_N)


def _program(n, gen):
    """The executed program at width n: per step t the rows h1, x1, h2, v, dd (δh2) and the events μ, f, and (t < T)
    the backward rows dx (δx1) and dA; returns (steps, g0, g1, W_0)."""
    act, dact, dl = _fns()
    ones = torch.ones(n, dtype=D)
    g0 = torch_ops.linear(ones, torch.randn(n, n, generator=gen, dtype=D), 1, 1, factor=1 / math.sqrt(n))
    g1 = torch_ops.linear(ones, torch.randn(n, n, generator=gen, dtype=D), 1, 1, factor=1 / math.sqrt(n))
    W0 = torch.randn(n, n, generator=gen, dtype=D)
    h1, vsum, gu, gv, dds, x1s, steps = g0, 0.0, [], [], [], [], []
    for t in range(T + 1):
        a = act(h1)
        mu = float((a * a).mean())
        x1 = GAMMA * a * _s(mu)
        h2 = torch_ops.linear(x1, W0, 1, 1, factor=1 / math.sqrt(n)) - ETA * outer_avg(dds, x1s, x1, torch)
        v = g1 - ETA * vsum
        f = float((v * act(h2)).mean())
        dd = dl(f) * v * dact(h2)
        s = {"h1": h1, "x1": x1, "mu": mu, "h2": h2, "v": v, "f": f, "dd": dd}
        steps.append(s)
        if t == T:
            break
        gv.append(dl(f) * act(h2))
        vsum = vsum + adam_hist(gv, torch)
        dx = torch_ops.linear(dd, W0, 1, 1, factor=1 / math.sqrt(n), transpose=True) - ETA * outer_avg_T(dds, x1s, dd, torch)
        tau = float((GAMMA * dx * a).mean())
        s["dx"] = dx
        s["dA"] = GAMMA * dx * _s(mu) - a * tau * _s(mu) ** 3
        gu.append(dact(h1) * s["dA"])
        h1 = h1 - ETA * adam_hist(gu, torch)
        dds.append(dd)
        x1s.append(x1)
    return steps, g0, g1, W0


def _train(U, W, v, n):
    """T steps of the shipped optimizer on the normalised network; per step the forward rows and n times the
    autograd gradients at h2, x1 and act(h1)."""
    act = torch.tanh
    params = [p.clone().requires_grad_(True) for p in (U, W, v)]
    opt = EngineOptimizer([dict(g, params=[p], direction="adam") for g, p in zip(groups(n), params)], betas=BETAS)
    x0 = torch.tensor([1.0, 0.0], dtype=D)
    out = []
    for t in range(T + 1):
        h1 = torch_ops.linear(x0, params[0], 1, 1)
        a = act(h1)
        x1 = GAMMA * torch_ops.norm(a, 1, None, EPS_N, "rms")
        h2 = torch_ops.linear(x1, params[1], 1, 1, factor=1 / math.sqrt(n))
        f = torch_ops.linear(act(h2), params[2].reshape(1, n), 1, 1, factor=1 / n)[0]
        for z in (a, x1, h2):
            z.retain_grad()
        opt.zero_grad()
        torch.log1p(torch.exp(-f)).backward()
        out.append({"f": float(f.detach()), "h1": h1.detach().clone(), "mu": float((a * a).mean().detach()),
                    "x1": x1.detach().clone(), "h2": h2.detach().clone(), "v": params[2].detach().clone(),
                    "dd": n * h2.grad, "dx": n * x1.grad, "dA": n * a.grad})
        if t < T:
            opt.step()
    return out


def test_executed_program_is_the_shipped_adam_run():
    """`norm_mlp_adam_t_steps_executed`: the program's rows and events are the shipped optimizer's run (t ≤ T), and its
    backward rows δx1_t, dA_t (t < T) are autograd's."""
    n = 64
    steps, g0, g1, W0 = _program(n, torch.Generator().manual_seed(3))
    U = torch.stack([g0, torch.zeros(n, dtype=D)], dim=1)
    run = _train(U, W0, g1, n)
    for t, (s, r) in enumerate(zip(steps, run)):
        assert abs(r["f"] - s["f"]) < 1e-11, (t, r["f"], s["f"])
        assert abs(r["mu"] - s["mu"]) < 1e-11, (t, r["mu"], s["mu"])
        for key in ("h1", "x1", "h2", "v", "dd") + (("dx", "dA") if t < T else ()):
            assert torch.allclose(r[key], s[key], rtol=1e-9, atol=1e-11), (t, key)
    assert abs(run[T]["f"] - run[0]["f"]) > 0.05                    # the run moves the output by Theta(1)
    assert (run[T]["h1"] - run[0]["h1"]).abs().mean() > 0.05        # and the first layer (features) by Theta(1)
