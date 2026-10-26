"""Area NormAdam (tensor_engine/claims/norm_adam.py): T executed muP Adam steps of the RMS-normalised MLP.

Network x -> <v, tanh(W x1/sqrt(n))>_n, x1 = gamma * RMSNorm(tanh(U x)) (`torch_ops.norm`, eps inside the root),
logistic loss, trained on x0 = (1, 0) by the shipped `EngineOptimizer` Adam with the muP groups of
`adam_programs.groups`, float64. Numerically tested: `norm_mlp_adam_t_steps_executed` and
`norm_mlp_adam_t_steps_limit`. The executed program (`Programs.NormAdamExec.Xexec`,
formal/TensorEngine/Proofs/NormAdam/Construction.lean, transcribed as the spec `_prog`: G-vars of W_0 by the executed
op, the events mu_t, yF_t, f_t, yB_t, tau_t as exact averages over the n rows, the norm scale `NormNet.sN`) is the
shipped optimizer's run with torch autograd: f_t, h1_t, mu_t, x1_t, h2_t, v_t and the backward rows, which the program
carries times n (delta h2_t = n dL/dh2, delta x1_t = n dL/dx1, dA_t = n dL/d act(h1)). The G-vars of the placeholder
instructions are sampled directly (iid N(0, 1)). The limit is checked against a Monte Carlo of the ideal program
(`_limit_m` on the same spec, outer averages over the limit samples).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tensor_engine import torch_ops
from tensor_engine.torch_optim import EngineOptimizer

from .adam_programs import BETAS, ETA, adam_hist, groups, outer_avg, outer_avg_T, run_program
from .tp_helpers import _limit_m

D = torch.float64
GAMMA, EPS_N, T = 1.3, 0.2, 2


def _fns(lib=torch):
    act = torch.tanh if lib is torch else np.tanh
    return act, (lambda v: 1 - act(v) ** 2), (lambda f: -1.0 / (1.0 + math.exp(f)))


def _s(mu):
    """`Programs.NormNet.sN ε`: the norm's scale 1/sqrt(max(μ, 0) + ε)."""
    return 1.0 / math.sqrt(max(mu, 0.0) + EPS_N)


def mu_i(t):
    return 2 + 5 * t


def f_i(t):
    return 3 + 5 * t


def o_i(t):
    return 4 + 5 * t


def b_i(t):
    return 5 + 5 * t


def tau_i(t):
    return 6 + 5 * t


def _steps(g, m, lib, cache, normalise=True):
    """The row trajectory as far as the G-vars g and moments m allow (`NormAdamExec.h1`, `x1`, `h2`, `vv`, `dd`, `dx`,
    `dA`; the events μ_t, f_t, τ_t are the moments at `muI`, `oI`, `tauI`), the outer events yF_t, yB_t as averages
    over the given rows (the n rows of the executed program, or the limit samples of the ideal one).
    ``normalise=False`` replaces the norm scale s(μ_t) by 1 (a mutation the limit check must reject)."""
    act, dact, dl = _fns(lib)
    K, st, gu, gv, vsum, h1, t = len(g), [], [], [], 0.0, g[0], 0
    while True:
        a = act(h1)
        s = {"h1": h1, "a": a}
        st.append(s)
        if mu_i(t) >= len(m):
            return st
        s["mu"] = m[mu_i(t)]
        sc = _s(s["mu"]) if normalise else 1.0
        s["x1"] = GAMMA * a * sc
        if f_i(t) >= K:
            return st
        dds, x1s = [st[r]["dd"] for r in range(t)], [st[r]["x1"] for r in range(t)]
        if ("F", t) not in cache:
            cache["F", t] = outer_avg(dds, x1s, s["x1"], lib)
        s["h2"] = g[f_i(t)] - ETA * cache["F", t]
        s["v"] = g[1] - ETA * vsum
        if o_i(t) >= len(m):
            return st
        s["f"] = m[o_i(t)]
        s["dd"] = dl(s["f"]) * s["v"] * dact(s["h2"])
        gv.append(dl(s["f"]) * act(s["h2"]))
        vsum = vsum + adam_hist(gv, lib)
        if b_i(t) >= K:
            return st
        if ("B", t) not in cache:
            cache["B", t] = outer_avg_T(dds, x1s, s["dd"], lib)
        s["dx"] = g[b_i(t)] - ETA * cache["B", t]
        if tau_i(t) >= len(m):
            return st
        s["dA"] = GAMMA * s["dx"] * sc - a * m[tau_i(t)] * sc ** 3
        gu.append(dact(h1) * s["dA"])
        h1 = h1 - ETA * adam_hist(gu, lib)
        t += 1


def _prog(normalise=True):
    """`NormAdamExec.aMat`, `aTr`, sigma = 1, the inputs `phiRow` (x1_t at fI t, δh2_t at bI t, 1 otherwise) and
    moments `psiRow` (act(h1_t)² at muI t, v_t act(h2_t) at oI t, γ δx1_t act(h1_t) at tauI t). One program per run:
    its closures share that run's cache of outer events."""
    K = 5 * T + 5
    cache: dict = {}
    mat = tuple(0 if k >= 2 and (k - 2) % 5 in (1, 3) else min(k + 1, K) for k in range(K))
    tr = tuple(k >= 2 and (k - 2) % 5 == 3 for k in range(K))

    def inputs(g, m, k, n, lib):
        if k >= 2 and (k - 2) % 5 in (1, 3):
            s = _steps(g, m, lib, cache, normalise)[(k - 2) // 5]
            return s["x1"] if (k - 2) % 5 == 1 else s["dd"]
        return torch.ones(n, dtype=D) if lib is torch else np.ones(n)

    def moments(g, m, b, lib):
        if b < 2 or (b - 2) % 5 not in (0, 2, 4):
            return None
        s, r = _steps(g, m, lib, cache, normalise)[(b - 2) // 5], (b - 2) % 5
        if r == 0:
            return s["a"] ** 2
        return s["v"] * _fns(lib)[0](s["h2"]) if r == 2 else GAMMA * s["dx"] * s["a"]
    return mat, tr, (1.0,) * K, inputs, moments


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
    g, m, (W0,) = run_program(_prog(), n, torch.Generator().manual_seed(3))
    steps = _steps(g, m, torch, {})
    U = torch.stack([g[0], torch.zeros(n, dtype=D)], dim=1)
    run = _train(U, W0, g[1], n)
    assert len(steps) == T + 1
    for t, (s, r) in enumerate(zip(steps, run)):
        assert abs(r["f"] - s["f"]) < 1e-11, (t, r["f"], s["f"])
        assert abs(r["mu"] - s["mu"]) < 1e-11, (t, r["mu"], s["mu"])
        for key in ("h1", "x1", "h2", "v", "dd") + (("dx", "dA") if t < T else ()):
            assert torch.allclose(r[key], s[key], rtol=1e-9, atol=1e-11), (t, key)
    assert abs(run[T]["f"] - run[0]["f"]) > 0.05                    # the run moves the output by Theta(1)
    assert (run[T]["h1"] - run[0]["h1"]).abs().mean() > 0.05        # and the first layer (features) by Theta(1)


def _limit_f(normalise, seeds, samples=4000):
    """The ideal program's limit outputs f*_1, f*_2 by Monte Carlo (`_limit_m`; the outer functions Fs, Gs as averages
    over the same limit samples, i.e. the consistent pair), averaged over independent seeds; returns (mean, s.e.)."""
    f = np.array([[_limit_m(_prog(normalise), samples=samples, seed=s)[3][o_i(t)] for t in (1, 2)]
                  for s in range(seeds)])
    return f.mean(axis=0), f.std(axis=0, ddof=1) / math.sqrt(seeds)


@pytest.mark.slow
def test_norm_adam_t_steps_limit():
    """`norm_mlp_adam_t_steps_limit` / `norm_mlp_adam_tanh_logistic`: the executed outputs f_1, f_2 approach the ideal
    program's Monte Carlo limit, and the limit computed without the norm scale s(μ_t) is rejected.

    Calibration: the limit's Monte Carlo s.e. (4 seeds) and the executed runs' s.e. (8 seeds at n = 2048) are measured
    here; z = 4 on their combination (bound ~0.02). The Monte Carlo's O(1/samples) bias was not resolved above noise
    (f*_1 at 1000 vs 4000 samples, 16 seeds each: 0.009 ± 0.005), nor the executed O(1/n) bias at n = 2048; neither is
    included in the bound. The mutation moves f*_1, f*_2 by ~0.06."""
    lim, se_lim = _limit_f(True, seeds=4)
    mut, _ = _limit_f(False, seeds=2)
    assert abs(lim[1] - lim[0]) > 0.1                                 # Θ(1) change of the output along training
    fs = {n: np.array([[m[o_i(t)] for t in (1, 2)]
                       for m in (run_program(_prog(), n, torch.Generator().manual_seed(1000 * n + s))[1]
                                 for s in range(8))]) for n in (128, 2048)}
    rms = {n: np.sqrt(((f - lim) ** 2).mean(axis=0)) for n, f in fs.items()}
    assert np.all(rms[2048] < rms[128]), rms                          # the gap shrinks with the width
    bound = 4 * np.sqrt(se_lim ** 2 + fs[2048].var(axis=0, ddof=1) / len(fs[2048]))
    mean = fs[2048].mean(axis=0)
    assert np.all(np.abs(mean - lim) < bound), (mean, lim, bound)
    assert np.all(np.abs(mean - mut) > bound), (mean, mut, bound)     # a wrong limit is rejected
