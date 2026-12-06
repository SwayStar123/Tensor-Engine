"""Area NormAdam (tensor_engine/claims/norm_adam.py): T executed muP Adam steps of the RMS-normalised MLP with a
trained gain.

Network x -> <v, tanh(W x1/sqrt(n))>_n, x1 = g * RMSNorm(tanh(U x)) (`torch_ops.norm`, eps inside the root, the gain g a
parameter starting at GAMMA), logistic loss, trained on x0 = (1, 0) by the shipped `EngineOptimizer` Adam with the muP
groups of `adam_programs.groups` and, for g, lr ETA_G and eps EPS0/n (the engine's gain rule), float64. Numerically
tested: `norm_mlp_adam_t_steps_executed`, `norm_mlp_adam_t_steps_limit` and, at eps 0, the clipped program of
`norm_mlp_adam_eps0_limit`. The executed program
(`Programs.NormAdamExec.Xexec`, formal/TensorEngine/Proofs/NormAdam/Construction.lean, transcribed as the spec `_prog`:
G-vars of W_0 by the executed op, the events mu_t, yF_t, f_t, yB_t, tau_t as exact averages over the n rows, the norm
scale `NormNet.sN`, the gain row `gm`) is the shipped optimizer's run with torch autograd: f_t, h1_t, mu_t, g_t, x1_t,
h2_t, v_t and the backward rows, which the program carries times n (delta h2_t = n dL/dh2, delta x1_t = n dL/dx1,
dA_t = n dL/d act(h1)). The G-vars of the placeholder instructions are sampled directly (iid N(0, 1)). The limit is
checked against a Monte Carlo of the ideal program (`_limit_m` on the same spec, outer averages over the limit samples).
"""
from __future__ import annotations

import functools
import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize, torch_ops
from tensor_engine.torch_optim import EngineOptimizer

from .adam_programs import (BETAS, EPS0, ETA, adam_hist, check_concentration, check_limit, groups, mc_limit, outer_avg,
                            outer_avg_T, run_program)
from .cached import copied

pytestmark = pytest.mark.on_change("tensor_engine/claims/norm_adam.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

D = torch.float64
GAMMA, ETA_G, EPS_N, T = 1.3, 0.5, 0.2, 2


def _fns(lib=torch):
    act = torch.tanh if lib is torch else np.tanh
    return act, (lambda v: 1 - act(v) ** 2), (lambda f: -1.0 / (1.0 + math.exp(f)))


def _s(mu, eps=EPS_N, floor=0.0):
    """The program's norm scale 1/sqrt(max(μ, floor) + ε): the network's `NormNet.sN ε` (floor 0) or the clipped
    program `NormAdamExec.clip c floor`."""
    return 1.0 / math.sqrt(max(mu, floor) + eps)


# Per step t: the moment / instruction offsets (+ 5 t) of μ_t, the forward use of W, f_t, the transposed use, τ_t.
IDX = {"mu": 2, "f": 3, "o": 4, "b": 5, "tau": 6}


def idx(key, t):
    return IDX[key] + 5 * t


def _steps(g, m, lib, cache, normalise=True, eta_g=ETA_G, scale=_s):
    """The row trajectory as far as the G-vars g and moments m allow (`NormAdamExec.h1`, `gm`, `x1`, `h2`, `vv`, `dd`,
    `dx`, `dA`, `gG`; the events μ_t, f_t, τ_t are the moments at `muI`, `oI`, `tauI`), the outer events yF_t, yB_t as
    averages over the given rows (the n rows of the executed program, or the limit samples of the ideal one).
    ``normalise=False`` replaces the norm scale s(μ_t) by 1 and ``eta_g=0`` freezes the gain (mutations the checks
    must reject); ``scale`` is the program's norm scale."""
    act, dact, dl = _fns(lib)
    ones = torch.ones_like(g[0]) if lib is torch else np.ones_like(g[0])
    K, st, gu, gv, gg, vsum, h1, gm, t = len(g), [], [], [], [], 0.0, g[0], GAMMA * ones, 0
    while True:
        a = act(h1)
        s = {"h1": h1, "a": a, "g": gm}
        st.append(s)
        if idx("mu", t) >= len(m):
            return st
        s["mu"] = m[idx("mu", t)]
        sc = scale(s["mu"]) if normalise else 1.0
        s["x1"] = gm * a * sc
        if idx("f", t) >= K:
            return st
        dds, x1s = [st[r]["dd"] for r in range(t)], [st[r]["x1"] for r in range(t)]
        if ("F", t) not in cache:
            cache["F", t] = outer_avg(dds, x1s, s["x1"], lib)
        s["h2"] = g[idx("f", t)] - ETA * cache["F", t]
        s["v"] = g[1] - ETA * vsum
        if idx("o", t) >= len(m):
            return st
        s["f"] = m[idx("o", t)]
        s["dd"] = dl(s["f"]) * s["v"] * dact(s["h2"])
        gv.append(dl(s["f"]) * act(s["h2"]))
        vsum = vsum + adam_hist(gv, lib)
        if idx("b", t) >= K:
            return st
        if ("B", t) not in cache:
            cache["B", t] = outer_avg_T(dds, x1s, s["dd"], lib)
        s["dx"] = g[idx("b", t)] - ETA * cache["B", t]
        if idx("tau", t) >= len(m):
            return st
        s["dA"] = gm * s["dx"] * sc - a * m[idx("tau", t)] * sc ** 3
        gu.append(dact(h1) * s["dA"])
        gg.append(s["dx"] * a * sc)
        h1 = h1 - ETA * adam_hist(gu, lib)
        gm = gm - eta_g * adam_hist(gg, lib)
        t += 1


def _prog(normalise=True, eta_g=ETA_G, scale=_s):
    """`NormAdamExec.aMat`, `aTr`, sigma = 1, the inputs `phiRow` (x1_t at fI t, δh2_t at bI t, 1 otherwise) and
    moments `psiRow` (act(h1_t)² at muI t, v_t act(h2_t) at oI t, g_t δx1_t act(h1_t) at tauI t). One program per run:
    its closures share that run's cache of outer events."""
    K = 5 * T + 5
    cache: dict = {}
    mat = tuple(0 if k >= 2 and (k - 2) % 5 in (1, 3) else min(k + 1, K) for k in range(K))
    tr = tuple(k >= 2 and (k - 2) % 5 == 3 for k in range(K))

    def inputs(g, m, k, n, lib):
        if k >= 2 and (k - 2) % 5 in (1, 3):
            s = _steps(g, m, lib, cache, normalise, eta_g, scale)[(k - 2) // 5]
            return s["x1"] if (k - 2) % 5 == 1 else s["dd"]
        return torch.ones(n, dtype=D) if lib is torch else np.ones(n)

    def moments(g, m, b, lib):
        if b < 2 or (b - 2) % 5 not in (0, 2, 4):
            return None
        s, r = _steps(g, m, lib, cache, normalise, eta_g, scale)[(b - 2) // 5], (b - 2) % 5
        if r == 0:
            return s["a"] ** 2
        return s["v"] * _fns(lib)[0](s["h2"]) if r == 2 else s["g"] * s["dx"] * s["a"]
    return mat, tr, (1.0,) * K, inputs, moments


@copied
def _gain_rule():
    """The engine's μP Adam rule for the RMSNorm gain of this network (pre-norm placement between W_in and W_h1)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h0")
    h = g.act(g.linear(g.norm(h, "ln"), n, "W_h1"), "tanh", name="h1")
    g.loss(g.linear(h, d_out, "W_out"))
    return parameterize(derive_for(g, ADAM), ADAM)["ln"]


def _gain_group(n):
    """The gain's Adam group from the engine's rule: lr ETA_G times its lr, eps EPS0 times its eps."""
    point = {"width": float(n)}
    return {"lr": ETA_G * _gain_rule().lr.value(point), "eps": EPS0 * _gain_rule().eps.value(point)}


def _train(U, W, v, n, eps_n=EPS_N, act=torch.tanh):
    """T steps of the shipped optimizer on the normalised network with a trained gain; per step the forward rows,
    the gain and n times the autograd gradients at h2, x1 and act(h1)."""
    params = [p.clone().requires_grad_(True) for p in (U, W, v, torch.full((n,), GAMMA, dtype=D))]
    opt = EngineOptimizer([dict(g, optimizer=ADAM, params=[p], direction="adam", betas=BETAS)
                           for g, p in zip(groups(n) + [_gain_group(n)], params)])
    x0 = torch.tensor([1.0, 0.0], dtype=D)
    out = []
    for t in range(T + 1):
        h1 = torch_ops.linear(x0, params[0], 1, 1)
        a = act(h1)
        x1 = torch_ops.norm(a, (-1,), params[3], eps_n, "rms")
        h2 = torch_ops.linear(x1, params[1], 1, 1, factor=1 / math.sqrt(n))
        f = torch_ops.linear(act(h2), params[2].reshape(1, n), 1, 1, factor=1 / n)[0]
        for z in (a, x1, h2):
            z.retain_grad()
        opt.zero_grad()
        torch.log1p(torch.exp(-f)).backward()
        out.append({"f": float(f.detach()), "h1": h1.detach().clone(), "mu": float((a * a).mean().detach()),
                    "g": params[3].detach().clone(), "x1": x1.detach().clone(), "h2": h2.detach().clone(),
                    "v": params[2].detach().clone(),
                    "dd": n * h2.grad, "dx": n * x1.grad, "dA": n * a.grad})
        if t < T:
            opt.step()
    return out


def _assert_same(steps, run):
    """The program's rows and events are the run's (t ≤ T), its backward rows δx1_t, dA_t (t < T) autograd's."""
    assert len(steps) == T + 1
    for t, (s, r) in enumerate(zip(steps, run)):
        assert abs(r["f"] - s["f"]) < 1e-11, (t, r["f"], s["f"])
        assert abs(r["mu"] - s["mu"]) < 1e-11, (t, r["mu"], s["mu"])
        for key in ("h1", "g", "x1", "h2", "v", "dd") + (("dx", "dA") if t < T else ()):
            assert torch.allclose(r[key], s[key], rtol=1e-9, atol=1e-11), (t, key)


def test_executed_program_is_the_shipped_adam_run():
    """`norm_mlp_adam_t_steps_executed`: the program's rows and events are the shipped optimizer's run (t ≤ T), and its
    backward rows δx1_t, dA_t (t < T) are autograd's; the program with a frozen gain is not. The operating point
    (ηG = ETA_G = 0.5, γ = GAMMA = 1.3, tanh) satisfies the hypotheses of `norm_mlp_adam_pivots` (γ ≠ 0, tanh
    injective)."""
    n = 64
    g, m, (W0,) = run_program(_prog(), n, torch.Generator().manual_seed(3))
    steps = _steps(g, m, torch, {})
    U = torch.stack([g[0], torch.zeros(n, dtype=D)], dim=1)
    run = _train(U, W0, g[1], n)
    _assert_same(steps, run)
    assert abs(run[T]["f"] - run[0]["f"]) > 0.05                    # the run moves the output by Theta(1)
    assert (run[T]["h1"] - run[0]["h1"]).abs().mean() > 0.05        # and the first layer (features) by Theta(1)
    assert (run[T]["g"] - GAMMA).abs().mean() > 0.05                # and the gain by Theta(1)
    gf, mf, _ = run_program(_prog(eta_g=0.0), n, torch.Generator().manual_seed(3))
    frozen = _steps(gf, mf, torch, {}, eta_g=0.0)
    assert abs(frozen[T]["f"] - run[T]["f"]) > 1e-3                 # a frozen-gain program is not the shipped run


def test_eps0_run_is_the_clipped_program():
    """`norm_mlp_adam_eps0_limit` (`scaleOK_clip`, `run_identity`): at ε_norm = 0 the shipped run (torch's RMS norm
    with eps 0) is the clipped program `clip c δ` (scale 1/sqrt(max(μ, δ))) when δ is below every moment μ_t. That
    half is the floor-0 program (the shipped eps-0 norm); the clip-specific content is the mutation: with δ above
    the moments the clip changes the run."""
    n = 64

    def program(floor):
        scale = functools.partial(_s, eps=0.0, floor=floor)
        g, m, (W0,) = run_program(_prog(scale=scale), n, torch.Generator().manual_seed(3))
        return g, W0, _steps(g, m, torch, {}, scale=scale)

    mus = [s["mu"] for s in program(0.0)[2]]
    g, W0, steps = program(min(mus) / 2)
    run = _train(torch.stack([g[0], torch.zeros(n, dtype=D)], dim=1), W0, g[1], n, eps_n=0.0)
    _assert_same(steps, run)
    assert abs(program(2 * max(mus))[2][T]["f"] - run[T]["f"]) > 1e-3   # an active clip is not the shipped run


def test_engine_gain_rule():
    """The engine's gain rule is the one the Lean network trains with (`NormAdam.step`): init Θ(1), lr Θ(1) (ηG),
    eps ε_Adam/n."""
    for width in (128, 512):
        point = {"width": float(width)}
        assert math.isclose(_gain_rule().init_std.value(point), 1.0)
        assert _gain_group(width) == pytest.approx({"lr": ETA_G, "eps": EPS0 / width}, rel=1e-12)


@pytest.mark.slow
def test_norm_adam_t_steps_limit():
    """`norm_mlp_adam_t_steps_limit` / `norm_mlp_adam_tanh_logistic`: the executed outputs f_1, f_2 approach the ideal
    program's Monte Carlo limit, and the limits computed without the norm scale s(μ_t) or with a frozen gain are
    rejected.

    Calibration: the limit's Monte Carlo s.e. (4 seeds) and the executed runs' s.e. (8 seeds at n = 2048; 4 runs at
    n = 128 for the shrinking gap) are measured here; z = 4 on their combination (bound ~0.025, 0.029). The Monte
    Carlo's O(1/samples) bias was not resolved above noise (f*_1, f*_2 at 1000 vs 4000 samples, 16 seeds each:
    -0.005 ± 0.004, -0.005 ± 0.005), nor the executed O(1/n) bias at n = 2048; neither is included in the bound. The
    executed means sit ~0.05 from both mutated limits (no norm scale: 0.051, 0.057; frozen gain: 0.046, 0.053)."""
    keys = [("o", 1), ("o", 2)]
    mean, lim, mut, bound = check_limit(_prog, lambda: _prog(False), lambda k: idx(*k), keys, [],
                                        samples=4000, seeds_lim=4, seeds_exec=8)
    frozen, _ = mc_limit(lambda: _prog(eta_g=0.0), lambda k: idx(*k), keys, 2, 4000)
    assert abs(lim[1] - lim[0]) > 0.1                                 # Θ(1) change of the output along training
    assert np.all(np.abs(mean - mut) > bound), (mean, mut, bound)     # a wrong limit is rejected
    assert np.all(np.abs(mean - frozen) > bound), (mean, frozen, bound)   # and so is the frozen-gain one


def _relu_fns(lib=torch):
    relu = torch.relu if lib is torch else (lambda v: np.maximum(v, 0))
    return relu, (lambda v: (v > 0) * 1.0), (lambda f: -1.0 / (1.0 + math.exp(f)))


def test_relu_outputs_concentrate(monkeypatch):
    """`norm_mlp_adam_relu_limit` on the shipped optimizer: relu with the RMS norm (eps inside the root, ε_norm = EPS_N) and
    the trained gain, x0 = (1, 0), logistic loss: the output f_T after T shipped Adam steps
    (a) concentrates as the width grows: its spread across seeds falls at the slope of `check_concentration` (null:
    spread independent of the width; control: a hidden coordinate h1_T, whose spread is width independent), and
    (b) approaches the Monte Carlo limit of the ideal program (`_limit_m` with act' = 1[. > 0]): the root mean square
    error over seeds falls with the width like n^(-1/2), plus the limit's Monte Carlo error; the limit has moved
    from f_0 ~ 0."""
    monkeypatch.setitem(globals(), "_fns", _relu_fns)
    lim, _ = mc_limit(_prog, lambda k: idx(*k), [("o", T)], 4, 4000)
    assert abs(lim[0]) > 0.1, lim
    cache = {}

    def run(n, seed):
        if (n, seed) not in cache:
            gen = torch.Generator().manual_seed(1000 * n + seed)
            U = torch.stack([torch.randn(n, generator=gen, dtype=D), torch.zeros(n, dtype=D)], dim=1)
            W, v = torch.randn(n, n, generator=gen, dtype=D), torch.randn(n, generator=gen, dtype=D)
            last = _train(U, W, v, n, act=torch.relu)[T]
            cache[n, seed] = (last["f"], float(last["h1"][0]))
        return cache[n, seed]

    widths, seeds = (128, 512, 2048), 16
    check_concentration(lambda n, s: run(n, s)[0], widths, seeds, lambda n, s: run(n, s)[1])
    errs = [np.sqrt(np.mean([(run(n, s)[0] - lim[0]) ** 2 for s in range(seeds)])) for n in widths]
    assert errs[-1] < errs[0], errs
    slope = np.polyfit(np.log(widths), np.log(errs), 1)[0]
    assert -0.9 < slope < -0.3, (errs, slope)
    # heuristic: the slope window brackets −1/2; the bound extrapolates n^(-1/2) from the smallest width,
    # with a factor 2 for the seed noise of the RMS estimates and the Monte Carlo error of the limit
    assert np.all(errs[-1] < 2 * errs[0] * np.sqrt(widths[0] / widths[-1])), (errs, lim)
