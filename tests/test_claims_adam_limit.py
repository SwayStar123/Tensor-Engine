"""Area AdamLimit (tensor_engine/claims/adam_limit.py): T executed muP Adam steps of an MLP with an n x n hidden matrix.

Network x -> <v, tanh(W tanh(U x)/sqrt(n))>_n (readout multiplier 1/n), logistic loss, trained on x0 = (1, 0) by the
shipped `EngineOptimizer` Adam (lr eta, eps eps0/n on U and v; lr eta/sqrt(n), eps eps0/(n sqrt(n)) on W), float64.
  * `adam_mlp_t_steps_executed`: the executed program (`Programs.AdamMlp.Xexec`, transcribed: G-vars by the executed
    op, events = exact outer averages over the n rows) equals the shipped optimizer's run at finite width (outputs,
    first layer, readout weights after each step);
  * the engine's muP Adam rules for mlp(depth=2) are this network in another gauge (same run);
  * `adam_map_bounded_lipschitz`: the Adam update of a history is bounded and Lipschitz (sampled);
  * `adam_mlp_t_steps_limit` / `adam_mlp_tanh_logistic` (tanh, logistic loss: no remaining hypothesis): the
    executed outputs f_1, f_2 approach the limit of the IDEAL program (outer averages
    replaced by their expectations over the limit rows), computed by Monte Carlo over the limit row map
    (`_limit_m`, the NETSOR⊤+ limit with Gram-Schmidt / Ż coefficients; outer expectations by sample averages over
    the same limit rows, i.e. the consistent pair), the error shrinking with the width.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from tensor_engine import ADAM, derive_for, parameterize, torch_ops
from tensor_engine.claims import (ADAM_MAP_BOUNDED_LIPSCHITZ, ADAM_MLP_T_STEPS_EXECUTED, ADAM_MLP_T_STEPS_LIMIT,
                                  ADAM_MLP_TANH_LOGISTIC, ADAM_OUTER_CONSISTENT, ADAM_TRANSPOSED_PIVOTS)
from tensor_engine.torch_optim import EngineOptimizer

from .models import mlp
from .tp_helpers import _limit_m

D = torch.float64
ETA, EPS0, BETAS, T = 0.5, 0.3, (0.9, 0.99), 2


def _fns(lib):
    tanh = torch.tanh if lib is torch else np.tanh
    return tanh, (lambda v: 1 - tanh(v) ** 2), (lambda f: -1.0 / (1.0 + math.exp(f)))


def _adam_hist(hist, lib, eps=EPS0, betas=BETAS):
    """`Programs.AdamMlp.adS`: the shipped update after len(hist) steps from the gradient history."""
    b1, b2 = betas
    t = len(hist)
    m = sum((1 - b1) * b1 ** (t - 1 - r) * g for r, g in enumerate(hist))
    w = sum((1 - b2) * b2 ** (t - 1 - r) * g * g for r, g in enumerate(hist))
    sqrt = torch.sqrt if lib is torch else np.sqrt
    return (m / (1 - b1 ** t)) / (sqrt(w / (1 - b2 ** t)) + eps)


def _uf(a_hist, b_hist, lib):
    """Uf_t(a ⊙ b) as a matrix over (outer row, summed row): Σ_(s<t) adS((a_r ⊗ b_r)_(r≤s))."""
    outer = (lambda a, b: torch.outer(a, b)) if lib is torch else np.outer
    prods = [outer(a, b) for a, b in zip(a_hist, b_hist)]
    return sum(_adam_hist(prods[:s + 1], lib) for s in range(len(prods)))


def _outer_avg(a_hist, b_hist, x, lib, block=1024):
    """y_i = (1/N) Σ_j Uf(a_i ⊙ b_j) x_j, blockwise over i."""
    if not a_hist:
        return 0.0 * x
    N = x.shape[0]
    parts = [_uf([a[i0:i0 + block] for a in a_hist], b_hist, lib) @ x / N for i0 in range(0, N, block)]
    return torch.cat(parts) if lib is torch else np.concatenate(parts)


def _outer_avg_T(a_hist, b_hist, x, lib, block=1024):
    """y_j = (1/N) Σ_l Uf(a_l ⊙ b_j) x_l, blockwise over l."""
    if not a_hist:
        return 0.0 * x
    N = x.shape[0]
    acc = 0.0
    for l0 in range(0, N, block):
        acc = acc + _uf([a[l0:l0 + block] for a in a_hist], b_hist, lib).T @ x[l0:l0 + block]
    return acc / N


def _f(t):
    return 2 + 3 * t


def _o(t):
    return 3 + 3 * t


def _b(t):
    return 4 + 3 * t


def _steps(g, m, lib, cache=None):
    """The row trajectory (`h1`, `x1`, `h2`, `vv`, `dd`, `d1`) as far as the available G-vars g and moments m allow,
    the outer events computed as averages over the given rows (the executed program on the n rows; the ideal
    program's limit on the limit samples). ``cache``: one dict per run (an outer event, once computed, depends only
    on earlier G-vars and moments, so a run may reuse it at later instructions)."""
    def cached(key, fn):
        if cache is None:
            return fn()
        if key not in cache:
            cache[key] = fn()
        return cache[key]

    act, dact, dl = _fns(lib)
    K = len(g)
    st, gu, gv = [], [], []
    h1, vsum, t = g[0], 0.0, 0
    while True:
        s = {"h1": h1, "x1": act(h1)}
        st.append(s)
        if _f(t) >= K:
            return st
        s["yF"] = cached(("F", t), lambda: _outer_avg([st[r]["dd"] for r in range(t)],
                                                        [st[r]["x1"] for r in range(t)], s["x1"], lib))
        s["h2"] = g[_f(t)] - ETA * s["yF"]
        s["v"] = g[1] - ETA * vsum
        if _o(t) >= len(m):
            return st
        f = m[_o(t)]
        s["dd"] = dl(f) * s["v"] * dact(s["h2"])
        gv.append(dl(f) * act(s["h2"]))
        vsum = vsum + _adam_hist(gv, lib)
        if _b(t) >= K:
            return st
        s["yB"] = cached(("B", t), lambda: _outer_avg_T([st[r]["dd"] for r in range(t)],
                                                           [st[r]["x1"] for r in range(t)], s["dd"], lib))
        s["d1"] = g[_b(t)] - ETA * s["yB"]
        gu.append(s["d1"] * dact(h1))
        h1 = h1 - ETA * _adam_hist(gu, lib)
        t += 1


def _prog():
    """`aMat`, `aTr`, σ ≡ 1, the inputs phiRow (x1_t at fI t, δh2_t at bI t, 1 otherwise) and moments psiRow
    (v_t tanh(h2_t) at oI t). One program per run: its closures share that run's cache of outer events."""
    K = 3 * T + 4
    cache: dict = {}                                       # the outer events of this run
    mat = tuple(0 if (k >= 2 and (k - 2) % 3 != 1) else k + 1 for k in range(K))
    tr = tuple(k >= 2 and (k - 2) % 3 == 2 for k in range(K))

    def inputs(g, m, k, n, lib):
        if k >= 2 and (k - 2) % 3 in (0, 2):
            s = _steps(g, m, lib, cache)[(k - 2) // 3]
            return s["x1"] if (k - 2) % 3 == 0 else s["dd"]
        return torch.ones(n, dtype=D) if lib is torch else np.ones(n)

    def moments(g, m, b, lib):
        if b >= 2 and (b - 2) % 3 == 1:
            s = _steps(g, m, lib, cache)[(b - 2) // 3]
            return s["v"] * _fns(lib)[0](s["h2"])
        return None
    return mat, tr, (1.0,) * K, inputs, moments


def _run_exec(n, gen):
    """The executed program at width n: G-vars by `torch_ops.linear` (factor 1/√n, transposed uses), moments = row
    averages; returns (G-vars, moments, W_0)."""
    mat, tr, sig, inputs, moments = _prog()
    K = len(mat)
    w, g, m = {}, [], []
    for k in range(K):
        val = moments(g, m, k, torch)
        m.append(0.0 if val is None else float(val.mean()))
        if mat[k] not in w:
            w[mat[k]] = torch.randn(n, n, generator=gen, dtype=D)
        g.append(torch_ops.linear(inputs(g, m, k, n, torch), w[mat[k]], 1, 1, factor=1 / math.sqrt(n), transpose=tr[k]))
    return g, m, w[0]


def _net(U, W, v):
    n = v.shape[0]
    x0 = torch.tensor([1.0, 0.0], dtype=D)
    h1 = torch_ops.linear(x0, U, 1, 1)
    h2 = torch_ops.linear(torch.tanh(h1), W, 1, 1, factor=1 / math.sqrt(n))
    f = torch_ops.linear(torch.tanh(h2), v.reshape(1, n), 1, 1, factor=1 / n)[0]
    return h1, f


def _train(U, W, v, groups):
    """T steps of the shipped optimizer; returns the outputs f_0..f_T and the first layers h1_0..h1_T."""
    params = [p.clone().requires_grad_(True) for p in (U, W, v)]
    opt = EngineOptimizer([dict(g, params=[p], direction="adam") for g, p in zip(groups, params)], betas=BETAS)
    fs, h1s, vs = [], [], []
    for t in range(T + 1):
        h1, f = _net(*params)
        fs.append(float(f.detach()))
        h1s.append(h1.detach().clone())
        vs.append(params[2].detach().clone())
        if t == T:
            break
        opt.zero_grad()
        torch.log1p(torch.exp(-f)).backward()
        opt.step()
    return fs, h1s, vs


def _groups(n):
    return [{"lr": ETA, "eps": EPS0 / n}, {"lr": ETA / math.sqrt(n), "eps": EPS0 / (n * math.sqrt(n))},
            {"lr": ETA, "eps": EPS0 / n}]


def test_claims_have_no_exponent_reading():
    for claim in (ADAM_MAP_BOUNDED_LIPSCHITZ, ADAM_MLP_T_STEPS_EXECUTED, ADAM_OUTER_CONSISTENT, ADAM_MLP_T_STEPS_LIMIT,
                  ADAM_TRANSPOSED_PIVOTS, ADAM_MLP_TANH_LOGISTIC):
        assert claim.terms == () and claim.lean_scaling is None


def test_executed_program_is_the_shipped_adam_run():
    """`adam_mlp_t_steps_executed`: the program's moments f_t, rows h1_t and v_t are the shipped optimizer's run."""
    n = 64
    gen = torch.Generator().manual_seed(3)
    g, m, W0 = _run_exec(n, gen)
    U = torch.stack([g[0], torch.zeros(n, dtype=D)], dim=1)
    fs, h1s, vs = _train(U, W0, g[1], _groups(n))
    st = _steps(g, m, torch)
    for t in range(T + 1):
        assert abs(fs[t] - m[_o(t)]) < 1e-11, (t, fs[t], m[_o(t)])
        assert torch.allclose(h1s[t], st[t]["h1"], rtol=1e-10, atol=1e-12)
        assert torch.allclose(vs[t], st[t]["v"], rtol=1e-10, atol=1e-12)
    assert abs(fs[T] - fs[0]) > 0.05                       # the run moves the output by Θ(1)


def test_engine_adam_rules_are_this_network():
    """The engine's μP Adam rules for mlp(depth=2) (W_in: lr Θ(1), eps ∝ 1/n; W_h1: init n^-1/2, lr ∝ 1/n,
    eps ∝ 1/n; W_out: init 1/n, lr ∝ 1/n, eps Θ(1)) rendered in their gauge run the same steps."""
    d = derive_for(mlp(depth=2, act="tanh", biases=False), ADAM)
    rules = parameterize(d, ADAM)
    val = lambda mono, n: mono.value({"width": float(n)})
    n = 128
    for name, init, lr, eps in (("W_in", 0, 0, -1), ("W_h1", -0.5, -1, -1), ("W_out", -1, -1, 0)):
        r = rules[name]
        assert math.isclose(val(r.init_std, n), n ** init) and math.isclose(val(r.lr, n), n ** lr)
        assert math.isclose(val(r.eps, n), n ** eps)
    gen = torch.Generator().manual_seed(5)
    U = torch.randn(n, 2, generator=gen, dtype=D)
    W = torch.randn(n, n, generator=gen, dtype=D)
    v = torch.randn(n, generator=gen, dtype=D)
    ref, _, _ = _train(U, W, v, _groups(n))
    # the engine's gauge: w_in = U, w_h = W/√n (init n^-1/2), w_out = v/n (init 1/n), no multipliers
    params = [U.clone().requires_grad_(True), (W / math.sqrt(n)).requires_grad_(True),
              (v / n).reshape(1, n).requires_grad_(True)]
    groups = [{"params": [params[0]], "lr": ETA * val(rules["W_in"].lr, n), "eps": EPS0 * val(rules["W_in"].eps, n)},
              {"params": [params[1]], "lr": ETA * val(rules["W_h1"].lr, n), "eps": EPS0 * val(rules["W_h1"].eps, n)},
              {"params": [params[2]], "lr": ETA * val(rules["W_out"].lr, n), "eps": EPS0 * val(rules["W_out"].eps, n)}]
    opt = EngineOptimizer([dict(g, direction="adam") for g in groups], betas=BETAS)
    x0 = torch.tensor([1.0, 0.0], dtype=D)
    for t in range(T + 1):
        f = torch_ops.linear(torch.tanh(torch_ops.linear(torch.tanh(torch_ops.linear(x0, params[0], 1, 1)),
                                                         params[1], 1, 1)), params[2], 1, 1)[0]
        assert abs(float(f.detach()) - ref[t]) < 1e-10, (t, float(f.detach()), ref[t])
        if t == T:
            break
        opt.zero_grad()
        torch.log1p(torch.exp(-f)).backward()
        opt.step()


def test_adam_map_bounded_lipschitz():
    """|adS| ≤ B and |adS(g) − adS(g')| ≤ L ‖g − g'‖_∞ on random histories (t = 3), L of order 1/ε."""
    rng = np.random.default_rng(0)
    t = 3
    gs = rng.standard_normal((200_000, t)) * np.exp(rng.uniform(-6, 6, (200_000, 1)))
    vals = _adam_hist(list(gs.T), np)
    assert np.all(np.abs(vals) < 10.0)
    dg = rng.standard_normal((200_000, t)) * 1e-4
    ratio = np.abs(_adam_hist(list((gs + dg).T), np) - vals) / np.abs(dg).max(axis=1)
    assert ratio.max() < 30.0 / EPS0


def test_adam_t_steps_limit():
    """`adam_mlp_t_steps_limit`: f_1, f_2 at widths 256..2048 approach the ideal program's Monte Carlo limit."""
    lim = _limit_m(_prog(), samples=8000, seed=0)[3]
    f_lim = [lim[_o(t)] for t in (1, 2)]
    assert abs(f_lim[1] - lim[_o(0)]) > 0.05               # Θ(1) change of the output along training
    widths, errs = (256, 512, 1024, 2048), []
    for n in widths:
        sq = []
        for seed in range(6):
            _, m, _ = _run_exec(n, torch.Generator().manual_seed(1000 * n + seed))
            sq.append([(m[_o(t)] - f_lim[i]) ** 2 for i, t in enumerate((1, 2))])
        errs.append(np.sqrt(np.mean(sq, axis=0)))
    errs = np.array(errs)
    slopes = [np.polyfit(np.log(widths), np.log(errs[:, i]), 1)[0] for i in range(2)]
    assert np.all(errs[-1] < errs[0]), errs
    assert all(-0.9 < sl < -0.2 for sl in slopes), (errs, slopes)  # ~ n^(-1/2), plus the limit's Monte Carlo error
    assert np.all(errs[-1] < 0.04), (errs, f_lim)
