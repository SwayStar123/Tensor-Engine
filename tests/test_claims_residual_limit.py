"""Area ResidualLimit (tensor_engine/claims/residual_limit.py): the engine's no-norm residual stream as a Tensor Program.

Network (all float64, CPU): x_0 = u, x_(l+1) = x_l + c W_l act(x_l)/sqrt(n) (`torch_ops.residual` with factor c and the
executed `torch_ops.linear`), f = <v, x_L>/n, logistic loss, SGD with learning rate eta n on every weight, the
engine's depth rule: c = c0 L^-alpha, hidden learning rate eta_W = eta0 L^(2 alpha - 1) (u, v: eta0).
  * `residual_init_limit`: the executed stream's mean square follows the limit recursion q_(l+1) = q_l + c^2 sigma_w^2
    E act(sqrt(q_l) Z)^2 (relu: closed form; tanh: Gauss-Hermite quadrature), the error shrinking with the width;
  * `residual_init_depth`: the recursion's sandwich / boundedness (alpha >= 1/2) / divergence (alpha < 1/2) with the
    engine's L^(1 - 2 alpha), compared with the engine's own `residual_depth_bound` exponent;
  * the engine's SGD rules for the residual stream are this network in another gauge (same run, autograd gradients);
  * `residual_t_steps_executed`: the T executed SGD steps equal the program's row recursion (transcription of
    `Programs.ResNet.val`, with the program's finite-n G-vars and moments), at finite width;
  * `residual_t_steps_limit`: the executed outputs approach the limit of the program (Monte Carlo over the limit row
    map `Programs.GenX.zG`, `tests/tp_helpers._limit_m`), the error shrinking with the width;
  * `residual_step_depth_uniform`: the finite-width step bound.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import SGD, Assumptions, Graph, Mono, derive_for, format_table, parameterize, torch_ops

from . import bands
from .quadrature import normal_nodes

pytestmark = pytest.mark.on_change("tensor_engine/claims/residual_limit.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

D = torch.float64
ACT = np.tanh


def _dact(x):
    return 1 - np.tanh(x) ** 2


def _dl(f):
    return -1.0 / (1.0 + np.exp(f))


# ----- the layout (`Layout.lean`) and the row functions (`Rows.lean`), transcribed ---------------------------------

class Layout:
    """Instruction indices of `Programs.ResNet` (iP, iF, iO, iQ, iB, tK) for L blocks and T steps."""

    def __init__(self, L, T):
        self.L, self.T = L, T
        self.bz = 2 * (L * (T + 1)) + 1
        self.K = 2 + self.bz * (T + 1)

    def _base(self, t):
        return 2 + self.bz * t

    def iP(self, l, r, t):
        return self._base(t) + l * (self.T + 1) + r

    def iF(self, l, t):
        return self._base(t) + l * (self.T + 1) + self.T

    def iO(self, t):
        return self._base(t) + self.L * (self.T + 1)

    def iQ(self, l, r, t):
        return self._base(t) + self.L * (self.T + 1) + 1 + (self.L - 1 - l) * (self.T + 1) + r

    def iB(self, l, t):
        return self._base(t) + self.L * (self.T + 1) + 1 + (self.L - 1 - l) * (self.T + 1) + self.T

    def dec(self, k):
        """`Programs.ResNet.dec`: the meaning of instruction k."""
        L, T = self.L, self.T
        if k == 0:
            return ("emb",)
        if k == 1:
            return ("vec",)
        t, p = divmod(k - 2, self.bz)
        if p < L * (T + 1):
            l, r = divmod(p, T + 1)
            return ("pm", t, l, r) if r < T else ("fw", t, l)
        if p == L * (T + 1):
            return ("out", t)
        q = p - L * (T + 1) - 1
        j, r = divmod(q, T + 1)
        l = L - 1 - j
        return ("qm", t, l, r) if r < T else ("bw", t, l)


def row_val(P, u, m, t, s, memo=None):
    """`Programs.ResNet.val`: slot s of step t from the G-var rows u(i) and the moments m(b)."""
    L, c, eu, eW, ev, lay = P["L"], P["c"], P["eu"], P["eW"], P["ev"], P["lay"]
    act, dact, dl = P["act"], P["dact"], P["dl"]
    memo = {} if memo is None else memo
    key = (t, s)
    if key in memo:
        return memo[key]
    V = lambda tt, ss: row_val(P, u, m, tt, ss, memo)
    if s == 0:
        out = u(0) - eu * sum((V(r, 2 * L + 2) for r in range(t)), 0.0 * u(0))
    elif s <= L:
        acc = sum((m(lay.iP(s - 1, r, t)) * V(r, 2 * L + 2 - s) for r in range(t)), 0.0 * u(0))
        out = V(t, s - 1) + c * (u(lay.iF(s - 1, t)) - eW * c * acc)
    elif s == L + 1:
        out = u(1) - ev * sum((dl(m(lay.iO(r))) * V(r, L) for r in range(t)), 0.0 * u(0))
    elif s == L + 2:
        out = dl(m(lay.iO(t))) * V(t, L + 1)
    else:
        l = 2 * L + 2 - s
        acc = sum((m(lay.iQ(l, r, t)) * act(V(r, l)) for r in range(t)), 0.0 * u(0))
        out = V(t, s - 1) + c * dact(V(t, l)) * (u(lay.iB(l, t)) - eW * c * acc)
    memo[key] = out
    return out


def program_inputs(P):
    """phi_k and psi_b of `rPhi` / `rPsi` for the Monte Carlo limit (`_limit_m` spec): rows g[0..k-1] (earlier G-vars),
    moments m[0..k-1]."""
    lay, L = P["lay"], P["L"]
    act = P["act"]

    def reader(g, m):
        zero = 0.0 * g[0] if g else 0.0
        return (lambda i: g[i] if i < len(g) else zero), (lambda b: m[b] if b < len(m) else 0.0)

    def inputs(g, m, k, n, lib):
        u, mo = reader(g, m)
        d = lay.dec(k)
        if d[0] == "fw":
            return act(row_val(P, u, mo, d[1], d[2]))
        if d[0] == "bw":
            return row_val(P, u, mo, d[1], 2 * L + 2 - (d[2] + 1))
        return np.ones(n) if lib is np else torch.ones(n, dtype=D)

    def moments(g, m, b, lib):
        u, mo = reader(g, m)
        d = lay.dec(b)
        if d[0] == "pm" and d[3] < d[1]:
            return act(row_val(P, u, mo, d[3], d[2])) * act(row_val(P, u, mo, d[1], d[2]))
        if d[0] == "out":
            return row_val(P, u, mo, d[1], L + 1) * row_val(P, u, mo, d[1], L)
        if d[0] == "qm" and d[3] < d[1]:
            s = 2 * L + 2 - (d[2] + 1)
            return row_val(P, u, mo, d[3], s) * row_val(P, u, mo, d[1], s)
        return None

    return inputs, moments


def _params(L, T, c, eu, eW, ev):
    return dict(L=L, T=T, c=c, eu=eu, eW=eW, ev=ev, lay=Layout(L, T), act=ACT, dact=_dact, dl=_dl)


def _spec(P):
    """The program spec of `_limit_m`: matrices (W_l for the uses, L / L + 1 for u and v, L + 2 dummy), transposes, sigmas."""
    lay, L = P["lay"], P["L"]
    mat, tr = [], []
    for k in range(lay.K):
        d = lay.dec(k)
        mat.append(d[2] if d[0] in ("fw", "bw") else (L if k == 0 else (L + 1 if k == 1 else L + 2)))
        tr.append(d[0] == "bw")
    inputs, moments = program_inputs(P)
    return mat, tr, [1.0] * lay.K, inputs, moments


def _program_run(P, Ws, n):
    """The program at width n on the matrices Ws (`gvarsT`, `momF` of the Lean program): G-vars and moments."""
    lay = P["lay"]
    inputs, moments = program_inputs(P)
    g, m = [], []
    for k in range(lay.K):
        mo = moments(g, m, k, np)
        m.append(0.0 if mo is None else float(np.mean(mo)))
        d = lay.dec(k)
        if k < 2:
            x, W = np.ones(n), Ws[P["L"] + k]
        else:
            x = inputs(g, m, k, n, np)
            W = Ws[d[2]] if d[0] in ("fw", "bw") else Ws[P["L"] + 2]
        g.append((W.T if d[0] == "bw" else W) @ x / math.sqrt(n))
    return g, m


def _executed_run(P, u, v, W, n):
    """T executed SGD steps (learning rate eta n per group; gradients by the backprop recursion `netDk`)."""
    L, T, c, eu, eW, ev = P["L"], P["T"], P["c"], P["eu"], P["eW"], P["ev"]
    u, v, W = u.copy(), v.copy(), [w.copy() for w in W]
    outs, xs_hist = [], []
    for t in range(T + 1):
        xs = [u]
        for l in range(L):
            xs.append(xs[-1] + c * (W[l] @ ACT(xs[-1])) / math.sqrt(n))
        f = v @ xs[-1] / n
        outs.append(f)
        xs_hist.append(xs)
        if t == T:
            break
        d = [None] * (L + 1)
        d[L] = _dl(f) * v
        for l in reversed(range(L)):
            d[l] = d[l + 1] + c * _dact(xs[l]) * (W[l].T @ d[l + 1]) / math.sqrt(n)
        W = [W[l] - eW * c * np.outer(d[l + 1], ACT(xs[l])) / math.sqrt(n) for l in range(L)]
        u = u - eu * d[0]
        v = v - ev * _dl(f) * xs[L]
    return outs, xs_hist


def test_executed_steps_are_the_program():
    """`residual_t_steps_executed`: the executed network (weights from the program's arrays) after t steps has the
    program's output moment f_t, and its stream is `val` of the program's rows (finite width, machine precision)."""
    L, T, n = 3, 2, 60
    P = _params(L, T, 0.4, 0.7, 0.9, 0.5)
    rng = np.random.default_rng(3)
    Ws = [rng.standard_normal((n, n)) for _ in range(L + 3)]
    g, m = _program_run(P, Ws, n)
    outs, xs_hist = _executed_run(P, g[0], g[1], Ws[:L], n)
    lay = P["lay"]
    for t in range(T + 1):
        assert abs(outs[t] - m[lay.iO(t)]) < 1e-10
        u = lambda i: g[i] if i < len(g) else 0.0 * g[0]
        mo = lambda b: m[b] if b < len(m) else 0.0
        for l in range(L + 1):
            assert np.max(np.abs(xs_hist[t][l] - row_val(P, u, mo, t, l))) < 1e-9


def _engine_rules(alpha):
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "U")
    h = g.stream(h, "stream", depth=Mono.of(depth=1))
    a = g.act(h, "relu", name="a")
    b = g.linear(a, n, "W")
    scale = None if alpha is None else Mono.of(depth=-Fraction(alpha))
    h = g.residual(h, b, "res", scale=scale)
    g.loss(g.linear(h, d_out, "v"))
    # The claims' network is the lazy regime of an imposed alpha < 1 (Depth-muP's): the engine's default desiderata
    # (`Assumptions.desiderata`) ask blocks to learn and move depth into the block matrices' init, L^(alpha - 1)
    # (tests/test_desiderata.py), which is another network.
    d = derive_for(g, SGD, Assumptions(desiderata=()))
    return g, d, parameterize(d, SGD)


@pytest.mark.parametrize("alpha", [Fraction(1, 2), Fraction(3, 4), Fraction(1)])
def test_engine_sgd_rules_are_this_networks_gauge(alpha):
    """The engine's SGD rules for the no-norm residual stream (imposed depth exponent alpha): multiplier L^-alpha, hidden
    learning rate L^(2 alpha - 1) (u, v: depth-free), widths as the program: u lr n, W (init n^-1/2) lr 1, v (init n^-1)
    lr n^-1. A torch run with these rules (engine gauge: W' = W / sqrt(n), v' = v / n) is the program's run."""
    g, d, rules = _engine_rules(alpha)
    assert not d.unresolved
    res = next(op for op in g.ops if op.kind == "residual")
    assert res.attrs["factor"].get("depth") == -alpha
    U, W, V = rules["U"], rules["W"], rules["v"]
    assert (U.lr.get("width"), U.lr.get("depth")) == (1, 0) and U.init_std.get("width") == 0
    assert (W.lr.get("width"), W.lr.get("depth")) == (0, 2 * alpha - 1) and W.init_std.get("width") == Fraction(-1, 2)
    # unit init is depth-free in the no-norm graph (with a pre-norm and alpha < 1 the engine adds an init depth factor
    # L^(alpha - 1) on the block output matrices; that graph is not the one of the claims)
    assert U.init_std.get("depth") == W.init_std.get("depth") == V.init_std.get("depth") == 0
    assert (V.lr.get("width"), V.lr.get("depth")) == (-1, 0) and V.init_std.get("width") == -1
    # the run, in the engine's gauge with torch autograd, against the program's gauge
    L, T, n, c0, eta0 = 3, 2, 48, 0.8, 0.6
    c = c0 * L ** -float(alpha)
    lr = {k: eta0 * r.lr.value({"width": n, "depth": L}) for k, r in (("U", U), ("W", W), ("v", V))}
    rng = np.random.default_rng(5)
    u0, v0 = rng.standard_normal(n), rng.standard_normal(n)
    W0 = [rng.standard_normal((n, n)) for _ in range(L)]
    uu = torch.tensor(u0, dtype=D, requires_grad=True)
    vv = torch.tensor(v0 / n, dtype=D, requires_grad=True)
    Wt = [torch.tensor(w / math.sqrt(n), dtype=D, requires_grad=True) for w in W0]
    outs = []
    for t in range(T + 1):
        x = uu
        for l in range(L):
            x = torch_ops.residual(x, torch_ops.linear(torch.tanh(x), Wt[l], 1, 1), c)
        f = vv @ x
        outs.append(float(f.detach()))
        if t == T:
            break
        loss = torch.log1p(torch.exp(-f))
        grads = torch.autograd.grad(loss, [uu, vv] + Wt)
        with torch.no_grad():
            uu -= lr["U"] * grads[0]
            vv -= lr["v"] * grads[1]
            for w, gw in zip(Wt, grads[2:]):
                w -= lr["W"] * gw
    P = _params(L, T, c, eta0, eta0 * L ** (2 * float(alpha) - 1), eta0)
    ref, _ = _executed_run(P, u0, v0, W0, n)
    assert np.allclose(outs, ref, rtol=1e-9, atol=1e-10)


def test_engine_derived_multiplier_is_depth_inverse():
    """Without an imposed multiplier the engine derives alpha = 1 (c = 1/L) and hidden learning rate L."""
    g, d, rules = _engine_rules(None)
    assert d.factors["res"].get("depth") == -1
    assert rules["W"].lr.get("depth") == 1


# ----- stage 1: init limit and depth ----------------------------------------------------------------------------------

_GH_X, _GH_W = normal_nodes(80)


def _F(act, q):
    """F(q) = E act(sqrt(q) Z)^2 by Gauss-Hermite quadrature."""
    return float(np.sum(_GH_W * act(math.sqrt(max(q, 0.0)) * _GH_X) ** 2))


def _qrec(F, s0, sw, c, L):
    qs = [s0 ** 2]
    for _ in range(L):
        qs.append(qs[-1] + c ** 2 * sw ** 2 * F(qs[-1]))
    return qs


@pytest.mark.parametrize("act, name", [(lambda x: np.maximum(x, 0.0), "relu"), (np.tanh, "tanh")])
def test_init_stream_follows_the_limit_recursion(act, name):
    """`residual_init_limit`: ms(x_l) -> q_l (q_(l+1) = q_l + c^2 sw^2 F(q_l)), the error shrinking with the width."""
    L, c, s0, sw = 6, 0.7, 1.3, 1.1
    qs = _qrec(lambda q: _F(act, q), s0, sw, c, L)
    if name == "relu":
        assert np.allclose(qs, [s0 ** 2 * (1 + c ** 2 * sw ** 2 / 2) ** l for l in range(L + 1)])   # `resQ_relu`
    errs = []
    for n in (100, 400, 1600):
        e = []
        for seed in range(6):
            rng = np.random.default_rng(100 + seed)
            x = s0 * rng.standard_normal(n)
            ms = [np.mean(x ** 2)]
            for _ in range(L):
                x = x + c * sw * (rng.standard_normal((n, n)) @ act(x)) / math.sqrt(n)
                ms.append(np.mean(x ** 2))
            e.append(max(abs(m - q) / q for m, q in zip(ms, qs)))
        errs.append(float(np.mean(e)))
    assert errs[2] < errs[0] and errs[2] < 0.12


def test_init_depth_sandwich_and_engine_exponent():
    """`residual_init_depth`: the sandwich with L^(1 - 2 alpha) (relu: C = C' = 1/2; tanh: C = 1), boundedness for
    alpha >= 1/2, growth for alpha < 1/2; the exponent of the engine's `residual_depth_bound` (read from the claim) is half
    of ours."""
    from tensor_engine.claims import RESIDUAL_DEPTH_BOUND
    s0, sw, c0 = 1.0, 1.0, 1.0
    relu = lambda x: np.maximum(x, 0.0)
    for alpha in (0.25, 0.5, 0.75, 1.0):
        # the engine's residual constraint gap: factor + depth/2 + branch - stream, factor = -alpha depth
        gap = RESIDUAL_DEPTH_BOUND.exponent(factor=Mono.of(depth=-Fraction(alpha)), depth=Mono.of(depth=1),
                                            branch=Mono(), stream=Mono())[0]
        assert 2 * gap.get("depth") == 1 - 2 * Fraction(alpha)
        top = []
        for L in (4, 16, 64, 256):
            c = c0 * L ** -alpha
            for act, lo, hi in ((relu, 0.5, 0.5), (np.tanh, None, 1.0)):
                qs = _qrec(lambda q: _F(act, q), s0, sw, c, L)
                grow = c0 ** 2 * sw ** 2 * L ** (1 - 2 * alpha)
                assert qs[L] <= s0 ** 2 * math.exp(hi * grow) * (1 + 1e-9)
                if lo is not None:
                    assert qs[L] >= s0 ** 2 * (1 + lo * grow) * (1 - 1e-9)
            top.append(qs[L])    # tanh
        if alpha >= 0.5:
            assert top[-1] <= s0 ** 2 * math.exp(1.0 * c0 ** 2 * sw ** 2)    # bounded uniformly in depth
    qs = [_qrec(lambda q: _F(relu, q), s0, sw, c0 * L ** -0.25, L)[L] for L in (4, 64, 1024)]
    assert qs[0] < qs[1] < qs[2] and qs[2] > 3 * qs[0]                        # alpha < 1/2: grows without bound


# ----- stage 2: the limit of the training program ----------------------------------------------------------------------

def test_executed_outputs_approach_the_program_limit():
    """`residual_t_steps_limit`: the executed outputs f_t at width n approach the limit moments (Monte Carlo over the limit
    row map, `tests/tp_helpers._limit_m`), the error shrinking with the width (L = 2 blocks, T = 1 step)."""
    from .tp_helpers import _limit_m
    P = _params(2, 1, 0.5, 0.7, 0.9, 0.5)
    lay = P["lay"]
    runs = [_limit_m(_spec(P), samples=100000, seed=seed)[3] for seed in range(8)]
    lim = np.array([runs[0][lay.iO(t)] for t in range(P["T"] + 1)])
    f0 = [m[lay.iO(0)] for m in runs]
    assert abs(np.mean(f0)) < bands.mean(f0)       # f_0 -> 0: v is independent of the stream
    errs = []
    for n in (50, 200, 800):
        e = []
        for seed in range(6):
            rng = np.random.default_rng(seed)
            Ws = [rng.standard_normal((n, n)) for _ in range(P["L"] + 3)]
            _, mm = _program_run(P, Ws, n)
            e.append(np.abs(np.array([mm[lay.iO(t)] for t in range(P["T"] + 1)]) - lim))
        errs.append(float(np.mean(e)))
    assert errs[2] < errs[0] and errs[2] < 0.12


# ----- stage 3: one step, uniform in depth -------------------------------------------------------------------------------

def _exp(x):
    return math.exp(x) if x < 700 else float("inf")


@pytest.mark.parametrize("alpha", [0.5, 0.75, 1.0])
def test_one_step_bound(alpha):
    """`residual_step_depth_uniform`: the executed one-step change of the stream is below the theorem's bound
    (S = c0 L^(1 - alpha), Theta = c0^2 eta0); at alpha = 1 the bound is the same constant for every depth."""
    n, c0, eta0, A, Bd, Bl = 200, 0.3, 0.5, 1.0, 1.0, 1.0
    bounds, changes = [], []
    for L in (2, 4, 8, 16, 32):
        c = c0 * L ** -alpha
        P = _params(L, 1, c, eta0, eta0 * L ** (2 * alpha - 1), eta0)
        r0 = np.random.default_rng(0)                    # the same u, v at every depth: nrm u, nrm v do not vary
        u, v = r0.standard_normal(n), r0.standard_normal(n)
        rng = np.random.default_rng(L)
        W = [rng.standard_normal((n, n)) for _ in range(L)]
        assert all(np.linalg.norm(w / math.sqrt(n), 2) <= 8 for w in W)
        _, xs = _executed_run(P, u, v, W, n)
        change = float(np.sqrt(np.mean((xs[1][L] - xs[0][L]) ** 2)))
        nu, nv = float(np.sqrt(np.mean(u ** 2))), float(np.sqrt(np.mean(v ** 2)))
        S, Th = c0 * L ** (1 - alpha), c0 ** 2 * eta0
        Db, Xb = _exp(8 * S * Bd) * Bl * nv, _exp(8 * S * A) * nu
        bound = _exp(8 * S * A + Th * Db * A * A * Xb) * (eta0 * Db + Th * Db * A * A * Xb * Xb)
        assert change <= bound
        assert change > 0.02                           # the step does move the stream (the check is not vacuous)
        bounds.append(bound)
        changes.append(change)
        if alpha == 1.0:                               # `residual_step_alpha1_uniform`: K does not depend on L
            K = math.exp(8 * c0 * A + c0 ** 2 * eta0 * (math.exp(8 * c0 * Bd) * Bl * nv) * A * A * (math.exp(8 * c0 * A) * nu)) * (
                eta0 * math.exp(8 * c0 * Bd) * Bl * nv + c0 ** 2 * eta0 * (math.exp(8 * c0 * Bd) * Bl * nv) * A * A
                * (math.exp(8 * c0 * A) * nu) ** 2)
            assert abs(K - bound) <= 1e-9 * K and change <= K
    assert max(changes) < 3 * min(changes)             # the measured change stays O(1) from L = 2 to 32 (all three alpha)
    if alpha == 1.0:
        assert max(bounds) / min(bounds) < 1 + 1e-9    # the same constant for every depth


def test_claims_registered():
    from tensor_engine import claims
    names = {c.name for c in claims.residual_limit.CLAIMS}
    assert names == {"residual_init_limit", "residual_init_depth", "residual_t_steps_executed", "residual_sgd_gradients",
                     "residual_t_steps_limit", "residual_step_depth_uniform", "residual_step_alpha1_uniform"}
    assert all(c.terms == () for c in claims.residual_limit.CLAIMS)
