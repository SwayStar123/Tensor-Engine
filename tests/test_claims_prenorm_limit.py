"""Area PreNormLimit (tensor_engine/claims/prenorm_limit.py): the engine's PRE-NORM residual stream as a Tensor Program.

Network (all float64, CPU): x_0 = u, a_l = gamma x_l / sqrt(ms(x_l) + eps) (an RMSNorm with a fixed scalar gain,
`torch_ops.norm`), x_(l+1) = x_l + c W_l act(a_l)/sqrt(n) (`torch_ops.residual` with factor c), f = <v, x_L>/n, logistic
loss, SGD with learning rate eta n on every weight, the engine's depth rule c = c0 L^-alpha, eta_W = eta0 L^(2 alpha - 1).
  * `prenorm_init_limit`: the executed stream's mean square follows q_(l+1) = q_l + c^2 E act(gamma sqrt(q_l/(q_l+eps)) Z)^2
    (relu: closed form at eps = 0; tanh: Gauss-Hermite quadrature), the error shrinking with the width, and the limit moment of
    the program's norm moment M(l, 0) is q_l (Monte Carlo over the limit row map);
  * `prenorm_init_depth`: the recursion's sandwich / boundedness (alpha >= 1/2) / divergence (alpha < 1/2): LINEAR growth in the
    number of blocks (compare the geometric growth of the no-norm stream, `residual_init_depth`);
  * `prenorm_sgd_gradients` / `prenorm_t_steps_executed`: the executed backward through the norm is the torch autograd
    gradient, and the T executed SGD steps equal the program's row recursion (transcription of `Programs.PreNorm.val`);
  * `prenorm_t_steps_limit`: the executed outputs and norm moments approach the limit of the program (Monte Carlo over the
    limit row map `Programs.GenX.zG`, `tests/tp_helpers._limit_m`), the error shrinking with the width;
  * `prenorm_step_depth_uniform` / `prenorm_step_alpha1_uniform`: the finite-width step bound (worst-case norm Jacobian,
    1/sqrt(eps)), and the `_scaled` versions with the stream's own scale (useful at the engine's eps = 1e-12).
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine.gaussian_quadrature import normal_nodes
from tests import bands

from tensor_engine import SGD, Assumptions, Graph, Mono, derive_for, parameterize, torch_ops

pytestmark = pytest.mark.on_change("tensor_engine/claims/prenorm_limit.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

D = torch.float64
ACT = np.tanh


def _dact(x):
    return 1 - np.tanh(x) ** 2


def _dl(f):
    return -1.0 / (1.0 + np.exp(f))


# ----- the layout (`Layout.lean`) and the row functions (`Rows.lean`), transcribed ---------------------------------

class Layout:
    """Instruction indices of `Programs.PreNorm` (iM, iP, iF, iO, iQ, iB, iA, tK) for L blocks and T steps."""

    def __init__(self, L, T):
        self.L, self.T = L, T
        self.bz = 2 * (L * (T + 2)) + 1
        self.K = 2 + self.bz * (T + 1)

    def _base(self, t):
        return 2 + self.bz * t

    def iM(self, l, t):
        return self._base(t) + l * (self.T + 2)

    def iP(self, l, r, t):
        return self._base(t) + l * (self.T + 2) + 1 + r

    def iF(self, l, t):
        return self._base(t) + l * (self.T + 2) + self.T + 1

    def iO(self, t):
        return self._base(t) + self.L * (self.T + 2)

    def _bw(self, l, t):
        return self._base(t) + self.L * (self.T + 2) + 1 + (self.L - 1 - l) * (self.T + 2)

    def iQ(self, l, r, t):
        return self._bw(l, t) + r

    def iB(self, l, t):
        return self._bw(l, t) + self.T

    def iA(self, l, t):
        return self._bw(l, t) + self.T + 1

    def dec(self, k):
        """`Programs.PreNorm.dec`: the meaning of instruction k."""
        L, T = self.L, self.T
        if k == 0:
            return ("emb",)
        if k == 1:
            return ("vec",)
        t, q = divmod(k - 2, self.bz)
        if q < L * (T + 2):
            l, p = divmod(q, T + 2)
            if p == 0:
                return ("mm", t, l)
            return ("pm", t, l, p - 1) if p < T + 1 else ("fw", t, l)
        if q == L * (T + 2):
            return ("out", t)
        j, p = divmod(q - L * (T + 2) - 1, T + 2)
        l = L - 1 - j
        if p < T:
            return ("qm", t, l, p)
        return ("bw", t, l) if p == T else ("tm", t, l)


def _sc(P, M):
    """The norm's scale function `NormNet.sN` eps."""
    return 1.0 / math.sqrt(max(float(M), 0.0) + P["eps"])


def row_val(P, u, m, t, s, memo=None):
    """`Programs.PreNorm.val`: slot s of step t from the G-var rows u(i) and the moments m(b)."""
    L, c, eu, eW, ev, g, lay = P["L"], P["c"], P["eu"], P["eW"], P["ev"], P["gamma"], P["lay"]
    dl = P["dl"]
    memo = {} if memo is None else memo
    key = (t, s)
    if key in memo:
        return memo[key]
    V = lambda tt, ss: row_val(P, u, m, tt, ss, memo)
    zero = 0.0 * u(0)
    if s == 0:
        out = u(0) - eu * sum((V(r, 2 * L + 2) for r in range(t)), zero)
    elif s <= L:
        acc = sum((m(lay.iP(s - 1, r, t)) * V(r, 2 * L + 2 - s) for r in range(t)), zero)
        out = V(t, s - 1) + c * (u(lay.iF(s - 1, t)) - eW * c * acc)
    elif s == L + 1:
        out = u(1) - ev * sum((dl(m(lay.iO(r))) * V(r, L) for r in range(t)), zero)
    elif s == L + 2:
        out = dl(m(lay.iO(t))) * V(t, L + 1)
    else:
        l = 2 * L + 2 - s
        sc = _sc(P, m(lay.iM(l, t)))
        w = wrow(P, u, m, t, l, memo)
        out = V(t, s - 1) + g * sc * (w - V(t, l) * sc ** 2 * m(lay.iA(l, t)))
    memo[key] = out
    return out


def zrow(P, u, m, t, l, memo=None):
    """`Programs.PreNorm.zRow`: the branch input z_l^t = act(gamma sc(M(l,t)) x_l^t)."""
    return P["act"](P["gamma"] * _sc(P, m(P["lay"].iM(l, t))) * row_val(P, u, m, t, l, memo))


def wrow(P, u, m, t, l, memo=None):
    """`Programs.PreNorm.wRow`: the gradient at the norm's output, w = c act'(a) (b - eta_W c sum_r Q z^r)."""
    lay, c, eW, g = P["lay"], P["c"], P["eW"], P["gamma"]
    acc = sum((m(lay.iQ(l, r, t)) * zrow(P, u, m, r, l, memo) for r in range(t)), 0.0 * u(0))
    return c * P["dact"](g * _sc(P, m(lay.iM(l, t))) * row_val(P, u, m, t, l, memo)) * (u(lay.iB(l, t)) - eW * c * acc)


def program_inputs(P):
    """phi_k and psi_b of `rPhi` / `rPsi` for the Monte Carlo limit (`_limit_m` spec): rows g[0..k-1] (earlier G-vars),
    moments m[0..k-1]."""
    lay, L = P["lay"], P["L"]

    def reader(g, m):
        zero = 0.0 * g[0] if g else 0.0
        return (lambda i: g[i] if i < len(g) else zero), (lambda b: m[b] if b < len(m) else 0.0)

    def inputs(g, m, k, n, lib):
        u, mo = reader(g, m)
        d = lay.dec(k)
        if d[0] == "fw":
            return zrow(P, u, mo, d[1], d[2])
        if d[0] == "bw":
            return row_val(P, u, mo, d[1], 2 * L + 2 - (d[2] + 1))
        return np.ones(n) if lib is np else torch.ones(n, dtype=D)

    def moments(g, m, b, lib):
        u, mo = reader(g, m)
        d = lay.dec(b)
        if d[0] == "mm":
            return row_val(P, u, mo, d[1], d[2]) ** 2
        if d[0] == "pm" and d[3] < d[1]:
            return zrow(P, u, mo, d[3], d[2]) * zrow(P, u, mo, d[1], d[2])
        if d[0] == "out":
            return row_val(P, u, mo, d[1], L + 1) * row_val(P, u, mo, d[1], L)
        if d[0] == "qm" and d[3] < d[1]:
            s = 2 * L + 2 - (d[2] + 1)
            return row_val(P, u, mo, d[3], s) * row_val(P, u, mo, d[1], s)
        if d[0] == "tm":
            return wrow(P, u, mo, d[1], d[2]) * row_val(P, u, mo, d[1], d[2])
        return None

    return inputs, moments


def _params(L, T, c, eu, eW, ev, gamma=1.0, eps=0.5):
    return dict(L=L, T=T, c=c, eu=eu, eW=eW, ev=ev, gamma=gamma, eps=eps, lay=Layout(L, T), act=ACT, dact=_dact, dl=_dl)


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


def _norm(P, x):
    """a = `Ops.rmsnormGain` eps (gamma, ..., gamma) x."""
    return P["gamma"] * x / np.sqrt(np.mean(x ** 2) + P["eps"])


def _executed_run(P, u, v, W, n):
    """T executed SGD steps (learning rate eta n per group; gradients by the backprop recursion `netDk`, through the norm
    backward `Ops.rmsnormGainVjp`)."""
    L, T, c, eu, eW, ev, g, eps = P["L"], P["T"], P["c"], P["eu"], P["eW"], P["ev"], P["gamma"], P["eps"]
    u, v, W = u.copy(), v.copy(), [w.copy() for w in W]
    outs, xs_hist = [], []
    for t in range(T + 1):
        xs, aa = [u], []
        for l in range(L):
            a = _norm(P, xs[-1])
            aa.append(a)
            xs.append(xs[-1] + c * (W[l] @ ACT(a)) / math.sqrt(n))
        f = v @ xs[-1] / n
        outs.append(f)
        xs_hist.append(xs)
        if t == T:
            break
        d = [None] * (L + 1)
        d[L] = _dl(f) * v
        for l in reversed(range(L)):
            w = c * _dact(aa[l]) * (W[l].T @ d[l + 1]) / math.sqrt(n)
            r = math.sqrt(np.mean(xs[l] ** 2) + eps)
            d[l] = d[l + 1] + g * w / r - xs[l] * g * (w @ xs[l]) / (n * r ** 3)
        W = [W[l] - eW * c * np.outer(d[l + 1], ACT(aa[l])) / math.sqrt(n) for l in range(L)]
        u = u - eu * d[0]
        v = v - ev * _dl(f) * xs[L]
    return outs, xs_hist


def _autograd_run(P, u0, v0, W0, n):
    """The same T SGD steps with torch autograd on the engine's ops (`torch_ops.norm`, `torch_ops.residual`)."""
    L, T, c, g, eps = P["L"], P["T"], P["c"], P["gamma"], P["eps"]
    uu = torch.tensor(u0, dtype=D, requires_grad=True)
    vv = torch.tensor(v0, dtype=D, requires_grad=True)
    Wt = [torch.tensor(w, dtype=D, requires_grad=True) for w in W0]
    outs = []
    for t in range(T + 1):
        x = uu
        for l in range(L):
            a = g * torch_ops.norm(x, (-1,), None, eps)
            x = torch_ops.residual(x, (Wt[l] @ torch.tanh(a)) / math.sqrt(n), c)
        f = (vv @ x) / n
        outs.append(float(f.detach()))
        if t == T:
            break
        loss = torch.log1p(torch.exp(-f))
        grads = torch.autograd.grad(loss, [uu, vv] + Wt)
        with torch.no_grad():
            uu -= P["eu"] * n * grads[0]
            vv -= P["ev"] * n * grads[1]
            for w, gw in zip(Wt, grads[2:]):
                w -= P["eW"] * n * gw
    return outs


def test_layout_decodes_to_its_own_indices():
    """The index functions of `Layout.lean` decode (`dec_iM`, `dec_iP`, `dec_iF`, `dec_iO`, `dec_iQ`, `dec_iB`, `dec_iA`)."""
    for L, T in ((1, 0), (3, 2), (2, 4)):
        lay = Layout(L, T)
        seen = set()
        for t in range(T + 1):
            for l in range(L):
                for k, role in ((lay.iM(l, t), ("mm", t, l)), (lay.iF(l, t), ("fw", t, l)), (lay.iB(l, t), ("bw", t, l)),
                                (lay.iA(l, t), ("tm", t, l))):
                    assert lay.dec(k) == role
                    seen.add(k)
                for r in range(T):
                    assert lay.dec(lay.iP(l, r, t)) == ("pm", t, l, r)
                    assert lay.dec(lay.iQ(l, r, t)) == ("qm", t, l, r)
                    seen.update((lay.iP(l, r, t), lay.iQ(l, r, t)))
            assert lay.dec(lay.iO(t)) == ("out", t)
            seen.add(lay.iO(t))
        assert seen == set(range(2, lay.K))                 # every instruction has exactly one role: a bijection


def test_autograd_gradient_is_the_backprop_recursion():
    """`prenorm_sgd_gradients`: the executed backward through the norm (`netDk`: `Ops.rmsnormGainVjp` of the branch gradient)
    is the torch autograd gradient: T SGD steps agree to machine precision."""
    L, T, n = 3, 2, 40
    P = _params(L, T, 0.4, 0.7, 0.9, 0.5, gamma=1.3, eps=0.3)
    rng = np.random.default_rng(1)
    u0, v0 = rng.standard_normal(n), rng.standard_normal(n)
    W0 = [rng.standard_normal((n, n)) for _ in range(L)]
    ref, _ = _executed_run(P, u0, v0, W0, n)
    assert np.allclose(_autograd_run(P, u0, v0, W0, n), ref, rtol=1e-9, atol=1e-10)


def test_executed_steps_are_the_program():
    """`prenorm_t_steps_executed`: the executed network (weights from the program's arrays) after t steps has the program's
    output moment f_t, its stream is `val` of the program's rows, and the program's norm moment M(l, t) is ms(x_l^t) (finite
    width, machine precision); the norm's output has mean square gamma^2 M/(M + eps) exactly (`prenorm_t_steps_limit` (5))."""
    L, T, n = 3, 2, 60
    P = _params(L, T, 0.4, 0.7, 0.9, 0.5, gamma=1.3, eps=0.3)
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
        for l in range(L):
            M = m[lay.iM(l, t)]
            assert abs(M - np.mean(xs_hist[t][l] ** 2)) < 1e-10
            a = _norm(P, xs_hist[t][l])
            assert abs(np.mean(a ** 2) - P["gamma"] ** 2 * M / (M + P["eps"])) < 1e-10


def _engine_rules(alpha, gain=False):
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "U")
    h = g.stream(h, "stream", depth=Mono.of(depth=1))
    a = g.act(g.norm(h, "ln", gain=gain), "tanh", name="a")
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
def test_engine_rules(alpha):
    """The engine's SGD rules for the pre-norm stream with a NON-trained gain (the norm without a gain parameter) are those of
    the no-norm stream: multiplier L^-alpha, hidden learning rate L^(2 alpha - 1) (u, v: depth-free), unit init. (With a trained
    gain the engine adds an init depth factor L^(alpha - 1) on the block matrices: a different graph, not covered.)"""
    g, d, rules = _engine_rules(alpha)
    assert not d.issues
    res = next(op for op in g.ops if op.kind == "residual")
    assert res.attrs["factor"].get("depth") == -alpha
    U, W, V = rules["U"], rules["W"], rules["v"]
    assert (U.lr.get("width"), U.lr.get("depth")) == (1, 0) and U.init_std.get("width") == 0
    assert (W.lr.get("width"), W.lr.get("depth")) == (0, 2 * alpha - 1) and W.init_std.get("width") == Fraction(-1, 2)
    assert U.init_std.get("depth") == W.init_std.get("depth") == V.init_std.get("depth") == 0
    assert (V.lr.get("width"), V.lr.get("depth")) == (-1, 0) and V.init_std.get("width") == -1
    # the run in the engine's gauge with torch autograd (W' = W / sqrt(n), v' = v / n) is the program's run
    L, T, n, c0, eta0, gamma, eps = 3, 2, 40, 0.8, 0.6, 1.2, 0.4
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
            a = gamma * torch_ops.norm(x, (-1,), None, eps)
            x = torch_ops.residual(x, torch_ops.linear(torch.tanh(a), Wt[l], 1, 1), c)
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
    P = _params(L, T, c, eta0, eta0 * L ** (2 * float(alpha) - 1), eta0, gamma=gamma, eps=eps)
    ref, _ = _executed_run(P, u0, v0, W0, n)
    assert np.allclose(outs, ref, rtol=1e-9, atol=1e-10)


# ----- init limit and depth ------------------------------------------------------------------------------------------

_GH_X, _GH_W = normal_nodes(80)


def _Fsq(act, x):
    """Fsq act x = E act(sqrt(x) Z)^2 by Gauss-Hermite quadrature."""
    return float(np.sum(_GH_W * act(math.sqrt(max(x, 0.0)) * _GH_X) ** 2))


def _preq(act, eps, gamma, s0, c, L):
    """`Programs.PreNorm.preQ`: q_0 = s0^2, q_(l+1) = q_l + c^2 Fsq act (gamma^2 q_l/(q_l + eps))."""
    qs = [s0 ** 2]
    for _ in range(L):
        q = qs[-1]
        qs.append(q + c ** 2 * _Fsq(act, gamma ** 2 * (q / (q + eps) if q + eps != 0 else 0.0)))
    return qs


@pytest.mark.parametrize("act, name", [(lambda x: np.maximum(x, 0.0), "relu"), (np.tanh, "tanh")])
def test_init_stream_follows_the_limit_recursion(act, name):
    """`prenorm_init_limit`: ms(x_l) -> q_l (norm in the branch), the error shrinking with the width; also the mean square of
    the norm's output is gamma^2 M/(M + eps) exactly."""
    L, c, s0, gamma, eps = 6, 0.7, 1.3, 1.2, 0.1
    qs = _preq(act, eps, gamma, s0, c, L)
    if name == "relu":      # eps = 0: q_l = s0^2 + l c^2 gamma^2/2 exactly (`preQ_relu_eps0`)
        assert np.allclose(_preq(act, 0.0, gamma, s0, c, L), [s0 ** 2 + l * c ** 2 * gamma ** 2 / 2 for l in range(L + 1)])
    errs = []
    for n in (100, 400, 1600):
        e = []
        for seed in range(6):
            rng = np.random.default_rng(100 + seed)
            x = s0 * rng.standard_normal(n)
            ms = [np.mean(x ** 2)]
            for _ in range(L):
                a = gamma * x / math.sqrt(np.mean(x ** 2) + eps)
                assert abs(np.mean(a ** 2) - gamma ** 2 * ms[-1] / (ms[-1] + eps)) < 1e-12
                x = x + c * (rng.standard_normal((n, n)) @ act(a)) / math.sqrt(n)
                ms.append(np.mean(x ** 2))
            e.append(max(abs(m - q) / q for m, q in zip(ms, qs)))
        errs.append(float(np.mean(e)))
    assert errs[2] < errs[0] and errs[2] < 0.12


def test_init_depth_sandwich_and_linear_growth():
    """`prenorm_init_depth`: the sandwich s0^2 + l (L^-a)^2 c0^2 C' gamma^2 s0^2/(s0^2 + eps) <= q_l <= s0^2 + l (L^-a)^2 c0^2 C gamma^2
    (relu: C = C' = 1/2; tanh: C = 1), boundedness for alpha >= 1/2, growth for alpha < 1/2, the exact eps = 0 values, and the
    contrast with the no-norm stream (geometric growth exp(c0^2 L^(1 - 2 alpha)))."""
    s0, gamma, eps, c0 = 1.0, 1.5, 0.2, 1.0
    relu = lambda x: np.maximum(x, 0.0)
    for alpha in (0.25, 0.5, 0.75, 1.0):
        top = []
        for L in (4, 16, 64, 256):
            c = c0 * L ** -alpha
            grow = L * c ** 2
            for act, lo, hi in ((relu, 0.5, 0.5), (np.tanh, None, 1.0)):
                qs = _preq(act, eps, gamma, s0, c, L)
                assert qs[L] <= s0 ** 2 + hi * c ** 2 * gamma ** 2 * L * (1 + 1e-9)
                assert all(qs[l] <= qs[l + 1] + 1e-12 for l in range(L))
                if lo is not None:
                    assert qs[L] >= s0 ** 2 + lo * gamma ** 2 * grow * s0 ** 2 / (s0 ** 2 + eps) * (1 - 1e-9)
            top.append(_preq(np.tanh, eps, gamma, s0, c, L)[L])
        if alpha >= 0.5:
            assert top[-1] <= s0 ** 2 + c0 ** 2 * gamma ** 2        # bounded uniformly in depth (tanh: C = 1)
    qs = [_preq(relu, eps, gamma, s0, c0 * L ** -0.25, L)[L] for L in (4, 64, 1024)]
    assert qs[0] < qs[1] < qs[2] and qs[2] > 3 * qs[0]            # alpha < 1/2: grows without bound
    # eps = 0, alpha = 1/2: q_L = s0^2 + c0^2 Fsq act (gamma^2) for every depth
    for L in (1, 4, 64):
        q = _preq(np.tanh, 0.0, gamma, s0, c0 * L ** -0.5, L)[L]
        assert abs(q - (s0 ** 2 + c0 ** 2 * _Fsq(np.tanh, gamma ** 2))) < 1e-9
    # the no-norm stream at alpha = 1/2 (relu): geometric, q_L = s0^2 (1 + c0^2/(2 L))^L -> s0^2 exp(c0^2/2) but q_l is
    # multiplicative in the stream's own size, the pre-norm one is additive: with a large initial scale they differ
    s_big = 10.0
    c = c0 * 64 ** -0.5
    nonorm = s_big ** 2 * (1 + c ** 2 / 2) ** 64
    prenorm = _preq(relu, eps, gamma, s_big, c, 64)[64]
    assert prenorm < nonorm


# ----- stage 2: the limit of the training program --------------------------------------------------------------------

def test_limit_moments_at_init_are_the_recursion_and_outputs_converge():
    """`prenorm_init_limit` (3) and `prenorm_t_steps_limit` (2), (3), (4): the limit norm moment M*(l, 0) of the program is
    q_l (Monte Carlo over the limit row map), and the executed outputs f_t and norm moments M(l, t) at width n approach the
    limit moments, the error shrinking with the width (L = 2 blocks, T = 1 step)."""
    from .tp_helpers import _limit_m
    gamma, eps = 1.2, 0.5
    P = _params(2, 1, 0.5, 0.7, 0.9, 0.5, gamma=gamma, eps=eps)
    lay = P["lay"]
    runs = [_limit_m(_spec(P), samples=100000, seed=s)[3] for s in range(8)]     # independent Monte Carlo runs
    qs = _preq(ACT, eps, gamma, 1.0, P["c"], P["L"])
    for l in range(P["L"]):
        draws = [m[lay.iM(l, 0)] for m in runs]
        assert abs(np.mean(draws) - qs[l]) <= bands.mean(draws, tests=P["L"] + 1)
    watch = [lay.iO(t) for t in range(P["T"] + 1)] + [lay.iM(l, t) for t in range(P["T"] + 1) for l in range(P["L"])]
    lim = np.array([runs[0][b] for b in watch])
    f0 = [m[watch[0]] for m in runs]
    assert abs(np.mean(f0)) <= bands.mean(f0, tests=P["L"] + 1)     # f_0 -> 0: v is independent of the stream
    errs = []
    for n in (50, 200, 800):
        e = []
        for seed in range(6):
            rng = np.random.default_rng(seed)
            Ws = [rng.standard_normal((n, n)) for _ in range(P["L"] + 3)]
            _, mm = _program_run(P, Ws, n)
            e.append(np.abs(np.array([mm[b] for b in watch]) - lim))
        errs.append(float(np.mean(e)))
    assert errs[2] < errs[0] and errs[2] < 0.12


# ----- stage 3: one step, uniform in depth -------------------------------------------------------------------------------

def _exp(x):
    return math.exp(x) if x < 700 else float("inf")


@pytest.mark.parametrize("alpha", [0.5, 0.75, 1.0])
def test_one_step_bound(alpha):
    """`prenorm_step_depth_uniform`: the executed one-step change of the stream is below the theorem's bound
    (S = c0 L^(1 - alpha), Theta = c0^2 eta0, K = 2 gamma/sqrt eps); at alpha = 1 the bound is the same constant for every depth
    (`prenorm_step_alpha1_uniform`)."""
    n, c0, eta0, A, Bd, Bl, gamma, eps = 200, 0.3, 0.5, 1.0, 1.0, 1.0, 1.0, 0.5
    K = 2 * gamma / math.sqrt(eps)
    bounds, changes = [], []
    for L in (2, 4, 8, 16, 32):
        c = c0 * L ** -alpha
        P = _params(L, 1, c, eta0, eta0 * L ** (2 * alpha - 1), eta0, gamma=gamma, eps=eps)
        r0 = np.random.default_rng(0)                    # the same u, v at every depth
        u, v = r0.standard_normal(n), r0.standard_normal(n)
        rng = np.random.default_rng(L)
        W = [rng.standard_normal((n, n)) for _ in range(L)]
        assert all(np.linalg.norm(w / math.sqrt(n), 2) <= 8 for w in W)
        _, xs = _executed_run(P, u, v, W, n)
        change = float(np.sqrt(np.mean((xs[1][L] - xs[0][L]) ** 2)))
        nv = float(np.sqrt(np.mean(v ** 2)))
        S, Th = c0 * L ** (1 - alpha), c0 ** 2 * eta0
        Db = _exp(8 * S * Bd * K) * Bl * nv
        bound = _exp(8 * S * A * K) * (eta0 + Th * A * A * gamma ** 2) * Db
        assert change <= bound
        assert change > 0.02                           # the step does move the stream (the check is not vacuous)
        bounds.append(bound)
        changes.append(change)
        if alpha == 1.0:                               # `prenorm_step_alpha1_uniform`: the bound does not depend on L
            Kc = math.exp(8 * c0 * A * K) * (eta0 + c0 ** 2 * eta0 * A * A * gamma ** 2) * (
                math.exp(8 * c0 * Bd * K) * Bl * nv)
            assert abs(Kc - bound) <= 1e-9 * Kc and change <= Kc
    assert max(changes) < 3 * min(changes)             # the measured change stays O(1) from L = 2 to 32 (all three alpha)
    if alpha == 1.0:
        assert max(bounds) / min(bounds) < 1 + 1e-9


@pytest.mark.parametrize("alpha", [0.5, 0.75, 1.0])
def test_scaled_one_step_bound_at_the_engine_eps(alpha):
    """`prenorm_step_depth_uniform_scaled` / `prenorm_step_alpha1_uniform_scaled`: at the engine's eps = 1e-12 the worst-case
    constant K = 2 gamma/sqrt(eps) = 2e6 makes `prenorm_step_depth_uniform` infinite, while the stream-scale constant K = 2 gamma/rho
    (rho = a lower bound of nrm(x^0_l), from the embedding at alpha = 1) gives a bound that holds and is within 1e4 of the
    measured change, the same constant for every depth at alpha = 1."""
    n, c0, eta0, A, Bd, Bl, gamma, eps, s0 = 200, 0.3, 0.5, 1.0, 1.0, 1.0, 1.0, 1e-12, 4.0
    bounds, changes = [], []
    for L in (2, 4, 8, 16, 32):
        c = c0 * L ** -alpha
        P = _params(L, 1, c, eta0, eta0 * L ** (2 * alpha - 1), eta0, gamma=gamma, eps=eps)
        r0 = np.random.default_rng(0)
        u, v = s0 * r0.standard_normal(n), r0.standard_normal(n)
        rng = np.random.default_rng(L)
        W = [rng.standard_normal((n, n)) for _ in range(L)]
        assert all(np.linalg.norm(w / math.sqrt(n), 2) <= 8 for w in W)
        _, xs = _executed_run(P, u, v, W, n)
        rms = lambda z: float(np.sqrt(np.mean(z ** 2)))
        change = rms(xs[1][L] - xs[0][L])
        nu, nv = rms(u), rms(v)
        S, Th = c0 * L ** (1 - alpha), c0 ** 2 * eta0
        # (1) hypothesis form: rho = the measured minimum of nrm(x^0_l) over l < L (the stream keeps its scale)
        rho = min(rms(xs[0][l]) for l in range(L))
        assert rho > 0.5 * nu
        K = 2 * gamma / rho
        bound = _exp(8 * S * A * K) * (eta0 + Th * A * A * gamma ** 2) * (_exp(8 * S * Bd * K) * Bl * nv)
        old = _exp(8 * S * A * 2 * gamma / math.sqrt(eps))
        assert old == float("inf")                       # the worst-case bound is useless at the engine's eps
        assert change <= bound < 1e8
        assert change > 0.02
        bounds.append(bound)
        changes.append(change)
        if alpha == 1.0:                                 # (2) embedding form: rho = nrm u - 8 c0 A gamma, the same K for every L
            rho_e = nu - 8 * c0 * A * abs(gamma)
            assert rho_e > 0 and rho_e <= rho            # the embedding condition implies the measured scale
            Ke = 2 * gamma / rho_e
            Kc = math.exp(8 * c0 * A * Ke) * (eta0 + c0 ** 2 * eta0 * A * A * gamma ** 2) * (
                math.exp(8 * c0 * Bd * Ke) * Bl * nv)
            assert change <= Kc and Kc / change < 1e4
    if alpha == 1.0:
        assert max(changes) < 3 * min(changes)


def test_norm_bounds_branch_and_jacobian():
    """`nrm_nz_le`, `nrm_nz_sub_le`, `nrm_vjp_le` (Lean): nrm(a) <= |gamma|, the norm is K-Lipschitz and its backward map is
    K-bounded in the root mean square, K = 2|gamma|/sqrt(eps), on random inputs of widely different scales."""
    rng = np.random.default_rng(0)
    gamma, eps, n = -1.3, 0.05, 64
    K = 2 * abs(gamma) / math.sqrt(eps)
    rms = lambda v: float(np.sqrt(np.mean(v ** 2)))
    for scale in (1e-3, 0.3, 1.0, 30.0):
        x = scale * rng.standard_normal(n)
        y = x + 0.1 * scale * rng.standard_normal(n)
        nz = lambda z: gamma * z / np.sqrt(np.mean(z ** 2) + eps)
        assert rms(nz(x)) <= abs(gamma) + 1e-12
        assert rms(nz(x) - nz(y)) <= K * rms(x - y) + 1e-12
        gvec = rng.standard_normal(n)
        r = math.sqrt(np.mean(x ** 2) + eps)
        vjp = gamma * gvec / r - x * gamma * (gvec @ x) / (n * r ** 3)
        assert rms(vjp) <= K * rms(gvec) + 1e-12


def test_claims_registered():
    from tensor_engine import claims
    names = {c.name for c in claims.prenorm_limit.CLAIMS}
    # a superset: round 6 (tests/test_claims_prenorm_depth.py) adds claims to the area
    assert names >= {"prenorm_init_depth", "prenorm_init_limit", "prenorm_t_steps_executed", "prenorm_sgd_gradients",
                     "prenorm_t_steps_limit", "prenorm_step_depth_uniform", "prenorm_step_alpha1_uniform",
                     "prenorm_step_depth_uniform_scaled", "prenorm_step_alpha1_uniform_scaled"}
    assert all(c.terms == () for c in claims.prenorm_limit.CLAIMS)
