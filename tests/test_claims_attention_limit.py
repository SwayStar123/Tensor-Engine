"""Area AttentionLimit (tensor_engine/claims/attention_limit.py): softmax attention over S fixed positions as a
NETSOR⊤+ program, at initialisation and along T muP SGD steps.

Network (float64): tokens H_p = Σ_c x_pc u_c (u_c iid N(0, 1)^n columns, frozen), one causal head, W_Q, W_K, W_V, W_O n x n
iid N(0, 1) with multiplier 1/√n, scores `contract(Q, K, factor = 1/n)` (muP 1/d attention scaling), readout
f_p = <v, W_O A_p/√n>/n, loss Σ_p (f_p − y_p)²/2, SGD with learning rate η n on every weight.
  * `test_program_is_sgd`: the Python transcription of the Lean program (`Programs.AttnNet`: tags, numbering, forms
    `qF`, ..., `sdF`, `attnSpec`) run at width n gives, at every step t <= T, exactly the outputs f_tp, scores and
    attention weights of torch autograd's SGD (`attention_t_steps_executed`); the engine's derived muP SGD rules for
    the same architecture are this network in another gauge (`derive_for`: scores multiplier 1/n, W_q/k/v/o init
    n^-1/2 and lr 1, readout init 1/n and lr 1/n), and the run in the engine's gauge is the same run;
  * `test_limit_numeric`: the executed moments approach the limit of the NETSOR⊤+ row map (`tp_helpers._limit_m`,
    Monte Carlo) with errors shrinking in the width (`attention_limit`, `attention_t_steps_limit`);
  * `test_init_scores_vanish`: at initialisation the limit scores are 0 and the limit attention is uniform over the
    causal window, 1/(p+1) (`attention_init_uniform`); `test_feature_learning_in_attention`: the limit scores stay 0
    through the first step and are nonzero from the second (numeric only, not proved).
"""
from __future__ import annotations

import math
import subprocess

import numpy as np
import pytest
import torch

from tensor_engine import SGD, Mono, derive_for, parameterize, torch_ops
from tensor_engine.claims import (ATTENTION_BACKWARD_IS_GRADIENT, ATTENTION_INIT_UNIFORM, ATTENTION_LIMIT,
                                  ATTENTION_T_STEPS_EXECUTED, ATTENTION_T_STEPS_LIMIT)
from tensor_engine.graph import Graph

from .lean_runner import FORMAL, LAKE, decode, floats
from .tp_helpers import _limit_m, _moment

D = torch.float64
ETA = 0.4


def _pair(a: int, b: int) -> int:
    """`Nat.pair`."""
    return b * b + a if a < b else a * a + a + b


class AttnProgram:
    """Python transcription of `Programs.AttnNet` (Tags.lean, Forms.lean): the tags, their rank / encoding / numbering,
    the forms of each block (a form is a dict tag -> coefficient on that tag's G-var, coefficients are functions of
    the moments hosted at earlier tags), the input forms and the moment forms of the instructions. One program per
    run (it caches forms, which are functions of the run's moments)."""

    def __init__(self, S, d, T, x, eta, y):
        self.S, self.d, self.T, self.x, self.eta, self.y = S, d, T, x, eta, y
        tags = [("emb", c) for c in range(d)] + [("rd",)]
        tags += [("gh", p, q) for p in range(S) for q in range(S)]
        tags += [(k, p) for k in ("fq", "fk", "fv") for p in range(S)]
        for t in range(T + 1):
            tags += [("sc", t, p, q) for p in range(S) for q in range(S)]
            tags += [("aa", t, r, pp, p) for r in range(T + 1) for pp in range(S) for p in range(S)]
            tags += [("fo", t, p) for p in range(S)] + [("fm", t, p) for p in range(S)]
            tags += [("yy", t, r, pp, p) for r in range(T + 1) for pp in range(S) for p in range(S)]
            tags += [("bo", t, p) for p in range(S)] + [("dp", t, p, q) for p in range(S) for q in range(S)]
        self.tags = sorted(tags, key=lambda a: (self.rank(a), self.enc(a)))
        self.idx = {a: i for i, a in enumerate(self.tags)}
        self.K = len(self.tags)
        self._cache: dict = {}
        self.m: list = []

    @staticmethod
    def rank(a) -> int:
        fam = a[0]
        if fam in ("emb", "rd"):
            return 0
        if fam == "gh":
            return 1
        if fam in ("fq", "fk", "fv"):
            return 2
        off = {"sc": 1, "aa": 2, "fo": 3, "fm": 4, "yy": 5, "bo": 6, "dp": 7}[fam]
        return 16 * (a[1] + 1) + off

    @staticmethod
    def enc(a) -> int:
        fam, args = a[0], a[1:]

        def nest(vs):
            return vs[0] if len(vs) == 1 else _pair(vs[0], nest(vs[1:]))
        code = {"emb": 0, "rd": 1, "gh": 2, "fq": 3, "fk": 4, "fv": 5, "sc": 6, "aa": 7, "fo": 8, "fm": 9, "yy": 10,
                "bo": 11, "dp": 12}[fam]
        return _pair(code, nest(args) if args else 0)

    # ---- layout of the executed program (`attnUse`, matrix numbering of `pMat`)
    def mat_tr(self):
        mat, tr = [], []
        for k, a in enumerate(self.tags):
            w = {"fq": 0, "fk": 1, "fv": 2, "fo": 3, "bo": 3}.get(a[0])
            mat.append(w if w is not None else 4 + k)
            tr.append(a[0] == "bo")
        return tuple(mat), tuple(tr)

    # ---- forms
    @staticmethod
    def _add(a, b, s=1.0):
        r = dict(a)
        for k, v in b.items():
            r[k] = r.get(k, 0.0) + s * v
        return r

    def _memo(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def mom(self, tag):
        return self.m[self.idx[tag]]

    def H(self, p):
        return {("emb", c): float(self.x[p][c]) for c in range(self.d)}

    def pw(self, t, p):
        s = np.array([self.mom(("sc", t, p, j)) if j <= p else -np.inf for j in range(self.S)])
        e = np.exp(s - s[: p + 1].max())
        return e / e.sum()

    def _acc(self, base, t, fam, fn, scale):
        """base − η Σ_(r<t, p') scale(r, p') * fn(r)[p']."""
        out = dict(base)
        for r in range(t):
            for pp in range(self.S):
                out = self._add(out, fn(r, pp), -self.eta * scale(r, pp))
        return out

    def Q(self, t, p):
        return self._memo(("Q", t, p), lambda: self._acc({("fq", p): 1.0}, t, "gQ", lambda r, pp: self.gQ(r, pp),
                                                         lambda r, pp: self.mom(("gh", pp, p))))

    def K_(self, t, p):
        return self._memo(("K", t, p), lambda: self._acc({("fk", p): 1.0}, t, "gK", lambda r, pp: self.gK(r, pp),
                                                         lambda r, pp: self.mom(("gh", pp, p))))

    def V(self, t, p):
        return self._memo(("V", t, p), lambda: self._acc({("fv", p): 1.0}, t, "gV", lambda r, pp: self.gV(r, pp),
                                                         lambda r, pp: self.mom(("gh", pp, p))))

    def A(self, t, p):
        def build():
            P = self.pw(t, p)
            out: dict = {}
            for q in range(self.S):
                out = self._add(out, self.V(t, q), float(P[q]))
            return out
        return self._memo(("A", t, p), build)

    def Y(self, t, p):
        return self._memo(("Y", t, p), lambda: self._acc({("fo", t, p): 1.0}, t, "gy", lambda r, pp: self.gy(r, pp),
                                                         lambda r, pp: self.mom(("aa", t, r, pp, p))))

    def v(self, t):
        def build():
            out = {("rd",): 1.0}
            for r in range(t):
                for pp in range(self.S):
                    out = self._add(out, self.Y(r, pp), -self.eta * self.y_dl(pp, self.mom(("fm", r, pp))))
            return out
        return self._memo(("v", t), build)

    def y_dl(self, p, f):
        return f - self.y[p]

    def gy(self, t, p):
        return self._memo(("gy", t, p), lambda: {k: self.y_dl(p, self.mom(("fm", t, p))) * c
                                                 for k, c in self.v(t).items()})

    def gA(self, t, p):
        return self._memo(("gA", t, p), lambda: self._acc({("bo", t, p): 1.0}, t, "A", lambda r, pp: self.A(r, pp),
                                                          lambda r, pp: self.mom(("yy", t, r, pp, p))))

    def dS(self, t, p):
        P = self.pw(t, p)
        dP = np.array([self.mom(("dp", t, p, j)) for j in range(self.S)])
        return P * (dP - (dP * P).sum())

    def gV(self, t, q):
        def build():
            out: dict = {}
            for p in range(self.S):
                out = self._add(out, self.gA(t, p), float(self.pw(t, p)[q]))
            return out
        return self._memo(("gV", t, q), build)

    def gQ(self, t, p):
        def build():
            out: dict = {}
            dS = self.dS(t, p)
            for q in range(self.S):
                out = self._add(out, self.K_(t, q), float(dS[q]))
            return out
        return self._memo(("gQ", t, p), build)

    def gK(self, t, q):
        def build():
            out: dict = {}
            for p in range(self.S):
                out = self._add(out, self.Q(t, p), float(self.dS(t, p)[q]))
            return out
        return self._memo(("gK", t, q), build)

    # ---- the program in the format of tests/tp_helpers (`_limit_m`, `_moment`)
    def ev(self, form, g, lib):
        out = 0.0 * g[0]
        for tag, c in form.items():
            if c != 0.0:
                out = out + c * g[self.idx[tag]]
        return out

    def inputs(self, g, m, k, n, lib):
        self.m = m
        a = self.tags[k]
        fam = a[0]
        if fam in ("fq", "fk", "fv"):
            return self.ev(self.H(a[1]), g, lib)
        if fam == "fo":
            return self.ev(self.A(a[1], a[2]), g, lib)
        if fam == "bo":
            return self.ev(self.gy(a[1], a[2]), g, lib)
        return torch.ones(n, dtype=D) if lib is torch else np.ones(n)

    def moments(self, g, m, b, lib):
        self.m = m
        if b >= self.K:
            return None
        a = self.tags[b]
        fam = a[0]
        if fam == "gh":
            return self.ev(self.H(a[1]), g, lib) * self.ev(self.H(a[2]), g, lib)
        if fam == "sc":
            return self.ev(self.Q(a[1], a[2]), g, lib) * self.ev(self.K_(a[1], a[3]), g, lib)
        if fam == "aa" and a[2] < a[1]:
            return self.ev(self.A(a[2], a[3]), g, lib) * self.ev(self.A(a[1], a[4]), g, lib)
        if fam == "fm":
            return self.ev(self.v(a[1]), g, lib) * self.ev(self.Y(a[1], a[2]), g, lib)
        if fam == "yy" and a[2] < a[1]:
            return self.ev(self.gy(a[2], a[3]), g, lib) * self.ev(self.gy(a[1], a[4]), g, lib)
        if fam == "dp":
            return self.ev(self.gA(a[1], a[2]), g, lib) * self.ev(self.V(a[1], a[3]), g, lib)
        return None

    def prog(self):
        mat, tr = self.mat_tr()
        return mat, tr, (1.0,) * self.K, self.inputs, self.moments


def _setup(S, d, T, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(S, d, generator=gen, dtype=D).numpy()
    y = torch.randn(S, generator=gen, dtype=D).numpy()
    return x, y


def _run_program(ap: AttnProgram, n, gen):
    """The executed program at width n: shared matrices W_0..W_3, the embedding and readout G-vars from fresh
    matrices with constant input (the other placeholders are never read, left at 0)."""
    mat, tr, sig, inputs, _ = prog = ap.prog()
    W = [torch.randn(n, n, generator=gen, dtype=D) for _ in range(4)]
    g, m = [], []
    for k in range(ap.K):
        m.append(_moment(prog, g, m, k, torch))
        fam = ap.tags[k][0]
        if fam in ("emb", "rd"):
            a = torch.randn(n, n, generator=gen, dtype=D)
            g.append(torch_ops.linear(torch.ones(n, dtype=D), a, 1, 1, factor=1 / math.sqrt(n)))
        elif mat[k] < 4:
            g.append(torch_ops.linear(sig[k] * inputs(g, m, k, n, torch), W[mat[k]], 1, 1, factor=1 / math.sqrt(n),
                                      transpose=tr[k]))
        else:
            g.append(torch.zeros(n, dtype=D))
    m.append(_moment(prog, g, m, ap.K, torch))
    return g, m, W


def _train_torch(ap: AttnProgram, g, W, gauge, n):
    """Torch autograd SGD of the network from the program's arrays. gauge 'mult': weights iid N(0, 1), multiplier 1/√n
    and readout multiplier 1/n, lr η n on every weight (the Lean network). gauge 'engine': the engine's gauge
    (W~ = W/√n with init n^-1/2 and lr η, v~ = v/n with init 1/n and lr η/n)."""
    S, T = ap.S, ap.T
    U = torch.stack([g[ap.idx[("emb", c)]] for c in range(ap.d)], 1)
    H = torch.tensor(ap.x, dtype=D) @ U.T                                  # S x n
    y = torch.tensor(ap.y, dtype=D)
    v0 = g[ap.idx[("rd",)]]
    if gauge == "mult":
        params = [w.clone().requires_grad_() for w in W] + [v0.clone().requires_grad_()]
        wm, vm, lrw, lrv = 1 / math.sqrt(n), 1 / n, ETA * n, ETA * n
    else:
        params = [(w / math.sqrt(n)).requires_grad_() for w in W] + [(v0 / n).requires_grad_()]
        wm, vm, lrw, lrv = 1.0, 1.0, ETA, ETA / n
    fs, scs, Ps = [], [], []
    for t in range(T + 1):
        q = (H @ params[0].T) * wm
        k = (H @ params[1].T) * wm
        vv = (H @ params[2].T) * wm
        sc = torch_ops.contract(q.unsqueeze(0), k.unsqueeze(0), 1, 1.0 / n)
        P = torch_ops.causal_softmax(sc)
        A = torch_ops.attend(P, vv.unsqueeze(0))[0]
        Y = (A @ params[3].T) * wm
        f = (Y @ params[4]) * vm
        fs.append(f.detach().clone())
        scs.append(sc.detach()[0].clone())
        Ps.append(P.detach()[0].clone())
        loss = (0.5 * (f - y) ** 2).sum()
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for i, (prm, gr) in enumerate(zip(params, grads)):
                prm -= (lrv if i == 4 else lrw) * gr
    return fs, scs, Ps


def _engine_graph():
    g = Graph(seq=Mono.of(seq=1))
    d_in = g.dim("d_in")
    width = g.dim("d_model", width=1)
    head_dim = g.dim("head_dim", width=1)
    heads = g.dim("heads")
    h = g.linear(g.input("tokens", d_in), width, "U")
    q, k, v = (g.linear(h, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (width,), "merge")
    y = g.linear(o, width, "W_o")
    g.loss(g.linear(y, g.dim("out"), "readout"))
    return g


def test_claims_present_and_honest():
    for claim in (ATTENTION_T_STEPS_EXECUTED, ATTENTION_BACKWARD_IS_GRADIENT, ATTENTION_LIMIT, ATTENTION_T_STEPS_LIMIT,
                  ATTENTION_INIT_UNIFORM):
        assert claim.terms == ()
        assert "S" in claim.statement and "fixed" in claim.statement
    for claim in (ATTENTION_LIMIT, ATTENTION_T_STEPS_LIMIT, ATTENTION_INIT_UNIFORM):
        assert "S → ∞" in claim.statement or "S -> infinity" in claim.statement      # what is not covered is named
        assert "frozen" in claim.statement.lower()


def test_program_is_sgd():
    """`attention_t_steps_executed`: the transcribed program's moments are the executed network's outputs, scores and
    attention weights at every step, and the engine's gauge gives the same run."""
    S, d, T, n = 3, 2, 2, 128
    x, y = _setup(S, d, T)
    ap = AttnProgram(S, d, T, x, ETA, y)
    g, m, W = _run_program(ap, n, torch.Generator().manual_seed(11))
    for gauge in ("mult", "engine"):
        fs, scs, Ps = _train_torch(ap, g, W, gauge, n)
        for t in range(T + 1):
            for p in range(S):
                assert abs(float(fs[t][p]) - m[ap.idx[("fm", t, p)]]) < 1e-9, (gauge, t, p)
                P = ap.pw(t, p)
                for q in range(p + 1):
                    assert abs(float(scs[t][p, q]) - m[ap.idx[("sc", t, p, q)]]) < 1e-10
                    assert abs(float(Ps[t][p, q]) - P[q]) < 1e-10
    assert abs(float(fs[T][0]) - float(fs[0][0])) > 0.05                    # the run moves the output by Θ(1)
    # the program moments dP_tpq are the executed attendBackP of the backward signal (checked through the SGD run:
    # the weights after the steps are the program's, so the outputs of steps >= 1 depend on them)


def test_engine_rules_are_this_network():
    d = derive_for(_engine_graph(), SGD)
    rules = parameterize(d, SGD)
    val = lambda mono, n: mono.value({"width": float(n)})
    n = 64
    for name in ("W_q", "W_k", "W_v", "W_o"):
        assert math.isclose(val(rules[name].init_std, n), n ** -0.5)
        assert math.isclose(val(rules[name].lr, n), 1.0)
    assert math.isclose(val(rules["readout"].init_std, n), 1 / n) and math.isclose(val(rules["readout"].lr, n), 1 / n)
    assert val(d.factors["scores"], n) == 1 / n                              # the 1/d attention scaling of the network


def _stats(ap, g, m):
    """f_tp, scores s_tpq (q <= p) and attention weights P_tpq of the program's moments."""
    out = []
    for t in range(ap.T + 1):
        for p in range(ap.S):
            out.append(m[ap.idx[("fm", t, p)]])
            out.extend(m[ap.idx[("sc", t, p, q)]] for q in range(p + 1))
            ap.m = m
            out.extend(float(w) for w in ap.pw(t, p)[: p + 1])
    return np.array(out)


def test_limit_numeric():
    """The executed outputs, scores and attention weights approach the limit row map (Monte Carlo over the NETSOR⊤+
    limit); the error shrinks with the width."""
    S, d, T = 2, 2, 1
    x, y = _setup(S, d, T, seed=3)
    ap = AttnProgram(S, d, T, x, ETA, y)
    c, L, z, m = _limit_m(ap.prog(), samples=40_000)
    ap_lim = ap
    targets = _stats(ap_lim, z, m)
    errors = []
    for width in (64, 512):
        gen = torch.Generator().manual_seed(500 + width)
        sims = []
        for _ in range(3):
            apw = AttnProgram(S, d, T, x, ETA, y)
            gw, mw, _ = _run_program(apw, width, gen)
            sims.append(_stats(apw, gw, mw))
        sims = np.array(sims)
        errors.append(float(np.sqrt(np.mean((sims - targets) ** 2))))
    assert errors[-1] < 0.7 * errors[0], errors                              # shrinking (floor: the Monte Carlo error)
    assert errors[-1] < 0.05, errors


def test_limit_numeric_after_training():
    """T = 2 SGD steps (eta = 1, where feature learning in attention is visible): the program at width 512 and 2048
    (equal to the executed network, `attention_t_steps_executed`) has the limit scores of steps 1 and 2 and the limit
    backward signal dP_1 up to the Monte Carlo error of the limit and the 1/sqrt(n) fluctuation of the width."""
    S, d, T, eta = 2, 2, 2, 1.0
    x, y = _setup(S, d, T, seed=3)
    ap = AttnProgram(S, d, T, x, eta, y)
    c, L, z, m = _limit_m(ap.prog(), samples=40_000)
    keys = [("sc", 1, p, q) for p in range(S) for q in range(p + 1)] +            [("sc", 2, p, q) for p in range(S) for q in range(p + 1)] +            [("dp", 1, p, q) for p in range(S) for q in range(p + 1)]
    target = np.array([m[ap.idx[k]] for k in keys])
    assert np.abs(target).max() > 0.1                                         # a nontrivial comparison
    errs = []
    for width in (512, 2048):
        gen = torch.Generator().manual_seed(700 + width)
        sims = []
        for _ in range(3):
            apw = AttnProgram(S, d, T, x, eta, y)
            gw, mw, _ = _run_program(apw, width, gen)
            sims.append([mw[apw.idx[k]] for k in keys])
        sims = np.array(sims)
        errs.append(float(np.sqrt(np.mean((sims.mean(0) - target) ** 2))))
        assert np.all(np.abs(sims.mean(0) - target) < 0.12), (width, sims.mean(0), target)
    assert errs[-1] < 0.08, errs


def test_init_scores_vanish():
    """`attention_init_uniform`: the limit scores of block 0 vanish, the limit attention is uniform over the causal
    window, and the executed scores shrink like n^-1/2."""
    S, d, T = 3, 2, 0
    x, y = _setup(S, d, T, seed=4)
    ap = AttnProgram(S, d, T, x, ETA, y)
    c, L, z, m = _limit_m(ap.prog(), samples=40_000)
    ap.m = m
    for p in range(S):
        for q in range(S):
            assert abs(m[ap.idx[("sc", 0, p, q)]]) < 0.08, (p, q, m[ap.idx[("sc", 0, p, q)]])
        assert np.allclose(ap.pw(0, p)[: p + 1], 1 / (p + 1), atol=0.04)
    # the executed scores at init are O(n^-1/2) (variance |H_p|^2 |H_q|^2 / n): their rms shrinks like the root of the width
    rms = []
    for width in (64, 512):
        gen = torch.Generator().manual_seed(900 + width)
        vals = []
        for _ in range(6):
            apw = AttnProgram(S, d, 0, x, ETA, y)
            gw, mw, _ = _run_program(apw, width, gen)
            vals.extend(mw[apw.idx[("sc", 0, p, q)]] for p in range(S) for q in range(p + 1))
        rms.append(float(np.sqrt(np.mean(np.square(vals)))))
    assert rms[0] / rms[1] > 1.8, rms                                         # ~ sqrt(512/64) = 2.8


def test_feature_learning_in_attention():
    """Numeric only (not proved): the limit scores stay 0 through the first SGD step (the first-step gradient at the
    attention probabilities, dP_0 = <gA_0, V_0>_n, is a correlation of independent Gaussians and vanishes in the limit,
    so Q and K do not move at first order) and are nonzero from the second step on (V and W_O have moved and
    correlate): feature learning in attention is delayed by one step. Stable under the Monte Carlo seed."""
    S, d, T = 2, 2, 2
    x, y = _setup(S, d, T, seed=3)
    for seed in (0, 1):
        ap = AttnProgram(S, d, T, x, 1.0, y)
        c, L, z, m = _limit_m(ap.prog(), samples=40_000, seed=seed)
        dp0 = [abs(m[ap.idx[("dp", 0, p, q)]]) for p in range(S) for q in range(S)]
        dp1 = [abs(m[ap.idx[("dp", 1, p, q)]]) for p in range(S) for q in range(S)]
        s1 = [abs(m[ap.idx[("sc", 1, p, q)]]) for p in range(S) for q in range(S)]
        s2 = [abs(m[ap.idx[("sc", 2, p, q)]]) for p in range(S) for q in range(S)]
        assert max(dp0) < 0.05 and max(dp1) > 0.05, (dp0, dp1)
        assert max(s1) < 0.02 and max(s2) > 0.01, (s1, s2)


def _torch_reference(H, W, v, y, eta, T):
    """torch_ops + autograd SGD (lr eta n on every weight, loss Σ_p (f_p − y_p)²/2): per step f, scores, attention
    weights P and dP = d loss / d P (autograd at the attention probabilities)."""
    n = H.shape[1]
    params = [w.clone().requires_grad_() for w in W] + [v.clone().requires_grad_()]
    out = []
    for t in range(T + 1):
        q = H @ params[0].T / math.sqrt(n)
        k = H @ params[1].T / math.sqrt(n)
        vv = H @ params[2].T / math.sqrt(n)
        sc = torch_ops.contract(q.unsqueeze(0), k.unsqueeze(0), 1, 1.0 / n)
        P = torch_ops.causal_softmax(sc)
        P.retain_grad()
        A = torch_ops.attend(P, vv.unsqueeze(0))[0]
        Y = A @ params[3].T / math.sqrt(n)
        f = Y @ params[4] / n
        loss = (0.5 * (f - y) ** 2).sum()
        grads = torch.autograd.grad(loss, params + [P])
        out.append((f.detach().clone(), sc.detach()[0].clone(), P.detach()[0].clone(), grads[-1][0].clone()))
        with torch.no_grad():
            for prm, gr in zip(params, grads[:-1]):
                prm -= eta * n * gr
    return out


@pytest.mark.skipif(LAKE is None, reason="Lean toolchain (lake) not installed")
def test_lean_network_matches_torch_ops():
    """The executed attention network of `Programs.AttnNet` (formal/TensorEngine/Proofs/AttentionLimit/NetFloat.lean:
    the generic network written with the executed ops `Ops.linear`, `contract`, `causalSoftmax`, `attendMap` and their
    backward maps, evaluated on Float; over ℝ it is the network the proofs are about, `NetGenEq.lean`) agrees with
    torch_ops and torch autograd SGD in float64: outputs, scores, attention weights and the gradient at the attention
    probabilities along T steps."""
    # the Float network is the un-memoised generic definition (closures over closures), so its cost grows like n^7:
    # S = 2, n = 3, one SGD step is already ~10 s in the interpreter
    S, n, T, eta = 2, 3, 1, 0.35
    g = torch.Generator().manual_seed(31)
    H = torch.randn(S, n, generator=g, dtype=D)
    W = [torch.randn(n, n, generator=g, dtype=D) for _ in range(4)]
    v = torch.randn(n, generator=g, dtype=D)
    y = torch.randn(S, generator=g, dtype=D)
    ref = _torch_reference(H, W, v, y, eta, T)
    tokens = [str(S), str(n), str(T), *floats(eta), *floats(y), *floats(H), *[t for w in W for t in floats(w)],
              *floats(v)]
    proc = subprocess.run([LAKE, "env", "lean", "--run", "TensorEngine/Proofs/AttentionLimit/NetFloat.lean"],
                          cwd=FORMAL, input=" ".join(tokens) + "\n", capture_output=True, text=True,
                          encoding="utf-8", timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    lines = proc.stdout.strip().splitlines()
    assert len(lines) == T + 1
    worst = 0.0
    for t, line in enumerate(lines):
        vals = decode(line)
        f, sc, P, dP = ref[t]
        expect = torch.cat([f.reshape(-1), sc.reshape(-1), P.reshape(-1), dP.reshape(-1)])
        assert vals.shape == expect.shape
        err = ((vals - expect).abs() / (1 + expect.abs())).max().item()
        worst = max(worst, err)
        assert err < 1e-10, (t, err)
    assert abs(float(ref[T][0][0]) - float(ref[0][0][0])) > 1e-3                   # the run moves the output
