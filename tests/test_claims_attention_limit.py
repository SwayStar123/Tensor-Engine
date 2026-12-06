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
Round 6 (T2 part B):
  * `test_step2_closed_form`: the exact second-step score of the limit calculus (`attention_step2_closed_form`, algebra
    checked in Lean) against the Monte Carlo of the limit row map and finite-width runs (3 seeds);
  * `test_step2_finite_width_bias_is_order_one_over_n`: the finite-width mean of the step-2 score is the closed form up
    to an O(1/n) correction (the 9-15% gap of the 3-seed run was sampling noise, per-seed sd ~ 5/sqrt(n));
  * `test_unit_gauge_step2`: the unit-scaled-scores variant (the `unit_scores` puzzle): the same formulas with the
    non-uniform P predict the finite-width second-step scores per seed; with the muP lr instead of the compensated one the
    scores move far more;
  * `test_adam_first_step_algebra`, `test_adam_first_step_regimes`: Adam's first update on a zero-limit gradient
    (`attention_adam_first_step`): the executed recursion is g / (|g| + eps); sign-like Adam moves the scores at step 1
    by Theta(eta) at every width, Adam with eps at the engine's scale by O(n^(-1/2)).
"""
from __future__ import annotations


from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.primitives.attend import attend

import math
import subprocess

import numpy as np
import pytest
import torch

from tensor_engine.calculus import Elementwise

from tensor_engine import SGD, Mono, derive_for, parameterize, torch_ops
from tensor_engine.claims import (ATTENTION_ADAM_FIRST_STEP, ATTENTION_BACKWARD_IS_GRADIENT, ATTENTION_INIT_UNIFORM,
                                  ATTENTION_LIMIT, ATTENTION_STEP2_CLOSED_FORM, ATTENTION_STEP2_LIMIT,
                                  ATTENTION_STEP2_LIMIT_GENERAL, ATTENTION_STEP2_TOKENS, ATTENTION_T_STEPS_EXECUTED,
                                  ATTENTION_T_STEPS_LIMIT)
from tensor_engine.graph import Graph

from . import bands
from .lean_runner import build_exe, decode, failure, floats, requires_lean
from .tp_helpers import _limit_exact, _limit_m, _moment

pytestmark = pytest.mark.on_change("tensor_engine/claims/attention_limit.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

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


def _moment_draws(ap, z, m, tag):
    """The per-sample terms whose mean is the limit moment at ``tag`` (the draws ``_limit_m`` ran on)."""
    b = ap.idx[tag]
    draws = ap.moments(z[:b], m[:b], b, np)
    ap.m = m
    return draws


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
    T = ap.T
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
        P = causal_softmax(sc)
        A = attend(P, vv.unsqueeze(0))[0]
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
    g.loss(g.linear(y, g.dim("out"), "readout"), CROSS_ENTROPY)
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
    tests = S * S + sum(range(2, S + 1))        # every score, and the entries of each attention row (row 0 is exactly 1)
    for p in range(S):
        draws = [_moment_draws(ap, z, m, ("sc", 0, p, q)) for q in range(S)]
        for q in range(S):
            assert abs(m[ap.idx[("sc", 0, p, q)]]) < bands.mean(draws[q], tests), (p, q, m[ap.idx[("sc", 0, p, q)]])
        # softmax of scores that are 0 +- their SE: the delta method's covariance of the p + 1 unmasked scores
        uniform = 1 / (p + 1)
        jacobian = uniform * (np.eye(p + 1) - uniform)
        se = np.sqrt(np.diag(jacobian @ np.atleast_2d(np.cov(draws[: p + 1])) @ jacobian.T) / len(draws[0]))
        assert np.all(np.abs(ap.pw(0, p)[: p + 1] - uniform) <= bands.z(tests) * se)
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
        P = causal_softmax(sc)
        P.retain_grad()
        A = attend(P, vv.unsqueeze(0))[0]
        Y = A @ params[3].T / math.sqrt(n)
        f = Y @ params[4] / n
        loss = (0.5 * (f - y) ** 2).sum()
        grads = torch.autograd.grad(loss, params + [P])
        out.append((f.detach().clone(), sc.detach()[0].clone(), P.detach()[0].clone(), grads[-1][0].clone()))
        with torch.no_grad():
            for prm, gr in zip(params, grads[:-1]):
                prm -= eta * n * gr
    return out


@requires_lean
def test_lean_network_matches_torch_ops():
    """The executed attention network of `Programs.AttnNet` (formal/TensorEngine/Proofs/AttentionLimit/NetFloat.lean:
    the generic network written with the executed ops `Ops.linear`, `contract`, `causalSoftmax`, `attendMap` and their
    backward maps, evaluated on Float; over ℝ it is the network the proofs are about, `NetGenEq.lean`) agrees with
    torch_ops and torch autograd SGD in float64: outputs, scores, attention weights and the gradient at the attention
    probabilities along T steps."""
    # the Float network is the un-memoised generic definition (closures over closures), so its cost grows like n^7
    S, n, T, eta = 2, 3, 1, 0.35
    g = torch.Generator().manual_seed(31)
    H = torch.randn(S, n, generator=g, dtype=D)
    W = [torch.randn(n, n, generator=g, dtype=D) for _ in range(4)]
    v = torch.randn(n, generator=g, dtype=D)
    y = torch.randn(S, generator=g, dtype=D)
    ref = _torch_reference(H, W, v, y, eta, T)
    tokens = [str(S), str(n), str(T), *floats(eta), *floats(y), *floats(H), *[t for w in W for t in floats(w)],
              *floats(v)]
    proc = subprocess.run([str(build_exe("attnnetcheck"))], input=" ".join(tokens) + "\n", capture_output=True,
                          text=True, encoding="utf-8", timeout=600)
    assert proc.returncode == 0, failure(proc)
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


# ---- round 6: the second step, unit-scaled scores, Adam -------------------------------------------------------------

def test_step2_closed_form():
    """`attention_step2_closed_form`: f_1, dP_1 and score_2 of the limit calculus against the NETSOR-plus limit (Monte Carlo
    of the limit row map) and finite width; the first-step quantities dP_0, score_1 vanish."""
    from experiments.attn_step2 import closed_form, finite_width, limit_mc
    y0, y1 = 0.7, -0.4
    for eta in (0.5, 1.0):
        cf = closed_form(eta, [y0, y1])
        # the closed form of the Lean file: score_2(1, 0) = (3 eta^2 / 2) y_0 [(1 - 3 eta / 2) y_1 - (3 eta / 2) y_0]
        lean = 1.5 * eta ** 2 * y0 * ((1 - 1.5 * eta) * y1 - 1.5 * eta * y0)
        assert abs(cf["score2"][1, 0] - lean) < 1e-12 and abs(cf["score2"][1, 1] + lean) < 1e-12
        assert np.all(cf["score2"][0] == 0)
        lim = limit_mc(eta, [y0, y1], samples=40_000, seed=0)
        assert np.abs(lim["dP0"]).max() < 0.02 and np.abs(lim["score1"]).max() < 0.02
        assert np.allclose(lim["f1"], cf["f1"], atol=0.03), (lim["f1"], cf["f1"])
        assert np.allclose(lim["dP1"], cf["dP1"], atol=0.05), (lim["dP1"], cf["dP1"])
        assert abs(lim["score2"][1, 0] - lean) < 0.03 + 0.06 * abs(lean), (lim["score2"], lean)
        vals = [finite_width(eta, y0, y1, 2048, s)["score2"][1, 0] for s in range(3)]
        assert abs(np.mean(vals) - lean) < 0.08 + 0.1 * abs(lean), (vals, lean)
    # the step-2 score is nonzero where the Lean theorem says so, and zero on its exceptional set
    assert abs(closed_form(0.5, [1.0, 1.0])["score2"][1, 0]) > 0.1
    assert abs(closed_form(1 / 3, [1.0, 1.0])["score2"][1, 0]) < 1e-12     # (1 - 3 eta / 2) y_1 = (3 eta / 2) y_0


def test_step2_general_s_closed_form():
    """The general-S formula agrees with Monte Carlo of the actual limit row map."""
    from experiments.attn_step2 import closed_form, limit_mc
    y = np.ones(3)
    exact = closed_form(0.5, y)
    runs = [limit_mc(0.5, y, samples=10_000, seed=seed) for seed in range(8)]

    def assert_with_mc_error(field, expected):
        estimates = np.stack([run[field] for run in runs])
        mean = estimates.mean(axis=0)
        standard_error = estimates.std(axis=0, ddof=1) / math.sqrt(len(estimates))
        tolerance = 6 * standard_error + 0.003 * (1 + np.abs(expected))
        assert np.all(np.abs(mean - expected) < tolerance), (field, mean, expected, standard_error)

    for field in ("f1", "dP1", "score2"):
        assert_with_mc_error(field, exact[field])

    # Both rows exist only when S > 2; zeroing either must be visible above Monte Carlo uncertainty.
    for field in ("dP1", "score2"):
        corrupted = exact[field].copy()
        corrupted[2] = 0
        with pytest.raises(AssertionError):
            assert_with_mc_error(field, corrupted)


def test_step2_finite_width_bias_is_order_one_over_n():
    """The 9-15% gap of `experiments/attn_step2.py` (3 seeds) is sampling noise: the per-seed standard deviation of
    score_2(1, 0) is ~5 / sqrt(n) (eta = 1), so three seeds at n = 4096 have a standard error of ~0.04. The mean over many
    seeds is the closed form up to an O(1/n) correction: measured (experiments/attn_step2_gap.py, 3000 seeds per width,
    32..256) bias = +(3.1 +- 0.4) / n at eta = 1, which the step-0 output f_0 - y (the limit takes f_0 = 0) causes, and
    no significant bias at n >= 512 (200 seeds, 4096 and 8192 included). Here: n = 128 and 256, 600 seeds each."""
    from experiments.attn_step2_gap import closed_form, step2_score
    cf = closed_form(1.0)["score2"]
    means, sds, ses = [], [], []
    for n in (128, 256):
        vals = np.array([step2_score(n, 1000 + s, 1.0) for s in range(600)])
        means.append(vals.mean())
        sds.append(vals.std(ddof=1))
        ses.append(vals.std(ddof=1) / math.sqrt(len(vals)))
        # the mean is the closed form up to the O(1/n) finite-width term (measured coefficient 3.1; allow twice that)
        assert abs(vals.mean() - cf) < 3 * ses[-1] + 6.0 / n, (n, vals.mean(), cf, ses[-1])
    # far below the gap of experiments/attn_step2.py (0.08-0.13) at either width, and pooled
    assert abs(means[1] - cf) < 0.05 and abs(means[0] - cf) < 0.07, (means, cf)
    w = 1.0 / np.square(ses)
    assert abs(np.dot(w, np.array(means) - cf) / w.sum()) < 0.04
    # the fluctuation, not the bias, is what 3 seeds see: sd ~ n^(-1/2), with sd sqrt(n) ~ 5
    assert 1.2 < sds[0] / sds[1] < 1.7, sds
    assert all(4.0 < sd * math.sqrt(n) < 6.5 for sd, n in zip(sds, (128, 256))), sds


def test_unit_gauge_step2():
    """The `unit_scores` puzzle in the Lean network: with unit-scaled scores (multiplier 1/sqrt n) and the compensated lr
    on W_Q, W_K (eta instead of eta n: abc-symmetry m_u^2 lr_u = m^2 lr) the change of the scores at step 2 is the same
    Theta(1) formula with the init P = softmax(s_0), predicted per seed from the measured P; the scores do not move at
    step 1; and with the muP lr on W_Q, W_K they move much more (no compensation)."""
    from experiments.attn_unit_scores import predict, run
    y = np.array([0.7, -0.4])
    eta = 0.5
    errs, scale = [], []
    for seed in range(3):
        out = run(1024, eta, y, seed, 1.0)
        s0, P0, _ = out[0]
        assert np.abs(out[1][0] - s0).max() < 0.02                           # no first-step change
        pred = predict(P0, eta, y)["score2"][1, 0]
        meas = (out[2][0] - s0)[1, 0]
        errs.append(abs(meas - pred))
        scale.append(abs(pred))
    assert max(errs) < 0.03, (errs, scale)
    assert max(scale) > 0.05
    naive = [abs((run(256, eta, y, seed, 256.0)[2][0] - run(256, eta, y, seed, 256.0)[0][0])[1, 0]) for seed in range(2)]
    assert min(naive) > 5 * max(scale), (naive, scale)


def test_adam_first_step_algebra():
    """`attention_adam_first_step`: the executed Adam recursion at count 1 is g / (|g| + eps), the sign for eps = 0 (scale
    invariant), at most |g| / eps for eps > 0; a rank-one gradient a b_j moves sum_j u_j b_j by sign(a) sum |b_j|."""
    rng = np.random.default_rng(0)
    b1, b2, damped = 0.9, 0.99, 0.5

    def adam1(g, eps):
        m = (1 - b1) * g / (1 - b1)
        v = (1 - b2) * g * g / (1 - b2)
        return m / (np.sqrt(v) + eps)

    for g in rng.standard_normal(20) * 10.0 ** rng.integers(-8, 3, 20):
        for eps in (0.0, 1e-3, 1.0):
            assert abs(adam1(g, eps) - g / (abs(g) + eps)) < 1e-12 * max(1.0, abs(g))
        assert abs(adam1(g, 0.0) - np.sign(g)) < 1e-12 and abs(adam1(10 * g, 0.0) - adam1(g, 0.0)) < 1e-12
        assert abs(adam1(g, damped)) <= abs(g) / damped    # |g| / (|g| + eps) < |g| / eps, by far more than round-off
    b = rng.standard_normal(500)
    for a in (1e-9, -1e-4, 3.0):
        coherent = float((adam1(a * b, 0.0) * b).sum())
        assert abs(coherent - np.sign(a) * np.abs(b).sum()) < 1e-6
        assert abs(float((adam1(a * b, 1.0) * b).sum())) <= abs(a) * float((b ** 2).sum()) + 1e-12
    # the shipped optimizer's first step is the same function
    gt = torch.tensor(rng.standard_normal(50) * 10.0 ** rng.integers(-6, 2, 50), dtype=D)
    for eps in (0.0, 1e-3, 1.0):
        u = Elementwise().execute(gt.clone(), {}, 1, (b1, b2), eps)
        assert torch.allclose(u, gt / (gt.abs() + eps), rtol=1e-10, atol=1e-14)


def test_step2_limit_claim_states_executable_gram_contract():
    identity = " ".join(ATTENTION_STEP2_LIMIT_GENERAL.lean_identity.split())
    assert identity.startswith("(∀ {S : ℕ} (η : ℝ) (y : Fin S → ℝ),")    # any S, any target: no pivot hypothesis
    contract = (
        "∀ e : Programs.AttnNet.Ch.GramQuery S S, Programs.AttnNet.Ch.GT Programs.AttnNet.Ch.xI η y "
        "(Programs.AttnNet.Ch.queryTags e).1 (Programs.AttnNet.Ch.queryTags e).2 "
        "= Programs.AttnNet.Ch.gramEntry η y Programs.AttnNet.Step2G.δ e"
    )
    assert contract in identity
    tokens = " ".join(ATTENTION_STEP2_TOKENS.lean_identity.split())
    assert tokens.startswith("(∀ {S d : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (y : Fin S → ℝ),")   # no hypothesis on x, y
    assert "≠" not in tokens and "δ" not in tokens
    for needle in ("Programs.AttnNet.Ch.gramEntry η y (Programs.AttnNet.Gx x) e",
                   "Programs.AttnNet.Step2G.f1 (Programs.AttnNet.Gx x)", "Programs.AttnNet.Step2G.dP1 (Programs.AttnNet.Gx x)",
                   "Programs.AttnNet.Step2G.score2 (Programs.AttnNet.Gx x)", "Programs.AttnNet.nSc",
                   "Programs.AttnNet.Step2G.xRep", "= 1 / 3", "= -1 / 3", "(1 / 3))"):
        assert needle in tokens, needle
    for needle in ("ANY frozen inputs", "repeated tokens", "no finite-width rate", "one head", "frozen embeddings"):
        assert needle in ATTENTION_STEP2_TOKENS.statement, needle


def test_adam_first_step_regimes():
    """`attention_adam_first_step` on the Lean network (S = 2, scores factor 1/n, engine gauge, Adam (0.9, 0.99)):
    the scores' change at step 1 is Theta(eta) at every width for sign-like Adam (eps0 = 1e-12: attention does NOT learn one
    step late) and decays like n^(-1/2) once eps is above the fluctuation of the zero-limit gradient (eps0 = 10)."""
    from experiments.attn_adam_limit import adam_run
    y, eta = [0.7, -0.4], 0.5

    def step1(n, eps0):
        vals = []
        for seed in range(3):
            out = adam_run(n, eps0, eta, y, seed, steps=1)
            vals.append(abs(out[1][0][1, 0] - out[0][0][1, 0]))
        return float(np.mean(vals))

    sign_small, sign_large = step1(64, 1e-12), step1(1024, 1e-12)
    assert sign_small > 0.2 and sign_large > 0.2 and 0.7 < sign_large / sign_small < 1.4, (sign_small, sign_large)
    eps_small, eps_large = step1(64, 10.0), step1(1024, 10.0)
    assert eps_large < 0.01 and eps_large < 0.75 * eps_small, (eps_small, eps_large)       # vanishing, decaying with n
    assert eps_large < 0.05 * sign_large                                                  # far below the sign regime


def _exact(eta, y, x=None):
    """The exact limit row map (`_limit_exact`) of the program with frozen tokens x (default: orthonormal, d = S),
    T = 2: the limit moments by tag and the Gram of two tags' G-vars."""
    S = len(y)
    x = np.eye(S) if x is None else x
    ap = AttnProgram(S, x.shape[1], 2, x, eta, np.asarray(y, dtype=float))
    z, m = _limit_exact(ap.prog())
    return (lambda tag: m[ap.idx[tag]]), (lambda a, b: (z[ap.idx[a]] * z[ap.idx[b]]).mean())


def test_rowmap_oracle_gram_table_and_step2():
    """The exact limit row map (every G-var a linear form in the Gaussian row) gives the closed form and the Gram table
    that the Lean proof of `attention_step2_limit` establishes (round 7, T14 A)."""
    pm = np.array([[1.0, 0.0], [0.5, 0.5]])
    mm = pm @ pm.T
    for eta, y in ((0.37, (0.8, -0.55)), (0.5, (1.0, 1.0)), (1.0, (0.7, -0.4))):
        m, gt = _exact(eta, y)
        cf = 1.5 * eta ** 2 * y[0] * ((1 - 1.5 * eta) * y[1] - 1.5 * eta * y[0])
        assert abs(m(("sc", 2, 1, 0)) - cf) < 1e-12 and abs(m(("sc", 2, 1, 1)) + cf) < 1e-12
        assert abs(m(("sc", 2, 0, 0))) < 1e-12 and abs(m(("sc", 2, 0, 1))) < 1e-12
        dl0 = [m(("fm", 0, p)) - y[p] for p in range(2)]
        dl1 = [m(("fm", 1, p)) - y[p] for p in range(2)]
        for p in range(2):
            assert abs(m(("fm", 0, p))) < 1e-12 and abs(gt(("rd",), ("fo", 0, p))) < 1e-12
            assert abs(gt(("rd",), ("fo", 1, p)) + eta * sum(mm[p, q] * dl0[q] for q in range(2))) < 1e-12
            for q in range(2):
                assert abs(gt(("fo", 0, q), ("fo", 1, p)) - mm[q, p]) < 1e-12
                assert abs(gt(("bo", 0, p), ("fv", q))) < 1e-12
                assert abs(gt(("bo", 1, p), ("fv", q))
                           + eta * dl1[p] * sum(dl0[r] * pm[r, q] for r in range(2))) < 1e-12
                assert abs(gt(("bo", 1, p), ("bo", 0, q)) - dl0[q] * dl1[p]) < 1e-12


def step2_g_mirror(eta, y, G, kf=3):
    """Python mirror of `Programs.AttnNet.Step2G` at the token Gram G: P, M_G = P G P^T, c_0, g, f_1, c_1, dP_1, score_2.
    kf is the step-1 output coefficient (3 in `Step2G.f1`)."""
    y = np.asarray(y, dtype=float)
    S = len(y)
    P = np.tril(np.ones((S, S))) / np.arange(1, S + 1)[:, None]
    MG = P @ G @ P.T
    c0 = -y
    g = P.T @ c0
    f1 = -kf * eta * (MG.T @ c0)
    c1 = f1 - y
    dP1 = -3 * eta * np.outer(c1, G @ g)
    dS1 = P * (dP1 - (dP1 * P).sum(1, keepdims=True))
    return dict(P=P, MG=MG, c0=c0, g=g, f1=f1, c1=c1, dP1=dP1, score2=-2 * eta * G @ dS1 @ G)


def gram_entry_mirror(eta, y, x, family, p, q, kf=3):  # keep in sync with `Chain.gramEntry`
    """Python mirror of `Programs.AttnNet.Ch.gramEntry` (Chain.lean) at the token Gram G = x x^T, returning the
    (tag, tag) pair of `queryTags` and the entry (`emb` is indexed by the embedding columns)."""
    G = x @ x.T
    cf = step2_g_mirror(eta, y, G, kf)
    S = len(y)
    return {
        "emb": lambda: ((("emb", p), ("emb", q)), float(p == q)),
        "rd": lambda: ((("rd",), ("rd",)), 1.0),
        "qq": lambda: ((("fq", p), ("fq", q)), G[p, q]),
        "kk": lambda: ((("fk", p), ("fk", q)), G[p, q]),
        "vv": lambda: ((("fv", p), ("fv", q)), G[p, q]),
        "qk": lambda: ((("fq", p), ("fk", q)), 0.0),
        "rf0": lambda: ((("rd",), ("fo", 0, p)), 0.0),
        "b0v": lambda: ((("bo", 0, p), ("fv", q)), 0.0),
        "rf1": lambda: ((("rd",), ("fo", 1, p)), -eta * sum(cf["MG"][r, p] * cf["c0"][r] for r in range(S))),
        "f0f1": lambda: ((("fo", 0, p), ("fo", 1, q)), cf["MG"][p, q]),
        "b1v": lambda: ((("bo", 1, p), ("fv", q)), -eta * cf["c1"][p] * (G @ cf["g"])[q]),
        "b1b0": lambda: ((("bo", 1, p), ("bo", 0, q)), cf["c0"][q] * cf["c1"][p]),
    }[family]()


def test_rowmap_oracle_matches_gram_entry_mirror():
    """Every `GramQuery` family of `Chain.gramEntry` (mirrored in Python) equals the Gram of the oracle's limit row map,
    for orthonormal, repeated one-hot and generic real tokens, including targets whose leading entries vanish and the
    zero target (`attention_step2_tokens` has no hypothesis on x or y: zero pivots are allowed)."""
    families = ("emb", "rd", "qq", "kk", "vv", "qk", "rf0", "b0v", "rf1", "f0f1", "b1v", "b1b0")
    rng = np.random.default_rng(0)

    def mismatches(kf, eta, y, x):
        _, gt = _exact(eta, y, x)
        bad = []
        for family in families:
            n = x.shape[1] if family == "emb" else len(y)
            for p in range(n):
                for q in range(n):
                    (a, b), expected = gram_entry_mirror(eta, y, x, family, p, q, kf)
                    if abs(gt(a, b) - expected) > 1e-12:
                        bad.append((family, p, q))
        return bad

    for eta, y, x in ((0.37, (0.8, -0.55), None), (1.0, (0.7, -0.4), None), (0.5, (0.0, 0.9), None),
                      (0.5, (1.0, 1.0, 1.0), None), (0.37, (0.0, 0.0, -0.6), None), (1.0, (0.3, -0.8, 0.5), None),
                      (0.5, (0.0, 0.0, 0.0), None), (0.37, (0.8, -0.55, 0.3), np.eye(2)[[0, 1, 0]]),
                      (0.5, (1.0, 0.0, 0.0), np.eye(2)[[0, 0, 1]]), (0.4, (0.3, 0.5, -0.2), rng.normal(size=(3, 2))),
                      (0.6, (0.1, -0.7), rng.normal(size=(2, 4)))):
        x = np.eye(len(y)) if x is None else x
        assert mismatches(3, eta, y, x) == [], (eta, y, x)
    # the check can fail: a mirror with the wrong step-1 coefficient (-2 eta M c instead of -3 eta M c) is caught
    assert mismatches(2, 1.0, (0.3, -0.8, 0.5), np.eye(3))


def test_step2_tokens_oracle():
    """`attention_step2_tokens`: for repeated one-hot, d > S, d < S and generic real token matrices the exact limit row
    map has f_1, dP_1 and score_2 of `Step2G` at the token Gram G = x x^T; the repeated-token witness (tokens (0, 0, 1),
    eta = 1/2, y = e_0) is 1/3 on the last position and -1/3 on both positions of the repeated token. The
    orthonormal-token closed form (G = I) is caught on repeated tokens."""
    rng = np.random.default_rng(1)
    cases = ((0.37, (0.8, -0.55, 0.3), np.eye(2)[[0, 1, 0]]), (0.5, (1.0, 0.0, 0.0), np.eye(2)[[0, 0, 1]]),
             (0.4, (0.3, 0.5, -0.2), rng.normal(size=(3, 2))), (0.6, (0.1, -0.7), rng.normal(size=(2, 4))),
             (0.5, (0.0, 0.0, 0.0), np.eye(1)[[0, 0, 0]]))
    for eta, y, x in cases:
        m, _ = _exact(eta, y, x)
        cf = step2_g_mirror(eta, y, x @ x.T)
        S = len(y)
        err = [abs(m(("fm", 1, p)) - cf["f1"][p]) for p in range(S)]
        err += [abs(m((fam, t, p, q)) - cf[key][p, q]) for p in range(S) for q in range(S)
                for fam, t, key in (("dp", 1, "dP1"), ("sc", 2, "score2"))]
        assert max(err) < 1e-10, (y, x)
    m, _ = _exact(0.5, (1.0, 0.0, 0.0), np.eye(2)[[0, 0, 1]])
    assert abs(m(("sc", 2, 2, 2)) - 1 / 3) < 1e-12 and abs(m(("sc", 2, 2, 0)) + 1 / 3) < 1e-12
    assert abs(m(("sc", 2, 2, 1)) + 1 / 3) < 1e-12
    assert abs(m(("sc", 2, 2, 2)) - step2_g_mirror(0.5, (1.0, 0.0, 0.0), np.eye(3))["score2"][2, 2]) > 1e-2


def test_rowmap_oracle_step2_witness_at_position_two():
    """The witness of `attention_step2_limit_general` (eta = 1/2, y = e_0): the oracle's limit score_2(2, 1) is 1/12 for
    S = 3, 4 (independent of S), and the closed form agrees."""
    from experiments.attn_step2 import closed_form
    for S in (3, 4):
        y = [1.0] + [0.0] * (S - 1)
        m, _ = _exact(0.5, y)
        assert abs(m(("sc", 2, 2, 1)) - 1 / 12) < 1e-12, (S, m(("sc", 2, 2, 1)))
        assert abs(closed_form(0.5, np.array(y))["score2"][2, 1] - 1 / 12) < 1e-12


def test_round6_claims_say_what_they_do_not_prove():
    from tensor_engine.claims import attention_limit
    assert set(attention_limit.CLAIMS) >= {ATTENTION_STEP2_CLOSED_FORM, ATTENTION_ADAM_FIRST_STEP}
    # round 7 (T14 A): the closed form is only the polynomial algebra; that it is the limit moment is its own claim
    assert ATTENTION_STEP2_LIMIT in attention_limit.CLAIMS
    assert "only" in ATTENTION_STEP2_CLOSED_FORM.statement and "attention_step2_limit" in ATTENTION_STEP2_CLOSED_FORM.statement
    for needle in ("y_0 != 0", "converges in probability", "no finite-width rate"):
        assert needle in ATTENTION_STEP2_LIMIT.statement, needle
    assert "attnMomStar" in ATTENTION_STEP2_LIMIT.lean_identity and "-3 / 16" in ATTENTION_STEP2_LIMIT.lean_identity
    # the general-S claim: any target (no pivot), the executed score, and a witness at position 2
    assert ATTENTION_STEP2_LIMIT_GENERAL in attention_limit.CLAIMS
    general = " ".join(ATTENTION_STEP2_LIMIT_GENERAL.lean_identity.split())
    assert general.startswith("(∀ {S : ℕ} (η : ℝ) (y : Fin S → ℝ), (∀ e")       # no hypothesis on y before the table
    assert "≠ 0 →" not in general.split("(∀ p q : Fin S, η ≠ 0")[0]             # the only premises are the nonzero ones
    for needle in ("Programs.AttnNet.nSc", "Programs.AttnNet.exSt", "Programs.CvP", "3 ≤ S", "⟨2, hS⟩", "= 1 / 12",
                   "(1 / 12))"):
        assert needle in general, needle
    for needle in ("no pivot hypothesis", "converges in probability", "no finite-width rate"):
        assert needle in ATTENTION_STEP2_LIMIT_GENERAL.statement, needle
    assert "does not extend" in ATTENTION_ADAM_FIRST_STEP.statement
    for c in (ATTENTION_STEP2_CLOSED_FORM, ATTENTION_ADAM_FIRST_STEP):
        assert c.terms == () and c.lean_identity.strip()
