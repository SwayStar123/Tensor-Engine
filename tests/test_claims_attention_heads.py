"""Area AttentionHeads (tensor_engine/claims/attention_heads.py): multi-head causal attention with a TRAINED one-hot
embedding as a NETSOR⊤+ program, at initialisation and along T muP SGD steps.

Network (float64): H heads (head_dim = n), inputs x_p = e_(tok p) (one-hot over the vocabulary d, tokens may repeat), a
trained embedding E (n x d, init iid N(0, 1), H_p = E x_p), per head W_Q^h, W_K^h, W_V^h (n x n iid N(0, 1), multiplier
1/√n), scores `contract(Q, K, factor = 1/n)`, per-head `causal_softmax` and `attend`, output projection W_O (n x (H n))
acting on the concatenation of the heads (blocks W_O^h, multiplier 1/√n), readout f_p = <v, Y_p>/n, loss
Σ_p (f_p − y_p)²/2, SGD with learning rate η n on every weight (E included).
  * `test_program_is_sgd`: the Python transcription of the Lean program (`Programs.Heads`: tags, numbering by rank, forms
    `hfF`, `zF`, ..., `gHF`, `sdF`, `attnSpec`) run at width n gives, at every step t <= T, exactly the executed
    network's outputs, per-head scores, attention weights, gradients at the attention probabilities (autograd) and the
    Gram of the trained embedding outputs (`heads_t_steps_executed`), in both gauges (the Lean one and the engine's);
  * `test_weights_have_outer_product_form`: after the steps every weight (E, W_Q^h, W_K^h, W_V^h, W_O^h, v) is the
    program's outer-product form `Programs.Heads.Inv`; the embedding column of a token moves by the sum over the
    positions holding it, an unseen token's column does not move (`heads_onehot_embedding`);
  * `test_engine_rules`: the engine's derived muP SGD rules for this architecture (embedding init 1 / lr n, W_q/k/v/o
    init n^-1/2 / lr 1, readout init 1/n / lr 1/n, scores 1/n) and the embedding's one-hot input geometry;
  * `test_limit_numeric`: the executed moments approach the limit row map (Monte Carlo) with shrinking errors;
  * `test_init_scores_vanish`: at init every head's limit scores are 0 and its attention uniform (`heads_init_uniform`);
    `test_first_step_shrinks`: the executed dP_0 and the executed scores after ONE step shrink with the width (the proved
    `heads_first_step_attention`); `test_scores_delayed`: numerically the limit scores are nonzero from the second step (closed form:
    `heads_step2_limit`, `test_step2_closed_form_oracle`).
"""
from __future__ import annotations


from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.primitives.attend import attend

import math

import numpy as np
import pytest
import torch

from tensor_engine import SGD, Mono, derive_for, parameterize, torch_ops
from tensor_engine.claims import (HEADS_BACKWARD_IS_GRADIENT, HEADS_FIRST_STEP_ATTENTION, HEADS_INIT_UNIFORM,
                                  HEADS_LIMIT, HEADS_MERGE_PROJECTION, HEADS_ONEHOT_EMBEDDING, HEADS_STEP2_LIMIT,
                                  HEADS_STEP2_TOKENS, HEADS_T_STEPS_EXECUTED, HEADS_T_STEPS_LIMIT)
from tensor_engine.graph import Graph
from tensor_engine.param_geometry import param_geometry

from tests import bands

from .tp_helpers import _limit_exact, _limit_m, _moment

pytestmark = [pytest.mark.usefixtures("one_thread"), pytest.mark.on_change("tensor_engine/claims/attention_heads.py",
                                                                           "tensor_engine/torch_ops.py",
                                                                           "tensor_engine/torch_optim.py",
                                                                           "tensor_engine/calculus.py",
                                                                           "tensor_engine/tp/")]
D = torch.float64
ETA = 0.4

FAMILIES = ("emb", "rd", "fz", "gh", "sc", "aa", "fo", "fm", "yy", "bo", "dp", "bz", "zz")
OFFSET = {"fz": 1, "gh": 2, "sc": 3, "aa": 4, "fo": 5, "fm": 6, "yy": 7, "bo": 8, "dp": 9, "bz": 10, "zz": 11}


class HeadsProgram:
    """Python transcription of `Programs.Heads` (Tags.lean, Forms.lean): the tags, their rank, the forms of each block (a
    form is a dict tag -> coefficient on that tag's G-var, coefficients are functions of the moments hosted at earlier
    tags), the input forms and the moment forms of the instructions. Tags whose moment is identically 0 in Lean (`gh`,
    `aa`, `yy`, `zz` with r >= t) are omitted (their G-vars are never read). Tie-breaking inside a rank differs from the
    Lean enumeration, which does not matter: nothing reads a tag of equal rank. One program per run (caches forms)."""

    def __init__(self, H, S, d, T, x, eta, y):
        self.H, self.S, self.d, self.T, self.x, self.eta, self.y = H, S, d, T, x, eta, y
        self.gx = x @ x.T
        tags = [("emb", c) for c in range(d)] + [("rd",)]
        for t in range(T + 1):
            for h in range(H):
                for p in range(S):
                    tags += [("fz", k, h, t, p) for k in range(3)] + [("fo", h, t, p), ("bo", h, t, p)]
                    tags += [("sc", h, t, p, q) for q in range(S)] + [("dp", h, t, p, q) for q in range(S)]
                    tags += [("bz", k, h, t, p) for k in range(3)]
                    for r in range(t):
                        for pp in range(S):
                            tags += [("aa", h, t, r, pp, p)] + [("zz", k, h, t, r, pp, p) for k in range(3)]
            for p in range(S):
                tags.append(("fm", t, p))
                for r in range(t):
                    for pp in range(S):
                        tags += [("gh", t, r, pp, p), ("yy", t, r, pp, p)]
        self.tags = sorted(tags, key=lambda a: (self.rank(a), FAMILIES.index(a[0]), a))
        self.idx = {a: i for i, a in enumerate(self.tags)}
        self.K = len(self.tags)
        self._cache: dict = {}
        self.m: list = []

    @staticmethod
    def rank(a) -> int:
        fam = a[0]
        if fam in ("emb", "rd"):
            return 0
        t = a[3] if fam in ("fz", "bz") else a[2] if fam in ("sc", "aa", "fo", "bo", "dp") else a[1]
        if fam == "zz":
            t = a[3]
        return 16 * (t + 1) + OFFSET[fam]

    # ---- layout of the executed program (`attnUse`, matrix numbering `wi k h = h + H k`)
    def mat_tr(self):
        H = self.H
        mat, tr = [], []
        for k_, a in enumerate(self.tags):
            fam = a[0]
            if fam in ("fz", "bz"):
                mat.append(a[2] + H * a[1])
                tr.append(fam == "bz")
            elif fam in ("fo", "bo"):
                mat.append(a[1] + 3 * H)
                tr.append(fam == "bo")
            else:
                mat.append(4 * H + k_)
                tr.append(False)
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

    def h0(self, p):
        out: dict = {}
        for c in range(self.d):
            if self.x[p][c] != 0.0:
                out[("emb", c)] = float(self.x[p][c])
        return out

    def pw(self, h, t, p):
        s = np.array([self.mom(("sc", h, t, p, j)) if j <= p else -np.inf for j in range(self.S)])
        e = np.exp(s - s[: p + 1].max())
        return e / e.sum()

    def dS(self, h, t, p):
        P = self.pw(h, t, p)
        dP = np.array([self.mom(("dp", h, t, p, j)) for j in range(self.S)])
        return P * (dP - (dP * P).sum())

    def Hf(self, t, p):
        def build():
            out = self.h0(p)
            for r in range(t):
                for pp in range(self.S):
                    out = self._add(out, self.gH(r, pp), -self.eta * float(self.gx[p][pp]))
            return out
        return self._memo(("Hf", t, p), build)

    def Z(self, k, h, t, p):
        def build():
            out = {("fz", k, h, t, p): 1.0}
            for r in range(t):
                for pp in range(self.S):
                    out = self._add(out, self.gZ(k, h, r, pp), -self.eta * self.mom(("gh", t, r, pp, p)))
            return out
        return self._memo(("Z", k, h, t, p), build)

    def A(self, h, t, p):
        def build():
            P = self.pw(h, t, p)
            out: dict = {}
            for q in range(self.S):
                out = self._add(out, self.Z(2, h, t, q), float(P[q]))
            return out
        return self._memo(("A", h, t, p), build)

    def Y(self, h, t, p):
        def build():
            out = {("fo", h, t, p): 1.0}
            for r in range(t):
                for pp in range(self.S):
                    out = self._add(out, self.gy(r, pp), -self.eta * self.mom(("aa", h, t, r, pp, p)))
            return out
        return self._memo(("Y", h, t, p), build)

    def Ytot(self, t, p):
        out: dict = {}
        for h in range(self.H):
            out = self._add(out, self.Y(h, t, p))
        return out

    def dl(self, p, f):
        return f - self.y[p]

    def v(self, t):
        def build():
            out = {("rd",): 1.0}
            for r in range(t):
                for pp in range(self.S):
                    out = self._add(out, self.Ytot(r, pp), -self.eta * self.dl(pp, self.mom(("fm", r, pp))))
            return out
        return self._memo(("v", t), build)

    def gy(self, t, p):
        return self._memo(("gy", t, p), lambda: {k: self.dl(p, self.mom(("fm", t, p))) * c
                                                 for k, c in self.v(t).items()})

    def gA(self, h, t, p):
        def build():
            out = {("bo", h, t, p): 1.0}
            for r in range(t):
                for pp in range(self.S):
                    out = self._add(out, self.A(h, r, pp), -self.eta * self.mom(("yy", t, r, pp, p)))
            return out
        return self._memo(("gA", h, t, p), build)

    def gZ(self, k, h, t, p):
        def build():
            out: dict = {}
            if k == 0:
                dS = self.dS(h, t, p)
                for q in range(self.S):
                    out = self._add(out, self.Z(1, h, t, q), float(dS[q]))
            elif k == 1:
                for pp in range(self.S):
                    out = self._add(out, self.Z(0, h, t, pp), float(self.dS(h, t, pp)[p]))
            else:
                for pp in range(self.S):
                    out = self._add(out, self.gA(h, t, pp), float(self.pw(h, t, pp)[p]))
            return out
        return self._memo(("gZ", k, h, t, p), build)

    def gH(self, t, p):
        def build():
            out: dict = {}
            for h in range(self.H):
                for k in range(3):
                    out = self._add(out, {("bz", k, h, t, p): 1.0})
                    for r in range(t):
                        for pp in range(self.S):
                            out = self._add(out, self.Hf(r, pp), -self.eta * self.mom(("zz", k, h, t, r, pp, p)))
            return out
        return self._memo(("gH", t, p), build)

    # ---- the program in the format of tests/tp_helpers (`_limit_m`, `_moment`)
    def ev(self, form, g, lib=torch):
        out = 0.0 * g[0]
        for tag, c in form.items():
            if c != 0.0:
                out = out + c * g[self.idx[tag]]
        return out

    def inputs(self, g, m, k, n, lib):
        self.m = m
        a = self.tags[k]
        fam = a[0]
        if fam == "fz":
            return self.ev(self.Hf(a[3], a[4]), g, lib)
        if fam == "fo":
            return self.ev(self.A(a[1], a[2], a[3]), g, lib)
        if fam == "bo":
            return self.ev(self.gy(a[2], a[3]), g, lib)
        if fam == "bz":
            return self.ev(self.gZ(a[1], a[2], a[3], a[4]), g, lib)
        return torch.ones(n, dtype=D) if lib is torch else np.ones(n)

    def moments(self, g, m, b, lib):
        self.m = m
        if b >= self.K:
            return None
        a = self.tags[b]
        fam = a[0]
        ev = lambda f: self.ev(f, g, lib)                                    # noqa: E731
        if fam == "gh":
            return ev(self.Hf(a[2], a[3])) * ev(self.Hf(a[1], a[4]))
        if fam == "sc":
            return ev(self.Z(0, a[1], a[2], a[3])) * ev(self.Z(1, a[1], a[2], a[4]))
        if fam == "aa":
            return ev(self.A(a[1], a[3], a[4])) * ev(self.A(a[1], a[2], a[5]))
        if fam == "fm":
            return ev(self.v(a[1])) * ev(self.Ytot(a[1], a[2]))
        if fam == "yy":
            return ev(self.gy(a[2], a[3])) * ev(self.gy(a[1], a[4]))
        if fam == "dp":
            return ev(self.gA(a[1], a[2], a[3])) * ev(self.Z(2, a[1], a[2], a[4]))
        if fam == "zz":
            return ev(self.gZ(a[1], a[2], a[4], a[5])) * ev(self.gZ(a[1], a[2], a[3], a[6]))
        return None

    def prog(self):
        mat, tr = self.mat_tr()
        return mat, tr, (1.0,) * self.K, self.inputs, self.moments


def _setup(S, d, T, seed=0, tok=None):
    gen = torch.Generator().manual_seed(seed)
    tok = list(tok) if tok is not None else [p % d for p in range(S)]
    x = np.eye(d)[tok]
    y = torch.randn(S, generator=gen, dtype=D).numpy()
    return x, y, tok


def _program_init(ap: HeadsProgram, n, gen):
    """Draw the shared matrices, then the initial G-vars in embedding and readout tag order."""
    Ws = [torch.randn(n, n, generator=gen, dtype=D) for _ in range(4 * ap.H)]
    ones = torch.ones(n, dtype=D)
    g = [torch_ops.linear(ones, torch.randn(n, n, generator=gen, dtype=D), 1, 1, factor=1 / math.sqrt(n))
         for _ in range(ap.d + 1)]
    return g, Ws


def _run_program(ap: HeadsProgram, n, gen):
    """The executed program at width n: the 4H shared matrices, the embedding and readout G-vars from fresh matrices with
    constant input (the other placeholders are never read, left at 0)."""
    mat, tr, sig, inputs, _ = prog = ap.prog()
    initial, Ws = _program_init(ap, n, gen)
    g, m = [], []
    for k in range(ap.K):
        m.append(_moment(prog, g, m, k, torch))
        fam = ap.tags[k][0]
        if fam in ("emb", "rd"):
            g.append(initial[k])
        elif mat[k] < 4 * ap.H:
            g.append(torch_ops.linear(sig[k] * inputs(g, m, k, n, torch), Ws[mat[k]], 1, 1, factor=1 / math.sqrt(n),
                                      transpose=tr[k]))
        else:
            g.append(torch.zeros(n, dtype=D))
    m.append(_moment(prog, g, m, ap.K, torch))
    return g, m, Ws


def _head_scores(Hs, Wq, Wk, wm, n):
    q, k = Hs @ Wq.T * wm, Hs @ Wk.T * wm
    return torch_ops.contract(q.unsqueeze(0), k.unsqueeze(0), 1, 1.0 / n)


def _train_torch(ap: HeadsProgram, g, Ws, gauge, n, *, scores_only=False):
    """Torch autograd SGD of the multi-head network from the program's arrays (weights iid N(0, 1), E included).
    gauge 'mult': multiplier 1/√n on the head matrices and the output projection, readout multiplier 1/n, lr η n on every
    weight (the Lean network). gauge 'engine': the engine's (W~ = W/√n with init n^-1/2 and lr η, v~ = v/n with init 1/n
    and lr η/n, the embedding unchanged: init 1 and lr η n). The output projection is ONE matrix n x (H n) acting on the
    concatenated heads (`mergeH`, `woCat`). Returns per step: f, per head scores / weights / dP, the embedding outputs H_t
    and, at the end, the trained parameters. With `scores_only`, return just the scores after the last update."""
    H, T = ap.H, ap.T
    E0 = torch.stack([g[ap.idx[("emb", c)]] for c in range(ap.d)], 1)               # n x d
    v0 = g[ap.idx[("rd",)]]
    X = torch.tensor(ap.x, dtype=D)
    y = torch.tensor(ap.y, dtype=D)
    if gauge == "mult":
        sw, sv, lrw, lrv = 1.0, 1.0, ETA * n, ETA * n
        wm, vm = 1 / math.sqrt(n), 1 / n
    else:
        sw, sv, lrw, lrv = 1 / math.sqrt(n), 1 / n, ETA, ETA / n
        wm, vm = 1.0, 1.0
    params = ([E0.clone().requires_grad_()] + [(w * sw).requires_grad_() for w in Ws[:3 * H]]
              + [torch.cat(Ws[3 * H:4 * H], dim=1).mul_(sw).requires_grad_(), (v0 * sv).requires_grad_()])
    lrs = [ETA * n] + [lrw] * (3 * H + 1) + [lrv]
    out = []
    for t in range(T + 1):
        E, WZ, WO, v = params[0], params[1:1 + 3 * H], params[1 + 3 * H], params[2 + 3 * H]
        final_scores_only = scores_only and t == T
        with torch.set_grad_enabled(not final_scores_only):
            Hs = X @ E.T                                                               # S x n
            scores = [_head_scores(Hs, WZ[h], WZ[H + h], wm, n) for h in range(H)]
        if final_scores_only:
            break
        Ps, As = [], []
        for h, sc in enumerate(scores):
            vv = Hs @ WZ[2 * H + h].T * wm
            P = causal_softmax(sc)
            P.retain_grad()
            As.append(attend(P, vv.unsqueeze(0))[0])
            Ps.append(P)
        Y = torch.cat(As, 1) @ WO.T * wm                                              # the concatenated heads
        f = (Y @ v) * vm
        loss = (0.5 * (f - y) ** 2).sum()
        grads = torch.autograd.grad(loss, params + Ps)
        if not scores_only:
            scs = [sc.detach()[0].clone() for sc in scores]
            out.append(dict(f=f.detach().clone(), sc=scs, P=[P.detach()[0].clone() for P in Ps],
                            dP=[gr[0].clone() for gr in grads[len(params):]], H=Hs.detach().clone()))
        if t < T:
            with torch.no_grad():
                for prm, gr, lr in zip(params, grads, lrs):
                    prm -= lr * gr
    if scores_only:
        return [sc[0] for sc in scores]
    final = dict(E=params[0].detach(), WZ=[[(params[1 + k * H + h] / sw).detach() for h in range(H)] for k in range(3)],
                 WO=(params[1 + 3 * H] / sw).detach(), v=(params[2 + 3 * H] / sv).detach())
    return out, final


def _engine_graph():
    g = Graph(seq=Mono.of(seq=1))
    vocab = g.dim("vocab")
    width = g.dim("d_model", width=1)
    head_dim = g.dim("head_dim", width=1)
    nheads = g.dim("heads")
    h = g.linear(g.input("tokens", vocab), width, "E")                              # one-hot input layer
    q, k, v = (g.linear(h, (nheads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (width,), "merge")
    y = g.linear(o, width, "W_o")
    g.loss(g.linear(y, g.dim("out"), "readout"), CROSS_ENTROPY)
    return g


ALL_CLAIMS = (HEADS_MERGE_PROJECTION, HEADS_T_STEPS_EXECUTED, HEADS_BACKWARD_IS_GRADIENT, HEADS_LIMIT,
              HEADS_T_STEPS_LIMIT, HEADS_INIT_UNIFORM, HEADS_FIRST_STEP_ATTENTION, HEADS_ONEHOT_EMBEDDING)


def test_claims_present_and_honest():
    for claim in ALL_CLAIMS:
        assert claim.terms == ()
        assert claim.lean_identity.strip().startswith("(") or claim.lean_identity.strip().startswith("∀")
        assert "sorry" not in claim.statement
    for claim in (HEADS_LIMIT, HEADS_T_STEPS_LIMIT, HEADS_INIT_UNIFORM, HEADS_FIRST_STEP_ATTENTION):
        assert "S → ∞" in claim.statement                                     # what is not covered is named
        assert "TRAINED" in claim.statement or "trained" in claim.statement
    assert "H → ∞" in HEADS_LIMIT.statement and "Adam" in HEADS_LIMIT.statement
    assert "only numerical" in HEADS_T_STEPS_LIMIT.statement                   # the delayed-attention finding
    assert "NOT covered" in HEADS_FIRST_STEP_ATTENTION.statement and "two or more steps" in HEADS_FIRST_STEP_ATTENTION.statement
    assert "one-hot" in HEADS_ONEHOT_EMBEDDING.statement.lower()
    assert "Programs.Heads.hdMomStar_sc_zero" in __import__("tensor_engine.claims.attention_heads",
                                                            fromlist=["x"]).EXTRA_THEOREMS
    # step 2: no hypothesis on the target, the executed scores, a witness for every H, and what is not covered
    step2 = " ".join(HEADS_STEP2_LIMIT.lean_identity.split())
    assert step2.startswith("(∀ {H S : ℕ} (η : ℝ) (y : Fin S → ℝ), (∀ (hd : Fin H)") and "≠" not in step2.split("1 ≤ H →")[0]
    for needle in ("Programs.Heads.nSc", "Programs.Heads.exSt", "Programs.CvP", "Step2H.score2 Programs.AttnNet.Step2G.δ",
                   "Step2H.Gam Programs.AttnNet.Step2G.δ", "Step2H.e0", "60 * H ^ 2 * η ^ 3 - 15 * H * η ^ 2 - 4", "1 ≤ H →",
                   "(H * (30 * H ^ 2 - 15 * H - 16) / 16 : ℝ) ≠ 0", "(H * (30 * H ^ 2 - 15 * H - 16) / 16))"):
        assert needle in step2, needle
    for needle in ("ANY target", "no finite-width rate", "G = delta case of `heads_step2_tokens`", "no Adam", "H -> inf"):
        assert needle in HEADS_STEP2_LIMIT.statement, needle
    # any token matrix: no hypothesis on x or y, the token Gram in every entry, a repeated-token witness for every H
    tok = " ".join(HEADS_STEP2_TOKENS.lean_identity.split())
    assert tok.startswith("(∀ {H S d : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (y : Fin S → ℝ), (∀ (hd : Fin H)")
    assert "≠" not in tok.split("1 ≤ H →")[0] and "δ" not in tok
    for needle in ("Step2H.f1 (Programs.AttnNet.Gx x)", "Step2H.dP1 (Programs.AttnNet.Gx x)", "= Programs.AttnNet.Gx x p' p",
                   "Step2H.Gam (Programs.AttnNet.Gx x)", "Step2H.score2 (Programs.AttnNet.Gx x)", "Programs.Heads.nSc",
                   "Step2G.xRep", "(32 * H * (H ^ 2 + 3) / 81 : ℝ) ≠ 0", "(Programs.Heads.Tag.sc hd 2 2 0))",
                   "(32 * H * (H ^ 2 + 3) / 81))"):
        assert needle in tok, needle
    for needle in ("ANY inputs", "repeated tokens", "no finite-width rate", "no Adam", "H -> inf"):
        assert needle in HEADS_STEP2_TOKENS.statement, needle


def test_engine_rules():
    """The engine's derived muP SGD rules are this network (in another gauge): E init 1 / lr n (a fixed-fan-in input
    layer reading one-hot data: column lookup, input norm ℓ1), head matrices n^-1/2 / 1, readout 1/n / 1/n, scores 1/n."""
    g = _engine_graph()
    d = derive_for(g, SGD)
    rules = parameterize(d, SGD)
    val = lambda mono, n: mono.value({"width": float(n)})                         # noqa: E731
    for n in (64, 256):
        assert math.isclose(val(rules["E"].init_std, n), 1.0) and math.isclose(val(rules["E"].lr, n), float(n))
        for name in ("W_q", "W_k", "W_v", "W_o"):
            assert math.isclose(val(rules[name].init_std, n), n ** -0.5)
            assert math.isclose(val(rules[name].lr, n), 1.0)
        assert math.isclose(val(rules["readout"].init_std, n), 1 / n) and math.isclose(val(rules["readout"].lr, n), 1 / n)
        assert val(d.factors["scores"], n) == 1 / n
    geom = param_geometry(g)
    assert geom["E"].input_norm == "ℓ1" and not geom["E"].fan_in_grows
    assert geom["W_q"].input_norm == "RMS" and geom["W_q"].fan_in_grows


def test_merge_projection_is_sum_over_heads():
    """`heads_merge_projection`: one linear layer on the concatenated heads = the sum of per-head projections."""
    gen = torch.Generator().manual_seed(5)
    H, n, S = 3, 7, 2
    As = [torch.randn(S, n, generator=gen, dtype=D) for _ in range(H)]
    WOs = [torch.randn(n, n, generator=gen, dtype=D) for _ in range(H)]
    cat = torch.cat(As, 1) @ torch.cat(WOs, 1).T
    assert torch.allclose(cat, sum(A @ W.T for A, W in zip(As, WOs)), atol=1e-12)


def test_program_is_sgd():
    """`heads_t_steps_executed`: the transcribed program's moments are the executed network's outputs, per-head scores,
    attention weights, gradients at the attention probabilities and the trained embedding's Gram at every step, and the
    engine's gauge gives the same run."""
    S, d, H, T, n = 3, 3, 2, 2, 96
    x, y, tok = _setup(S, d, T, tok=[0, 1, 0])
    ap = HeadsProgram(H, S, d, T, x, ETA, y)
    g, m, Ws = _run_program(ap, n, torch.Generator().manual_seed(11))
    for gauge in ("mult", "engine"):
        out, _ = _train_torch(ap, g, Ws, gauge, n)
        for t in range(T + 1):
            ap.m = m
            for p in range(S):
                assert abs(float(out[t]["f"][p]) - m[ap.idx[("fm", t, p)]]) < 1e-9, (gauge, t, p)
                for h in range(H):
                    P = ap.pw(h, t, p)
                    for q in range(p + 1):
                        assert abs(float(out[t]["sc"][h][p, q]) - m[ap.idx[("sc", h, t, p, q)]]) < 1e-10
                        assert abs(float(out[t]["P"][h][p, q]) - P[q]) < 1e-10
                    for q in range(S):
                        assert abs(float(out[t]["dP"][h][p, q]) - m[ap.idx[("dp", h, t, p, q)]]) < 1e-9, (gauge, t, h)
            for r in range(t):
                for pp in range(S):
                    for p in range(S):
                        gram = float(out[r]["H"][pp] @ out[t]["H"][p]) / n
                        assert abs(gram - m[ap.idx[("gh", t, r, pp, p)]]) < 1e-9
    assert abs(float(out[T]["f"][0]) - float(out[0]["f"][0])) > 0.05          # the run moves the output by Θ(1)
    # the trained embedding moves by Θ(1): ‖H_T − H_0‖² / n is not small, and repeated tokens move together
    dH = ((out[T]["H"] - out[0]["H"]) ** 2).sum(1) / n
    assert float(dH.max()) > 1e-3
    assert torch.allclose(out[T]["H"][0], out[T]["H"][2])                       # tokens 0 and 2 are the same token


def test_weights_have_outer_product_form():
    """`Programs.Heads.Inv` (and `heads_onehot_embedding`): after T executed steps every weight is the program's
    outer-product form, evaluated on the program's G-vars."""
    S, d, H, T, n = 3, 4, 2, 2, 64
    x, y, tok = _setup(S, d, T, seed=2, tok=[1, 0, 1])                          # token 2 and 3 never occur
    ap = HeadsProgram(H, S, d, T, x, ETA, y)
    g, m, Ws = _run_program(ap, n, torch.Generator().manual_seed(21))
    ap.m = m
    _, fin = _train_torch(ap, g, Ws, "mult", n)
    ev = lambda f: ap.ev(f, g)                                                   # noqa: E731
    # the embedding: column c = emb_c − η Σ_(r<T) Σ_(p': tok p' = c) gH_rp'
    for c in range(d):
        form = torch.zeros(n, dtype=D)
        for r in range(T):
            for pp in range(S):
                if tok[pp] == c:
                    form = form + ev(ap.gH(r, pp))
        want = g[ap.idx[("emb", c)]] - ETA * form
        assert torch.allclose(fin["E"][:, c], want, atol=1e-8), c
    for c in (2, 3):                                                             # unseen tokens: E_unseen
        assert torch.allclose(fin["E"][:, c], g[ap.idx[("emb", c)]], atol=1e-12)
    # head matrices: W = W0 − η Σ_(r<T,p') g ⊗ in / √n
    for k in range(3):
        for h in range(H):
            upd = torch.zeros(n, n, dtype=D)
            for r in range(T):
                for pp in range(S):
                    upd = upd + torch.outer(ev(ap.gZ(k, h, r, pp)), ev(ap.Hf(r, pp))) / math.sqrt(n)
            assert torch.allclose(fin["WZ"][k][h], Ws[h + H * k] - ETA * upd, atol=1e-8), (k, h)
    for h in range(H):
        upd = torch.zeros(n, n, dtype=D)
        for r in range(T):
            for pp in range(S):
                upd = upd + torch.outer(ev(ap.gy(r, pp)), ev(ap.A(h, r, pp))) / math.sqrt(n)
        assert torch.allclose(fin["WO"][:, h * n:(h + 1) * n], Ws[h + 3 * H] - ETA * upd, atol=1e-8), h
    assert torch.allclose(fin["v"], ev(ap.v(T)), atol=1e-8)


def _stats(ap, m):
    """f_tp, per-head scores s^h_tpq (q <= p) and attention weights P^h_tpq of the program's moments."""
    out = []
    ap.m = m
    for t in range(ap.T + 1):
        for p in range(ap.S):
            out.append(m[ap.idx[("fm", t, p)]])
            for h in range(ap.H):
                out.extend(m[ap.idx[("sc", h, t, p, q)]] for q in range(p + 1))
                out.extend(float(w) for w in ap.pw(h, t, p)[: p + 1])
    return np.array(out)


def test_limit_numeric():
    """The executed outputs, scores and attention weights approach the limit row map (Monte Carlo over the NETSOR⊤+
    limit); the error shrinks with the width."""
    S, d, H, T = 2, 2, 2, 1
    x, y, tok = _setup(S, d, T, seed=3)
    ap = HeadsProgram(H, S, d, T, x, ETA, y)
    c, L, z, m = _limit_m(ap.prog(), samples=30_000)
    targets = _stats(ap, m)
    errors = []
    for width in (64, 512):
        gen = torch.Generator().manual_seed(500 + width)
        sims = []
        for _ in range(3):
            apw = HeadsProgram(H, S, d, T, x, ETA, y)
            gw, mw, _ = _run_program(apw, width, gen)
            sims.append(_stats(apw, mw))
        errors.append(float(np.sqrt(np.mean((np.array(sims) - targets) ** 2))))
    assert errors[-1] < 0.7 * errors[0], errors                                   # shrinking (floor: the Monte Carlo error)
    assert errors[-1] < 0.06, errors


def test_init_scores_vanish():
    """`heads_init_uniform`: every head's limit scores of block 0 vanish, its limit attention is uniform over the causal
    window, and the executed scores shrink like n^-1/2."""
    S, d, H, T = 3, 3, 2, 0
    x, y, tok = _setup(S, d, T, seed=4)
    ap = HeadsProgram(H, S, d, T, x, ETA, y)
    sets = np.array([_limit_m(ap.prog(), samples=30_000, seed=s)[3] for s in range(8)])    # independent Monte Carlo
    tests = 2 * H * S * (S + 1) // 2                        # every score and every causal weight
    for h in range(H):
        for p in range(S):
            weights = []
            for m in sets:
                ap.m = m
                weights.append(ap.pw(h, 0, p)[: p + 1])
            weights = np.array(weights)
            for q in range(p + 1):
                scores = sets[:, ap.idx[("sc", h, 0, p, q)]]
                assert abs(scores.mean()) <= bands.mean(scores, tests=tests), (h, p, q)
                assert abs(weights[:, q].mean() - 1 / (p + 1)) <= bands.mean(weights[:, q], tests=tests), (h, p, q)
    rms = []
    for width in (64, 512):
        gen = torch.Generator().manual_seed(900 + width)
        vals = []
        for _ in range(6):
            apw = HeadsProgram(H, S, d, 0, x, ETA, y)
            gw, mw, _ = _run_program(apw, width, gen)
            vals.extend(mw[apw.idx[("sc", h, 0, p, q)]] for h in range(H) for p in range(S) for q in range(p + 1))
        rms.append(float(np.sqrt(np.mean(np.square(vals)))))
    assert rms[0] / rms[1] > 1.8, rms                                             # ~ sqrt(512/64) = 2.8


def test_scores_delayed():
    """With several heads and a trained embedding the limit scores stay 0 through the first SGD step (dP_0 = <gA_0,
    V_0>_n is a correlation of independent Gaussians: PROVED, `heads_first_step_attention`) and are nonzero from the second
    step on (numeric here; the step-2 closed form is `heads_step2_limit`): feature learning in attention is delayed by one step. Stable under the Monte Carlo
    seed."""
    S, d, H, T = 2, 2, 2, 2
    x, y, tok = _setup(S, d, T, seed=3)
    for seed in (0, 1):
        ap = HeadsProgram(H, S, d, T, x, ETA, y)
        c, L, z, m = _limit_m(ap.prog(), samples=30_000, seed=seed)
        get = lambda fam, t: [abs(m[ap.idx[(fam, h, t, p, q)]]) for h in range(H) for p in range(S) for q in range(S)]  # noqa: E731
        assert max(get("dp", 0)) < 0.06 and max(get("dp", 1)) > 0.04, (get("dp", 0), get("dp", 1))
        assert max(get("sc", 1)) < 0.03 and max(get("sc", 2)) > 0.01, (get("sc", 1), get("sc", 2))
        # the trained embedding is trained in the limit: the scaled gradient at its output has Θ(1) entries at step 0
        assert float(np.mean(ap.ev(ap.gH(0, 0), z, np) ** 2)) > 0.5


def test_first_step_shrinks():
    """`heads_first_step_attention` (proved): the executed gradient at the attention probabilities after 0 steps (dP_0) and
    the executed scores after ONE SGD step are 0 in the limit, so their rms over seeds and positions shrinks with the
    width (like n^-1/2), while the executed dP after one step (the second gradient) stays Θ(1)."""
    S, d, H, T = 3, 3, 2, 1
    x, y, tok = _setup(S, d, T, seed=6)
    rms = {}
    for width in (64, 512):
        gen = torch.Generator().manual_seed(1300 + width)
        dp0, sc1, dp1 = [], [], []
        for _ in range(6):
            apw = HeadsProgram(H, S, d, T, x, ETA, y)
            gw, mw, _ = _run_program(apw, width, gen)
            dp0.extend(mw[apw.idx[("dp", h, 0, p, q)]] for h in range(H) for p in range(S) for q in range(S))
            sc1.extend(mw[apw.idx[("sc", h, 1, p, q)]] for h in range(H) for p in range(S) for q in range(p + 1))
            dp1.extend(mw[apw.idx[("dp", h, 1, p, q)]] for h in range(H) for p in range(S) for q in range(S))
        rms[width] = [float(np.sqrt(np.mean(np.square(v)))) for v in (dp0, sc1, dp1)]
    assert rms[64][0] / rms[512][0] > 1.8, rms                                   # dP_0 -> 0
    assert rms[64][1] / rms[512][1] > 1.8, rms                                   # scores after one step -> 0
    assert rms[512][2] > 0.2, rms                                                # dP_1 does not vanish


def step2_mirror(H, eta, y, G=None, kw=4):
    """Python mirror of `Programs.Heads.Step2H` (Step2H.lean) at the token Gram G (default: distinct one-hot tokens,
    G = I): f_1, dP_1, Gam = <H_2p, H_1r> (indexed [p, r]), score_2. kw is the weight of the step-1 backward signal in
    the embedding Gram (4 in `Step2H.w`)."""
    y = np.asarray(y, dtype=float)
    S = len(y)
    G = np.eye(S) if G is None else G
    P = np.tril(np.ones((S, S))) / np.arange(1, S + 1)[:, None]
    c0 = -y
    g = P.T @ c0
    f1 = -4 * H * eta * (P @ G @ P.T @ c0)
    c1 = f1 - y
    dP1 = -4 * eta * np.outer(c1, G @ g)
    dS1 = P * (dP1 - (dP1 * P).sum(1, keepdims=True))
    gam = G + eta ** 2 * H * np.outer(G @ (g + kw * P.T @ c1), G @ g)
    score2 = -eta * (gam @ dS1 @ G + G @ dS1 @ gam.T + 2 * gam @ dS1 @ gam.T)
    return dict(f1=f1, dP1=dP1, gam=gam, score2=score2)


def test_step2_closed_form_oracle():
    """`heads_step2_limit`: the exact limit row map of the multi-head program (every G-var a linear form in the
    Gaussian row, tests/tp_helpers.py `_limit_exact`) has the step-1 outputs, dP_1, the embedding Gram
    <H_1, H_2> and the step-2 scores of the closed form `Step2H`, for several H, S, targets with vanishing leading
    entries and the zero target (no pivot hypothesis), and the S = 2, y = e_0 factorisation and witness of the claim. A closed form missing one of the four
    contributions of the step-1 backward signal to the embedding Gram is caught."""
    def mismatch(mirror, H, eta, y, x=None):
        S = len(y)
        x = np.eye(S) if x is None else x
        ap = HeadsProgram(H, S, x.shape[1], 2, x, eta, np.asarray(y, dtype=float))
        _, m = _limit_exact(ap.prog())
        get = lambda tag: m[ap.idx[tag]]                                        # noqa: E731
        cf = mirror(H, eta, y, x @ x.T)
        err = [abs(get(("fm", 1, p)) - cf["f1"][p]) for p in range(S)]
        err += [abs(get(("gh", 1, 0, r, p)) - (x @ x.T)[r, p]) for p in range(S) for r in range(S)]
        err += [abs(get(("gh", 2, 1, r, p)) - cf["gam"][p, r]) for p in range(S) for r in range(S)]
        err += [abs(get((fam, h, t, p, q)) - cf[key][p, q]) for h in range(H) for p in range(S) for q in range(S)
                for fam, t, key in (("dp", 1, "dP1"), ("sc", 2, "score2"))]
        return max(err)

    cases = ((1, 0.37, (0.8, -0.55)), (2, 0.5, (1.0, 0.0)), (2, 0.37, (0.8, -0.55, 0.3)), (3, 0.9, (0.1, -0.5, 0.7)),
             (2, 0.4, (0.0, 0.9, -0.3)), (1, 0.4, (0.0, 0.0, 0.5)), (2, 0.5, (0.0, 0.0, 0.0)))
    for H, eta, y in cases:
        assert mismatch(step2_mirror, H, eta, y) < 1e-12, (H, eta, y)
    for H in (1, 2, 3, 5):                                                       # the Lean factorisation / witness
        for eta in (0.5, 0.37):
            cf = 2 * H * eta ** 3 * (60 * H ** 2 * eta ** 3 - 15 * H * eta ** 2 - 4)
            assert abs(step2_mirror(H, eta, (1.0, 0.0))["score2"][1, 0] - cf) < 1e-9
        assert abs(step2_mirror(H, 0.5, (1.0, 0.0))["score2"][1, 0] - H * (30 * H ** 2 - 15 * H - 16) / 16) < 1e-9

    assert mismatch(lambda H, eta, y, G: step2_mirror(H, eta, y, G, kw=3), 2, 0.37, (0.8, -0.55, 0.3)) > 1e-3


def test_step2_tokens_oracle():
    """`heads_step2_tokens`: for repeated one-hot tokens, d > S, d < S and generic real token matrices the exact limit
    row map has the closed form `Step2H` at the token Gram G = x x^T; the repeated-token witness of the claim
    (tokens (0, 0, 1), eta = 1/2, y = e_0) is 32 H (H^2 + 3) / 81 with equal scores on the repeated token. The
    orthonormal-token closed form (G = I) is caught on repeated tokens, so the check can fail."""
    rng = np.random.default_rng(0)
    onehot = lambda tok, d: np.eye(d)[list(tok)]                                 # noqa: E731
    cases = ((2, 0.37, (0.8, -0.55, 0.3), onehot((0, 1, 0), 2)), (1, 0.5, (1.0, 0.0), onehot((0, 0), 1)),
             (3, 0.3, (0.2, -0.4, 0.9, 0.1), onehot((1, 0, 1, 1), 3)), (2, 0.45, (0.3, 0.5, -0.2), rng.normal(size=(3, 2))),
             (1, 0.4, (0.0, 0.7), rng.normal(size=(2, 4))), (2, 0.5, (0.0, 0.0, 0.0), onehot((0, 0, 1), 2)))
    for H, eta, y, x in cases:
        S = len(y)
        ap = HeadsProgram(H, S, x.shape[1], 2, x, eta, np.asarray(y, dtype=float))
        _, m = _limit_exact(ap.prog())
        cf = step2_mirror(H, eta, y, x @ x.T)
        err = [abs(m[ap.idx[("fm", 1, p)]] - cf["f1"][p]) for p in range(S)]
        err += [abs(m[ap.idx[("gh", 2, 1, r, p)]] - cf["gam"][p, r]) for p in range(S) for r in range(S)]
        err += [abs(m[ap.idx[(fam, h, t, p, q)]] - cf[key][p, q]) for h in range(H) for p in range(S) for q in range(S)
                for fam, t, key in (("dp", 1, "dP1"), ("sc", 2, "score2"))]
        assert max(err) < 1e-10, (H, y, x)
    G = onehot((0, 0, 1), 2) @ onehot((0, 0, 1), 2).T
    for H in (1, 2, 3, 5):                                                       # the Lean witness
        s2 = step2_mirror(H, 0.5, (1.0, 0.0, 0.0), G)["score2"]
        assert abs(s2[2, 2] - 32 * H * (H ** 2 + 3) / 81) < 1e-9 and abs(s2[2, 0] - s2[2, 1]) < 1e-12
    H, eta, y, x = cases[0]
    ap = HeadsProgram(H, 3, 2, 2, x, eta, np.asarray(y))
    _, m = _limit_exact(ap.prog())
    assert abs(m[ap.idx[("sc", 0, 2, 2, 0)]] - step2_mirror(H, eta, y)["score2"][2, 0]) > 1e-2


def test_limit_exact_matches_monte_carlo():
    """`_limit_exact` is the limit row map `_limit_m` evaluates by Monte Carlo: on a two-head one-hot program
    their limit moments agree within the Monte Carlo error."""
    S, d, H, T = 2, 2, 2, 1
    x, y, _ = _setup(S, d, T, seed=5)
    _, exact = _limit_exact(HeadsProgram(H, S, d, T, x, ETA, y).prog())
    _, _, _, mc = _limit_m(HeadsProgram(H, S, d, T, x, ETA, y).prog(), samples=400_000, seed=0)
    err = max(abs(a - b) / (1 + abs(a)) for a, b in zip(exact, mc))           # ~0.009 at 4e5 samples, shrinks as 1/sqrt
    assert err < 0.02 and max(abs(a) for a in exact) > 2, err


@pytest.mark.slow
def test_step2_executed():
    """The executed network (autograd SGD, both heads, trained embedding) after two steps: its scores approach the
    closed form `Step2H.score2` as the width grows (mean over seeds; the fluctuations are O(n^-1/2))."""
    H, S, eta = 2, 3, ETA
    y = np.array([0.8, -0.55, 0.3])
    target = step2_mirror(H, eta, y)["score2"][np.tril_indices(S)]
    err = {}
    for n in (256, 2048):
        vals = []
        for seed in range(6):
            gen = torch.Generator().manual_seed(seed + 10 * n)
            ap = HeadsProgram(H, S, S, 2, np.eye(S), eta, y)
            g, Ws = _program_init(ap, n, gen)
            scores = _train_torch(ap, g, Ws, "mult", n, scores_only=True)
            vals += [score.numpy()[np.tril_indices(S)] for score in scores]
            del Ws
        err[n] = float(np.abs(np.mean(vals, 0) - target).max())
    assert err[2048] < 0.1 and err[2048] < err[256], err
