"""Area BatchLimit (tensor_engine/claims/batch_limit.py): the deep MLP trained by T SGD steps on the MEAN gradient of a
batch of B inputs (any Gram matrix), U : n x d, W : n x n, v : n, muP learning rate eta*n on every weight, tanh and
per-example logistic losses (labels y_b), float64, CPU.

  * `batch_mlp_gradient`: the Lean per-example gradients (`netGradU/W/V`, transcribed with `torch_ops.linear`, backprop
    through W^T by the transposed op) are torch autograd's; the batch step is the SGD step of the mean loss (also run
    by the shipped `EngineOptimizer` with the engine's own gauge);
  * `batch_mlp_t_steps_executed`: the program (`BatchLimit.Cfg.tPhi` / `tPsi`, transcribed: G-vars by the executed op,
    moments = row averages) reproduces torch's batch-SGD run: outputs on every batch input AND on the evaluation input
    at every step, first layer, readout weights (repeated and linearly dependent inputs included);
  * the engine's muP SGD rules for mlp(depth=2) are this network in another gauge (same run);
  * `batch_mlp_t_steps_free` / `batch_mlp_t_steps_executed_free`: the executed outputs approach the limit row map's
    moments (Monte Carlo over the limit row map, `tp_helpers._limit_m`), the error shrinking with the width.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch

from tensor_engine import SGD, derive_for, parameterize, torch_ops
from tensor_engine.claims import (BATCH_MLP_GRADIENT, BATCH_MLP_T_STEPS_EXECUTED, BATCH_MLP_T_STEPS_EXECUTED_FREE,
                                  BATCH_MLP_T_STEPS_FREE, BATCH_MLP_TANH_LOGISTIC, BATCH_MLP_TRAINED_AVERAGES,
                                  BATCH_MLP_TANH_WEIGHTED, BATCH_RELU_FRESH_WITNESS, BATCH_RELU_KINKS_OK,
                                  BATCH_RELU_KINKS_OK_ONE_STEP, BATCH_RELU_MLP_T_STEPS,
                                  BATCH_RELU_MLP_T_STEPS_FRESH, BATCH_RELU_MLP_T_STEPS_ONE_STEP,
                                  BATCH_RELU_TRAINED_AVERAGES, BATCH_RELU_TRAINED_AVERAGES_FRESH,
                                  BATCH_RELU_TRAINED_AVERAGES_ONE_STEP)
from tensor_engine.torch_optim import EngineOptimizer

from tensor_engine.model_zoo.models import mlp
from .tp_helpers import _limit_m, _moment

D = torch.float64
ETA = 0.5


class Cfg:
    """`BatchLimit.Cfg` and its derived layout (Defs.lean): d, B batch inputs X[:B], E evaluation inputs X[B:], T steps,
    labels y_b for the per-example logistic losses (``linear_loss``: ℓ' ≡ 1 instead, the loss of `wit2Cfg`)."""

    def __init__(self, X, labels, E, T, eta=ETA, linear_loss=False, span=False):
        self.span = span
        self.linear_loss = linear_loss
        self.X = [list(map(float, x)) for x in X]
        self.d, self.B, self.E, self.T, self.eta = len(self.X[0]), len(self.X) - E, E, T, eta
        self.y = list(labels) + [0.0] * E            # dl b for b >= B: 0 (never read; evaluation inputs have no transposed use)
        self.P, self.o = self.B + E, self.d + 1
        self.N = T * self.P
        self.bsz = (4 if span else 2) * self.N + 3
        self.nb = self.N + self.P
        self.K = self.o + self.bsz * self.nb

    # block coordinates
    def pos(self, k):
        return (k - self.o) % self.bsz

    def step(self, k):
        return (k - self.o) // self.bsz

    def cut(self, s):
        return self.P * (s // self.P)

    def wt(self, b):
        return 1.0 / self.B if self.span or b < self.B else 0.0

    def gram(self, a, b):
        return sum(p * q for p, q in zip(self.X[a], self.X[b]))

    def p_idx(self, r, s):
        return self.o + r + self.bsz * s

    def f_idx(self, s):
        return self.o + self.N + self.bsz * s

    def out_idx(self, s):
        return self.o + self.N + 1 + self.bsz * s

    def q_idx(self, r, s):
        return self.o + self.N + 2 + r + self.bsz * s

    def b_idx(self, s):
        return self.o + 2 * self.N + 2 + self.bsz * s

    def is_w(self, k):
        return k >= self.o and (self.pos(k) == self.N or (self.pos(k) == 2 * self.N + 2 and self.step(k) < self.N
                                                           and (self.span or self.step(k) % self.P < self.B)))

    def tr(self, k):
        return (k >= self.o and self.pos(k) == 2 * self.N + 2 and self.step(k) < self.N
                and (self.span or self.step(k) % self.P < self.B))

    def mat(self, k):
        return 0 if self.is_w(k) else k + 1

    def dl(self, b, f, lib):
        if self.linear_loss:
            return 1.0
        y = self.y[b % self.P]
        return -y / (1.0 + math.exp(y * f))


def _act_fns(lib, kind):
    """act and act' for the program: tanh (1 − tanh²) or relu (1[x > 0], relu'(0) = 0 as torch's backward)."""
    if kind == "tanh":
        tanh = torch.tanh if lib is torch else np.tanh
        return tanh, (lambda x: 1 - tanh(x) ** 2)
    if lib is torch:
        return (lambda x: x.clamp(min=0)), (lambda x: (x > 0).to(D))
    return (lambda x: np.maximum(x, 0)), (lambda x: (x > 0).astype(float))


def _prog(cfg, lib, kind="tanh"):
    """The program of `BatchLimit` (inputs `tPhi`, moments `tPsi`) in the spec format of `tp_helpers._limit_m`. One
    program (hence one cache of row functions) per run: h1_s, h2_s, v_s, δh2_s read earlier G-vars and moments only."""
    c = cfg
    tanh, dact = _act_fns(lib, kind)       # `tanh` below is the activation (tanh or relu)
    cache: dict = {}

    def memo(key, fn):
        if key not in cache:
            cache[key] = fn()
        return cache[key]

    def h1(g, m, s):
        def go():
            b = s % c.P
            base = sum(c.X[b][j] * g[j] for j in range(c.d))
            tot = 0.0
            for r in range(c.cut(s)):
                dx = g[c.b_idx(r)] - c.eta * sum(
                    (c.wt(q % c.P) * m[c.q_idx(q, r)] * tanh(h1(g, m, q)) for q in range(c.cut(r))), 0.0)
                tot = tot + c.wt(r % c.P) * c.gram(r % c.P, b) * (dx * dact(h1(g, m, r)))
            return base - c.eta * tot
        return memo(("h1", s), go)

    def vv(g, m, s):
        return memo(("v", s), lambda: g[c.d] - c.eta * sum(
            (c.wt(q % c.P) * c.dl(q, m[c.out_idx(q)], lib) * tanh(h2(g, m, q)) for q in range(c.cut(s))), 0.0))

    def d2(g, m, s):
        return memo(("d2", s), lambda: c.dl(s, m[c.out_idx(s)], lib) * vv(g, m, s) * dact(h2(g, m, s)))

    def h2(g, m, s):
        return memo(("h2", s), lambda: g[c.f_idx(s)] - c.eta * sum(
            (c.wt(r % c.P) * m[c.p_idx(r, s)] * d2(g, m, r) for r in range(c.cut(s))), 0.0))

    def inputs(g, m, k, n, lib_):
        if k >= c.o and c.pos(k) == c.N:
            return tanh(h1(g, m, c.step(k)))
        if k >= c.o and c.pos(k) == 2 * c.N + 2 and c.step(k) < c.N and (c.span or c.step(k) % c.P < c.B):
            return d2(g, m, c.step(k))
        return torch.ones(n, dtype=D) if lib_ is torch else np.ones(n)

    def moments(g, m, b, lib_):
        if b < c.o:
            return None
        p, s = c.pos(b), c.step(b)
        last = s if c.span else c.cut(s) - 1
        if p < c.N and p <= last:
            return tanh(h1(g, m, p)) * tanh(h1(g, m, s))
        if p == c.N + 1:
            return vv(g, m, s) * tanh(h2(g, m, s))
        if c.N + 2 <= p < 2 * c.N + 2 and p - (c.N + 2) <= last:
            return d2(g, m, p - (c.N + 2)) * d2(g, m, s)
        if c.span and 2 * c.N + 3 <= p < 3 * c.N + 3 and p - (2 * c.N + 3) <= s:
            return d2(g, m, p - (2 * c.N + 3)) * tanh(h1(g, m, s))
        if c.span and 3 * c.N + 3 <= p < 4 * c.N + 3 and p - (3 * c.N + 3) <= s:
            return tanh(h1(g, m, p - (3 * c.N + 3))) * d2(g, m, s)
        return None
    mat = tuple(c.mat(k) for k in range(c.K))
    tr = tuple(c.tr(k) for k in range(c.K))
    return mat, tr, (1.0,) * c.K, inputs, moments, (h1, h2, vv, d2)


def _run(cfg, n, gen, kind="tanh", fast=False):
    """The executed program at width n: initial G-vars A 1/√n by the executed op (``fast``: drawn directly, N(0, 1)
    entries), W-uses by `torch_ops.linear` (transposed ones by the transposed op), moments = row averages; the
    placeholder G-vars are never read, left at 0."""
    prog = _prog(cfg, torch, kind)
    mat, tr, sig, inputs, _, fns = prog
    w = torch.randn(n, n, generator=gen, dtype=D)
    g, m = [], []
    for k in range(cfg.K):
        m.append(_moment(prog[:5], g, m, k, torch))
        if k < cfg.o and fast:
            g.append(torch.randn(n, generator=gen, dtype=D))
        elif k < cfg.o:
            a = torch.randn(n, n, generator=gen, dtype=D)
            g.append(torch_ops.linear(torch.ones(n, dtype=D), a, 1, 1, factor=1 / math.sqrt(n)))
        elif mat[k] == 0:
            g.append(torch_ops.linear(inputs(g, m, k, n, torch), w, 1, 1, factor=1 / math.sqrt(n), transpose=tr[k]))
        else:
            g.append(torch.zeros(n, dtype=D))
    return g, m, w, fns


# ----- the executed network: Lean's per-example gradients, the batch step ----------------------------------------

def _forward(cfg, U, W, v, x):
    """`netH1`, `netH2`, `netOut` on a stack of inputs x (rows), by `torch_ops.linear`."""
    n = v.shape[0]
    h1 = torch_ops.linear(x, U, 1, 1)
    h2 = torch_ops.linear(torch.tanh(h1), W, 1, 1, factor=1 / math.sqrt(n))
    f = torch_ops.linear(torch.tanh(h2), v.reshape(1, n), 1, 1, factor=1 / n)[..., 0]
    return h1, h2, f


def _lean_step(cfg, U, W, v):
    """`Cfg.stepU/W/V`: weight − η n × (1/B) Σ_b of the per-example gradients `netGradU/W/V` (explicit formulas)."""
    n = v.shape[0]
    dact = lambda x: 1 - torch.tanh(x) ** 2
    gu, gw, gv = torch.zeros_like(U), torch.zeros_like(W), torch.zeros_like(v)
    for b in range(cfg.B):
        x = torch.tensor(cfg.X[b], dtype=D)
        h1, h2, f = _forward(cfg, U, W, v, x)
        dlf = cfg.dl(b, float(f), math)
        delta2 = dlf * v * dact(h2)                                                   # netDelta2
        dx1 = torch_ops.linear(delta2, W, 1, 1, factor=1 / math.sqrt(n), transpose=True)      # netDx1 (linearT)
        gv = gv + dlf * (1 / n) * torch.tanh(h2)                                      # netGradV
        gw = gw + (1 / n) * torch.outer(delta2, torch.tanh(h1)) * (1 / math.sqrt(n))         # netGradW
        gu = gu + (1 / n) * torch.outer(dx1 * dact(h1), x)                            # netGradU
    s = cfg.eta * n / cfg.B
    return U - s * gu, W - s * gw, v - s * gv


def mean_loss(cfg, U, W, v):
    x = torch.tensor(cfg.X[:cfg.B], dtype=D)
    f = _forward(cfg, U, W, v, x)[2]
    y = torch.tensor(cfg.y[:cfg.B], dtype=D)
    return torch.nn.functional.softplus(-y * f).mean()


def _outputs(cfg, U, W, v):
    """The network's output on every input b < P (batch and evaluation)."""
    return _forward(cfg, U, W, v, torch.tensor(cfg.X, dtype=D))[2]


def _inputs_case(T=2):
    # a repeated input (x0 = x2), a linearly dependent one (x1 = −2 x0) and one evaluation input; labels ±1
    x0 = [1.0, 0.0, 0.5]
    return Cfg([x0, [-2.0 * t for t in x0], list(x0), [-0.5, 0.4, 1.0]], labels=[1.0, -1.0, 1.0], E=1, T=T)


def test_claims_statements():
    for claim in (BATCH_MLP_GRADIENT, BATCH_MLP_T_STEPS_EXECUTED, BATCH_MLP_T_STEPS_FREE,
                  BATCH_MLP_T_STEPS_EXECUTED_FREE, BATCH_MLP_TRAINED_AVERAGES, BATCH_RELU_MLP_T_STEPS,
                  BATCH_RELU_TRAINED_AVERAGES, BATCH_RELU_KINKS_OK, BATCH_RELU_MLP_T_STEPS_FRESH,
                  BATCH_RELU_TRAINED_AVERAGES_FRESH, BATCH_RELU_KINKS_OK_ONE_STEP, BATCH_RELU_MLP_T_STEPS_ONE_STEP,
                  BATCH_RELU_TRAINED_AVERAGES_ONE_STEP, BATCH_RELU_FRESH_WITNESS, BATCH_MLP_TANH_LOGISTIC,
                  BATCH_MLP_TANH_WEIGHTED):
        assert claim.terms == () and claim.lean_scaling is None
    # Smooth span convergences require no pivots.
    for claim in (BATCH_MLP_T_STEPS_FREE, BATCH_MLP_T_STEPS_EXECUTED_FREE):
        ident = claim.lean_identity
        assert "NonDegenerate" not in ident and "Function.Injective" not in ident and "≠ 0" not in ident
        assert "Lip c.act" in ident and "Lip c.dact" in ident and "|c.dact x| ≤ Bd" in ident
    ident = BATCH_MLP_T_STEPS_FREE.lean_identity
    assert "∀ j < c.spanCfg.lay.tK" in ident and "ToConst (c.spanMoment j) (c.spanMomentStar j)" in ident
    assert "PseudoLipschitz f L 1" in ident and "ToConst (c.spanRowAverage f) (c.spanRowAverageStar f)" in ident
    ident = BATCH_MLP_T_STEPS_EXECUTED_FREE.lean_identity
    assert "∀ t ≤ c.T, ∀ b < c.P" in ident and "ToConst (c.spanOutput t b) (c.spanOutputStar t b)" in ident
    assert "b < c.P" in BATCH_MLP_T_STEPS_EXECUTED.lean_identity
    # the relu theorems are conditional on KO only; ND enters only the every-degree conclusion
    ident = BATCH_RELU_MLP_T_STEPS.lean_identity
    assert "KinksOK" in ident and "→" in ident.split("KinksOK")[1]
    assert ident.index("NonDegenerateG") > ident.index("Limits.PseudoLipschitz f L 1")
    assert "Limits.PseudoLipschitz f L p" in ident.split("NonDegenerateG")[1]
    ident = BATCH_RELU_TRAINED_AVERAGES.lean_identity
    assert "KinksOK" in ident and "NonDegenerate" not in ident and "Programs.GenX.Lip φ" in ident
    assert "ASSUMED, not proved" in BATCH_RELU_MLP_T_STEPS.statement
    assert "`batch_relu_kinks_ok`" in BATCH_RELU_MLP_T_STEPS.statement
    assert "NOT proved here" not in BATCH_RELU_MLP_T_STEPS.statement
    assert "checks it numerically at its two runs" in BATCH_RELU_MLP_T_STEPS.statement and "relu'(0) = 0" in BATCH_RELU_MLP_T_STEPS.statement
    assert "relu'(0) = 0" in BATCH_MLP_GRADIENT.statement and "does NOT apply" in BATCH_MLP_GRADIENT.statement
    ident = BATCH_RELU_MLP_T_STEPS.lean_identity
    assert "Lip c.act" not in ident and "pwFun c.tPhiE = c.tPhi" in ident
    ident = BATCH_MLP_TRAINED_AVERAGES.lean_identity
    assert "Programs.GenX.Lip f" in ident and "ToConst (c.spanAverage t b k f) (c.spanAverageStar t b k f)" in ident
    # KinksOK from nonzero inputs and freshness: the limits without KinksOK; the zero-input failure is syntactic
    ko = BATCH_RELU_KINKS_OK
    imp, zero, nd = ko.lean_identity.strip().split(") ∧\n  (")          # the three conjuncts of the claim
    assert imp.rstrip().endswith("c.K") and "c.FwdFresh → c.BwdFresh →" in imp and "KinksOK" not in imp.split("→")[0]
    assert zero.split("→ ")[-1].startswith("¬ ") and "KinksOK" in zero.split("→ ")[-1]
    assert "NonDegenerateG" in nd.split("→")[0] and nd.rstrip(")").endswith("c.FwdFresh ∧ c.BwdFresh")
    for claim in (BATCH_RELU_MLP_T_STEPS_FRESH, BATCH_RELU_TRAINED_AVERAGES_FRESH):
        ident = claim.lean_identity
        assert "c.FwdFresh → c.BwdFresh →" in ident and "KinksOK" not in ident and "NonDegenerate" not in ident
        assert ident.index("0 < c.T → ∀ b < c.P") < ident.index("c.FwdFresh → c.BwdFresh →")
    assert "KinksOK" not in ko.used_by
    assert "c.avgEmp" in BATCH_RELU_MLP_T_STEPS_FRESH.lean_identity
    # at T = 1 nonzero inputs alone suffice (no freshness), and the freshness conditions have a witness
    one = BATCH_RELU_KINKS_OK_ONE_STEP.lean_identity
    assert "c.T = 1" in one and "↔ ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0" in one and "Fresh" not in one
    for claim in (BATCH_RELU_MLP_T_STEPS_ONE_STEP, BATCH_RELU_TRAINED_AVERAGES_ONE_STEP):
        ident = claim.lean_identity
        assert "c.T = 1" in ident and "Fresh" not in ident and "KinksOK" not in ident and "NonDegenerate" not in ident
    assert "KinksOK" not in BATCH_RELU_KINKS_OK_ONE_STEP.used_by
    # the witnesses: every T at one input (a ∀ over the loss derivative, η and T), and concrete B = 2 batches (T = 1, and
    # orthogonal inputs at T = 2 with the remaining hypotheses of the `_fresh` limit)
    ident = BATCH_RELU_FRESH_WITNESS.lean_identity.strip()
    assert ident.startswith("(∀ (dl : ℝ → ℝ) (η : ℝ) (T : ℕ), Programs.GenX.Lip dl → (∀ f, dl f ≠ 0) → η ≠ 0 →")
    assert "(BatchLimit.cfg1 (fun _ => 1) 1 2).FwdFresh" in ident and "BatchLimit.witCfg.FwdFresh ∧ BatchLimit.witCfg.BwdFresh" in ident
    assert "BatchLimit.wit2Cfg.FwdFresh ∧ BatchLimit.wit2Cfg.BwdFresh ∧ BatchLimit.wit2Cfg.B = 2 ∧ BatchLimit.wit2Cfg.T = 2" in ident
    assert "BatchLimit.wit2Cfg.act = Ops.relu" in ident and "∃ j : Fin BatchLimit.wit2Cfg.d" in ident
    assert "Programs.GenX.Lip φ" in BATCH_RELU_TRAINED_AVERAGES_FRESH.lean_identity
    ident = BATCH_MLP_T_STEPS_EXECUTED_FREE.lean_identity
    assert "b < c.P" in ident and "c.spanOutputStar t b" in ident
    # the weighted claim: the exact identity for every aggregation, the limit at the class σ b, the tanh instance
    ident = BATCH_MLP_TANH_WEIGHTED.lean_identity
    assert "Programs.Agg c.B B σ s dl c.dl" in ident and "s b * c.spanOutputStar t (σ b)" in ident
    assert "s b * ys b = κ (σ b)" in ident and "fun b j => s b * X (σ b) j" in ident
    assert "(B' : ℝ) * mult u / B" in ident and "NonDegenerate" not in ident


def _sgd_run(X, labels, weights, init, n, T):
    """T shipped `EngineOptimizer` SGD steps (lr η n) on Σ_s weights[s] softplus(-y_s f(x_s)); the weights and the
    outputs on every input after each step."""
    params = [p.clone().requires_grad_(True) for p in init]
    opt = EngineOptimizer([dict(optimizer=SGD, params=[p], lr=ETA * n, direction="sgd", betas=(0.0, 0.0)) for p in params])
    x, y, w = torch.tensor(X, dtype=D), torch.tensor(labels, dtype=D), torch.tensor(weights, dtype=D)
    record = []
    for _ in range(T):
        opt.zero_grad()
        (w * torch.nn.functional.softplus(-y * _forward(None, *params, x)[2])).sum().backward()
        opt.step()
        record.append(([p.detach().clone() for p in params], _forward(None, *params, x)[2].detach()))
    return record


def _weighted_vs_expanded(weights_of):
    """Multiplicities (1, 2, 3): the expanded batch's run vs the distinct batch's with per-class loss weights."""
    xs, ys, mult = [[1.0, 0.3, -0.2], [-0.4, 0.9, 0.5], [0.3, -0.7, 1.1]], [1.0, -1.0, 1.0], (1, 2, 3)
    sigma = [u for u, m in enumerate(mult) for _ in range(m)]
    n, B, T = 24, len(sigma), 3
    gen = torch.Generator().manual_seed(3)
    init = (torch.randn(n, 3, generator=gen, dtype=D), torch.randn(n, n, generator=gen, dtype=D),
            torch.randn(n, generator=gen, dtype=D))
    expanded = _sgd_run([xs[u] for u in sigma], [ys[u] for u in sigma], [1 / B] * B, init, n, T)
    distinct = _sgd_run(xs, ys, weights_of(mult, B), init, n, T)
    return init, sigma, expanded, distinct


def _agree(sigma, expanded, distinct):
    return all(torch.allclose(a, b, rtol=0, atol=1e-11) for (pe, _), (pd, _) in zip(expanded, distinct)
               for a, b in zip(pe, pd)) and all(
        torch.allclose(fe, fd[sigma], rtol=0, atol=1e-11) for (_, fe), (_, fd) in zip(expanded, distinct))


def test_unequal_multiplicities_train_like_the_weighted_distinct_batch():
    """`batch_mlp_tanh_weighted` (1): with multiplicities (1, 2, 3) the shipped SGD run on the expanded batch is the run
    on the distinct batch with class-u loss weight B' m_u / B (mean over B'), at every step: weights and outputs."""
    init, sigma, expanded, distinct = _weighted_vs_expanded(lambda mult, B: [m / B for m in mult])
    assert _agree(sigma, expanded, distinct)
    assert max(float((a - b).abs().max()) for a, b in zip(expanded[-1][0], init)) > 1e-3
    # mutation: uniform class weights (the plain distinct batch) give a different run
    _, sigma, expanded, uniform = _weighted_vs_expanded(lambda mult, B: [1 / len(mult)] * len(mult))
    assert not _agree(sigma, expanded, uniform)


def test_signed_batch_trains_like_the_weighted_distinct_batch():
    """`batch_mlp_tanh_weighted` (3) with signs on the shipped SGD: the batch x_0 (label 1), −x_0 (label −1), 0, x_1
    (label −1) trains exactly like the distinct batch x_0, x_1 with labels 1, −1 and class weights m_u / B = 2/4, 1/4;
    the output on −x_0 is minus the output on x_0 and the zero sample's is 0."""
    x0, x1 = [1.0, 0.3, -0.2], [-0.4, 0.9, 0.5]
    n, T = 24, 3
    gen = torch.Generator().manual_seed(5)
    init = (torch.randn(n, 3, generator=gen, dtype=D), torch.randn(n, n, generator=gen, dtype=D),
            torch.randn(n, generator=gen, dtype=D))
    signed = _sgd_run([x0, [-a for a in x0], [0.0] * 3, x1], [1.0, -1.0, 1.0, -1.0], [1 / 4] * 4, init, n, T)
    distinct = _sgd_run([x0, x1], [1.0, -1.0], [2 / 4, 1 / 4], init, n, T)
    for (ps, fs), (pd, fd) in zip(signed, distinct):
        assert all(torch.allclose(a, b, rtol=0, atol=1e-11) for a, b in zip(ps, pd))
        assert torch.allclose(fs, torch.stack([fd[0], -fd[0], torch.zeros((), dtype=D), fd[1]]), rtol=0, atol=1e-11)
    assert max(float((a - b).abs().max()) for a, b in zip(signed[-1][0], init)) > 1e-3
    # mutation: an inconsistent signed label on −x_0 gives a different run
    other = _sgd_run([x0, [-a for a in x0], [0.0] * 3, x1], [1.0, 1.0, 1.0, -1.0], [1 / 4] * 4, init, n, T)
    assert not all(torch.allclose(a, b, rtol=0, atol=1e-11) for a, b in zip(other[-1][0], distinct[-1][0]))


def test_lean_batch_step_is_torch_batch_mean_sgd():
    """`batch_mlp_gradient`: Lean's explicit per-example gradients (netGradU/W/V) averaged over the batch and scaled by
    η n are torch autograd's step on the mean loss, for a repeated and a linearly dependent input; the shipped
    `EngineOptimizer` (direction "sgd") takes the same step."""
    cfg = _inputs_case()
    n, gen = 40, torch.Generator().manual_seed(1)
    U = torch.randn(n, cfg.d, generator=gen, dtype=D)
    W = torch.randn(n, n, generator=gen, dtype=D)
    v = torch.randn(n, generator=gen, dtype=D)
    params = [p.clone().requires_grad_(True) for p in (U, W, v)]
    grads = torch.autograd.grad(mean_loss(cfg, *params), params)
    ref = [p.detach() - cfg.eta * n * g for p, g in zip(params, grads)]
    for got, want in zip(_lean_step(cfg, U, W, v), ref):
        assert torch.allclose(got, want, rtol=1e-11, atol=1e-13)
    shipped = [p.clone().requires_grad_(True) for p in (U, W, v)]
    opt = EngineOptimizer([dict(optimizer=SGD, params=[p], lr=cfg.eta * n, direction="sgd", betas=(0.0, 0.0)) for p in shipped])
    opt.zero_grad()
    mean_loss(cfg, *shipped).backward()
    opt.step()
    for got, want in zip(shipped, ref):
        assert torch.allclose(got.detach(), want, rtol=1e-11, atol=1e-13)


def test_program_is_batch_sgd():
    """`batch_mlp_t_steps_executed`: with the program's arrays as weights (U = [g_0 .. g_(d−1)], v = g_d, W_0), T executed
    batch-SGD steps (Lean's step) give, on EVERY input b < B + E (batch and evaluation), the program moment
    f_(tP+b), and the first layer h1_(tP+b) and readout weights v_(tP+b) are the program's rows (W_t is never
    formed in the program)."""
    cfg = _inputs_case(T=2)
    n = 120
    g, m, w, (h1, h2, vv, _) = _run(cfg, n, torch.Generator().manual_seed(9))
    U = torch.stack(g[:cfg.d], dim=1)
    W, v = w, g[cfg.d]
    X = torch.tensor(cfg.X, dtype=D)
    for t in range(cfg.T + 1):
        h1u, h2u, f = _forward(cfg, U, W, v, X)
        for b in range(cfg.P):
            s = t * cfg.P + b
            assert abs(float(f[b]) - m[cfg.out_idx(s)]) < 1e-9, (t, b, float(f[b]), m[cfg.out_idx(s)])
            assert torch.allclose(h1u[b], h1(g, m, s), rtol=1e-9, atol=1e-11)
            assert torch.allclose(h2u[b], h2(g, m, s), rtol=1e-9, atol=1e-11)
            assert torch.allclose(v, vv(g, m, s), rtol=1e-9, atol=1e-11)
        if t < cfg.T:
            U, W, v = _lean_step(cfg, U, W, v)
    outs = [m[cfg.out_idx(s)] for s in range(cfg.nb)]
    assert abs(outs[cfg.N] - outs[0]) > 1e-3 and abs(outs[cfg.N + 3] - outs[3]) > 1e-3   # training moves the outputs


def _val(mono, n):
    return mono.value({"width": float(n)})


def test_engine_sgd_rules_are_this_network():
    """The engine's μP SGD rules for mlp(depth=2) (W_in: init Θ(1), lr ∝ n; W_h1: init n^-1/2, lr Θ(1); W_out: init 1/n,
    lr 1/n) rendered in their gauge (w_in = U, w_h = W/√n, w_out = v/n, no multipliers) run the same batch steps."""
    d = derive_for(mlp(depth=2, act="tanh", biases=False), SGD)
    rules = parameterize(d, SGD)
    n = 128
    for name, init, lr in (("W_in", 0, 1), ("W_h1", -0.5, 0), ("W_out", -1, -1)):
        r = rules[name]
        assert math.isclose(_val(r.init_std, n), n ** init) and math.isclose(_val(r.lr, n), n ** lr)
    cfg = _inputs_case(T=3)
    gen = torch.Generator().manual_seed(5)
    U = torch.randn(n, cfg.d, generator=gen, dtype=D)
    W = torch.randn(n, n, generator=gen, dtype=D)
    v = torch.randn(n, generator=gen, dtype=D)
    ref = []
    cur = (U, W, v)
    for t in range(cfg.T + 1):
        ref.append(_outputs(cfg, *cur).detach())
        cur = _lean_step(cfg, *cur)
    params = [U.clone().requires_grad_(True), (W / math.sqrt(n)).requires_grad_(True),
              (v / n).reshape(1, n).requires_grad_(True)]
    names = ("W_in", "W_h1", "W_out")
    opt = EngineOptimizer([dict(optimizer=SGD, params=[p], lr=cfg.eta * _val(rules[k].lr, n), direction="sgd", betas=(0.0, 0.0))
                           for p, k in zip(params, names)])
    X = torch.tensor(cfg.X, dtype=D)
    y = torch.tensor(cfg.y[:cfg.B], dtype=D)

    def out(x):
        h1 = torch_ops.linear(x, params[0], 1, 1)
        h2 = torch_ops.linear(torch.tanh(h1), params[1], 1, 1)
        return torch_ops.linear(torch.tanh(h2), params[2], 1, 1)[..., 0]
    for t in range(cfg.T + 1):
        f = out(X)
        assert torch.allclose(f.detach(), ref[t], rtol=1e-9, atol=1e-10), (t, f.detach(), ref[t])
        if t == cfg.T:
            break
        opt.zero_grad()
        torch.nn.functional.softplus(-y * f[:cfg.B]).mean().backward()
        opt.step()


# ----- the limit --------------------------------------------------------------------------------------------------

def _limit_case(span=False):
    # d = 2, two batch inputs (not parallel: the Gram matrix is nonsingular here; the Lean theorem does not need it)
    # and one evaluation input; T = 1 step, labels (+1, −1), a large step so that the output moves by Θ(1)
    return Cfg([[1.0, 0.0], [0.6, 0.8], [-0.3, 0.9]], labels=[1.0, -1.0], E=1, T=1, eta=2.0, span=span)


def _stats(cfg, g, m, fns, lib):
    """The outputs f_(tP+b) (all inputs, before and after the step), degree-1 (second-moment) averages of G-vars, and
    averages of the Lipschitz φ = relu / |.| of the trained first layer, second layer and readout weights after the
    step (`batch_mlp_trained_averages`; h1F etc. evaluated on the rows g and the moments m)."""
    h1, h2, vv, _ = fns
    relu = (lambda x: x.clamp(min=0)) if lib is torch else (lambda x: np.maximum(x, 0))
    ab = torch.abs if lib is torch else np.abs
    ms = [float((g[cfg.f_idx(s)] ** 2).mean()) for s in (0, 3, 4)] + [float((g[cfg.b_idx(s)] ** 2).mean()) for s in (0, 1)]
    if cfg.span:
        ms = [m[cfg.p_idx(0, 0)], m[cfg.p_idx(0, 3)], m[cfg.q_idx(0, 0)],
              m[cfg.o + 2 * cfg.N + 3 + cfg.bsz * 3]]
    trained = ([float(relu(h1(g, m, s)).mean()) for s in (3, 4, 5)] + [float(relu(h2(g, m, s)).mean()) for s in (3, 4, 5)]
               + [float(ab(vv(g, m, 3)).mean())])
    return ([m[cfg.out_idx(s)] for s in range(cfg.nb)] + ms + ([] if cfg.span else [float((g[cfg.f_idx(0)] * g[cfg.f_idx(3)]).mean())])
            + trained)


def _limit_errors(cfg, kind, widths=(256, 1024, 2048), seeds=4, samples=60_000, *, kink_delta=()):
    prog = _prog(cfg, np, kind)
    _, L, z, m = _limit_m(prog[:5], samples=samples, seed=0)
    target = np.array(_stats(cfg, z, m, prog[5], np))
    mass = _kink_mass(cfg, kink_delta, z, m, prog[5]) if kink_delta else None
    del z, m
    errs = []
    for width in widths:
        gen = torch.Generator().manual_seed(300 + width)
        sims = np.array([_stats(cfg, g, mm, fns, torch)
                         for g, mm, _, fns in (_run(cfg, width, gen, kind, fast=True) for _ in range(seeds))])
        errs.append(np.sqrt(np.mean((sims - target) ** 2, axis=0)) / np.maximum(np.abs(target), 0.1))
    return L, target, np.array(errs), mass


def test_batch_limit_numeric():
    """`batch_mlp_t_steps_free` / `batch_mlp_t_steps_executed_free` / `batch_mlp_trained_averages`: the executed outputs
    f_(tP+b) on the batch inputs and on the evaluation input, before and after the batch step, second-moment averages of
    the program's G-vars, and averages of relu / |.| of the trained first layer, second layer and readout weights approach
    the limit row map's values (Monte Carlo over `zG K θ*`), the error shrinking with the width (~ n^-1/2)."""
    cfg = _limit_case(span=True)
    g, m, W, _ = _run(cfg, 20, torch.Generator().manual_seed(7))
    params = (torch.stack(g[:cfg.d], dim=1), W, g[cfg.d])
    for t in range(cfg.T + 1):
        expected = torch.as_tensor([m[cfg.out_idx(t * cfg.P + b)] for b in range(cfg.P)], dtype=D)
        torch.testing.assert_close(_outputs(cfg, *params), expected, atol=1e-12, rtol=0)
        params = _lean_step(cfg, *params)
    _, target, errs, _ = _limit_errors(cfg, "tanh")
    assert np.max(np.abs(target[3:6] - target[:3])) > 0.15               # one batch step moves the outputs by Θ(1)
    assert np.all(errs[-1] < 0.15), (errs, target)
    assert errs[-1].mean() < 0.7 * errs[0].mean(), (errs, target)


def _kink_mass(cfg, delta, z, m, fns):
    """P(|h1_s| < δ) and P(|h2_s| < δ) for each s and δ under the limit row map: the kink arguments of the relu program
    (`KinksOK`: no atom at 0). Without an atom it shrinks like δ; an atom of mass p keeps it ≥ p."""
    h1, h2 = fns[:2]
    return np.array([[float(np.mean(np.abs(h(z, m, s)) < d)) for d in delta] for h in (h1, h2) for s in range(cfg.nb)])


def _w_uses(cfg):
    return [cfg.f_idx(s) for s in range(cfg.nb)] + [cfg.b_idx(s) for s in range(cfg.N) if s % cfg.P < cfg.B]


def _freshness(cfg, L):
    """The numeric FwdFresh and BwdFresh of the limit Cholesky factor L (`Cfg.cholL`, as in `batch_relu_kinks_ok`):
    per sub-step s ≥ P, the residual norm of the forward row of s after projecting out the rows of the batch
    sub-steps before cut s (FwdFresh: > 0), and the least over the sign sets S of the previous step's batch
    sub-steps with some nonzero ⟨x_q, x_s⟩ of the largest |Σ_S ⟨x_q, x_s⟩ L_(bIdx q, bIdx q')| over q' (BwdFresh: > 0;
    inf when no S has a nonzero gram entry)."""
    def entry(k, j):
        return L[k, j] if j <= k else 0.0           # lower triangle incl. the diagonal must be present

    def row(k):
        return np.array([entry(k, j) for j in range(cfg.K)])
    fwd, bwd = {}, {}
    for s in range(cfg.P, cfg.nb):
        rows = [row(cfg.f_idx(q)) for q in range(cfg.cut(s)) if q % cfg.P < cfg.B]
        v = row(cfg.f_idx(s))
        A = np.array(rows).T
        fwd[s] = float(np.linalg.norm(v - A @ np.linalg.lstsq(A, v, rcond=None)[0]))
        step = [q for q in range(cfg.cut(s) - cfg.P, cfg.cut(s)) if q % cfg.P < cfg.B]
        best = np.inf
        for r in range(1, len(step) + 1):
            for S in itertools.combinations(step, r):
                g = [cfg.gram(q % cfg.P, s % cfg.P) for q in S]
                if any(abs(x) > 1e-12 for x in g):
                    best = min(best, max(abs(sum(gq * entry(cfg.b_idx(q), cfg.b_idx(q2))
                                                 for gq, q in zip(g, S))) for q2 in step))
        bwd[s] = best
    return fwd, bwd


FRESH_SAMPLES = 40_000
MC_C = 0.2                                      # an exactly zero entry reads ≤ 0.141 / √samples (7.1e-4 at 40k)
MC_FLOOR = MC_C / FRESH_SAMPLES ** 0.5          # = 1e-3: Monte-Carlo noise of the limit Cholesky entries


def test_relu_freshness_numeric():
    """`batch_relu_kinks_ok` (FwdFresh, BwdFresh, numerically at the generic and the repeated-input runs (T = 1), the
    repeated + dependent + evaluation inputs (T = 2) and the orthogonal-input linear-loss run of `wit2Cfg` (e0, e1,
    E = 0, T = 2, ℓ' ≡ 1, η = 1); the conflicting-label run is T = 2). The residuals of the limit Cholesky rows are
    Monte Carlo estimates whose noise floor is `MC_FLOOR` = MC_C / √samples (the reading of an exactly zero residual:
    3e-4..7e-4 at 40k samples). Fresh means ≥ 30 floors (observed least: 0.049 = 49 floors, the evaluation-input run's
    forward row; the `wit2Cfg` run, three seeds: forward least 195 floors, backward least 420 floors), failing means
    ≤ 3 floors (observed at most 7e-4 = 0.7 floor). Sub-steps whose example has zero Gram with every batch example of
    the previous step have no BwdFresh condition (no set S qualifies); they are checked separately, not folded into
    the minimum. For the same input with conflicting labels (the step cancels, the features repeat) FwdFresh and
    BwdFresh FAIL, while the limit kink mass (P(|h1_s| < δ), P(|h2_s| < δ)) still shrinks like δ: the conditions are
    not claimed necessary, and kink mass in this one example is the only evidence."""
    runs = {"generic": _limit_case(), "repeated": Cfg([[1.0, 0.0], [1.0, 0.0], [-0.3, 0.9]], labels=[1.0, 1.0], E=1,
                                                       T=1, eta=2.0), "inputs": _inputs_case(2),
            "wit2": Cfg([[1.0, 0.0], [0.0, 1.0]], labels=[0.0, 0.0], E=0, T=2, eta=1.0, linear_loss=True)}
    for name, cfg in runs.items():
        L = _limit_m(_prog(cfg, np, "relu")[:5], samples=FRESH_SAMPLES, seed=0)[1]
        fwd, bwd = _freshness(cfg, L)
        no_condition = [s for s, v in bwd.items() if v == np.inf]
        assert all(s % cfg.P >= cfg.B for s in no_condition), (name, no_condition)     # evaluation inputs only
        assert (name == "inputs") == bool(no_condition), (name, no_condition)
        least = min(min(fwd.values()), min(v for v in bwd.values() if v < np.inf))
        assert least > 30 * MC_FLOOR, (name, least / MC_FLOOR, "floors", fwd, bwd)
    conflict = Cfg([[1.0, 0.0], [1.0, 0.0], [-0.3, 0.9]], labels=[1.0, -1.0], E=1, T=2, eta=2.0)
    L = _limit_m(_prog(conflict, np, "relu")[:5], samples=FRESH_SAMPLES, seed=0)[1]
    fwd, bwd = _freshness(conflict, L)
    assert max(min(fwd.values()), min(bwd.values())) < 3 * MC_FLOOR, (min(fwd.values()) / MC_FLOOR,
                                                                      min(bwd.values()) / MC_FLOOR, "floors")
    prog = _prog(conflict, np, "relu")
    z, m = _limit_m(prog[:5], samples=60_000, seed=0)[2:]
    mass = _kink_mass(conflict, (0.1, 0.01, 0.001), z, m, prog[5])
    assert np.all(mass[:, 1:] < 0.2 * mass[:, :-1]), mass


def test_relu_batch_limit_numeric():
    """`batch_relu_mlp_t_steps` / `batch_relu_trained_averages` (conditional on KO): for generic inputs the limit pivots
    of every use of W are positive and the executed relu program approaches the limit, as for tanh. For a REPEATED input
    (same label, so the step moves the outputs) the pivot of the second forward use is zero (ND fails: the repeated
    input has the same relu(h1) as the first), and the executed program still approaches the limit: the theorem needs no
    pivot hypothesis. At both runs KO holds numerically: the limit mass of every kink argument near 0 shrinks like δ."""
    cfg = _limit_case()
    delta = (0.1, 0.01, 0.001)
    L, target, errs, mass = _limit_errors(cfg, "relu", kink_delta=delta)
    assert min(L[k, k] for k in _w_uses(cfg)) > 0.05, {k: L[k, k] for k in _w_uses(cfg)}
    assert np.max(np.abs(target[3:6] - target[:3])) > 0.1
    assert np.all(errs[-1] < 0.25), (errs, target)
    assert errs[-1].mean() < 0.7 * errs[0].mean(), (errs, target)
    rep = Cfg([[1.0, 0.0], [1.0, 0.0], [-0.3, 0.9]], labels=[1.0, 1.0], E=1, T=1, eta=2.0)
    Lr, target_r, errs_r, mass_r = _limit_errors(rep, "relu", kink_delta=delta)
    assert Lr[rep.f_idx(1), rep.f_idx(1)] < 1e-5 and Lr[rep.f_idx(0), rep.f_idx(0)] > 0.1
    assert np.max(np.abs(target_r[3:6] - target_r[:3])) > 0.3, target_r    # measured 0.61
    assert np.all(errs_r[-1] < 0.25), (errs_r, target_r)
    assert errs_r[-1].mean() < 0.7 * errs_r[0].mean(), (errs_r, target_r)
    for mass in (mass, mass_r):
        assert np.all(mass[:, 1:] < 0.2 * mass[:, :-1]), mass       # measured ratio ≈ 0.1
