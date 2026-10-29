"""Checks for the finite-width rank-S Adam identities and the executed attention Adam program
(`attention_adam_t_steps_executed`): the Python transcription of the program (`Programs.AttentionAdam.Prog`: G-vars
by the executed op, Q/K/V/Y/gA as G-var minus eta times the exact OUTER average of the summed Adam updates, scores,
outputs and <gA, V>_n as moments) equals the shipped `EngineOptimizer` Adam run of the attention network at finite
width, and the run is the engine's muP Adam rule set (`derive_for`) in another gauge. `AttnProg` is the same program
as a spec for `_limit_m`: the proved limits at one position (`attention_adam_pos0_limit`, S = 1, T = 2) and after one
step at two positions (`attention_adam_step1_limit`, S = d = 2) are checked against a Monte Carlo of the ideal
program; the W_O pivots of the shipped run are checked against the structural prediction of `Prog.PerpRel`."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, derive_for, parameterize, torch_ops
from tensor_engine.calculus import Elementwise
from tensor_engine.claims import (AREAS, ATTENTION_ADAM_INIT_PIVOTS, ATTENTION_ADAM_LIMIT,
                                  ATTENTION_ADAM_MATRIX_INVARIANT, ATTENTION_ADAM_OUTER_CONSISTENT,
                                  ATTENTION_ADAM_POS0_LIMIT, ATTENTION_ADAM_RANK_S_OUTER,
                                  ATTENTION_ADAM_RANK_S_OUTER_REGULAR, ATTENTION_ADAM_RUN_EXECUTED,
                                  ATTENTION_ADAM_STEP1_LIMIT, ATTENTION_ADAM_STEP1_PIVOT_VANISHES,
                                  ATTENTION_ADAM_STEP2_LIMIT, ATTENTION_ADAM_STEP2_PIVOTS,
                                  ATTENTION_ADAM_STEP1_OUTPUT_SIGN, ATTENTION_ADAM_STEP2_RELATION,
                                  ATTENTION_ADAM_STEP2_WITNESS,
                                  ATTENTION_ADAM_T_STEPS_EXECUTED, ATTENTION_ADAM_WEIGHTS_RANK_S)
from tensor_engine.primitives.attend import attend
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.torch_optim import EngineOptimizer

from .adam_programs import adam_hist, check_limit, outer_avg, outer_avg_T, run_program
from .test_claims_attention_limit import _engine_graph

D = torch.float64
ETA, EPS0, BETAS = 0.5, 0.3, (0.9, 0.99)


def test_attention_adam_claims_are_registered():
    for claim in (ATTENTION_ADAM_RANK_S_OUTER, ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
                  ATTENTION_ADAM_MATRIX_INVARIANT, ATTENTION_ADAM_RUN_EXECUTED,
                  ATTENTION_ADAM_WEIGHTS_RANK_S, ATTENTION_ADAM_T_STEPS_EXECUTED,
                  ATTENTION_ADAM_OUTER_CONSISTENT, ATTENTION_ADAM_INIT_PIVOTS, ATTENTION_ADAM_LIMIT,
                  ATTENTION_ADAM_POS0_LIMIT, ATTENTION_ADAM_STEP1_LIMIT, ATTENTION_ADAM_STEP1_PIVOT_VANISHES,
                  ATTENTION_ADAM_STEP2_PIVOTS, ATTENTION_ADAM_STEP2_LIMIT, ATTENTION_ADAM_STEP2_RELATION,
                  ATTENTION_ADAM_STEP1_OUTPUT_SIGN, ATTENTION_ADAM_STEP2_WITNESS):
        assert claim in AREAS["AttentionAdam"].CLAIMS


def _wo_input_grams(S, dim, n, seed):
    """The t = 0 forward inputs of W_O, A_0p = sum_q P_pq V_q with V = H W_V^T/sqrt(n), H = x U^T: their empirical
    Gram (1/n) A A^T and its limit (P X)(P X)^T, P the uniform causal attention (the limit scores are 0)."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(S, dim, generator=gen, dtype=D)
    U = torch.randn(n, dim, generator=gen, dtype=D)
    Wq, Wk, Wv = (torch.randn(n, n, generator=gen, dtype=D) for _ in range(3))
    H = x @ U.T
    Q, K, V = (H @ w.T / math.sqrt(n) for w in (Wq, Wk, Wv))
    A = causal_softmax((Q @ K.T / n).unsqueeze(0))[0] @ V
    Pbar = torch.tril(torch.ones(S, S, dtype=D)) / torch.arange(1, S + 1, dtype=D)[:, None]
    return A @ A.T / n, Pbar @ x @ x.T @ Pbar.T


def test_wo_forward_pivots_need_independent_tokens():
    """The limit Gram of the t = 0 forward W_O inputs is (P X)(P X)^T: sufficiency of independent x_p is
    `attention_adam_init_pivots` (Lean); this test checks necessity numerically (rank X < S, here d < S, gives a
    singular Gram at every width) and that the empirical Gram approaches the limit."""
    for seed in range(3):
        emp, lim = _wo_input_grams(3, 3, 1500, seed)
        assert torch.linalg.eigvalsh(lim)[0] > 0                         # independent x_p: nondegenerate limit
        assert (emp - lim).abs().max() < 0.15 * lim.abs().max()
        emp, lim = _wo_input_grams(3, 2, 300, seed)
        assert torch.linalg.matrix_rank(lim) == 2 and torch.linalg.matrix_rank(emp) == 2   # d < S: a zero pivot



def _wo_pivots(S, T, n, seed, y=None, eps0=EPS0):
    """Squared Cholesky pivots of the empirical Grams (1/n) of the W_O inputs of the shipped `EngineOptimizer` Adam run
    (mult gauge, orthonormal tokens x, d = 3, logistic loss softplus(-y_p f_p), labels y (default 1), so ℓ' never
    vanishes): forward A_tp (t <= T, p < S, in index order) and transposed v_t (t < T); also x and the per-step
    attention weights P_t and outputs f_t."""
    gen = torch.Generator().manual_seed(seed)
    y = torch.ones(S, dtype=D) if y is None else torch.tensor(y, dtype=D)
    x = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=D))[0][:S]
    H = x @ torch.randn(n, 3, generator=gen, dtype=D).T
    params = [torch.randn(n, n, generator=gen, dtype=D).requires_grad_() for _ in range(4)]
    params.append(torch.randn(n, generator=gen, dtype=D).requires_grad_())
    lrs = [ETA / math.sqrt(n)] * 4 + [ETA]
    epss = [eps0 / (n * math.sqrt(n))] * 4 + [eps0 / n]
    opt = EngineOptimizer([{"params": [p], "lr": lr, "eps": e, "direction": "adam"}
                           for p, lr, e in zip(params, lrs, epss)], betas=BETAS)
    fwd, bwd, steps = [], [], []
    for t in range(T + 1):
        Q, K, V = (H @ params[m].T / math.sqrt(n) for m in range(3))
        P = causal_softmax(torch_ops.contract(Q.unsqueeze(0), K.unsqueeze(0), 1, 1.0 / n))
        A = attend(P, V.unsqueeze(0))[0]
        f = A @ params[3].T / math.sqrt(n) @ params[4] / n
        fwd.append(A.detach().clone())
        steps.append((P[0].detach().clone(), f.detach().clone()))
        if t == T:
            break
        bwd.append(params[4].detach().clone().unsqueeze(0))
        opt.zero_grad()
        torch.nn.functional.softplus(-y * f).sum().backward()
        opt.step()
    pivots = lambda X: torch.diagonal(torch.linalg.cholesky(X @ X.T / n)) ** 2
    return pivots(torch.cat(fwd)), pivots(torch.cat(bwd)), x, steps


def test_wo_pivots_one_position_only():
    """At S = 1 every forward and transposed W_O pivot (here T = 3) is positive and, relative to the first, does not
    shrink from n = 512 to n = 2048, as for a nonzero limit (`attention_adam_pos0_limit` at S = 1). For S = 2 the
    step-1 input at p = 1 adds no direction: its pivot is ~0 at finite n (a finite-width check of
    `attention_adam_step1_pivot_vanishes`, not of the limit), while the one at p = 0 is not."""
    for seed in range(3):
        rel = []
        for n in (512, 2048):
            fwd, bwd, _, _ = _wo_pivots(1, 3, n, seed)
            rel.append(torch.cat([fwd / fwd[0], bwd / bwd[0]]))
        assert (rel[0] > 0).all() and (rel[1] > 0.5 * rel[0]).all()
        two, _, _, _ = _wo_pivots(2, 1, 1024, seed)
        assert two[2] > 0.02 * two[0]
        assert two[3] < 1e-5 * two[0]


def test_out10_sign_shipped_run():
    """`attention_adam_step1_output_sign` (`Prog.out10_sign`) on the shipped run at S = 2, T = 1
    (orthonormal tokens, logistic loss, eta > 0): f_10 has the sign of -<x_0, k_0>, k_0 at the run's step-0 moments.
    Labels (1, 1): <x_0, k_0> ~ -0.75, f_10 ~ 0.6-0.75; labels (1, -3): <x_0, k_0> ~ 0.18-0.3 and f_10 ~ -0.17 to
    -0.26, the opposite of the sign position 0's own label pushes f_0 to. n = 1024, 3 seeds; |<x_0, k_0>| > 0.1 and
    -sign(<x_0, k_0>) f_10 > 0.1 (min measured 0.17)."""
    for labels in ((1.0, 1.0), (1.0, -3.0)):
        y = torch.tensor(labels, dtype=D)
        for seed in range(3):
            _, _, x, steps = _wo_pivots(2, 1, 1024, seed, y=labels)
            P0, f0 = steps[0]
            x0k0 = x[0] @ ((P0.T @ (-y * torch.sigmoid(-y * f0))) @ x)
            f10 = steps[1][1][0]
            assert abs(x0k0) > 0.1 and -x0k0.sign() * f10 > 0.1, (labels, seed, x0k0, f10)


def test_wo_pivots_follow_struct_rel():
    """`attention_adam_limit`'s StructRel branch at S = 3, T = 2, loss at every position. With k_r = sum_q kappa_rq
    x_q, kappa_rq = sum_p P_rpq l'_p(f_rp) and w_p = sum_q P_tpq x_q (the shipped run's finite-width moments),
    PerpRel (hence StructRel) holds at (t, p) for every p >= t when M_t = (<w_p', k_r>)_(r, p' < t) is nonsingular: the
    uses (1, 1), (1, 2), (2, 2) are predicted degenerate; (1, 0) is proved nonzero (`Prog.pivot_fo1_pos0`), (2, 0) is
    proved nonzero when <x_0, k_0> != 0, k_1 != 0 and beta1 > 0 at the limit moments (`Prog.pivot_fo2`,
    `Prog.perpRel_of_structRel_two`, `Prog.not_perpRel_zero`), (2, 1) when moreover PerpRel fails there (not proved
    for this configuration; the finite-width M_2 below is its evidence). The configuration keeps (2, 0), (2, 1)
    detectable. Labels (1, -1, 1): with all labels 1,
    k_0, k_1 are nearly parallel (cos >= 0.99), M_2 is near singular (smallest singular value of the normalised M_2
    <= 0.05), so (2, 1) is near PerpRel. Base eps 0.03: at eps 0.3, (2, 1) is undetectable (relative pivot <= 2e-6
    although sigma_min(M_2) is 0.12-0.21; heuristically Adam is then near linear, the rank-one W_V gradient
    v^_r (x) k_r adds one direction per step, and (2, 1) gets one only from Adam's nonlinearity). Here sigma_min of
    the normalised M_t > 0.2 (measured >= 0.26). Per use, 3 seeds, n = 256 and 2048: degenerate relative pivots
    < 1e-5 (max measured 2.5e-6) with seed geometric mean shrinking (ratio n = 2048 / 256 < 0.6, max measured 0.30);
    the others > 2e-5 (min measured 9.5e-5, at (2, 1)) and not shrinking (ratio > 0.5, min measured 0.84; 0.88 at
    (2, 1))."""
    labels, degenerate, other = (1.0, -1.0, 1.0), [4, 5, 8], [1, 2, 3, 6, 7]
    y = torch.tensor(labels, dtype=D)
    rel = {}
    for n in (256, 2048):
        rel[n] = []
        for seed in range(3):
            fwd, _, x, steps = _wo_pivots(3, 2, n, seed, y=labels, eps0=0.03)
            k = torch.stack([(P.T @ (-y * torch.sigmoid(-y * f))) @ x for P, f in steps[:2]])
            for t in (1, 2):
                w = steps[t][0][:t] @ x
                M = (k[:t] / k[:t].norm(dim=1, keepdim=True)) @ (w / w.norm(dim=1, keepdim=True)).T
                assert torch.linalg.svdvals(M).min() > 0.2, (t, M)
            rel[n].append(fwd / fwd[0])
        rel[n] = torch.stack(rel[n])
        assert (rel[n][:, degenerate] < 1e-5).all() and (rel[n][:, other] > 2e-5).all(), (n, rel[n])
    gmean = lambda r: r.log().mean(0).exp()
    assert (gmean(rel[2048][:, other]) > 0.5 * gmean(rel[256][:, other])).all(), rel
    assert (gmean(rel[2048][:, degenerate]) < 0.6 * gmean(rel[256][:, degenerate])).all(), rel


def _program(H, W, v0, y, T, betas):
    """`Prog`, transcribed: per step the rows Q/K/V = W H/sqrt(n) - eta zf, scores <Q_p, K_q>_n, A = P V,
    Y = g^fo - eta zf_3, f = <v, Y>_n, gA_p = l'(f_p) (g^bo - eta za) with g^bo = W_O^T v/sqrt(n), <gA_p, V_q>_n, dS,
    gV, gQ, gK; zf_i = (1/n) sum_j Dsum_ij x_j and za_j = (1/n) sum_l Dsum_lj v_l with Dsum the summed base-eps Adam
    updates of the scaled gradient histories sum_p lft_p,i rgt_p,j (`qM`); v_t = v_0 - eta sum adS(sum_p l'(f_rp) Y_rp).
    Returns per step (f, scores, P, Y, v, <gA, V>_n)."""
    n = H.shape[1]
    rs = 1 / math.sqrt(n)
    states = [{} for _ in range(5)]
    Dsum = [torch.zeros(n, n, dtype=D) for _ in range(4)]
    v = v0.clone()
    out = []
    for t in range(T + 1):
        Q, K, V = (H @ W[m].T * rs - ETA * H @ Dsum[m].T / n for m in range(3))
        sc = Q @ K.T / n
        P = causal_softmax(sc.unsqueeze(0))[0]
        A = P @ V
        Y = A @ W[3].T * rs - ETA * A @ Dsum[3].T / n
        f = Y @ v / n
        gA = (f - y)[:, None] * (v @ W[3] * rs - ETA * v @ Dsum[3] / n)[None, :]
        dP = gA @ V.T / n
        out.append((f, sc, P, Y, v.clone(), dP))
        if t == T:
            break
        gy = (f - y)[:, None] * v[None, :]
        dS = P * (dP - (dP * P).sum(1, keepdim=True))
        gV, gQ, gK = P.T @ gA, dS @ K, dS.T @ Q
        for m, G in enumerate((gQ.T @ H, gK.T @ H, gV.T @ H, gy.T @ A)):
            Dsum[m] += Elementwise().execute(G, states[m], t + 1, betas, EPS0)
        v = v - ETA * Elementwise().execute((f - y) @ Y, states[4], t + 1, betas, EPS0)
    return out


def _torch_run(H, W, v0, y, T, gauge, rules, betas):
    """torch autograd + `EngineOptimizer` Adam, per step (f, scores, P, Y, v, dL/dP) in the multiplier gauge.
    gauge 'mult': the Lean network (multipliers 1/sqrt(n) and 1/n; lr eta/sqrt(n), eps eps0/(n sqrt(n)) on W_Q, W_K,
    W_V, W_O; lr eta, eps eps0/n on v: `lrv`, `epsv`). gauge 'engine': W~ = W/sqrt(n), v~ = v/n, no multipliers, lr
    and eps read from the engine's rules, so the two runs agreeing ties `lrv`, `epsv` to the engine."""
    n = H.shape[1]
    names = ("W_q", "W_k", "W_v", "W_o", "readout")
    if gauge == "mult":
        params = [w.clone().requires_grad_() for w in W] + [v0.clone().requires_grad_()]
        wm, vm, vscale = 1 / math.sqrt(n), 1 / n, 1.0
        lrs = [ETA / math.sqrt(n)] * 4 + [ETA]
        epss = [EPS0 / (n * math.sqrt(n))] * 4 + [EPS0 / n]
    else:
        params = [(w / math.sqrt(n)).requires_grad_() for w in W] + [(v0 / n).requires_grad_()]
        wm, vm, vscale = 1.0, 1.0, float(n)
        val = lambda mono: mono.value({"width": float(n)})
        lrs = [ETA * val(rules[k].lr) for k in names]
        epss = [EPS0 * val(rules[k].eps) for k in names]
    opt = EngineOptimizer([{"params": [p], "lr": lr, "eps": e, "direction": "adam"}
                           for p, lr, e in zip(params, lrs, epss)], betas=betas)
    out = []
    for t in range(T + 1):
        Q, K, V = (H @ params[m].T * wm for m in range(3))
        sc = torch_ops.contract(Q.unsqueeze(0), K.unsqueeze(0), 1, 1.0 / n)
        P = causal_softmax(sc)
        P.retain_grad()
        A = attend(P, V.unsqueeze(0))[0]
        Y = A @ params[3].T * wm
        f = Y @ params[4] * vm
        opt.zero_grad()
        (0.5 * (f - y) ** 2).sum().backward()
        out.append(tuple(z.detach().clone() for z in (f, sc[0], P[0], Y, params[4] * vscale, P.grad[0])))
        if t < T:
            opt.step()
    return out


@pytest.mark.parametrize("S,dim,betas", [(3, 2, (0.9, 0.99)), (2, 3, (0.9, 0.99)), (3, 4, (0.5, 0.9))])
def test_executed_program_is_the_shipped_adam_run(S, dim, betas):
    """`attention_adam_t_steps_executed` (transcribed): outputs, scores, attention weights, Y_tp, v_t and
    <gA_tp, V_tq>_n (= dL/dP, autograd) equal the shipped run in both gauges; the engine's muP Adam rules are
    W_q/k/v/o init n^-1/2, lr and eps ~ 1/n, readout init 1/n, lr ~ 1/n, eps Theta(1)."""
    d = derive_for(_engine_graph(), ADAM)
    rules = parameterize(d, ADAM)
    T, n = 3, 48
    val = lambda mono: mono.value({"width": float(n)})
    for name, init, lr, eps in (("W_q", -0.5, -1, -1), ("W_k", -0.5, -1, -1), ("W_v", -0.5, -1, -1),
                                ("W_o", -0.5, -1, -1), ("readout", -1, -1, 0)):
        r = rules[name]
        assert math.isclose(val(r.init_std), n ** init) and math.isclose(val(r.lr), n ** lr)
        assert math.isclose(val(r.eps), n ** eps)
    assert val(d.factors["scores"]) == 1 / n
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(S, dim, generator=gen, dtype=D)
    y = torch.randn(S, generator=gen, dtype=D)
    U = torch.randn(n, dim, generator=gen, dtype=D)
    W = [torch.randn(n, n, generator=gen, dtype=D) for _ in range(4)]
    v0 = torch.randn(n, generator=gen, dtype=D)
    H = x @ U.T
    prog = _program(H, W, v0, y, T, betas)
    for gauge in ("mult", "engine"):
        ref = _torch_run(H, W, v0, y, T, gauge, rules, betas)
        for t in range(T + 1):
            for a, b in zip(prog[t], ref[t]):
                torch.testing.assert_close(a, b, rtol=0, atol=1e-9)
    assert (prog[T][0] - prog[0][0]).abs().max() > 0.05           # the run moves the outputs by Theta(1)


class _Missing(Exception):
    """A row quantity needs a G-var or moment beyond those available."""


class AttnProg:
    """`Programs.AttentionAdam.Prog` for tokens x (S x d), targets y (loss 0.5 (f - y)^2) and T steps, transcribed: the
    slot layout (`idx`, `K`), `aMat` / `aTr`, `phiRow` / `psiRow`, and the row functions (`xR`, `pR`, `aR`, `yR`, `vR`,
    `gAR`, `dSR`, `lft`, `rgt`), the outer events zf / za as averages over the given rows (`qM`: the summed base-eps
    Adam updates of the histories sum_p lft_p rgt_p)."""

    def __init__(self, x, y, T, wo_outer=True):
        self.x, self.y, self.T = np.asarray(x, dtype=float), np.asarray(y, dtype=float), T
        self.wo_outer = wo_outer        # False: drop W_O's forward outer term (a mutation the limit check must reject)
        self.S, self.d = self.x.shape
        self.R = self.S * self.S + self.d + 1
        self.K = (11 + 10 * T) * self.R
        S, d = self.S, self.d
        slots = [("emb", c) for c in range(d)] + [("rd",)] + [("fw", mu, p) for mu in range(3) for p in range(S)]
        for t in range(T + 1):
            slots += [("zf", mu, t, p) for mu in range(4) for p in range(S)] + [("sc", t, p, q) for p in range(S)
                                                                            for q in range(S)]
            slots += [("fo", t, p) for p in range(S)] + [("fm", t, p) for p in range(S)] + [("bo", t), ("za", t)]
            slots += [("dp", t, p, q) for p in range(S) for q in range(S)]
        self.dec = {self.idx(s): s for s in slots if self.idx(s) < self.K}

    def idx(self, s):
        S, d = self.S, self.d
        kind = s[0]
        major, minor = {
            "emb": lambda: (0, s[1]), "rd": lambda: (0, d), "fw": lambda: (1 + s[1], s[2]),
            "zf": lambda: (4 + 10 * s[2] + s[1] + 2 * (s[1] // 3), s[3]), "sc": lambda: (7 + 10 * s[1], s[2] * S + s[3]),
            "fo": lambda: (8 + 10 * s[1], s[2]), "fm": lambda: (10 + 10 * s[1], s[2]), "bo": lambda: (11 + 10 * s[1], 0),
            "za": lambda: (12 + 10 * s[1], 0), "dp": lambda: (13 + 10 * s[1], s[2] * S + s[3])}[kind]()
        return major * self.R + minor

    def rows(self, g, m, lib, cache, upto):
        """The rows and events of steps t <= upto as far as g, m allow, as a dict (key, t, ...) -> value."""
        S, out = self.S, {}
        G = lambda s: g[self.idx(s)] if self.idx(s) < len(g) else _raise()
        M = lambda s: m[self.idx(s)] if self.idx(s) < len(m) else _raise()
        dl = lambda p, f: f - self.y[p]
        try:
            H = [sum(self.x[p, a] * G(("emb", a)) for a in range(self.d)) for p in range(S)]
            out["H"] = H
            lft, rgt, gv, vsum = [[] for _ in range(4)], [[] for _ in range(4)], [], 0.0
            for t in range(upto + 1):
                X = [[G(("fw", mu, p)) - ETA * self._outer(cache, ("zf", mu, t), lft[mu], rgt[mu], H, lib)[:, p]
                      for p in range(S)] for mu in range(3)]
                out["X", t] = X
                sc = [[M(("sc", t, p, q)) for q in range(S)] for p in range(S)]
                P = [_causal_softmax_row(sc[p], p) for p in range(S)]
                A = [sum(P[p][q] * X[2][q] for q in range(S)) for p in range(S)]
                out["A", t] = A
                zf3 = self._outer(cache, ("zf", 3, t), lft[3], rgt[3], A, lib)
                Y = [G(("fo", t, p)) - ETA * self.wo_outer * zf3[:, p] for p in range(S)]
                out["Y", t] = Y
                v = G(("rd",)) - ETA * vsum
                out["v", t] = v
                f = [M(("fm", t, p)) for p in range(S)]
                gv.append(sum(dl(p, f[p]) * Y[p] for p in range(S)))
                vsum = vsum + adam_hist(gv, lib)
                bo = G(("bo", t)) - ETA * self._outer_T(cache, ("za", t), lft[3], rgt[3], v, lib)
                gA = [dl(p, f[p]) * bo for p in range(S)]
                out["gA", t] = gA
                dP = [[M(("dp", t, p, q)) for q in range(S)] for p in range(S)]
                dS = [[P[p][q] * (dP[p][q] - sum(dP[p][j] * P[p][j] for j in range(S))) for q in range(S)]
                      for p in range(S)]
                lft[0].append([sum(dS[p][k] * X[1][k] for k in range(S)) for p in range(S)])
                lft[1].append([sum(dS[p][q] * X[0][p] for p in range(S)) for q in range(S)])
                lft[2].append([sum(P[p][q] * gA[p] for p in range(S)) for q in range(S)])
                lft[3].append([dl(p, f[p]) * v for p in range(S)])
                for mu in range(3):
                    rgt[mu].append(H)
                rgt[3].append(A)
        except _Missing:
            pass
        return out

    def _outer(self, cache, key, a_hist, b_hist, xs, lib):
        """zf at every position p (column p): (1/N) sum_j Uf(sum_p' lft_ip' rgt_jp') x_jp (forward use)."""
        if key not in cache:
            cache[key] = outer_avg(a_hist, b_hist, torch.stack(xs, 1) if lib is torch else np.stack(xs, 1), lib,
                                   prods=_pos_prods)
        return cache[key]

    def _outer_T(self, cache, key, a_hist, b_hist, x, lib):
        """za: (1/N) sum_l Uf(sum_p' lft_lp' rgt_jp') x_l (transposed use)."""
        if key not in cache:
            cache[key] = outer_avg_T(a_hist, b_hist, x, lib, prods=_pos_prods)
        return cache[key]

    def prog(self):
        """(aMat, aTr, sigma = 1, phiRow, psiRow); one program per run (its closures share the run's outer events)."""
        cache: dict = {}
        mat = tuple({"fw": lambda s: s[1], "fo": lambda s: 3, "bo": lambda s: 3}.get(
            self.dec.get(k, ("",))[0], lambda s, k=k: k + 4)(self.dec.get(k)) for k in range(self.K))
        tr = tuple(self.dec.get(k, ("",))[0] == "bo" for k in range(self.K))

        def inputs(g, m, k, n, lib):
            s = self.dec.get(k, ("",))
            if s[0] == "fw":
                return self.rows(g, m, lib, cache, 0)["H"][s[2]]
            if s[0] == "fo":
                return self.rows(g, m, lib, cache, s[1])["A", s[1]][s[2]]
            if s[0] == "bo":
                return self.rows(g, m, lib, cache, s[1])["v", s[1]]
            return torch.ones(n, dtype=D) if lib is torch else np.ones(n)

        def moments(g, m, b, lib):
            s = self.dec.get(b, ("",))
            if s[0] not in ("sc", "fm", "dp"):
                return None
            r = self.rows(g, m, lib, cache, s[1])
            if s[0] == "sc":
                return r["X", s[1]][0][s[2]] * r["X", s[1]][1][s[3]]
            if s[0] == "fm":
                return r["v", s[1]] * r["Y", s[1]][s[2]]
            return r["gA", s[1]][s[2]] * r["X", s[1]][2][s[3]]
        return mat, tr, (1.0,) * self.K, inputs, moments


def _raise():
    raise _Missing


def _causal_softmax_row(sc, p):
    """`Ops.causalSoftmaxRow p`: softmax over the keys q <= p, 0 beyond."""
    top = max(sc[:p + 1], key=float)
    e = [math.exp(float(sc[q]) - float(top)) if q <= p else 0.0 for q in range(len(sc))]
    return [w / sum(e) for w in e]


def _pos_prods(a_hist, b_hist, lib, i0, i1):
    """The gradient history of the entries (rows i0:i1, all columns): sum_p a_rp (x) b_rp."""
    outer = torch.outer if lib is torch else np.outer
    return [sum(outer(a[p][i0:i1], b[p]) for p in range(len(a))) for a, b in zip(a_hist, b_hist)]


def _closed_form_direction(history, horizon, betas, eps):
    gradients = history[:horizon].sum(1)
    b1, b2 = betas
    powers = torch.arange(horizon - 1, -1, -1, dtype=history.dtype)
    m = (1 - b1) * torch.sum(b1 ** powers[:, None, None] * gradients, dim=0)
    v = (1 - b2) * torch.sum(b2 ** powers[:, None, None] * gradients.square(), dim=0)
    return (m / (1 - b1 ** horizon)) / ((v / (1 - b2 ** horizon)).sqrt() + eps)


@pytest.mark.parametrize("betas,eps", [((0.0, 0.5), 0.07), ((0.8, 0.95), 0.07),
                                         ((0.999, 1e-6), 0.13), ((0.2, 0.999), 0.03)])
def test_rank_s_adam_history_matches_closed_form(betas, eps):
    torch.manual_seed(731)
    history = torch.randn(4, 3, 5, 7, dtype=torch.float64)
    state = {}
    for horizon, gradient in enumerate(history.sum(1), 1):
        actual = Elementwise().execute(gradient, state, horizon, betas, eps)
        torch.testing.assert_close(actual, _closed_form_direction(history, horizon, betas, eps))


def test_attention_program_spec_is_the_executed_program():
    """`AttnProg` (the program spec the limit check runs) at width n equals `_program` (checked against the shipped
    run above) on the same arrays: H_p = sum_c x_pc g^emb_c, W = matrices 0-3, v_0 = g^rd."""
    S, dim, T, n = 2, 2, 2, 40
    gen = torch.Generator().manual_seed(11)
    x, y = torch.randn(S, dim, generator=gen, dtype=D), torch.randn(S, generator=gen, dtype=D)
    ap = AttnProg(x.numpy(), y.numpy(), T)
    g, m, W = run_program(ap.prog(), n, gen, shared=(0, 1, 2, 3))
    H = torch.stack(ap.rows(g, m, torch, {}, 0)["H"])
    ref = _program(H, W, g[ap.idx(("rd",))], y, T, (0.9, 0.99))
    for t in range(T + 1):
        f, sc, _, _, _, dP = ref[t]
        for p in range(S):
            assert abs(m[ap.idx(("fm", t, p))] - float(f[p])) < 1e-10
            for q in range(S):
                assert abs(m[ap.idx(("sc", t, p, q))] - float(sc[p, q])) < 1e-10
                if t < T:
                    assert abs(m[ap.idx(("dp", t, p, q))] - float(dP[p, q])) < 1e-10


def _check_limit(x, y, T, keys, zero_keys, samples, seeds_lim, seeds_exec):
    """`adam_programs.check_limit` on the attention program; the mutation drops W_O's forward outer term."""
    idx = AttnProg(x, y, T).idx
    return check_limit(lambda: AttnProg(x, y, T).prog(), lambda: AttnProg(x, y, T, False).prog(), idx, keys,
                       zero_keys, samples, seeds_lim, seeds_exec, shared=(0, 1, 2, 3))


@pytest.mark.slow
def test_attention_adam_pos0_limit_one_position():
    """`attention_adam_pos0_limit` at S = 1 (d = 2, T = 2, squared loss with target 1, so ℓ' ≠ 0 at the limit
    outputs): the executed outputs f_1, f_2 approach the ideal program's Monte Carlo limit
    (|f*_1| ≈ 0.9, |f*_2| ≈ 1.6), f_0 and the scores (W_Q, W_K never move, sc_t = sc_0) have limit 0, and the limit
    without W_O's forward outer term (f*_1 ≈ 0.64, f*_2 ≈ 1.23) is rejected with margin > 3 bounds."""
    mean, lim, mut, bound = _check_limit(np.array([[1.0, 0.5]]), np.array([1.0]), 2,
                                         [("fm", 1, 0), ("fm", 2, 0)], [("fm", 0, 0), ("sc", 0, 0, 0), ("sc", 2, 0, 0)],
                                         samples=2000, seeds_lim=4, seeds_exec=8)
    assert np.all(np.abs(mean - mut) > 3 * bound), (mean, mut, bound)


@pytest.mark.slow
def test_attention_two_positions_step1_limit():
    """`attention_adam_step1_limit` at S = d = 2, T = 1 (squared loss, targets y = (0.5, -1)): its hypothesis
    <x_0, k_0> ≠ 0 holds, k_0 = sum_q kappa_q x_q, kappa_q = sum_p P_0pq l'_p(f_0p) at the limit step-0 moments (scores
    0, so P_0 is the uniform causal softmax; f_0 = 0, so l'_p = -y_p): kappa = (0, 0.5), <x_0, k_0> = -0.02. The
    executed program approaches the Monte Carlo of the ideal program. Discriminating key f_11 (|f*_11| ≈ 0.45,
    bound ≈ 0.07; f*_0p = 0, so the output moves by Θ(1) in one step); f_0p and dp_0pq have limit 0 (v_0 and the
    transposed G-var of W_O at step 0 are fresh); the limit without W_O's forward outer term (f*_11 ≈ 0.31) is
    rejected with margin > 1.5 bounds (measured 1.6)."""
    x, y = np.array([[1.0, 0.3], [-0.4, 1.2]]), np.array([0.5, -1.0])
    P0 = np.tril(np.ones((2, 2))) / np.arange(1, 3)[:, None]
    k0 = (P0.T @ -y) @ x
    assert abs(x[0] @ k0 + 0.02) < 1e-12
    mean, lim, mut, bound = _check_limit(x, y, 1, [("fm", 1, 1)], [("fm", 0, p) for p in range(2)] +
                                         [("dp", 0, p, q) for p in range(2) for q in range(2)],
                                         samples=3000, seeds_lim=8, seeds_exec=16)
    assert np.all(np.abs(mean - mut) > 1.5 * bound), (mean, mut, bound)
