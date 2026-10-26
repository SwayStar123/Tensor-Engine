"""Checks for the finite-width rank-S Adam identities and the executed attention Adam program
(`attention_adam_t_steps_executed`): the Python transcription of the program (`Programs.AttentionAdam.Prog`: G-vars
by the executed op, Q/K/V/Y/gA as G-var minus eta times the exact OUTER average of the summed Adam updates, scores,
outputs and <gA, V>_n as moments) equals the shipped `EngineOptimizer` Adam run of the attention network at finite
width, and the run is the engine's muP Adam rule set (`derive_for`) in another gauge."""
from __future__ import annotations

import math

import pytest
import torch

from tensor_engine import ADAM, derive_for, parameterize, torch_ops
from tensor_engine.calculus import Elementwise
from tensor_engine.claims import (AREAS, ATTENTION_ADAM_INIT_PIVOTS, ATTENTION_ADAM_MATRIX_INVARIANT,
                                  ATTENTION_ADAM_ONE_POSITION_LIMIT, ATTENTION_ADAM_OUTER_CONSISTENT,
                                  ATTENTION_ADAM_RANK_S_OUTER,
                                  ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
                                  ATTENTION_ADAM_RUN_EXECUTED, ATTENTION_ADAM_STEP1_PIVOTS_FAIL,
                                  ATTENTION_ADAM_T_STEPS_EXECUTED,
                                  ATTENTION_ADAM_INIT_LIMIT,
                                  ATTENTION_ADAM_WEIGHTS_RANK_S)
from tensor_engine.primitives.attend import attend
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.torch_optim import EngineOptimizer

from .test_claims_attention_limit import _engine_graph

D = torch.float64
ETA, EPS0, BETAS = 0.5, 0.3, (0.9, 0.99)


def test_attention_adam_claims_are_registered():
    for claim in (ATTENTION_ADAM_RANK_S_OUTER, ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
                  ATTENTION_ADAM_MATRIX_INVARIANT, ATTENTION_ADAM_RUN_EXECUTED,
                  ATTENTION_ADAM_WEIGHTS_RANK_S, ATTENTION_ADAM_T_STEPS_EXECUTED,
                  ATTENTION_ADAM_OUTER_CONSISTENT, ATTENTION_ADAM_INIT_LIMIT, ATTENTION_ADAM_INIT_PIVOTS,
                  ATTENTION_ADAM_ONE_POSITION_LIMIT, ATTENTION_ADAM_STEP1_PIVOTS_FAIL):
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



def _wo_pivots(S, T, n, seed):
    """Squared Cholesky pivots of the empirical Grams (1/n) of the W_O inputs of the shipped `EngineOptimizer` Adam run
    (mult gauge, orthonormal tokens, d = 3, logistic loss with label 1, so ℓ' never vanishes): forward A_tp (t <= T,
    p < S, in index order) and transposed v_t (t < T)."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=D))[0][:S]
    H = x @ torch.randn(n, 3, generator=gen, dtype=D).T
    params = [torch.randn(n, n, generator=gen, dtype=D).requires_grad_() for _ in range(4)]
    params.append(torch.randn(n, generator=gen, dtype=D).requires_grad_())
    lrs = [ETA / math.sqrt(n)] * 4 + [ETA]
    epss = [EPS0 / (n * math.sqrt(n))] * 4 + [EPS0 / n]
    opt = EngineOptimizer([{"params": [p], "lr": lr, "eps": e, "direction": "adam"}
                           for p, lr, e in zip(params, lrs, epss)], betas=BETAS)
    fwd, bwd = [], []
    for t in range(T + 1):
        Q, K, V = (H @ params[m].T / math.sqrt(n) for m in range(3))
        A = attend(causal_softmax(torch_ops.contract(Q.unsqueeze(0), K.unsqueeze(0), 1, 1.0 / n)), V.unsqueeze(0))[0]
        fwd.append(A.detach().clone())
        if t == T:
            break
        bwd.append(params[4].detach().clone().unsqueeze(0))
        opt.zero_grad()
        torch.nn.functional.softplus(-(A @ params[3].T / math.sqrt(n) @ params[4] / n)).sum().backward()
        opt.step()
    pivots = lambda X: torch.diagonal(torch.linalg.cholesky(X @ X.T / n)) ** 2
    return pivots(torch.cat(fwd)), pivots(torch.cat(bwd))


def test_wo_pivots_one_position_only():
    """At S = 1 every forward and transposed W_O pivot (here T = 3) is positive and, relative to the first, does not
    shrink from n = 512 to n = 2048, as for a nonzero limit (`attention_adam_one_position_limit`). For S = 2 the
    step-1 input at p = 1 adds no direction: its pivot is ~0 at finite n (a finite-width check of
    `attention_adam_step1_pivots_fail`, not of the limit), while the one at p = 0 is not."""
    for seed in range(3):
        rel = []
        for n in (512, 2048):
            fwd, bwd = _wo_pivots(1, 3, n, seed)
            rel.append(torch.cat([fwd / fwd[0], bwd / bwd[0]]))
        assert (rel[0] > 0).all() and (rel[1] > 0.5 * rel[0]).all()
        two, _ = _wo_pivots(2, 1, 1024, seed)
        assert two[2] > 0.02 * two[0]
        assert two[3] < 1e-5 * two[0]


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
