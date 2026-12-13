"""Checks for the finite-width rank-S Adam identities and the net's executed attention Adam program (`AsNet.toIR_run`:
`AsNet.exec` is `AdamNet.Net.exRun`): a Python transcription of the net's rows (forward G-vars as the executed op, Q/K/V/Y/gA
as the G-var minus eta times the exact OUTER average of the summed Adam updates, scores, outputs and <gA, V>_n as
moments) equals the shipped `EngineOptimizer` Adam run of the attention network at finite width, and the run is the
engine's muP Adam rule set (`derive_for`) in another gauge. The step-1 W_O pivots and the step-1 output sign of the
shipped run are checked against `attention_adam_step1_pivot_vanishes` and `attention_adam_step1_output_sign`."""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, Mono, derive_for, parameterize, torch_ops
from tensor_engine.calculus import Elementwise
from tensor_engine.claims import (AREAS, ATTENTION_ADAM_AVG_LIMIT, ATTENTION_ADAM_LIMIT,
                                  ATTENTION_ADAM_MATRIX_INVARIANT, ATTENTION_ADAM_OUTER_CONSISTENT,
                                  ATTENTION_ADAM_RANK_S_OUTER, ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
                                  ATTENTION_ADAM_RUN_EXECUTED, ATTENTION_ADAM_STEP1_OUTPUT_SIGN,
                                  ATTENTION_ADAM_STEP1_PIVOT_VANISHES, ATTENTION_ADAM_WEIGHTS_RANK_S)
from tensor_engine.primitives.attend import attend
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.torch_optim import EngineOptimizer
from tests.cached import cache

from .test_claims_attention_limit import _engine_graph


D = torch.float64
ETA, EPS0, BETAS = 0.5, 0.3, (0.9, 0.99)


def test_attention_adam_claims_are_registered():
    for claim in (ATTENTION_ADAM_RANK_S_OUTER, ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
                  ATTENTION_ADAM_MATRIX_INVARIANT, ATTENTION_ADAM_RUN_EXECUTED,
                  ATTENTION_ADAM_WEIGHTS_RANK_S, ATTENTION_ADAM_OUTER_CONSISTENT, ATTENTION_ADAM_LIMIT,
                  ATTENTION_ADAM_AVG_LIMIT,
                  ATTENTION_ADAM_STEP1_OUTPUT_SIGN, ATTENTION_ADAM_STEP1_PIVOT_VANISHES):
        assert claim in AREAS["AttentionAdam"].CLAIMS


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
    opt = EngineOptimizer([{"optimizer": ADAM, "betas": BETAS, "params": [p], "lr": lr, "eps": e, "direction": "adam"}
                           for p, lr, e in zip(params, lrs, epss)])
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


@cache
def _step1_pivots(seed, labels=(1.0, 1.0)):
    return _wo_pivots(2, 1, 1024, seed, y=labels)


def test_step1_pivot_vanishes_shipped_run():
    """`attention_adam_step1_pivot_vanishes` at finite width (S = 2, T = 1): the step-1 W_O input at p = 1 adds no
    direction, its pivot is ~0 at n = 1024 (relative < 1e-5), while the one at p = 0 is not (> 0.02); 3 seeds."""
    for seed in range(3):
        two, _, _, _ = _step1_pivots(seed)
        assert two[2] > 0.02 * two[0]
        assert two[3] < 1e-5 * two[0]


def test_out10_sign_shipped_run():
    """`attention_adam_step1_output_sign` (`AsNet.out10_sign`) on the shipped run at S = 2, T = 1
    (orthonormal tokens, logistic loss, eta > 0): f_10 has the sign of -<x_0, k_0>, k_0 at the run's step-0 moments.
    Labels (1, 1): <x_0, k_0> ~ -0.75, f_10 ~ 0.6-0.75; labels (1, -3): <x_0, k_0> ~ 0.18-0.3 and f_10 ~ -0.17 to
    -0.26, the opposite of the sign position 0's own label pushes f_0 to. n = 1024, 3 seeds; |<x_0, k_0>| > 0.1 and
    -sign(<x_0, k_0>) f_10 > 0.1 (min measured 0.17)."""
    for labels in ((1.0, 1.0), (1.0, -3.0)):
        y = torch.tensor(labels, dtype=D)
        for seed in range(3):
            _, _, x, steps = _step1_pivots(seed, labels)
            P0, f0 = steps[0]
            x0k0 = x[0] @ ((P0.T @ (-y * torch.sigmoid(-y * f0))) @ x)
            f10 = steps[1][1][0]
            assert abs(x0k0) > 0.1 and -x0k0.sign() * f10 > 0.1, (labels, seed, x0k0, f10)


def _program(H, W, v0, y, T, betas):
    """The net's executed program (`AsNet.toIR_run`): per step the rows Q/K/V = W H/sqrt(n) - eta zf, scores <Q_p, K_q>_n,
    A = P V, Y = g^fo - eta zf_3, f = <v, Y>_n, gA_p = l'(f_p) (g^bo - eta za) with g^bo = W_O^T v/sqrt(n), <gA_p, V_q>_n,
    dS, gV, gQ, gK; zf_i = (1/n) sum_j Dsum_ij x_j and za_j = (1/n) sum_l Dsum_lj v_l with Dsum the summed base-eps Adam
    updates of the scaled gradient histories; v_t = v_0 - eta sum adS(sum_p l'(f_rp) Y_rp). Returns per step
    (f, scores, P, Y, v, <gA, V>_n, Q, K, V, A) and, for t < T, n times dL/dY, dL/dA, dL/dV, dL/dQ, dL/dK."""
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
        gy = (f - y)[:, None] * v[None, :]
        dS = P * (dP - (dP * P).sum(1, keepdim=True))
        gV, gQ, gK = P.T @ gA, dS @ K, dS.T @ Q
        out.append((f, sc, P, Y, v.clone(), dP, Q, K, V, A) + ((gy, gA, gV, gQ, gK) if t < T else ()))
        if t == T:
            break
        for m, G in enumerate((gQ.T @ H, gK.T @ H, gV.T @ H, gy.T @ A)):
            Dsum[m] += Elementwise().execute(G, states[m], t + 1, betas, EPS0)
        v = v - ETA * Elementwise().execute((f - y) @ Y, states[4], t + 1, betas, EPS0)
    return out


def _torch_run(H, W, v0, y, T, gauge, rules, betas, eps=None):
    """torch autograd + `EngineOptimizer` Adam, per step (f, scores, P, Y, v, dL/dP, Q, K, V, A) and, for t < T,
    n times dL/dY, dL/dA, dL/dV, dL/dQ, dL/dK (`fldW`), in the multiplier gauge.
    gauge 'mult': the Lean network (multipliers 1/sqrt(n) and 1/n; lr eta/sqrt(n), eps eps0/(n sqrt(n)) on W_Q, W_K,
    W_V, W_O; lr eta, eps eps0/n on v: `lrv`, `epsv`). gauge 'engine': W~ = W/sqrt(n), v~ = v/n, no multipliers, lr
    and eps read from the engine's rules (``eps``: those eps instead), so the two runs agreeing ties `lrv`, `epsv` to
    the engine."""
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
        val = lambda mono: mono.value({"width": float(n), "seq": float(H.shape[0])})
        lrs = [ETA * val(rules[k].lr) for k in names]
        epss = [EPS0 * val((eps or {}).get(k, rules[k].eps)) for k in names]
    opt = EngineOptimizer([{"optimizer": ADAM, "betas": betas, "params": [p], "lr": lr, "eps": e, "direction": "adam"}
                           for p, lr, e in zip(params, lrs, epss)])
    out = []
    for t in range(T + 1):
        Q, K, V = (H @ params[m].T * wm for m in range(3))
        sc = torch_ops.contract(Q.unsqueeze(0), K.unsqueeze(0), 1, 1.0 / n)
        P = causal_softmax(sc)
        A = attend(P, V.unsqueeze(0))[0]
        Y = A @ params[3].T * wm
        f = Y @ params[4] * vm
        for z in (Q, K, V, P, A, Y):
            z.retain_grad()
        opt.zero_grad()
        (0.5 * (f - y) ** 2).sum().backward()
        bwd = tuple(n * z.grad for z in (Y, A, V, Q, K)) if t < T else ()
        out.append(tuple(z.detach().clone() for z in (f, sc[0], P[0], Y, params[4] * vscale, P.grad[0], Q, K, V, A)
                         + bwd))
        if t < T:
            opt.step()
    return out


@pytest.mark.parametrize("S,dim,betas", [(3, 2, (0.9, 0.99)), (2, 3, (0.9, 0.99)), (3, 4, (0.5, 0.9))])
def test_executed_program_is_the_shipped_adam_run(S, dim, betas):
    """The net's executed program (transcribed): outputs, scores, attention weights, Y_tp, v_t, <gA_tp, V_tq>_n (= dL/dP,
    autograd) and the fields of `attention_adam_avg_limit` (`fldW`: Q, K, V, A at every t ≤ T; the backward rows gy, gA,
    gV, gQ, gK = n times the autograd gradients of Y, A, V, Q, K only for t < T, not the claim's t = T ones) equal the
    shipped run in both gauges; the engine's muP Adam rules are
    W_q/k/v/o init n^-1/2, lr and eps ~ 1/n, readout init 1/n, lr ~ 1/n, eps Theta(1), but W_q / W_k / W_v's eps: the
    engine sizes them at their init reading (seq^-1/2 n^-1/2, seq^-1/2 n^-1/2 and seq^-1/2 below their training
    gradient), where `AsNet.epsv` puts every matrix's (the Lean claims do not cover the shipped W_q / W_k / W_v eps). The
    engine run reads theirs at the training gradient, and with the shipped ones it differs (negative control)."""
    d = derive_for(_engine_graph(), ADAM)
    rules = parameterize(d, ADAM)
    trained = {k: ADAM.eps(replace(d.params[k], eps_gradient=None), rules[k].multiplier) for k in rules
               if d.params[k].eps_gradient is not None and d.params[k].eps_gradient != d.params[k].grad}
    below = Mono.of(seq=Fraction(-1, 2), width=Fraction(-1, 2))
    gaps = {"U": Mono.of(seq=Fraction(-1, 2)), "W_q": below, "W_k": below, "W_v": Mono.of(seq=Fraction(-1, 2))}
    assert {k: rules[k].eps - trained[k] for k in trained} == gaps
    T, n = 3, 48
    val = lambda mono: mono.value({"width": float(n)})
    for name, init, lr, eps in (("W_q", -0.5, -1, -1), ("W_k", -0.5, -1, -1), ("W_v", -0.5, -1, -1),
                                ("W_o", -0.5, -1, -1), ("readout", -1, -1, 0)):
        r = rules[name]
        assert math.isclose(val(r.init_std), n ** init) and math.isclose(val(r.lr), n ** lr)
        assert math.isclose(val(trained.get(name, r.eps)), n ** eps)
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
        ref = _torch_run(H, W, v0, y, T, gauge, rules, betas, trained)
        for t in range(T + 1):
            assert len(prog[t]) == len(ref[t]) == (15 if t < T else 10)
            for a, b in zip(prog[t], ref[t]):
                torch.testing.assert_close(a, b, rtol=0, atol=1e-9)
    assert (prog[T][0] - prog[0][0]).abs().max() > 0.05           # the run moves the outputs by Theta(1)
    shipped = _torch_run(H, W, v0, y, T, "engine", rules, betas)
    assert (prog[T][0] - shipped[T][0]).abs().max() > 1e-6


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
