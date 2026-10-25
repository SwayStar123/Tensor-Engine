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
from tensor_engine.claims import (AREAS, ATTENTION_ADAM_MATRIX_INVARIANT, ATTENTION_ADAM_OUTER_CONSISTENT,
                                  ATTENTION_ADAM_RANK_S_OUTER,
                                  ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
                                  ATTENTION_ADAM_RUN_EXECUTED,
                                  ATTENTION_ADAM_T_STEPS_EXECUTED,
                                  ATTENTION_ADAM_T_STEPS_LIMIT,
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
                  ATTENTION_ADAM_OUTER_CONSISTENT, ATTENTION_ADAM_T_STEPS_LIMIT):
        assert claim in AREAS["AttentionAdam"].CLAIMS


def test_limit_claim_names_its_open_witness():
    assert "pivot" in ATTENTION_ADAM_T_STEPS_LIMIT.statement
    assert "witness is open" in ATTENTION_ADAM_T_STEPS_LIMIT.statement


def _program(H, W, v0, y, T):
    """`Prog`: per step the rows Q/K/V = W H/sqrt(n) - eta zf, scores <Q_p, K_q>_n, A = P V, Y = g^fo - eta zf_3,
    f = <v, Y>_n, gy = l'(f) v, gA = g^bo - eta za, <gA_p, V_q>_n, dS, gV, gQ, gK; zf_i = (1/n) sum_j Dsum_ij x_j and
    za_j = (1/n) sum_l Dsum_lj gy_l with Dsum the summed base-eps Adam updates of the scaled gradient histories
    sum_p lft_p,i rgt_p,j (`qM`); v_t = v_0 - eta sum adS(sum_p l'(f_rp) Y_rp)."""
    n = H.shape[1]
    rs = 1 / math.sqrt(n)
    states = [{} for _ in range(5)]
    Dsum = [torch.zeros(n, n, dtype=D) for _ in range(4)]
    v = v0.clone()
    fs = []
    for t in range(T + 1):
        Q, K, V = (H @ W[m].T * rs - ETA * H @ Dsum[m].T / n for m in range(3))
        sc = Q @ K.T / n
        P = causal_softmax(sc.unsqueeze(0))[0]
        A = P @ V
        Y = A @ W[3].T * rs - ETA * A @ Dsum[3].T / n
        f = Y @ v / n
        fs.append(f)
        if t == T:
            break
        gy = (f - y)[:, None] * v[None, :]
        gA = gy @ W[3] * rs - ETA * gy @ Dsum[3] / n
        dP = gA @ V.T / n
        dS = P * (dP - (dP * P).sum(1, keepdim=True))
        gV, gQ, gK = P.T @ gA, dS @ K, dS.T @ Q
        for m, G in enumerate((gQ.T @ H, gK.T @ H, gV.T @ H, gy.T @ A)):
            Dsum[m] += Elementwise().execute(G, states[m], t + 1, BETAS, EPS0)
        v = v - ETA * Elementwise().execute((f - y) @ Y, states[4], t + 1, BETAS, EPS0)
    return fs


def _torch_run(H, W, v0, y, T, gauge, rules=None):
    """torch autograd + `EngineOptimizer` Adam. gauge 'mult': the Lean network (multipliers 1/sqrt(n) and 1/n; lr
    eta/sqrt(n), eps eps0/(n sqrt(n)) on W_Q, W_K, W_V, W_O; lr eta, eps eps0/n on v: `lrv`, `epsv`). gauge 'engine':
    W~ = W/sqrt(n), v~ = v/n, no multipliers, lr and eps from the engine's rules."""
    n = H.shape[1]
    names = ("W_q", "W_k", "W_v", "W_o", "readout")
    if gauge == "mult":
        params = [w.clone().requires_grad_() for w in W] + [v0.clone().requires_grad_()]
        wm, vm = 1 / math.sqrt(n), 1 / n
        lrs = [ETA / math.sqrt(n)] * 4 + [ETA]
        epss = [EPS0 / (n * math.sqrt(n))] * 4 + [EPS0 / n]
    else:
        params = [(w / math.sqrt(n)).requires_grad_() for w in W] + [(v0 / n).requires_grad_()]
        wm, vm = 1.0, 1.0
        val = lambda mono: mono.value({"width": float(n)})
        lrs = [ETA * val(rules[k].lr) for k in names]
        epss = [EPS0 * val(rules[k].eps) for k in names]
    opt = EngineOptimizer([{"params": [p], "lr": lr, "eps": e, "direction": "adam"}
                           for p, lr, e in zip(params, lrs, epss)], betas=BETAS)
    fs = []
    for t in range(T + 1):
        Q, K, V = (H @ params[m].T * wm for m in range(3))
        sc = torch_ops.contract(Q.unsqueeze(0), K.unsqueeze(0), 1, 1.0 / n)
        A = attend(causal_softmax(sc), V.unsqueeze(0))[0]
        f = (A @ params[3].T * wm) @ params[4] * vm
        fs.append(f.detach().clone())
        if t == T:
            break
        opt.zero_grad()
        (0.5 * (f - y) ** 2).sum().backward()
        opt.step()
    return fs


def test_executed_program_is_the_shipped_adam_run():
    """`attention_adam_t_steps_executed` (transcribed) and the engine's muP Adam rules: W_q/k/v/o init n^-1/2, lr and
    eps ~ 1/n; readout init 1/n, lr ~ 1/n, eps Theta(1); in the multiplier gauge `lrv`, `epsv`."""
    d = derive_for(_engine_graph(), ADAM)
    rules = parameterize(d, ADAM)
    S, dim, T, n = 3, 2, 3, 48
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
    prog = _program(H, W, v0, y, T)
    for gauge in ("mult", "engine"):
        ref = _torch_run(H, W, v0, y, T, gauge, rules)
        for t in range(T + 1):
            torch.testing.assert_close(prog[t], ref[t], rtol=0, atol=1e-10)
    assert (prog[T] - prog[0]).abs().max() > 0.05           # the run moves the outputs by Theta(1)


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
