"""Area UpdateActions (tensor_engine/claims/update_actions.py): the update structures' actions on a layer's input and
changes, from the executed optimizers, without independence.

No engine rule computes from these claims (no exponent reading). The tests check, float64 on CPU:
  * the Lean objects transcribe the executed code: `mom1` / `mom2` / `adamDir` / `lionDir` / `sgdBuf` are
    `calculus.Elementwise.execute` / `_lion` / `_sgd` step by step, and `Ops.orthogonalise` is `newton_schulz.orthogonalise`
    (the Lean op itself is differential-tested in tests/test_lean_differential_updates.py);
  * the proved bounds hold for the steps the shipped `EngineOptimizer` takes (Adam, Lion, Muon, SGD with momentum) on
    random and aligned inputs;
  * `muon_operator_norm` for every input (tiny singular values, zero matrix, tall / wide, any step count);
  * the engine's flat product Gq qmu does not depend on the rank.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tensor_engine import Mono, rules
from tensor_engine.calculus import transform_named, Chain, Orthogonal
from tensor_engine.claims import (ADAM_ACTIONS, BOUNDED_MATRIX_ACTION, MUON_ACTIONS,
                                  MUON_OPERATOR_NORM, SGD_ACTIONS, SIGN_COHERENT_ACTIONS, SIGN_GAUSSIAN_MODEL, SIGN_ROW_ACTION,
                                  UPDATE_GAINS_COVER)
from tensor_engine.exponents import ONE
from tensor_engine.newton_schulz import orthogonalise
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.calculus import Elementwise, Identity


D = torch.float64


# ----- Python transcriptions of the Lean definitions (Proofs/UpdateActions/Adam.lean, Sgd.lean) ----------------------

def mom1(b, g, t):
    m = 0.0
    for s in range(t):
        m = b * m + (1 - b) * g[s]
    return m


def mom2(b, g, t):
    v = 0.0
    for s in range(t):
        v = b * v + (1 - b) * g[s] ** 2
    return v


def _div(a, b):
    """Lean's x / 0 = 0 (torch: nan)."""
    return 0.0 if b == 0 else a / b


def adam_dir(b1, b2, eps, g, t):
    if t == 0:
        return 0.0
    root = math.sqrt(_div(mom2(b2, g, t), 1 - b2 ** t))
    return _div(_div(mom1(b1, g, t), 1 - b1 ** t), root + eps)


def adam_bound(b1, b2):
    return (1 - b1) / ((1 - b1 / math.sqrt(b2)) * math.sqrt(1 - b2))


def lion_dir(b1, b2, g, s):
    x = b1 * mom1(b2, g, s - 1) + (1 - b1) * g[s - 1]
    return float(np.sign(x))


def sgd_buf(b, g, s):
    m = 0.0
    for k in range(s):
        m = b * m + g[k]
    return m


def _sequences(rng, T):
    """Gradient sequences of one entry: random, heavy-tailed, constant, alternating, growing / decaying fast."""
    yield rng.standard_normal(T)
    yield rng.standard_cauchy(T)
    yield np.full(T, 0.37)
    yield np.array([(-1.0) ** k for k in range(T)])
    yield np.array([1.3 ** k for k in range(T)])
    yield np.array([0.5 ** k for k in range(T)])
    yield np.zeros(T)
    yield rng.standard_normal(T) * 10.0 ** rng.integers(-8, 8, T)


# ----- the claims' statements --------------------------------------------------------------------------------------

def test_claims_statements():
    claims = (BOUNDED_MATRIX_ACTION, MUON_OPERATOR_NORM, SIGN_ROW_ACTION, SIGN_GAUSSIAN_MODEL,
              UPDATE_GAINS_COVER,
              ADAM_ACTIONS, SIGN_COHERENT_ACTIONS, MUON_ACTIONS, SGD_ACTIONS)
    for claim in claims:
        assert claim.terms == () and claim.lean_scaling is None and claim.constants == ()
    assert "Ops.orthogonalise steps eps g i j" in MUON_OPERATOR_NORM.lean_identity
    assert "Rules.Actions.AdamActionsStatement" in ADAM_ACTIONS.lean_identity
    assert "Rules.Actions.LionActionsStatement" in ADAM_ACTIONS.lean_identity
    assert MUON_ACTIONS.lean_identity == "Rules.Actions.MuonActionsStatement"
    assert SGD_ACTIONS.lean_identity == "Rules.Actions.SgdActionsStatement"
    assert SIGN_COHERENT_ACTIONS.lean_identity == "Rules.Actions.SignCoherentActionsStatement"
    assert UPDATE_GAINS_COVER.lean_identity == "Rules.Actions.GainsCoverStatement"


# ----- the Lean objects are the executed code ---------------------------------------------------------------------

@pytest.mark.parametrize("betas", [(0.9, 0.99), (0.9, 0.999), (0.0, 0.5), (0.5, 0.9)])
@pytest.mark.parametrize("eps", [0.0, 1e-8, 0.3])
def test_adam_lion_sgd_directions_are_executed(betas, eps):
    rng = np.random.default_rng(0)
    b1, b2 = betas
    T = 12
    seqs = list(_sequences(rng, T))
    G = torch.tensor(np.stack(seqs), dtype=D)                    # one row per sequence: entries of a matrix
    for name, step, mirror in (
            ("adam", lambda g, st, t: Elementwise().execute(g, st, t, betas, eps), lambda s, t: adam_dir(b1, b2, eps, s, t)),
            ("lion", lambda g, st, t: Elementwise(damped=False).execute(g, st, t, betas, eps), lambda s, t: lion_dir(b1, b2, s, t)),
            ("sgd", lambda g, st, t: Identity().execute(g, st, t, betas, eps), lambda s, t: sgd_buf(b1, s, t))):
        state = {}
        for t in range(1, T + 1):
            executed = step(G[:, t - 1:t], state, t)             # (rows, 1): column t-1 of every sequence
            for r, s in enumerate(seqs):
                want = mirror(s, t)
                got = float(executed[r, 0])
                if eps == 0.0 and name == "adam" and not np.isfinite(got):
                    continue                                     # 0/0 at zero gradients: torch nan, Lean 0
                assert got == pytest.approx(want, rel=1e-9, abs=1e-9), (name, t, r)


# ----- muon_operator_norm ------------------------------------------------------------------------------------------

def _op_norm(O):
    return float(torch.linalg.matrix_norm(O, 2))


def test_muon_operator_norm_every_input():
    rng = np.random.default_rng(4)
    worst = 0.0
    for m, n in [(1, 1), (1, 9), (9, 1), (5, 5), (8, 30), (30, 8), (64, 64)]:
        for steps in (0, 1, 3, 5, 8):
            for eps in (0.0, 1e-7, 1.0):
                cases = [torch.zeros(m, n, dtype=D), torch.tensor(rng.standard_normal((m, n)), dtype=D) * 1e-30,
                         torch.tensor(rng.standard_normal((m, n)), dtype=D) * 1e12]
                r = min(m, n)
                U, _ = np.linalg.qr(rng.standard_normal((m, r)))
                V, _ = np.linalg.qr(rng.standard_normal((n, r)))
                for spectrum in (np.logspace(0, -9, r), np.ones(r), np.logspace(0, -2, r)[::-1], np.eye(r)[0] + 1e-12):
                    cases.append(torch.tensor(U @ np.diag(spectrum) @ V.T, dtype=D))
                for g in cases:
                    if steps == 0:
                        O = g / (g.norm() + eps)             # zero steps: the normalised input, norm <= 1
                    else:
                        O = orthogonalise(g, steps, eps)
                    if not torch.isfinite(O).all():
                        assert float(g.norm()) + eps == 0.0          # torch's 0/0 at the zero matrix without eps (Lean: 0)
                        continue
                    worst = max(worst, _op_norm(O))
                    assert _op_norm(O) <= 1.21
    assert worst > 1.0                                         # the bound is not vacuous: the quintic overshoots 1


# ----- the shipped optimizer's steps satisfy the proved bounds -----------------------------------------------------

def _run(direction, m, n, lr, steps, rng, **opt_kw):
    """T steps of the shipped EngineOptimizer on one m x n matrix with gradients c_t x_t^T (one example per step);
    returns the weights W_0, ..., W_T, the gradients and the inputs."""
    W = torch.tensor(rng.standard_normal((m, n)), dtype=D) / math.sqrt(n)
    W.requires_grad_(True)
    opt = EngineOptimizer([dict(optimizer=Chain(transform_named(direction)), params=[W], lr=lr, direction=direction, **opt_kw)])
    Ws, grads, xs = [W.detach().clone()], [], []
    for _ in range(steps):
        x = torch.tensor(rng.standard_normal(n), dtype=D)
        c = torch.tensor(rng.standard_normal(m), dtype=D)
        opt.zero_grad()
        (c * (W @ x)).sum().backward()
        grads.append(W.grad.detach().clone())
        xs.append(x)
        opt.step()
        Ws.append(W.detach().clone())
    return Ws, grads, xs


def _check_bounds(dW, G, s2, sG, xs, rng, m, n, kf=0.9):
    """ms(kf dW u) <= kf^2 s2 (n/m) ms(u) and the same for G, for random u, u aligned with the inputs, and the top
    right singular vectors of dW and G (the worst case); returns the largest ratios attained."""
    best = {}
    for name, M, bound in (("step", dW, s2), ("grown", G, sG)):
        us = [torch.tensor(rng.standard_normal(n), dtype=D) for _ in range(5)] + list(xs) + [
            torch.linalg.svd(M)[2][0], torch.sign(xs[-1]), M[0].clone() if float(M[0].norm()) > 0 else xs[0]]
        ratios = []
        for u in us:
            ms_y = float(((kf * (M @ u)) ** 2).mean())
            ms_u = float((u ** 2).mean())
            limit = kf ** 2 * bound * (n / m) * ms_u
            assert ms_y <= limit * (1 + 1e-9), (name, ms_y, limit)
            ratios.append(ms_y / limit)
        best[name] = max(ratios)
    return best


@pytest.mark.parametrize("direction, betas", [("adam", (0.9, 0.99)), ("adam", (0.9, 0.999)), ("lion", (0.9, 0.99))])
def test_adam_lion_steps_satisfy_the_bound(direction, betas):
    rng = np.random.default_rng(6)
    m, n, lr, T = 24, 40, 0.02, 4
    Ws, grads, xs = _run(direction, m, n, lr, T, rng, betas=betas, eps=1e-12)
    dW, G = Ws[T] - Ws[T - 1], Ws[T - 1] - Ws[0]
    cB = adam_bound(*betas) if direction == "adam" else 1.0
    q = (lr * cB) ** 2                                          # entry bound of the step (every entry)
    assert float(dW.abs().max()) <= lr * cB * (1 + 1e-9) and float(G.abs().max()) <= (T - 1) * lr * cB * (1 + 1e-9)
    Tg = max(1, T - 1)
    best = _check_bounds(dW, G, m * n * q, m * n * Tg ** 2 * q, xs, rng, m, n)
    assert best["step"] > 0.0
    # the first step is exactly +-lr per entry: with the Lion bound (cB = 1) the aligned input attains the bound
    first = Ws[1] - Ws[0]
    assert float(first.abs().min()) == pytest.approx(lr, rel=1e-4)
    u = torch.sign(xs[0])
    ratio = float(((first @ u) ** 2).sum()) / (m * n * lr ** 2 * float((u ** 2).sum()))
    assert ratio >= 0.99                                         # rank one: sigma_max = Frobenius; the bound with cB = 1 is attained


def test_muon_steps_satisfy_the_bound_and_attain_it():
    rng = np.random.default_rng(7)
    for (m, n) in [(24, 40), (40, 24), (32, 32)]:
        lr, T = 0.03, 3
        Ws, grads, xs = _run("muon", m, n, lr, T, rng, momentum=0.95, eps=1e-7, betas=(0.9, 0.99))
        dW, G = Ws[T] - Ws[T - 1], Ws[T - 1] - Ws[0]
        s = (1.21 * lr) ** 2
        Tg = max(1, T - 1)
        best = _check_bounds(dW, G, s, Tg ** 2 * s, xs, rng, m, n)
        # attained up to a constant: the top singular direction of the step is acted on with ratio >= (0.68/1.21)^2
        assert _op_norm(dW) <= 1.21 * lr * (1 + 1e-9)
        assert _op_norm(dW) >= 0.5 * lr
        assert best["step"] >= 0.3


@pytest.mark.parametrize("mom", [0.0, 0.9])
def test_sgd_steps_satisfy_the_gradient_scale_bound(mom):
    rng = np.random.default_rng(8)
    m, n, lr, T = 16, 20, 0.05, 4
    Ws, grads, xs = _run("sgd", m, n, lr, T, rng, betas=(mom, 0.0))
    dW, G = Ws[T] - Ws[T - 1], Ws[T - 1] - Ws[0]
    gamma = max(float((g ** 2).sum()) / (m * n) for g in grads)  # the gradients' own scale (every draw: here, every step)
    q = T ** 2 * lr ** 2 * gamma                                  # t^2 eta_m^2 gamma
    Tg = max(1, T - 1)
    assert float((dW ** 2).sum()) <= m * n * q * (1 + 1e-9)
    assert float((G ** 2).sum()) <= m * n * Tg ** 2 * q * (1 + 1e-9)
    _check_bounds(dW, G, m * n * q, m * n * Tg ** 2 * q, xs, rng, m, n)
    # without a bound on the gradients the step is unbounded: scaling the loss scales dW (degree 1, claims.SGD_MOMENTUM)
    Ws2, _, _ = _run("sgd", m, n, 100 * lr, 1, np.random.default_rng(8), betas=(mom, 0.0))
    Ws1, _, _ = _run("sgd", m, n, lr, 1, np.random.default_rng(8), betas=(mom, 0.0))
    assert float((Ws2[1] - Ws2[0]).norm()) == pytest.approx(100 * float((Ws1[1] - Ws1[0]).norm()), rel=1e-9)


# ----- the engine's gains are the scales the actions are derived with ---------------------------------------------

@pytest.mark.parametrize("rank", ["full", "one", Mono.of(width="1/2")])
@pytest.mark.parametrize("fi, fo", [(Mono.of(width=1), Mono.of(width=1)), (Mono.of(width=1), Mono.of(width=2)),
                                    (Mono.of(width=2), Mono.of(width=1))])
def test_flat_product_does_not_depend_on_the_rank(rank, fi, fo):
    """qmu * Gq = (entry scale * gain)^2 = (121/100 eta_m)^2 n/m: the exponent of Orthogonal.entry plus the flat gain
    is (fan_in - fan_out)/2 whatever the rank cap."""
    o = Orthogonal(rank=rank)
    entry = o.entry(ONE, fi, fo)
    gains = rules.update_gains(fi, fo, "flat", rank=o.cap)
    # the entry is the min over the readings (an Envelope when the rank cap is unordered with the fans); the gain's
    # terms are the max: pair each reading with its own gain
    entries = entry.terms if hasattr(entry, "terms") else (entry,)
    assert len(entries) == len(gains) >= 1
    assert all(e + g == (fi - fo) / 2 for e, g in zip(entries, gains, strict=True))
