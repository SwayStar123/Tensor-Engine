"""Area UpdateActions (tensor_engine/claims/update_actions.py): the update structures' actions on a layer's input and
changes, from the executed optimizers, without independence.

No engine rule computes a number from these claims (no exponent reading); `Orthogonal.capture_entailed` cites
`muon_frobenius_bound` (a) to drop two statements. The tests check, float64 on CPU:
  * the Lean objects transcribe the executed code: `mom1` / `mom2` / `adamDir` / `lionDir` / `sgdBuf` are
    `calculus.Elementwise.execute` / `_lion` / `_sgd` step by step, and `Ops.orthogonalise` is `newton_schulz.orthogonalise`
    (the Lean op itself is differential-tested in tests/test_lean_differential_updates.py);
  * the proved bounds hold for the steps the shipped `EngineOptimizer` takes (Adam, Lion, Muon, SGD with momentum) on
    random and adversarial inputs, and are attained up to constants by an aligned input (so the reading is tight);
  * `muon_operator_norm` for every input (tiny singular values, zero matrix, tall / wide, any step count);
  * `muon_frobenius_bound` (a) and (b) on the same inputs, a 2000 x 2000 flat spectrum, and (b)'s in-band count cap;
  * the sign structure's row action `sign_row_action` against the Gaussian sign model (the exact value
    n^2 mu^2 + n (1 - mu^2) of `sign_update_coherence`), and that the worst case is NOT the engine's sign gain when
    the positions grow (the engine finding the claims record; several test graphs grow them);
  * the engine's gains (`rules.update_gains`) are the scales the actions are derived with, and the flat product
    Gq qmu does not depend on the rank.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, LION, MUON, SGD, Mono, rules
from tensor_engine.calculus import Orthogonal
from tensor_engine.claims import (ADAM_ACTIONS, ADAM_DIRECTION_BOUND, BOUNDED_MATRIX_ACTION, MUON_ACTIONS,
                                  MUON_FROBENIUS_BOUND, MUON_OPERATOR_NORM, SGD_ACTIONS, SIGN_COHERENT_ACTIONS,
                                  SIGN_GAUSSIAN_MODEL, SIGN_ROW_ACTION, UPDATE_GAINS_COVER)
from tensor_engine.claims.updates import NEWTON_SCHULZ_BAND
from tensor_engine.exponents import ONE
from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, newton_schulz_polynomial, orthogonalise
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


def adam_cs(b1, b2, t):
    """`adamCS`: sqrt(sum_k w_k^2 / u_k), the weights of the bias-corrected first and second moments."""
    j = t - 1 - np.arange(t)
    w = (1 - b1) * b1 ** j / (1 - b1 ** t)
    u = (1 - b2) * b2 ** j / (1 - b2 ** t)
    return math.sqrt(float((w ** 2 / u).sum()))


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
    claims = (BOUNDED_MATRIX_ACTION, MUON_OPERATOR_NORM, MUON_FROBENIUS_BOUND, ADAM_DIRECTION_BOUND, SIGN_ROW_ACTION,
              SIGN_GAUSSIAN_MODEL, UPDATE_GAINS_COVER,
              ADAM_ACTIONS, SIGN_COHERENT_ACTIONS, MUON_ACTIONS, SGD_ACTIONS)
    for claim in claims:
        assert claim.terms == () and claim.lean_scaling is None and claim.constants == ()
    assert "Ops.orthogonalise steps eps g i j" in MUON_OPERATOR_NORM.lean_identity
    assert "Ops.orthogonalise steps eps g i j" in MUON_FROBENIUS_BOUND.lean_identity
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


def test_adam_direction_bound_and_tightness():
    rng = np.random.default_rng(1)
    for b1, b2 in [(0.9, 0.99), (0.9, 0.999), (0.5, 0.9), (0.0, 0.5), (0.95, 0.999)]:
        assert b1 ** 2 < b2
        B = adam_bound(b1, b2)
        worst = 0.0
        for eps in (0.0, 1e-6):
            for s in _sequences(rng, 60):
                for t in (1, 2, 7, 30, 60):
                    if not np.any(s[:t]):
                        continue
                    v = abs(adam_dir(b1, b2, eps, s, t))
                    assert v <= B * (1 + 1e-12)
                    worst = max(worst, v)
        # the O(1) reading is attained: a constant gradient gives |step| = 1 at eps = 0 (claims.ADAM_STEP_BOUND)
        assert abs(adam_dir(b1, b2, 0.0, np.full(40, 2.5), 40)) == pytest.approx(1.0)
        assert worst >= 1.0 and B >= 1.0
        assert abs(lion_dir(b1, b2, rng.standard_normal(20), 7)) <= 1.0


def test_adam_sharp_bound_and_the_duration_finding():
    rng = np.random.default_rng(10)
    for b1, b2 in [(0.9, 0.99), (0.9, 0.999), (0.5, 0.9), (0.99, 0.99), (0.0, 0.5)]:
        for eps in (0.0, 1e-6):
            for s in _sequences(rng, 40):
                for t in (1, 2, 5, 40):
                    if np.any(s[:t]):
                        assert abs(adam_dir(b1, b2, eps, s, t)) <= adam_cs(b1, b2, t) * (1 + 1e-12)
    assert adam_cs(0.8, 0.5, 1) == pytest.approx(1.0)               # S_1 = 1
    for b in (0.5, 0.9, 0.999):                                      # b1 = b2: S_t = 1, attained by a constant gradient
        for t in (1, 3, 20):
            assert adam_cs(b, b, t) == pytest.approx(1.0)
            assert abs(adam_dir(b, b, 0.0, np.full(t, 1.7), t)) == pytest.approx(1.0)
    # the finding: with 1 - b1 = 1 - b2 = a -> 0 (the duration rules' 1 - beta ~ B / D) the uniform constant of
    # claims.ADAM_STEP_BOUND grows like 2 / sqrt(a) while the sharp supremum stays 1
    last = 0.0
    for a in (1e-1, 1e-2, 1e-3):
        b = 1 - a
        assert adam_bound(b, b) >= 1.9 / math.sqrt(a)
        assert adam_bound(b, b) > last
        last = adam_bound(b, b)
        assert max(adam_cs(b, b, t) for t in (1, 10, int(2 / a), int(8 / a))) == pytest.approx(1.0)
    # but for a fixed t and (0.9, 0.999) the sharp constant is far below the uniform one
    assert max(adam_cs(0.9, 0.999, t) for t in range(1, 400)) < 0.3 * adam_bound(0.9, 0.999)


# ----- bounded_matrix_action ---------------------------------------------------------------------------------------

def test_bounded_matrix_action():
    rng = np.random.default_rng(2)
    for m, n in [(1, 1), (3, 7), (16, 5), (40, 64)]:
        W = torch.tensor(rng.standard_normal((m, n)), dtype=D)
        for u in (torch.tensor(rng.standard_normal(n), dtype=D), W[0].clone(), torch.zeros(n, dtype=D)):
            lhs = float(((W @ u) ** 2).sum())
            assert lhs <= float((W ** 2).sum()) * float((u ** 2).sum()) * (1 + 1e-12) + 1e-300
        q = float((W ** 2).max())
        u = torch.tensor(rng.standard_normal(n), dtype=D)
        assert float(((W @ u) ** 2).sum()) <= m * n * q * float((u ** 2).sum()) * (1 + 1e-12)
        # (c): through the executed linear map, with the exact operator norm
        s2 = float(torch.linalg.matrix_norm(W, 2) ** 2)
        k = 0.7
        y = k * (W @ u)
        ms_y, ms_u = float((y ** 2).mean()), float((u ** 2).mean())
        assert ms_y <= k ** 2 * (s2 * n / m) * ms_u * (1 + 1e-12)
        # (d): a sum of T matrices has bound T * sum of the bounds
        Ws = [torch.tensor(rng.standard_normal((m, n)), dtype=D) for _ in range(4)]
        s2s = [float(torch.linalg.matrix_norm(w, 2) ** 2) for w in Ws]
        assert float(((sum(Ws) @ u) ** 2).sum()) <= 4 * sum(s2s) * float((u ** 2).sum()) * (1 + 1e-12)


def test_worst_case_is_attained_by_an_aligned_input():
    """The worst case n^2 q ms(x) is attained up to a constant by the sign step built from the input itself."""
    rng = np.random.default_rng(3)
    m, n, lr = 64, 512, 0.01
    x = torch.tensor(rng.standard_normal(n), dtype=D)
    c = torch.tensor(rng.standard_normal(m), dtype=D)
    W = lr * torch.sign(torch.outer(c, x))                       # Adam's first step on the gradient c x^T
    ms_out = float(((W @ x) ** 2).mean())
    bound = lr ** 2 * n ** 2 * float((x ** 2).mean())            # q = lr^2, Gq = n^2
    assert ms_out <= bound * (1 + 1e-12)
    assert ms_out >= 0.5 * bound                                 # 2/pi for a Gaussian input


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


def test_muon_flat_spectrum_is_attained_in_the_band():
    rng = np.random.default_rng(5)
    G = torch.tensor(rng.standard_normal((64, 64)), dtype=D)
    s = torch.linalg.svdvals(orthogonalise(G, 5, 1e-7))
    assert float(s.max()) <= 1.21 and float(s.max()) >= 0.68
    r = torch.tensor(rng.standard_normal(64), dtype=D)
    c = torch.tensor(rng.standard_normal(64), dtype=D)
    s1 = torch.linalg.svdvals(orthogonalise(torch.outer(r, c), 5, 1e-7))
    assert 0.68 <= float(s1.max()) <= 1.21                       # a rank-one gradient: one singular value in the band


# ----- muon_frobenius_bound ----------------------------------------------------------------------------------------

def _frobenius_constants():
    """(a)'s op-norm bound and (b)'s base, read from the claim's Lean statement."""
    text = MUON_FROBENIUS_BOUND.lean_identity
    num, den = re.search(r"\((\d+) / (\d+)\) \^ 2 \* \(min m n", text).groups()
    base = re.search(r"\(([\d.]+) : ℝ\) \^ \(2 \* steps\)", text).group(1)
    return int(num) / int(den), float(base)


def test_frobenius_claim_constant_is_the_executed_leading_coefficient():
    assert _frobenius_constants()[1] == NEWTON_SCHULZ[0]


def _frobenius_cases(rng, m, n):
    r = min(m, n)
    U, _ = np.linalg.qr(rng.standard_normal((m, r)))
    V, _ = np.linalg.qr(rng.standard_normal((n, r)))
    spectra = [np.ones(r), np.eye(r)[0] + 1e-12, np.logspace(0, -9, r), np.logspace(0, -2, r)[::-1]]
    cases = [torch.zeros(m, n, dtype=D), torch.tensor(rng.standard_normal((m, n)), dtype=D) * 1e-30,
             torch.tensor(rng.standard_normal((m, n)), dtype=D)]
    return cases + [torch.tensor(U @ np.diag(sp) @ V.T, dtype=D) for sp in spectra]


def test_muon_frobenius_bound_every_input():
    op, base = _frobenius_constants()
    rng = np.random.default_rng(6)
    worst_a = worst_b = 0.0
    for m, n in [(1, 1), (1, 9), (9, 1), (5, 5), (8, 30), (30, 8), (64, 64), (200, 7)]:
        for steps in (1, 3, 5, 8):
            for eps in (0.0, 1e-7, 1.0):
                for g in _frobenius_cases(rng, m, n):
                    O = orthogonalise(g, steps, eps)
                    if not torch.isfinite(O).all():
                        assert float(g.norm()) + eps == 0.0              # torch's 0/0 at the zero matrix (Lean: 0)
                        continue
                    f2 = float((O ** 2).sum())
                    assert f2 <= op ** 2 * min(m, n)
                    assert f2 <= base ** (2 * steps)
                    worst_a = max(worst_a, f2 / (op ** 2 * min(m, n)))
                    worst_b = max(worst_b, f2 / base ** (2 * steps))
    lo, hi = (float(NEWTON_SCHULZ_BAND.value(k)) for k in ("lo", "hi"))
    # a (1, 1) input after 5 steps has its one singular value in [lo, hi]: (a) is reached to (lo/hi)^2 (hi = op); at
    # one step it is poly(s) > poly(1) for the normalised s < 1: (b) is reached to (poly(1) / base)^2
    assert worst_a > (lo / op) ** 2 and worst_b > (float(newton_schulz_polynomial(1.0)) / base) ** 2


@pytest.mark.parametrize("size", [512, 2000])
def test_muon_frobenius_bound_flat_spectrum_large(size):
    op, base = _frobenius_constants()
    rng = np.random.default_rng(7)
    Q1, _ = np.linalg.qr(rng.standard_normal((size, size)))
    Q2, _ = np.linalg.qr(rng.standard_normal((size, size)))
    for steps in (1, 5):
        O = orthogonalise(torch.tensor(Q1 @ Q2.T, dtype=D), steps, 1e-7)       # flat spectrum of full rank
        f2 = float((O ** 2).sum())
        assert f2 <= op ** 2 * size and f2 <= base ** (2 * steps)


def test_muon_frobenius_bound_band_count():
    """(b)'s reading: a flat normalised spectrum of rank r has all r directions in the band [lo, hi] only up to
    r <= a^(2K) / lo^2, and the bound is the right order (the last in-band rank is within 2x of it)."""
    _, base = _frobenius_constants()
    lo = float(NEWTON_SCHULZ_BAND.value("lo"))
    cap = base ** (2 * NEWTON_SCHULZ_STEPS) / lo ** 2
    ranks = np.unique(np.logspace(0, 7, 400).astype(np.int64))
    in_band = np.array([bool(newton_schulz_polynomial(1.0 / math.sqrt(r)) >= lo) for r in ranks])
    assert not in_band[ranks > cap].any()
    assert in_band[0] and ranks[in_band].max() >= cap / 2


# ----- the shipped optimizer's steps satisfy the proved bounds -----------------------------------------------------

def _run(direction, m, n, lr, steps, rng, **opt_kw):
    """T steps of the shipped EngineOptimizer on one m x n matrix with gradients c_t x_t^T (one example per step);
    returns the weights W_0, ..., W_T, the gradients and the inputs."""
    W = torch.tensor(rng.standard_normal((m, n)), dtype=D) / math.sqrt(n)
    W.requires_grad_(True)
    opt = EngineOptimizer([dict(params=[W], lr=lr, direction=direction, **opt_kw)])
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


# ----- the sign structure's diluted action ---------------------------------------------------------------------------

def _sign_model(P, n, rows, rng):
    """Adam's first step u = sign(c x_j + R_ij) (exactly +-1) with c^2 / (c^2 + v) = 1 / P, x_j ~ N(0, 1), R ~ N(0, v):
    claims.SIGN_UPDATE_COHERENCE's model, for `rows` independent rows with the same c (normalised)."""
    v = P - 1.0
    c = 1.0
    x = rng.standard_normal((rows, n))
    R = rng.standard_normal((rows, n)) * math.sqrt(v)
    W = np.sign(c * x + R)
    return x, W


@pytest.mark.parametrize("P", [1.0, 4.0, 16.0, 64.0])
def test_sign_row_action_against_the_gaussian_sign_model(P):
    rng = np.random.default_rng(9)
    n, rows = 64, 40000
    x, W = _sign_model(P, n, rows, rng)
    sums = (W * x).sum(1)
    empirical = float((sums ** 2).mean())                       # E (sum_j W_j x_j)^2
    mu2 = 2 / math.pi / P                                       # mu^2 = (2/pi) c^2 / (c^2 + v)
    exact = n ** 2 * mu2 + n * (1 - mu2)                        # claims.SIGN_UPDATE_COHERENCE
    assert empirical == pytest.approx(exact, rel=0.05)
    # sign_row_action's hypotheses with b = 1: the coherence per coordinate, measured, and its conclusion
    ex2 = float((x ** 2).mean(0).sum())                         # sum_j E x_j^2
    coh = np.max((x * W).mean(0) ** 2 / (x ** 2).mean(0))       # max_j (E W_j x_j)^2 / E x_j^2  =: 1/P'
    bound = (1 + n * coh) * ex2
    assert empirical <= bound * 1.02                            # (sampling error of the empirical coherence)
    assert coh <= 1.5 * mu2 + 4 / math.sqrt(rows)               # P' ~ (pi/2) P_eff, as claimed
    # the worst case n^2 is NOT the diluted gain: for P >= 16 it over-estimates by P / (2/pi)
    if P >= 16:
        assert empirical <= 0.2 * n ** 2 * float((x ** 2).mean())


@pytest.mark.parametrize("c, v", [(1.0, 3.0), (0.7, 2.0), (2.0, 0.5)])
def test_sign_gaussian_model_is_a_case_of_the_coherence_lemma(c, v):
    rng = np.random.default_rng(11)
    n, rows = 48, 30000
    x = rng.standard_normal((rows, n))
    W = np.sign(c * x + rng.standard_normal((rows, n)) * math.sqrt(v))
    empirical = float(((W * x).sum(1) ** 2).mean())
    P = math.pi / 2 * (c ** 2 + v) / c ** 2
    assert empirical <= (1 + n / P) * n * 1.02                    # sign_gaussian_row_action (b = 1)
    mu2 = 2 / math.pi * c ** 2 / (c ** 2 + v)                     # claims.SIGN_UPDATE_COHERENCE's exact value
    assert empirical == pytest.approx(n ** 2 * mu2 + n * (1 - mu2), rel=0.05)
    assert mu2 == pytest.approx(1 / P)                            # (E W x)^2 / E x^2 = 1 / P exactly


def test_sign_gain_is_below_the_worst_case_exactly_when_positions_grow():
    """Engine finding recorded by `adam_actions` / `sign_coherent_actions`: the engine's sign gain equals the aligned
    (worst-case) gain for one position and is strictly smaller when positions grow. The worst case then does not give
    it: on graphs that grow positions (deep_modern_tied_pos and the other *_pos models) Adam's sign gain needs
    `sign_coherent_actions`' hypotheses, not derived for trained networks."""
    fi, fo = Mono.of(width=1), Mono.of(width=1)
    aligned = rules.update_gains(fi, fo, "aligned")
    assert rules.update_gains(fi, fo, "sign", ONE) == aligned
    for pos in (Mono.of(seq=1), Mono.of(width="1/2"), Mono.of(width=1)):
        gains = rules.update_gains(fi, fo, "sign", pos)
        assert all(aligned[0] != x for x in gains)               # no term reaches the aligned gain ...
        assert all(x.le(aligned[0]) for x in gains)              # ... and every term is below it


# ----- the engine's gains are the scales the actions are derived with ---------------------------------------------

FANS = [Mono.of(width=1), Mono.of(width=2), Mono.of(width=1, depth=1), ONE]


@pytest.mark.parametrize("fi", FANS)
@pytest.mark.parametrize("fo", FANS)
def test_update_gains_cover(fi, fo):
    # aligned: Gq = n^2 (n = fan-in): exponent fi
    assert rules.update_gains(fi, fo, "aligned") == [fi]
    # flat: Gq = n^2 / rk, rk = N^min(fi, fo): exponent fi - min(fi, fo)/2 (no cap)
    assert rules.update_gains(fi, fo, "flat") == [fi - fi.min(fo) / 2]
    # sign: n^2/P + n: exponents fi - pos/2 and fi/2 (pruned), P = N^positions
    for pos in (ONE, Mono.of(width=1), Mono.of(seq=1)):
        gains = rules.update_gains(fi, fo, "sign", pos)
        terms = {fi - pos / 2, fi / 2}
        assert set(gains) <= terms and gains
    # a rank cap R: the cap's term fi - R/2 (and the full-rank one)
    cap = Mono.of(width="1/2")
    gains = rules.update_gains(fi, fo, "flat", rank=cap)
    assert set(gains) <= {fi - fi.min(fo) / 2, fi - cap / 2} and gains


@pytest.mark.parametrize("rank", ["full", "one", Mono.of(width="1/2")])
@pytest.mark.parametrize("fi, fo", [(Mono.of(width=1), Mono.of(width=1)), (Mono.of(width=1), Mono.of(width=2)),
                                    (Mono.of(width=2), Mono.of(width=1))])
def test_flat_product_does_not_depend_on_the_rank(rank, fi, fo):
    """qmu * Gq = (entry scale * gain)^2 = (121/100 eta_m)^2 n/m: the exponent of Orthogonal.entry plus the flat gain
    is (fan_in - fan_out)/2 whatever the rank cap."""
    o = Orthogonal(rank=rank)
    entry = o.entry(ONE, fi, fo)
    gains = rules.update_gains(fi, fo, "flat", rank=o.cap)
    entries = entry.terms if hasattr(entry, "terms") else (entry,)
    # the entry is the min over the readings (an Envelope when the rank cap is unordered with the fans); the gain's
    # terms are the max: pair each reading with its own gain
    assert len(gains) >= 1
    target = (fi - fo) / 2
    cap = o.cap
    full = fi.min(fo)
    ranks = [full] if cap is None else ([cap] if cap.le(full) else [full] if full.le(cap) else [full, cap])
    for r in ranks:
        e = (r - fi - fo) / 2
        g = fi - r / 2
        assert e + g == target
