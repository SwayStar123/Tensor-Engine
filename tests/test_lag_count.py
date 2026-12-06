"""The lag lift of a counted rank (`calculus.LAG_LIFT`, `lag_count`) against the shipped executors (`execute`, float64):
on a history of fresh lags (each step's R outer products orthonormal to every earlier one), ||Q_t||_F^2 / ||Q_1||_F^2
after t steps is the derived lag count L(t), at t = 1, 3 and past the horizon (the first step whose L(t) is within 1% of
the stationary L). Muon and a graft of two Muons through the engine's `Transform.lag_response` (its step map on its
fixed filter) at their own momentum: engine checks. A map that keeps one term one term (`calculus.one_term`) is checked
on its executed steps at momentum 0, where it reads no lift. Shampoo
declares none (its filters are the param group's betas, unknown at derivation), so its branch is not an engine check:
it is the executor evidence behind the findings entry, its per-lag response h_k w_k^-(e_left + e_right) this test's own
formula, checked at the group's betas at its inverse-root refreshes (between them its stale roots divide a newer lag
by eps). SOAP has no per-lag response: its executed ratio is far from Shampoo's, whose map it would equal in its own
eigenbasis.

The identity is exact on orthonormal lags without damping, so the seed null (Haar-random lag bases per seed) measures
float64 roundoff; the tolerance is ten times its largest relative spread, plus the damping's derived bias where eps
must stay (Shampoo's roots of the statistics' null space): the weights w_k + eps move L(t) and L(1) each by at most
eps / min_k w_k(t). Muon runs undamped. The mutant reads the per-step R (L = 1, no lift) and fails.
"""
from __future__ import annotations

import functools
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from tensor_engine.calculus import Grafted, Kronecker, Orthogonal, Rotated, lag_bounds, lag_count, memoryless
from tensor_engine.linear_filter import Filter
from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, newton_schulz_polynomial
from tensor_engine.update_norms import Balanced, SignOrthogonal
from tests import bands

D = torch.float64
SEEDS = 4
BETAS = (0.9, 0.95)        # Shampoo's param group's (a short horizon keeps the history small)
CASES = {"muon": (Orthogonal(), 0.0), "graft": (Grafted(Orthogonal(), Orthogonal()), 0.0),
         "shampoo": (Kronecker(), 1e-12)}     # (transform, eps)


def _response(transform, t, uses):
    """a_0..a_(t-1): Muon's declared one; Shampoo's from its filters at `BETAS` (bias-corrected EMAs of the first
    moment, h, and of the statistics, w, on both sides: h_k w_k^-(e_left + e_right))."""
    if isinstance(transform, Kronecker):
        k = np.arange(t)
        h, w = (Filter.ema(beta)(k) / (1 - beta ** t) for beta in BETAS)
        return h * w ** -(transform.e_left + transform.e_right)
    return transform.lag_response(t, uses)


def _lift(transform, t, uses) -> float:
    return float(np.sum(_response(transform, t, uses) ** 2) / _response(transform, 1, uses)[0] ** 2)


def _stationary(transform, uses) -> float:
    """Muon's `lag_count`; Shampoo's closed form (1 - b1)^2 / ((1 - b2) (1 - b1^2 / b2)) at e_left + e_right = 1/2."""
    if isinstance(transform, Kronecker):
        b1, b2 = BETAS
        return (1 - b1) ** 2 / ((1 - b2) * (1 - b1 ** 2 / b2))
    return lag_count(transform, uses)


def horizon(transform, uses) -> int:
    """The first executed check step whose L(t) is within 1% of the stationary L."""
    stationary, t = _stationary(transform, uses), 1
    while abs(_lift(transform, t, uses) - stationary) > 1e-2 * stationary:
        t += 1
    every = getattr(transform, "every", 1)
    return t + (-(t - 1)) % every       # a refresh step for a transform with periodic roots


def _steps(transform, uses) -> tuple[int, ...]:
    every = getattr(transform, "every", 1)
    early = (1, 3) if every == 1 else (1, 1 + every)
    return (*early, horizon(transform, uses))


def _damping_bias(transform, eps, t) -> float:
    """The relative bias eps puts on L(t) / L(1): 2 eps / min_k w_k(t), w the bias-corrected statistics' weights."""
    if eps == 0:
        return 0.0
    beta = BETAS[1]
    return 2 * eps / ((1 - beta) * beta ** (t - 1) / (1 - beta ** t))


def _measured(transform, uses, steps, seed, eps) -> dict[int, float]:
    """||Q_t||_F^2 / ||Q_1||_F^2 at ``steps`` on fresh orthonormal lags of ``uses`` directions each."""
    n = uses * max(steps) + 8
    gen = torch.Generator().manual_seed(seed)
    left, right = (torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=D))[0] for _ in range(2))
    state, out = {}, {}
    for t in range(1, max(steps) + 1):
        lag = slice((t - 1) * uses, t * uses)
        step = transform.execute(left[:, lag] @ right[:, lag].T, state, t, BETAS, eps)
        if t in steps:
            out[t] = float(step.norm() ** 2)
    return {t: value / out[1] for t, value in out.items()}


@pytest.mark.parametrize("uses", [1, 2])
@pytest.mark.parametrize("name", CASES)
def test_the_executed_lift_is_the_derived_lag_count(name, uses):
    transform, eps = CASES[name]
    steps = _steps(transform, uses)
    runs = [_measured(transform, uses, steps, seed, eps) for seed in range(SEEDS)]
    for t in steps:
        values = np.array([run[t] for run in runs])
        derived = _lift(transform, t, uses)
        tolerance = bands.mean_rel(values, derived, tests=len(steps)) + _damping_bias(transform, eps, t)
        assert abs(values.mean() / derived - 1) <= tolerance, (t, values.mean(), derived, tolerance)
        if t > 1:
            assert abs(values.mean() / 1.0 - 1) > 100 * tolerance, (t, values.mean())    # the mutant: no lift
    assert _lift(transform, steps[-1], uses) > 1.3     # the lift past the horizon is not small


def test_soap_has_no_per_lag_response():
    """SOAP's second moment stays in the coordinates it was accumulated in; a refresh reorders the lags against it, so
    past step one an older lag is divided by ~eps: the executed ratio is far from Shampoo's lag count, the map SOAP
    would equal in its own eigenbasis, and no lag count is derived."""
    soap, shampoo = Rotated(), Kronecker()
    assert lag_count(soap, 1) is None and lag_count(shampoo, 1) is None
    t = 1 + soap.every
    runs = [_measured(soap, 1, (1, t), seed, CASES["shampoo"][1])[t] for seed in range(SEEDS)]
    assert min(runs) > 10 * _lift(shampoo, t, 1)


@pytest.mark.parametrize("transform", [Balanced(momentum=0.0), SignOrthogonal(momentum=0.0)], ids=lambda t: t.name)
def test_a_one_term_map_without_momentum_steps_on_one_term(transform):
    """`one_term`'s premise on the executed steps: without momentum each step on a fresh rank-one lag is rank one (its
    second singular value at float64 roundoff of its first), so it reads no lift; with momentum the map mixes the lags'
    directions and derives none."""
    assert memoryless(transform, 1) and lag_count(transform, 1) == 1.0
    assert lag_count(replace(transform, momentum=0.95), 1) is None
    n, steps = 24, 6
    left, right = (torch.linalg.qr(torch.randn(n, n, generator=torch.Generator().manual_seed(seed), dtype=D))[0]
                   for seed in range(2))
    state = {}
    for t in range(1, steps + 1):
        step = transform.execute(left[:, t - 1:t] @ right[:, t - 1:t].T, state, t, BETAS, 0.0)
        s = torch.linalg.svdvals(step)
        assert s[1] <= n * torch.finfo(D).eps * s[0], (t, s[:2])


def _quintic(y):
    """One Newton-Schulz iteration f on a singular value."""
    a, b, c = NEWTON_SCHULZ
    return a * y + b * y ** 3 + c * y ** 5


def _proved_from() -> float:
    """The R from which Muon's partial lifts are proved to lie between L(1) = 1 and the stationary L. With
    f(y) = a y + b y^3 + c y^5 (b < 0 < c) increasing on [0, y_f] (y_f its first critical point), f(y) / y decreasing
    there (y_f^2 < -b / 2c) and f(y_f) > y_f, every x <= x* = f^-(K-1)(y_f) keeps the iterates y_0..y_(K-1) in
    (0, y_f], increasing in x, so g(x) = p(x) / x = prod_i f(y_i) / y_i is non-increasing on (0, x*]. Lag k's
    normalised singular value is x_k(t) = h_k / (|h_(<t)| sqrt(R)) <= 1 / sqrt(R) and sum_(k<t) x_k(t)^2 = 1 / R, so for
    R >= 1 / x*^2: L_t = R sum x_k(t)^2 g(x_k(t))^2 / g(1/sqrt(R))^2 >= 1; and x_k(t) >= x_k(inf) gives
    g(x_k(t)) <= g(x_k(inf)), non-decreasing in k for a non-increasing filter h, whose h^2-weighted mean over k < t is at
    most its mean over all k: L_t <= L. Checks the premises on the executed quintic and filter and returns 1 / x*^2."""
    a, b, c = NEWTON_SCHULZ
    y_f = math.sqrt((-3 * b - math.sqrt(9 * b * b - 20 * a * c)) / (10 * c))      # f'(y) = 0, its smaller root
    assert y_f ** 2 < -b / (2 * c) and _quintic(y_f) > y_f
    x = y_f
    for _ in range(NEWTON_SCHULZ_STEPS - 1):      # f's inverse on its increasing branch [0, y_f], by bisection
        lo, hi = 0.0, x
        for _ in range(100):
            lo, hi = ((lo + hi) / 2, hi) if _quintic((lo + hi) / 2) < x else (lo, (lo + hi) / 2)
        x = lo
    h = Orthogonal().momentum_filter(None)(np.arange(1 << 12))
    assert np.all(np.diff(h) <= 0) and h[-1] >= 0, "the proof needs a non-negative non-increasing filter"
    return 1 / x ** 2


def test_the_proof_premises_hold_on_the_executed_quintic():
    """The proof's g = p(x) / x, from the engine's polynomial, is non-increasing on (0, x*] (a numerical check of the
    argument), and the bounds hold at R from 1 / x*^2 to the engine's settled R = 2^40, to four horizons."""
    proved = _proved_from()
    x = np.linspace(1e-6, proved ** -0.5, 100001)
    assert np.all(np.diff(newton_schulz_polynomial(x) / x) <= 0)
    muon = Orthogonal()
    for uses in (proved, 4 * proved, 2.0 ** 40):
        partial = [_lift(muon, t, uses) for t in range(1, 4 * horizon(muon, uses) + 1)]
        assert all(1.0 - 1e-12 <= p <= lag_count(muon, uses) * (1 + LAG_COUNT_TOLERANCE) for p in partial), uses


GRID = 8        # R grid points per octave below the proved R: the engine's lift grid (`calculus._lifted_crossings`)
LAG_COUNT_TOLERANCE = 1e-9      # `lag_count`'s convergence


@functools.lru_cache(maxsize=None)
def _partials() -> list[tuple[float, np.ndarray, float]]:
    """(R, L_1..L_t to four horizons, stationary L) of Muon on R = 2^(j / GRID) from 1 up to the proved R."""
    muon, out = Orthogonal(), []
    for j in range(math.ceil(GRID * math.log2(_proved_from())) + 1):
        uses = 2.0 ** (j / GRID)
        stationary, partial = lag_count(muon, uses), [1.0]
        while abs(partial[-1] - stationary) > 1e-2 * stationary:       # to the horizon (`horizon`)
            partial.append(_lift(muon, len(partial) + 1, uses))
        partial += [_lift(muon, t, uses) for t in range(len(partial) + 1, 4 * len(partial) + 1)]
        out.append((uses, np.array(partial), stationary))
    return out


def test_muons_partial_lift_stays_below_the_stationary_lift():
    """A past-step-one crossover bounds steps 2..k with the stationary L (`Crossover.applies`), which needs every
    partial L_t at most it: checked on the dense grid below the proved R (`_proved_from` covers the rest)."""
    for uses, partial, stationary in _partials():
        assert np.all(partial <= stationary * (1 + LAG_COUNT_TOLERANCE)), uses


def test_the_engines_lift_interval_covers_every_partial_lift():
    """The lower half of a constant-L premise fails (L_2 < 1 at R ~ 2.3 and 10.4-11.8; 0.871 at R = 11, executed), so
    the engine carries the interval [min(1, inf_t L_t), sup_t L_t] (`lag_bounds`): on the dense grid below the proved
    R it is the partial lifts' own range (to four horizons), and it dips below 1 exactly where they do."""
    dips = []
    for uses, partial, stationary in _partials():
        low, high = lag_bounds(Orthogonal(), uses)
        assert low == pytest.approx(min(1.0, partial.min()), rel=1e-12), uses
        assert high == pytest.approx(max(partial.max(), stationary), rel=LAG_COUNT_TOLERANCE), uses
        if low < 1:
            dips.append(uses)
    assert dips and all(2.2 < r < 2.4 or 10.3 < r < 11.9 for r in dips), dips
