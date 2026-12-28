"""The lag lift of a counted rank (`calculus.LAG_LIFT`, `lag_lift`) against Muon's shipped executor (`execute`,
float64): on a history of fresh lags (each step's R outer products orthonormal to every earlier one),
||Q_t||_F^2 / ||Q_1||_F^2 after t steps is the lag count L(t) of this test's per-lag response, at t = 1, 3 and past the
horizon (the first step whose L(t) is within 1% of the engine's stationary L, `Orthogonal.lag_lift`). Shampoo and SOAP
declare no lift.

The identity is exact on orthonormal lags without damping, so the seed null (Haar-random lag bases per seed) measures
float64 roundoff; the tolerance is ten times its largest relative spread. The mutant reads the per-step R (L = 1, no
lift) and fails.
"""
from __future__ import annotations

import functools
import math

import numpy as np
import pytest
import torch

from tensor_engine.calculus import Kronecker, Orthogonal, Rotated
from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, newton_schulz_polynomial
from tests import bands

D = torch.float64
SEEDS = 4
BETAS = (0.9, 0.95)        # the executor's, unread by Muon at its own momentum


def lift_bounds(transform, uses) -> tuple[float, float]:
    """The engine's enclosure of (min(1, inf_t L_t), sup_t L_t) at ``uses`` directions per lag (`LagLift.enclose`)."""
    ends = transform.lag_lift.enclose(1 / uses, 1 / uses)
    return ends.low[0], ends.high[1]


def _response(transform, t, uses):
    """a_0..a_(t-1): Muon's quintic of its normalised lags h_k / (|h| sqrt(uses))."""
    h = transform.momentum_filter(None)(np.arange(t))
    return newton_schulz_polynomial(h / (np.linalg.norm(h) * math.sqrt(uses)))


def _lift(transform, t, uses) -> float:
    return float(np.sum(_response(transform, t, uses) ** 2) / _response(transform, 1, uses)[0] ** 2)


def _stationary(transform, uses) -> float:
    """The engine's (`LagLift.enclose`)."""
    return transform.lag_lift.enclose(1 / uses, 1 / uses).stationary[1]


def horizon(transform, uses) -> int:
    """The first executed check step whose L(t) is within 1% of the stationary L."""
    stationary, t = _stationary(transform, uses), 1
    while abs(_lift(transform, t, uses) - stationary) > 1e-2 * stationary:
        t += 1
    return t


def _measured(transform, uses, steps, seed) -> dict[int, float]:
    """||Q_t||_F^2 / ||Q_1||_F^2 at ``steps`` on fresh orthonormal lags of ``uses`` directions each."""
    n = uses * max(steps) + 8
    gen = torch.Generator().manual_seed(seed)
    left, right = (torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=D))[0] for _ in range(2))
    state, out = {}, {}
    for t in range(1, max(steps) + 1):
        lag = slice((t - 1) * uses, t * uses)
        step = transform.execute(left[:, lag] @ right[:, lag].T, state, t, BETAS, 0.0)
        if t in steps:
            out[t] = float(step.norm() ** 2)
    return {t: value / out[1] for t, value in out.items()}


@pytest.mark.parametrize("uses", [1, 2])
def test_the_executed_lift_is_the_derived_lag_count(uses):
    transform = Orthogonal()
    steps = (1, 3, horizon(transform, uses))
    runs = [_measured(transform, uses, steps, seed) for seed in range(SEEDS)]
    for t in steps:
        values = np.array([run[t] for run in runs])
        derived = _lift(transform, t, uses)
        tolerance = bands.mean_rel(values, derived, tests=len(steps))
        assert abs(values.mean() / derived - 1) <= tolerance, (t, values.mean(), derived, tolerance)
        if t > 1:
            assert abs(values.mean() / 1.0 - 1) > 100 * tolerance, (t, values.mean())    # the mutant: no lift
    assert _lift(transform, steps[-1], uses) > 1.3     # the lift past the horizon is not small


def test_no_per_lag_lift_is_derived_for_shampoo_or_soap():
    """Shampoo's per-lag response needs the group's betas, unknown at derivation; SOAP's second moment stays in the
    coordinates it was accumulated in, so a refresh reorders the lags against it."""
    assert Rotated().lag_lift is None and Kronecker().lag_lift is None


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
    argument), and the bounds hold at R from 1 / x*^2 through 2^40, to four horizons."""
    proved = _proved_from()
    x = np.linspace(1e-6, proved ** -0.5, 100001)
    assert np.all(np.diff(newton_schulz_polynomial(x) / x) <= 0)
    muon = Orthogonal()
    for uses in (proved, 4 * proved, 2.0 ** 40):
        partial = [_lift(muon, t, uses) for t in range(1, 4 * horizon(muon, uses) + 1)]
        assert all(1.0 - 1e-12 <= p <= _stationary(muon, uses) * (1 + LAG_COUNT_TOLERANCE) for p in partial), uses


GRID = 8        # this execution oracle's samples per octave below the proved R
LAG_COUNT_TOLERANCE = 1e-9      # this float oracle against the engine's enclosure


@functools.lru_cache(maxsize=None)
def _partials() -> list[tuple[float, np.ndarray, float]]:
    """(R, L_1..L_t to four horizons, stationary L) of Muon on R = 2^(j / GRID) from 1 up to the proved R."""
    muon, out = Orthogonal(), []
    for j in range(math.ceil(GRID * math.log2(_proved_from())) + 1):
        uses = 2.0 ** (j / GRID)
        stationary, partial = _stationary(muon, uses), [1.0]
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
    the engine carries the interval [min(1, inf_t L_t), sup_t L_t] (`lift_bounds`): on the dense grid below the proved
    R it is the partial lifts' own range (to four horizons), and it dips below 1 exactly where they do."""
    dips = []
    for uses, partial, stationary in _partials():
        low, high = lift_bounds(Orthogonal(), uses)
        assert low == pytest.approx(min(1.0, partial.min()), rel=1e-12), uses
        assert high == pytest.approx(max(partial.max(), stationary), rel=LAG_COUNT_TOLERANCE), uses
        if low < 1:
            dips.append(uses)
    assert dips and all(2.2 < r < 2.4 or 10.3 < r < 11.9 for r in dips), dips
