"""The lag lift of a counted rank (`calculus.LAG_LIFT`, `lag_count`) against the shipped executors (`execute`, float64):
on a history of fresh lags (each step's R outer products orthonormal to every earlier one), ||Q_t||_F^2 / ||Q_1||_F^2
after t steps is the derived lag count L(t), at t = 1, 3 and past the horizon (the first step whose L(t) is within 1% of
the stationary L). Muon through the engine's `Orthogonal.lag_response` at its own momentum: an engine check. Shampoo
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

import numpy as np
import pytest
import torch

from tensor_engine.calculus import Kronecker, Orthogonal, Rotated, lag_count
from tensor_engine.linear_filter import Filter

D = torch.float64
SEEDS = 4
BETAS = (0.9, 0.95)        # Shampoo's param group's (a short horizon keeps the history small)
CASES = {"muon": (Orthogonal(), 0.0), "shampoo": (Kronecker(), 1e-12)}     # (transform, eps)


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


def _horizon(transform, uses) -> int:
    """The first executed check step whose L(t) is within 1% of the stationary L."""
    stationary, t = _stationary(transform, uses), 1
    while abs(_lift(transform, t, uses) - stationary) > 1e-2 * stationary:
        t += 1
    every = getattr(transform, "every", 1)
    return t + (-(t - 1)) % every       # a refresh step for a transform with periodic roots


def _steps(transform, uses) -> tuple[int, ...]:
    every = getattr(transform, "every", 1)
    early = (1, 3) if every == 1 else (1, 1 + every)
    return (*early, _horizon(transform, uses))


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
        tolerance = 10 * np.max(np.abs(values / values.mean() - 1)) + _damping_bias(transform, eps, t)
        derived = _lift(transform, t, uses)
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


@pytest.mark.parametrize("uses", [1, 2, 64, 1024])
def test_muons_partial_lift_stays_between_step_one_and_the_stationary_lift(uses):
    """A past-step-one crossover bounds steps 2..k with the stationary L (`Crossover.applies`), which needs every partial
    L_t between L(1) = 1 and it. Muon's L_t is not monotone (at R = 2 the quintic maps step 2's two lags past step 3's:
    L_2 = 1.71, L_3 = 1.29), but it stays within those bounds, here to four horizons."""
    muon = Orthogonal()
    stationary = lag_count(muon, uses)
    partial = [_lift(muon, t, uses) for t in range(1, 4 * _horizon(muon, uses) + 1)]
    assert partial[0] == 1.0 and all(1.0 <= x <= stationary * (1 + 1e-12) for x in partial)
    if uses == 2:
        assert partial[1] > partial[2]          # not monotone: the bound, not monotonicity, is what holds
