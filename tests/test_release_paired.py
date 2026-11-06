"""The release protocol's paired verdicts (experiments/verdicts.py): the flip regression, divergence handling, size
and power against Monte Carlo through the shipped functions, the power rule, and the tolerance."""
import math

import numpy as np
import pytest
from scipy import stats

from experiments.paired_power import binomial_interval, draws, non_inferior_passes, rate, ratio_delta
from experiments.verdicts import (LEVEL, POWER, dropped, equivalence_power, equivalent, non_inferior,
                                        seed_count, tolerance)

DRAWS = 3000
INF = math.inf
TESTS = (non_inferior, equivalent)


def paired(reference, shifts):
    return {i + 1: x + s for i, (x, s) in enumerate(zip(reference, shifts))}, {i + 1: x for i, x in enumerate(reference)}


@pytest.mark.parametrize("test", TESTS)
@pytest.mark.parametrize("delta", [1.0, 2.99])
def test_constant_gap_beyond_tolerance_fails_at_any_seed_count(test, delta):
    """The removed range rule passed this once two seeds widened the ranges; the paired difference is unchanged."""
    losses, reference = paired([1.0, 2.0, 3.0], [3.0] * 3)
    assert not test(losses, reference, delta)
    losses, reference = paired([1.0, 2.0, 3.0, 0.0, 5.0], [3.0] * 5)
    assert not test(losses, reference, delta)


@pytest.mark.parametrize("test", TESTS)
def test_differences_within_tolerance_pass(test):
    losses, reference = paired([1.0, 2.0, 3.0, 0.0, 5.0], [0.1, -0.1, 0.05, 0.0, -0.05])
    assert test(losses, reference, 1.0)


def test_divergence():
    ok, bad = {1: 1.0, 2: 2.0, 3: 3.0}, {1: 1.0, 2: INF, 3: 3.0}
    assert not non_inferior(bad, ok, 1.0) and not equivalent(bad, ok, 1.0)
    assert non_inferior(ok, bad, 1.0) and not equivalent(ok, bad, 1.0)    # the reference-only seed is dropped
    assert not non_inferior(bad, bad, 1.0) and not equivalent(bad, bad, 1.0)
    assert dropped(ok, bad) == [2] and dropped(bad, ok) == [] and dropped(bad, bad) == []


def test_a_reference_diverged_seed_does_not_rescue_clearly_worse_finite_pairs():
    losses, reference = {1: 5.0, 2: 6.0, 3: 7.0, 4: 8.0}, {1: 1.0, 2: INF, 3: 3.0, 4: 4.0}    # worse by 4 where both ran
    assert not non_inferior(losses, reference, 1.0)
    assert dropped(losses, reference) == [2]


def test_fewer_than_two_finite_pairs_fail_non_inferiority():
    assert not non_inferior({1: -100.0, 2: -100.0, 3: -100.0}, {1: 1.0, 2: INF, 3: INF}, 1.0)    # no test is possible


@pytest.mark.parametrize("test", TESTS)
def test_unpaired_or_single_seed_raises(test):
    with pytest.raises(ValueError, match="unpaired"):
        test({1: 1.0, 2: 2.0}, {1: 1.0, 3: 2.0}, 1.0)
    with pytest.raises(ValueError, match="at least 2"):
        test({1: 1.0}, {1: 1.0}, 1.0)


@pytest.mark.parametrize("seeds", [2, 5, 20])
def test_size_at_the_boundary(seeds):
    """A true difference of exactly Δ: non_inferior rejects at LEVEL, TOST at most LEVEL, at either edge."""
    rng = np.random.default_rng(seeds)
    delta = ratio_delta(0.1)
    noise = draws(rng, "normal", seeds, DRAWS)
    low, high = binomial_interval(LEVEL, DRAWS)
    assert low <= rate(non_inferior, noise, delta, delta) <= high
    assert rate(equivalent, noise, delta, delta) <= high
    assert rate(equivalent, noise, -delta, delta) <= high


@pytest.mark.parametrize("r", [0.1, 0.25])
def test_mutant_fires_at_the_power_rule_count(r):
    """At a true 2Δ: non_inferior fails with the noncentral-t probability; TOST passes only where non_inferior does."""
    delta = ratio_delta(r)
    n = seed_count(delta, 1.0)
    passes = stats.nct.cdf(-stats.t.isf(LEVEL, n - 1), n - 1, delta * math.sqrt(n))
    noise = draws(np.random.default_rng(n), "normal", n, DRAWS)
    low, high = binomial_interval(passes, DRAWS)
    assert low <= rate(non_inferior, noise, 2 * delta, delta) <= high
    assert rate(equivalent, noise, 2 * delta, delta) <= high


@pytest.mark.parametrize("seeds,delta", [(3, 2.0), (5, 1.0), (10, 0.8), (20, 0.6)])
def test_equivalence_power_matches_monte_carlo(seeds, delta):
    noise = draws(np.random.default_rng(seeds), "normal", seeds, DRAWS)
    power = equivalence_power(delta, 1.0, seeds)
    low, high = binomial_interval(power, DRAWS)
    assert low <= rate(equivalent, noise, 0.0, delta) <= high


@pytest.mark.parametrize("delta,spread", [(0.9, 1.0), (0.35, 1.0), (2.0, 1.0), (1.0, 7.0), (0.05, 0.5)])
def test_seed_count_is_minimal(delta, spread):
    n = seed_count(delta, spread)
    assert n >= 2 and equivalence_power(delta, spread, n) >= POWER
    assert n == 2 or equivalence_power(delta, spread, n - 1) < POWER


@pytest.mark.parametrize("delta,spread", [(0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, INF), (1.0, math.nan)])
def test_seed_count_refuses_undetermined_input(delta, spread):
    with pytest.raises(ValueError, match="no seed count"):
        seed_count(delta, spread)


def test_tolerance():
    assert tolerance(1.0) == 1 / 32 and tolerance(8.0) == 0.25
    for kappa in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError, match="no tolerance"):
            tolerance(kappa)


def test_the_sufficient_statistic_draw_passes_at_the_rate_of_non_inferior():
    """`paired_power` draws the non-inferiority test from the sample mean and variance's laws when n is too large to
    materialise: two independent estimates of one rate differ by more than 4 binomial sds with probability ~6e-5."""
    rng = np.random.default_rng(3)
    n, gap, bound = 20, 0.5, 0.9
    exact = rate(non_inferior, draws(rng, "normal", n, DRAWS), gap, bound)
    drawn = sum(non_inferior_passes(rng, n, gap, 1.0, bound) for _ in range(DRAWS)) / DRAWS
    pooled = (exact + drawn) / 2
    assert 0.1 < pooled < 0.9    # a rate the comparison can resolve
    assert abs(exact - drawn) < 4 * math.sqrt(2 * pooled * (1 - pooled) / DRAWS)
