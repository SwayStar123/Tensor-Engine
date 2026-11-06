"""The release protocol's paired verdicts (experiments/verdicts.py): the flip regression, divergence handling, size
and power against Monte Carlo through the shipped functions, the power rule, and the tolerance."""
import math

import numpy as np
import pytest
from scipy import stats

from experiments.paired_power import binomial_interval, draws, non_inferior_passes, rate, ratio_delta
from experiments.verdicts import (LEVEL, POWER, STEP, dropped, drift_bounds, drift_fixed, drift_negative, drift_tolerance,
                                  equivalence_power, equivalent, non_inferior, seed_count, tolerance)
from experiments import verdicts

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


def test_a_diverged_tested_seed_reports_no_gap_but_a_diverged_reference_seed_does_not():
    record = verdicts.paired({1: INF, 2: 1.0, 3: 1.1, 4: 0.9}, {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}, 1.0)
    assert record["diverged"] == [1] and record["gap"] is None and record["interval"] is None    # not the finite pairs' gap
    assert record["equivalent"] is False and record["non_inferior"] is False
    record = verdicts.paired({1: 1.0, 2: 1.0, 3: 1.1, 4: 0.9}, {1: INF, 2: 1.0, 3: 1.0, 4: 1.0}, 1.0)
    assert record["diverged"] == [] and record["dropped"] == [1] and record["gap"] == pytest.approx(0.0)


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


def curvature_table(seeds, ratio, estimate=0.5):
    """A seeds x 3 table whose κ̂ is ``estimate`` and whose bound at LOOK_LEVEL is ``ratio`` times it: the curve's second
    difference, plus a ± residual of opposite signs on alternate seeds (seed means and shifts untouched), scaled to fit."""
    base = [estimate * STEP**2 / 2, 0.0, estimate * STEP**2 / 2]
    pattern = [[(-1) ** j, -(-1) ** j, 0.0] for j in range(seeds)]
    table = lambda amp: [[b + amp * e for b, e in zip(base, row)] for row in pattern]    # noqa: E731
    low, bound = verdicts.curvature_bound(table(1.0), verdicts.LOOK_LEVEL)
    assert low == pytest.approx(estimate)
    return table((1 - ratio) * estimate / (low - bound))


def walked(*looks):
    """`verdicts.walk` over the first looks' tables of the registered seed counts (the later ones absent): ``looks`` are
    (ratio, estimate) pairs."""
    def table_at(seeds):
        look = verdicts.LOOKS.index(len(seeds))
        if look >= len(looks):
            raise verdicts.Pending(f"look {look + 1} absent")
        return curvature_table(len(seeds), *looks[look])

    return verdicts.walk(table_at)


def walk(*looks):
    """(bound, done) of `walked`."""
    result = walked(*looks)
    return result.bound, result.due is None


def test_curvature_table_has_the_requested_bound():
    for ratio, estimate in ((0.5, 0.5), (-2.0, 1.0), (0.9, 0.2)):
        got, bound = verdicts.curvature_bound(curvature_table(8, ratio, estimate), verdicts.LOOK_LEVEL)
        assert (got, bound) == (pytest.approx(estimate), pytest.approx(ratio * estimate))


def test_the_walk_reports_the_last_look_walked_and_the_next_due_one_from_one():
    result = walked((0.5, 1.0))
    assert (result.last, result.due) == (1, 2) and isinstance(result.wait, verdicts.Pending)
    assert walked((0.5, 1.0), (0.9, 1.0))[2:4] == (2, None)    # precise at look 2
    assert walked()[2:4] == (0, 1)
    assert [list(verdicts.look_seeds(look)) for look in (1, 2)] == [[2, 3], [2, 3, 4, 5]]
    assert [list(verdicts.new_seeds(look)) for look in (1, 2, 3)] == [[2, 3], [4, 5], list(range(6, 10))]


@pytest.mark.parametrize("seeds", [2, 8])
def test_the_curvature_bound_exceeds_the_true_curvature_at_its_level(seeds):
    """Two-way model: the curve κ(x − x*)²/2 at the anchor's three lrs, a per-seed shift (it cancels) and run noise."""
    kappa, sigma = 0.4, 0.05
    rng = np.random.default_rng(seeds)
    curve = np.array([kappa * STEP**2 / 2, 0.0, kappa * STEP**2 / 2])
    tables = curve + rng.normal(0, 3 * sigma, (DRAWS, seeds, 1)) + rng.normal(0, sigma, (DRAWS, seeds, 3))
    low, high = binomial_interval(LEVEL, DRAWS)
    assert low <= np.mean([verdicts.curvature_bound(table, LEVEL)[1] > kappa for table in tables.tolist()]) <= high


def test_a_positive_but_imprecise_bound_does_not_stop_the_looks():
    best, done = walk((0.5, 1.0))
    assert best == pytest.approx(0.5) and not done    # positive: held, but the next look is due


def test_the_largest_positive_bound_walked_is_used_not_the_last():
    best, done = walk((0.6, 2.0), (-1.0, 1.0), (0.3, 1.0), (0.8, 1.0))    # bounds 1.2, <0, 0.3, 0.8 (precise: 0.8 ≥ PRECISION · 1)
    assert best == pytest.approx(1.2) and done


def test_the_walk_stops_at_the_first_precise_look():
    best, done = walk((0.5, 1.0), (0.9, 1.0))
    assert best == pytest.approx(0.9) and done
    assert walk((0.5, 1.0), (0.9, 1.0), (0.99, 100.0)) == (best, done)    # a later, larger look is never consulted


def test_a_walk_with_no_positive_bound_is_undetermined_only_after_the_last_look():
    negative = [(-0.5, 1.0)] * len(verdicts.LOOKS)
    assert walk(*negative[:-1]) == (None, False)    # a look is still due
    assert walk(*negative) == (None, True)          # every look in: undetermined


def test_the_walk_is_done_after_the_last_look_with_an_imprecise_positive_bound():
    best, done = walk(*[(0.4, 1.0)] * len(verdicts.LOOKS))
    assert best == pytest.approx(0.4) and done


@pytest.mark.parametrize("margin, stops", [(1 + 1e-9, True), (1 - 1e-9, False)])
def test_the_precision_boundary(margin, stops):
    best, done = walk((verdicts.PRECISION * margin, 1.0))
    assert done == stops and best == pytest.approx(verdicts.PRECISION)


AXIS = [8.0, 9.0, 10.0, 11.0]    # log2 of the gate's four widths
SXX = 5.0                        # Σ(x − x̄)² of the axis
TAU = drift_tolerance(2.0)


def test_drift_tolerance():
    assert drift_tolerance(1.0) == 0.25 and drift_tolerance(2.0) == 0.125
    for doublings in (0.5, 2.0, math.log2(3)):    # the transferred optimum's miss |β|D is exactly the grid's half step
        assert drift_tolerance(doublings) * doublings == STEP / 2
    for doublings in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError, match="no drift tolerance"):
            drift_tolerance(doublings)


def test_drift_bounds_of_a_line_and_a_wanderer():
    assert drift_bounds(AXIS, [1 + 2 * x for x in AXIS]) == pytest.approx((2.0, 2.0))
    low, high = drift_bounds(AXIS, [0.0, 1.0, 1.0, 0.0])    # zero net slope; residual sum of squares 1, df 2
    half = stats.t.isf(LEVEL, 2) * math.sqrt(1 / 2 / SXX)
    assert (low, high) == pytest.approx((-half, half))
    with pytest.raises(ValueError, match="at least 3"):
        drift_bounds([8.0, 9.0], [0.0, 0.0])


def test_drift_fixed_verdicts():
    flat = [-8.0 + 0.01 * i for i in (0, 1, 0, -1)]    # small residuals around zero slope
    assert drift_fixed(AXIS, flat, TAU)
    assert drift_fixed(AXIS, [0.0] * 4, TAU)
    assert not drift_fixed(AXIS, [2 * TAU * (x - 8) for x in AXIS], TAU)    # a drift of 2τ
    assert not drift_fixed(AXIS, [-2 * TAU * (x - 8) for x in AXIS], TAU)
    assert not drift_fixed(AXIS, [0.0, 1.0, 1.0, 0.0], TAU)    # wanders and returns: slope 0, the residuals widen the interval
    assert not drift_fixed(AXIS, [0.0, 0.1, 0.1, 0.0], 0.05)  # a tolerance the line's fit does not clear


def test_drift_negative_verdicts():
    assert drift_negative(AXIS, [-0.5 * (x - 8) + 0.02 * i for x, i in zip(AXIS, (1, -1, 1, -1))])
    assert not drift_negative(AXIS, [0.0] * 4)    # no drift: the one-sided test does not reject (a sign check passed half the time)
    assert not drift_negative(AXIS, [0.5 * (x - 8) for x in AXIS])
    assert not drift_negative(AXIS, [-0.5, 0.0, -0.5, 0.5])    # falling on average, too noisy to show


def optima(rng, slope, noise, draws=DRAWS):
    """Fitted optima at the four widths: a line of ``slope`` plus iid N(0, noise²)."""
    return slope * (np.asarray(AXIS) - 9.5) + noise * rng.standard_normal((draws, len(AXIS)))


def pass_rate(test, sample):
    return float(np.mean([test(AXIS, row) for row in sample]))


def test_drift_fixed_size_at_the_boundary():
    """A true slope of exactly ±τ: the far test is not binding at this noise, so P(pass) is the near test's level."""
    rng = np.random.default_rng(1)
    low, high = binomial_interval(LEVEL, DRAWS)
    for slope in (TAU, -TAU):
        assert low <= pass_rate(lambda axis, row: drift_fixed(axis, row, TAU), optima(rng, slope, TAU / 20)) <= high


@pytest.mark.parametrize("noise_over_tau", [0.1, 0.3, 0.6])
def test_drift_fixed_mutant_fires(noise_over_tau):
    """A true slope of 2τ passes iff the slope's t statistic falls below −t_crit: a noncentral t, δ = τ/SE(slope)."""
    rng = np.random.default_rng(2)
    noise = noise_over_tau * TAU
    expected = stats.nct.cdf(-stats.t.isf(LEVEL, 2), 2, TAU / (noise / math.sqrt(SXX)))
    low, high = binomial_interval(expected, DRAWS)
    assert low <= pass_rate(lambda axis, row: drift_fixed(axis, row, TAU), optima(rng, 2 * TAU, noise)) <= high


def test_drift_negative_size_and_power():
    rng = np.random.default_rng(3)
    low, high = binomial_interval(LEVEL, DRAWS)
    assert low <= pass_rate(drift_negative, optima(rng, 0.0, 0.1)) <= high
    noise = 0.5
    expected = 1 - stats.nct.cdf(stats.t.isf(LEVEL, 2), 2, 0.5 / (noise / math.sqrt(SXX)))    # slope −0.5
    low, high = binomial_interval(expected, DRAWS)
    assert low <= pass_rate(drift_negative, optima(rng, -0.5, noise)) <= high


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
