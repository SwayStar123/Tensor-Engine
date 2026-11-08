"""The release protocol's paired verdicts (experiments/verdicts.py): the flip regression, divergence handling, size
and power against Monte Carlo through the shipped functions, the power rule, and the tolerance."""
import math
import warnings

import numpy as np
import pytest
from scipy import integrate, stats
from scipy.interpolate import CubicSpline

from experiments.paired_power import (KAPPA, VARIANTS, anchor_tables, binomial_interval, draws, non_inferior_passes, rate,
                                      ratio_delta)
from experiments.verdicts import (LEVEL, POWER, STEP, dropped, drift_bounds, drift_fixed, drift_negative, drift_tolerance,
                                  equivalence_power, equivalent, non_inferior, seed_count, tolerance, vertex_weight)
from experiments import verdicts
from experiments.release import analyze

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
    """A seeds x 3 table (an even number of seeds) whose κ̂ is ``estimate`` and whose bound at LOOK_LEVEL is ``ratio`` times
    it: the curve's second difference, plus a ± residual of opposite signs on alternate seeds (the seeds' second
    differences alternate around κ̂), scaled to fit."""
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
    assert walked((0.5, 1.0), (0.9, 1.0))[3:5] == (2, None)    # precise at look 2
    assert walked()[3:5] == (0, 1)
    assert [list(verdicts.look_seeds(look)) for look in (1, 2)] == [[2, 3, 4, 5], list(range(2, 10))]
    assert [list(verdicts.new_seeds(look)) for look in (1, 2, 3)] == [[2, 3, 4, 5], list(range(6, 10)), list(range(10, 18))]


def test_the_curvature_bound_is_the_t_interval_of_the_seeds_second_differences():
    """Hand-derived: second differences (1, 2, 3, 6) / h² have mean 3 / h², sd √(14/3) / h², so κ̂ = 3 / h² and the bound
    is κ̂ − t(level, 3 df) · sd / 2 (df = s − 1)."""
    table = [[1.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0], [6.0, 0.0, 0.0]]
    estimate, bound = verdicts.curvature_bound(table, LEVEL)
    assert estimate == pytest.approx(3 / STEP**2)
    assert bound == pytest.approx(3 / STEP**2 - stats.t.isf(LEVEL, 3) * math.sqrt(14 / 3) / STEP**2 / 2)


def test_run_noise_is_the_two_way_residual_sd():
    """Hand-derived: rows (0, 1, 2) and (0, 1, 3) have residuals ±(1/6, 1/6, −1/3), sum of squares 1/3 over (2 − 1)(3 − 1) df;
    a per-seed shift and a per-lr mean add nothing."""
    table = [[0.0, 1.0, 2.0], [0.0, 1.0, 3.0]]
    assert verdicts.run_noise(table) == pytest.approx(math.sqrt(1 / 6))
    shifted = [[y + shift + lr for y, lr in zip(row, (0.5, -2.0, 7.0))] for row, shift in zip(table, (3.0, -4.0))]
    assert verdicts.run_noise(shifted) == pytest.approx(math.sqrt(1 / 6))


def test_a_seeds_shift_and_tilt_cancel_in_the_curvature_bound():
    base = [[0.3, 0.0, 0.2], [0.1, 0.4, 0.1], [0.0, 0.2, 0.9]]
    shifted = [[y + shift + tilt * x for y, x in zip(row, (-1, 0, 1))] for row, shift, tilt in zip(base, (5, -3, 1), (2, -1, 0.5))]
    assert verdicts.curvature_bound(shifted, LEVEL) == pytest.approx(verdicts.curvature_bound(base, LEVEL))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("seeds", [2, 8])
def test_the_curvature_bound_exceeds_the_true_curvature_at_its_level(seeds, variant):
    """Each seed's second difference is one iid draw of κ under the plain, per-seed tilted and middle-lr-noisier models, so
    the t bound holds exactly at its level."""
    sigma = 0.25 * KAPPA * STEP**2
    tables = anchor_tables(np.random.default_rng(seeds), variant, sigma, seeds, DRAWS)
    low, high = binomial_interval(LEVEL, DRAWS)
    assert low <= np.mean([verdicts.curvature_bound(table, LEVEL)[1] > KAPPA for table in tables.tolist()]) <= high


WALKS = 20000    # the one-sided 0.999 bound below then sits ≈ 0.005 above LEVEL


@pytest.mark.slow    # 20000 walks per variant, ≈ 35 s each
@pytest.mark.parametrize("variant", VARIANTS)
def test_the_walks_bound_exceeds_the_true_curvature_with_probability_at_most_the_level(variant, monkeypatch):
    """Simultaneous coverage through `verdicts.walk` over every registered look, at a noise where the walk goes to its last
    look (r = 0.5): P(the bound used > κ) ≤ LEVEL by the looks' Bonferroni level, and an uncorrected per-look level breaks
    it, so the walk is shown able to fail."""
    tables = anchor_tables(np.random.default_rng(7), variant, 0.5 * KAPPA * STEP**2, verdicts.LOOKS[-1], WALKS).tolist()

    def exceeds():
        walks = [verdicts.walk(lambda seeds, table=table: table[: len(seeds)]) for table in tables]
        assert np.mean([walk.last for walk in walks]) > 4.5    # almost every walk consults every look
        return np.mean([walk.bound is not None and walk.bound > KAPPA for walk in walks])

    high = stats.binom.ppf(0.999, WALKS, LEVEL) / WALKS    # one-sided: flags coverage below ≈ 0.945
    assert exceeds() <= high
    monkeypatch.setattr(verdicts, "LOOK_LEVEL", LEVEL)
    assert exceeds() > high


def test_a_positive_but_imprecise_bound_does_not_stop_the_looks():
    best, done = walk((0.5, 1.0))
    assert best == pytest.approx(0.5) and not done    # positive: held, but the next look is due


def test_the_largest_positive_bound_walked_is_used_not_the_last():
    best, done = walk((0.6, 2.0), (-1.0, 1.0), (0.3, 1.0), (0.8, 1.0))    # bounds 1.2, <0, 0.3, 0.8 (precise: 0.8 ≥ PRECISION · 1)
    assert best == pytest.approx(1.2) and done


def test_the_walk_records_the_look_that_gave_the_largest_bound():
    result = walked((0.6, 2.0), (-1.0, 1.0), (0.3, 1.0), (0.8, 1.0))
    assert (result.look, result.last, result.kappa) == (1, 4, 2.0)    # not the last look
    assert walked((-1.0, 1.0)).look == 0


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
CENTRED = [0.0] * 4              # every vertex at its fit's centre point: equal weights
ENDS = [STEP / 2, 0.0, 0.0, STEP / 2]    # the leverage points off-centre by h/2: their vertices are the noisiest


def test_drift_tolerance():
    assert drift_tolerance(1.0) == 0.25 and drift_tolerance(2.0) == 0.125
    for doublings in (0.5, 2.0, math.log2(3)):    # the transferred optimum's miss |β|D is exactly the grid's half step
        assert drift_tolerance(doublings) * doublings == STEP / 2
    for doublings in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError, match="no drift tolerance"):
            drift_tolerance(doublings)


def test_vertex_weight_is_the_inverse_relative_vertex_variance():
    """Var(x̂) ∝ 1 + 12 d²/h² (PROTOCOL): d = 0 → 1, d = h/2 → 1/4, d = h/√12 → 1/2."""
    assert vertex_weight(0.0) == 1.0
    assert vertex_weight(STEP / 2) == pytest.approx(1 / 4)
    assert vertex_weight(STEP / math.sqrt(12)) == pytest.approx(1 / 2)
    assert vertex_weight(-STEP / 2) == vertex_weight(STEP / 2)


def test_drift_bounds_of_a_line_and_a_wanderer():
    assert drift_bounds(AXIS, [1 + 2 * x for x in AXIS], CENTRED) == pytest.approx((2.0, 2.0))
    low, high = drift_bounds(AXIS, [0.0, 1.0, 1.0, 0.0], CENTRED)    # zero net slope; residual sum of squares 1, df 2
    half = stats.t.isf(LEVEL, 2) * math.sqrt(1 / 2 / SXX)
    assert (low, high) == pytest.approx((-half, half))
    with pytest.raises(ValueError, match="at least 3"):
        drift_bounds([8.0, 9.0], [0.0, 0.0], [0.0, 0.0])


def test_drift_bounds_weight_each_vertex_by_its_offset():
    """Offsets (h/2, 0, 0, h/2) weigh the vertices (1/4, 1, 1, 1/4): Σw = 2.5, x̄_w = 9.5, ȳ_w = 0.8, Σw(x − x̄)² = 1.625,
    Σw(x − x̄)(y − ȳ) = 0 (slope 0), Σw(y − ȳ)² = 0.4, so SE² = 0.4 / 2 / 1.625 at df 2; the unweighted fit has 1 / 2 / 5."""
    low, high = drift_bounds(AXIS, [0.0, 1.0, 1.0, 0.0], ENDS)
    half = stats.t.isf(LEVEL, 2) * math.sqrt(0.4 / 2 / 1.625)
    assert (low, high) == pytest.approx((-half, half))
    assert half != pytest.approx(stats.t.isf(LEVEL, 2) * math.sqrt(1 / 2 / SXX))


def test_drift_slope_is_the_weighted_slope_the_bounds_surround():
    optima = [0.0, 1.0, 1.0, 0.5]
    slope = verdicts.drift_slope(AXIS, optima, ENDS)
    low, high = drift_bounds(AXIS, optima, ENDS)
    assert (low + high) / 2 == pytest.approx(slope)
    assert slope != pytest.approx(verdicts.drift_slope(AXIS, optima, CENTRED))    # the offsets move it
    assert verdicts.drift_slope(AXIS, [1 + 2 * x for x in AXIS], ENDS) == pytest.approx(2.0)


def test_drift_fixed_verdicts():
    flat = [-8.0 + 0.01 * i for i in (0, 1, 0, -1)]    # small residuals around zero slope
    assert drift_fixed(AXIS, flat, CENTRED, TAU)
    assert drift_fixed(AXIS, [0.0] * 4, CENTRED, TAU)
    assert not drift_fixed(AXIS, [2 * TAU * (x - 8) for x in AXIS], CENTRED, TAU)    # a drift of 2τ
    assert not drift_fixed(AXIS, [-2 * TAU * (x - 8) for x in AXIS], CENTRED, TAU)
    assert not drift_fixed(AXIS, [0.0, 1.0, 1.0, 0.0], CENTRED, TAU)    # wanders and returns: slope 0, the residuals widen the interval
    assert not drift_fixed(AXIS, [0.0, 0.1, 0.1, 0.0], CENTRED, 0.05)  # a tolerance the line's fit does not clear


def test_drift_negative_verdicts():
    assert drift_negative(AXIS, [-0.5 * (x - 8) + 0.02 * i for x, i in zip(AXIS, (1, -1, 1, -1))], CENTRED)
    assert not drift_negative(AXIS, [0.0] * 4, CENTRED)    # no drift: the one-sided test does not reject (a sign check passed half the time)
    assert not drift_negative(AXIS, [0.5 * (x - 8) for x in AXIS], CENTRED)
    assert not drift_negative(AXIS, [-0.5, 0.0, -0.5, 0.5], CENTRED)    # falling on average, too noisy to show


GRID = [-8 + STEP * i for i in range(-3, 4)]    # a registered W grid


def cubic(x, optimum, asymmetry):
    """1 + 2u² + c u³, u = x − optimum: its minimum is ``optimum`` while |c| < 2 / (3 · 1.5) keeps the grid one-dipped."""
    u = np.asarray(x, dtype=float) - optimum
    return 1 + 2 * u**2 + asymmetry * u**3


def test_spline_optimum_is_a_cubics_argmin():
    for asymmetry in (0.0, 0.8, -0.8):    # exact on a cubic, asymmetric or not
        assert verdicts.spline_optimum(GRID, cubic(GRID, -7.83, asymmetry)) == pytest.approx(-7.83, abs=1e-9)
    for flat in ([1 - x / 100 for x in GRID], cubic(GRID, -9.6, 0.0)):    # monotone; a minimum past the edge
        with pytest.raises(ValueError, match="no interior minimum"):
            verdicts.spline_optimum(GRID, flat)
    for short in (GRID[:1], GRID[:2]):    # a block cut down by divergences
        with pytest.raises(ValueError, match=f"has {len(short)} finite point"):
            verdicts.spline_optimum(short, cubic(short, -8.0, 0.0))


def drifting_seeds(rng, slope, seeds, noise):
    """Per width (GRID, seeds × GRID losses): cubics of differing asymmetry whose optima lie on a line of ``slope`` per
    doubling, plus independent noise."""
    optima = -8 + slope * (np.asarray(AXIS) - 9.5)
    return [(GRID, cubic(GRID, v, c) + noise * rng.standard_normal((seeds, len(GRID))))
            for v, c in zip(optima, (0.0, 0.8, -0.8, 0.4))]


def quartic(x):
    """A smooth double well: minima at 0 and 1 (the deeper), a maximum at 0.4."""
    x = np.asarray(x, dtype=float)
    return 1 + x**4 / 4 - 1.4 * x**3 / 3 + 0.2 * x**2


def test_optimum_drift_reads_the_spline_optima_slope_and_decides_clear_cases():
    rng = np.random.default_rng(5)
    for slope, fixed, falls in ((0.0, True, False), (-0.5, False, True), (2 * TAU, False, False)):
        curves = drifting_seeds(rng, slope, 6, 0.01)
        found = verdicts.optimum_drift(curves, AXIS, TAU)
        optima = [verdicts.spline_optimum(grid, np.mean(table, axis=0)) for grid, table in curves]
        assert found["slope"] == pytest.approx(np.polyfit(AXIS, optima, 1)[0])
        low, high = found["bounds"]
        assert low < slope < high and (found["fixed"], found["falls"]) == (fixed, falls)


@pytest.mark.parametrize("grid", [tuple(GRID), (0.0, 0.5, 1.25), (0.1, 0.3, 0.8, 1.0), (0.0, 0.35, 0.5, 1.2, 1.3, 2.0)])
def test_pieces_are_scipys_not_a_knot_spline(grid):
    expected = CubicSpline(grid, np.eye(len(grid))).c[::-1].transpose(1, 0, 2)    # pieces × ascending power × points
    assert np.abs(verdicts._pieces(grid) - expected).max() < 1e-12


def test_argmin_reach_is_the_farthest_point_every_t_test_keeps():
    """Against a 20 001-point scan of the one-sided t's (slope at level / 2, the gap to each grid point at
    level / (2 · points)): never short of a kept scan point, and within the scan's spacing."""
    rng = np.random.default_rng(1)
    xs = np.linspace(GRID[0], GRID[-1], 20001)
    basis = CubicSpline(GRID, np.eye(len(GRID)))
    for _ in range(100):
        n, sign = int(rng.integers(2, 10)), int(rng.choice([-1, 1]))
        mean = quartic(rng.uniform(0.3, 1.5) * (np.asarray(GRID) + 8) + rng.uniform(-0.5, 1.5))
        table = mean + rng.normal(0, rng.uniform(0.003, 0.3), (n, len(GRID)))
        spline = table @ basis(xs).T
        tests = [(sign * table @ basis(xs, 1).T, LEVEL / 2),
                 *((spline - table[:, [g]], LEVEL / (2 * len(GRID))) for g in range(len(GRID)))]
        kept = np.all([(d.mean(0) <= 0) | (n * d.mean(0) ** 2 <= stats.t.isf(level, n - 1) ** 2 * d.var(0, ddof=1))
                       for d, level in tests], axis=0)
        kept[0 if sign > 0 else -1] = True
        scan = xs[kept].max() if sign > 0 else xs[kept].min()
        reach = verdicts.argmin_reach(GRID, table, sign, LEVEL)
        assert sign * (reach - scan) >= 0 and reach == pytest.approx(scan, abs=2e-4)


@pytest.mark.parametrize("shift", [-0.6, 0.2, 0.9, 1.8])
def test_argmin_reach_passes_the_argmin_at_most_at_its_level_on_a_double_well(shift):
    """A double well (depth gap 0.017, noise sd 0.01) shifted so the spline's argmin is the deeper well, the deeper well
    near the right end, the shallower well (the deeper one past the grid) and the right end: the reach toward each
    side falls short of the true argmin at most at the level (`argmin_reach`'s exactness)."""
    rng = np.random.default_rng(2)
    mean = quartic(np.asarray(GRID) + 8 - shift)
    spline = CubicSpline(GRID, np.eye(len(GRID)))
    xs = np.linspace(GRID[0], GRID[-1], 20001)
    truth = xs[np.argmin(spline(xs) @ mean)]
    for sign in (1, -1):
        for n in (2, 8, 64):
            misses = sum(sign * (verdicts.argmin_reach(GRID, mean + 0.01 * rng.standard_normal((n, len(GRID))), sign,
                                                       LEVEL) - truth) < 0 for _ in range(DRAWS // 3))
            assert misses / (DRAWS // 3) <= LEVEL + 4 * math.sqrt(LEVEL * (1 - LEVEL) / (DRAWS // 3))


@pytest.mark.parametrize("slope", [TAU, -TAU])
def test_optimum_drift_holds_its_level_at_the_tolerance_on_asymmetric_curves(slope):
    """At either null edge ±τ, on cubics whose asymmetry differs across widths, the bound TOST declares fixed at most at
    the level; the same seeds at drift 0 pass mostly."""
    rng = np.random.default_rng(6)
    rate = np.mean([verdicts.optimum_drift(drifting_seeds(rng, slope, 8, 0.1), AXIS, TAU)["fixed"]
                    for _ in range(DRAWS)])
    assert rate <= LEVEL + 4 * math.sqrt(LEVEL * (1 - LEVEL) / DRAWS)
    assert np.mean([verdicts.optimum_drift(drifting_seeds(rng, 0.0, 32, 0.1), AXIS, TAU)["fixed"]
                    for _ in range(DRAWS // 10)]) > 0.5


def test_optimum_drift_bounds_close_on_noise_free_seeds():
    """Identical seeds (variance 0): each kept set is the argmin alone, so both bounds are the spline optima's slope."""
    found = verdicts.optimum_drift(drifting_seeds(np.random.default_rng(8), 0.1, 2, 0.0), AXIS, TAU)
    assert found["bounds"] == pytest.approx([found["slope"]] * 2, abs=1e-6) and found["slope"] == pytest.approx(0.1)


REVIEW_GRID = tuple(STEP * i for i in range(-3, 4))
REVIEW_MINIMA = (0.048, 0.173, 0.298)    # drift exactly τ = 0.125 per doubling


def review_draw(rng, minima=REVIEW_MINIMA):
    """The review's repro (2026-11-08): quadratics 1 + (x − m)² at three widths, 8 seeds, iid noise sd 1e-9."""
    return [(REVIEW_GRID, 1 + (np.asarray(REVIEW_GRID) - m) ** 2 + 1e-9 * rng.standard_normal((8, 7))) for m in minima]


def test_optimum_drift_holds_its_level_at_tiny_noise():
    """The review's repro passed 238 / 500 at the null edge τ when the kept sets' ends were roots of n·mean² −
    c²·variance (cancellation lost the narrow kept intervals); the certified bisection keeps its level, and drift 0
    still passes."""
    rng = np.random.default_rng(11)
    rate = np.mean([verdicts.optimum_drift(review_draw(rng), [0.0, 1.0, 2.0], TAU)["fixed"] for _ in range(500)])
    assert rate <= LEVEL + 4 * math.sqrt(LEVEL * (1 - LEVEL) / 500)
    assert all(verdicts.optimum_drift(review_draw(rng, [0.173] * 3), [0.0, 1.0, 2.0], TAU)["fixed"] for _ in range(50))


def test_optimum_drift_decisions_are_scale_and_offset_free():
    """Rescaling the losses by 10^k or adding a constant changes no decision (the review's repro and noisier cubics)."""
    rng = np.random.default_rng(12)
    cases = [(review_draw(rng), [0.0, 1.0, 2.0]) for _ in range(20)]
    cases += [(drifting_seeds(rng, slope, 8, 0.1), AXIS) for slope in (0.0, TAU, -TAU, 2 * TAU) for _ in range(5)]
    for curves, axis in cases:
        found = verdicts.optimum_drift(curves, axis, TAU)
        for scale, offset in ((1e-9, 0.0), (1e3, 0.0), (1.0, 1e3), (1.0, -1e3)):
            moved = verdicts.optimum_drift([(grid, scale * table + offset) for grid, table in curves], axis, TAU)
            assert (moved["fixed"], moved["falls"]) == (found["fixed"], found["falls"])
            assert moved["bounds"] == pytest.approx(found["bounds"], abs=1e-6)


@pytest.mark.parametrize("seeds", [2, 16, 256])
def test_optimum_drift_fails_a_drift_that_jumps_wells(seeds):
    """The review's counterexample to the score test (which passed it 400 / 400): f(−x), 1 + x², f(x) on seven
    half-octave points, f the double well, noise sd 1e-6: the spline optima drift 0.946 per doubling, never fixed."""
    rng = np.random.default_rng(7)
    grid = tuple(STEP * i for i in range(-3, 4))
    means = [quartic(-np.asarray(grid)), 1 + np.asarray(grid) ** 2, quartic(grid)]
    curves = [(grid, mean + 1e-6 * rng.standard_normal((seeds, len(grid)))) for mean in means]
    found = verdicts.optimum_drift(curves, [0.0, 1.0, 2.0], TAU)
    assert found["slope"] == pytest.approx(0.946, abs=1e-3) and found["bounds"][1] > 0.9 and not found["fixed"]


def test_drift_interval_is_the_t_interval_of_each_seeds_weighted_slope():
    rng = np.random.default_rng(3)
    vertices = rng.standard_normal((6, 4))
    found = verdicts.drift_interval(AXIS, vertices, ENDS)
    slopes = [verdicts.drift_slope(AXIS, row, ENDS) for row in vertices]
    assert found["bounds"] == pytest.approx(list(verdicts.interval(slopes)))
    assert found["slope"] == pytest.approx(np.mean(slopes)) and found["spread"] == pytest.approx(np.std(slopes, ddof=1))
    tost = verdicts.drift_tost(AXIS, vertices, ENDS, 10.0)
    assert tost["fixed"] and not verdicts.drift_tost(AXIS, vertices, ENDS, 0.01)["fixed"]


@pytest.mark.parametrize("slope", [TAU, -TAU])
def test_drift_tost_holds_its_level_at_the_tolerance_under_correlated_vertices(slope):
    """Vertices sharing most of their noise across widths (correlation 0.9): the per-seed slope's t is exact."""
    rng = np.random.default_rng(4)
    sigma = 0.1**2 * (0.1 * np.eye(4) + 0.9)
    hits = sum(verdicts.drift_tost(AXIS, slope * (np.asarray(AXIS) - 9.5) + rng.multivariate_normal(np.zeros(4), sigma, 5),
                                   ENDS, TAU)["fixed"] for _ in range(DRAWS))
    assert abs(hits / DRAWS - LEVEL) <= 4 * math.sqrt(LEVEL * (1 - LEVEL) / DRAWS)


def optima(rng, slope, noise, offsets, draws=DRAWS):
    """Fitted optima at the four widths: a line of ``slope`` plus independent noise of sd noise·√(1 + 12 d²/h²) at offset d."""
    sd = np.sqrt(1 + 12 * np.asarray(offsets) ** 2 / STEP**2)
    return slope * (np.asarray(AXIS) - 9.5) + noise * sd * rng.standard_normal((draws, len(AXIS)))


def pass_rate(test, sample, offsets):
    return float(np.mean([test(AXIS, row, offsets) for row in sample]))


def test_drift_fixed_size_at_the_boundary():
    """A true slope of exactly ±τ: the far test is not binding at this noise, so P(pass) is the near test's level, also
    when the leverage vertices are the noisiest (the unweighted fit passes ~0.08 there)."""
    rng = np.random.default_rng(1)
    low, high = binomial_interval(LEVEL, DRAWS)
    for offsets in (CENTRED, ENDS):
        for slope in (TAU, -TAU):
            sample = optima(rng, slope, TAU / 20, offsets)
            assert low <= pass_rate(lambda axis, row, off: drift_fixed(axis, row, off, TAU), sample, offsets) <= high
    unweighted = pass_rate(lambda axis, row, off: drift_fixed(axis, row, CENTRED, TAU), sample, ENDS)
    assert unweighted > high    # the contrast: the size test can fail


@pytest.mark.parametrize("noise_over_tau", [0.1, 0.3, 0.6])
def test_drift_fixed_mutant_fires(noise_over_tau):
    """A true slope of 2τ passes iff the slope's t statistic falls below −t_crit: a noncentral t, δ = τ/SE(slope)."""
    rng = np.random.default_rng(2)
    noise = noise_over_tau * TAU
    expected = stats.nct.cdf(-stats.t.isf(LEVEL, 2), 2, TAU / (noise / math.sqrt(SXX)))
    low, high = binomial_interval(expected, DRAWS)
    sample = optima(rng, 2 * TAU, noise, CENTRED)
    assert low <= pass_rate(lambda axis, row, off: drift_fixed(axis, row, off, TAU), sample, CENTRED) <= high


def test_drift_negative_size_and_power():
    rng = np.random.default_rng(3)
    low, high = binomial_interval(LEVEL, DRAWS)
    for offsets in (CENTRED, ENDS):
        assert low <= pass_rate(drift_negative, optima(rng, 0.0, 0.1, offsets), offsets) <= high
    assert pass_rate(drift_negative, optima(rng, 0.0, 0.1, ENDS), CENTRED) > high    # unweighted: anti-conservative
    noise = 0.5
    expected = 1 - stats.nct.cdf(stats.t.isf(LEVEL, 2), 2, 0.5 / (noise / math.sqrt(SXX)))    # slope −0.5
    low, high = binomial_interval(expected, DRAWS)
    assert low <= pass_rate(drift_negative, optima(rng, -0.5, noise, CENTRED), CENTRED) <= high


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


def test_pooled_fixed_is_drift_fixed_for_one_fit_and_pools_df_over_fits():
    """One fit: `drift_fixed`. Two identical k-point fits: the same variance and slope on df 2(k − 2), so the pass edge
    is |slope| + t(2(k − 2)) · √(R / (k − 2) / sxx), checked from both sides; an undetermined fit fails and leaves the
    pool."""
    from experiments.optimum_power import pooled_fixed

    axis, optima, offsets = [0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 0.3, 0.1, 0.5, 0.35], [0.0, 0.1, 0.0, 0.2, 0.1]
    fit = (axis, optima, offsets)
    line = verdicts.weighted_line(*fit)
    k = len(axis)
    for tau in (0.2, 0.5, 1.0):
        assert pooled_fixed([fit], [tau]) == [drift_fixed(*fit, tau)]
    edge = abs(line.slope) + float(stats.t.isf(LEVEL, 2 * (k - 2))) * math.sqrt(line.residual / (k - 2) / line.sxx)
    assert pooled_fixed([fit, fit], [edge * 1.0001] * 2) == [True, True]
    assert pooled_fixed([fit, fit], [edge * 0.9999] * 2) == [False, False]
    assert pooled_fixed([fit, None], [edge * 1.0001] * 2) == [drift_fixed(*fit, edge * 1.0001), False]


def test_an_inaccurate_power_integral_raises_instead_of_steering_the_seed_count(monkeypatch):
    def warns(*args, **kwargs):
        warnings.warn("roundoff", integrate.IntegrationWarning)
        return 0.5, 0.0
    monkeypatch.setattr(verdicts.integrate, "quad", warns)
    with pytest.raises(integrate.IntegrationWarning):
        verdicts.equivalence_power(0.1, 1.0, 100)
