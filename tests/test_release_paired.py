"""The release protocol's paired verdicts (experiments/verdicts.py): the flip regression, divergence handling, size
and power against Monte Carlo through the shipped functions, the power rule, and the tolerance."""
import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy import integrate, stats

from experiments.paired_power import (KAPPA, VARIANTS, anchor_tables, binomial_interval, draws, non_inferior_passes, rate,
                                      ratio_delta, removed_range_rule)
from experiments.verdicts import (LEVEL, POWER, STEP, dropped, drift_tolerance,
                                  equivalence_power, equivalent, non_inferior, seed_count, tolerance, vertex_weight)
from experiments import verdicts
from experiments.looks import look_level
from experiments.release import coord
from tensor_engine.validate import Check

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


@pytest.mark.parametrize("delta", [0.03125, 0.125])
@pytest.mark.parametrize("gaps", [[0.03125] * 3, [0.0625, 0.078125, 0.046875]])
def test_shared_seed_offset_leaves_paired_verdict_and_flips_range_rule(gaps, delta):
    """The critique's case: the same seed-specific offset in both arms leaves the paired record unchanged at a fixed Δ,
    while the removed range rule flips (dyadic values, so equality is exact)."""
    base = paired([1.0] * 3, gaps)
    shifted = paired([1.0, 1.125, 0.875], gaps)
    assert verdicts.paired(*base, delta) == verdicts.paired(*shifted, delta)
    assert verdicts.paired(*base, delta)["non_inferior"] == (delta == 0.125)
    assert not removed_range_rule(*base) and removed_range_rule(*shifted)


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


def test_drift_slope_is_the_vertex_weighted_slope():
    """Weights (1/4, 1, 1, 1/4) at ENDS: x̄_w = 9.5, ȳ_w = 0.85, Σw(x − x̄)² = 1.625, Σw(x − x̄)(y − ȳ) = 0.1875; equal
    weights give 0.75 / 5."""
    optima = [0.0, 1.0, 1.0, 0.5]
    assert verdicts.drift_slope(AXIS, optima, ENDS) == pytest.approx(0.1875 / 1.625)
    assert verdicts.drift_slope(AXIS, optima, CENTRED) == pytest.approx(0.75 / 5)
    assert verdicts.drift_slope(AXIS, [1 + 2 * x for x in AXIS], ENDS) == pytest.approx(2.0)


GRID = [-8 + STEP * i for i in range(-3, 4)]    # a registered W grid


def basis(grid, xs, derivative=0):
    """The interpolant's cardinal functions (`verdicts.exact_pieces`) or their slopes at ``xs`` (none a knot but the
    ends): xs × points."""
    j = np.clip(np.searchsorted(grid, xs, side="right") - 1, 0, len(grid) - 2)
    t = np.asarray(xs) - np.asarray(grid)[j]
    powers = np.arange(4)
    terms = powers * t[:, None] ** np.maximum(powers - 1, 0) if derivative else t[:, None] ** powers
    return np.einsum("xk,xkg->xg", terms, verdicts._pieces(tuple(grid))[j])


def cubic(x, optimum, asymmetry):
    """1 + 2u² + c u³, u = x − optimum: its minimum is ``optimum`` while |c| < 2 / (3 · 1.5) keeps the grid one-dipped."""
    u = np.asarray(x, dtype=float) - optimum
    return 1 + 2 * u**2 + asymmetry * u**3


def test_interpolant_optimum_is_a_cubics_argmin():
    for asymmetry in (0.0, 0.8, -0.8):    # exact on a cubic, asymmetric or not
        assert verdicts.interpolant_optimum(GRID, cubic(GRID, -7.83, asymmetry)) == pytest.approx(-7.83, abs=1e-9)
    for flat in ([1 - x / 100 for x in GRID], cubic(GRID, -9.6, 0.0)):    # monotone; a minimum past the edge
        with pytest.raises(verdicts.NoOptimum, match="no interior minimum"):
            verdicts.interpolant_optimum(GRID, flat)
    for short in (GRID[:1], GRID[:2]):    # a block cut down by divergences
        with pytest.raises(verdicts.NoOptimum, match=f"has {len(short)} finite point"):
            verdicts.interpolant_optimum(short, cubic(short, -8.0, 0.0))


def test_finite_mean_has_no_curve_where_every_run_at_a_point_diverged():
    """The seed mean of the finite runs per point; `verdicts.NoOptimum` once every run at one point diverged."""
    table = [[1.0, INF, 3.0], [3.0, 2.0, INF]]
    assert verdicts.finite_mean(table).tolist() == [2.0, 2.0, 3.0]
    with pytest.raises(verdicts.NoOptimum, match="every compared run diverged"):
        verdicts.finite_mean([[1.0, INF, 3.0], [3.0, INF, 1.0]])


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


def test_optimum_drift_reads_the_interpolant_optima_slope_and_decides_clear_cases():
    rng = np.random.default_rng(5)
    for slope, fixed, falls in ((0.0, True, False), (-0.5, False, True), (2 * TAU, False, False)):
        curves = drifting_seeds(rng, slope, 6, 0.01)
        found = verdicts.optimum_drift(curves, AXIS, TAU)
        optima = [verdicts.interpolant_optimum(grid, np.mean(table, axis=0)) for grid, table in curves]
        assert found["slope"] == pytest.approx(np.polyfit(AXIS, optima, 1)[0])
        low, high = found["bounds"]
        assert low < slope < high and (found["fixed"], found["falls"]) == (fixed, falls)


def test_the_drift_looks_are_gate_1a1s_schedule_and_spend_each_share_by_halves():
    """PROTOCOL 2.1's looks: n0 · 2^(k/2) rounded up to the cap (`coord.look_schedule`), look k spending exactly
    2^-(k+1) of each share (`claims.SPENT_LEVEL`), so all looks spend less than each share; the shares sum to LEVEL."""
    assert verdicts.DRIFT_LOOKS == tuple(coord.look_schedule(verdicts.DRIFT_LOOKS[0], verdicts.DRIFT_LOOKS[-1]))
    assert sum(verdicts.DRIFT_LEVELS.values()) == Fraction(1, 20) == Fraction(str(LEVEL))
    for share, level in verdicts.DRIFT_LEVELS.items():
        spent = [verdicts.drift_levels(look)[share] for look in range(len(verdicts.DRIFT_LOOKS))]
        assert spent == [level / 2 ** (look + 1) for look in range(len(spent))] and sum(spent) < level


def test_drift_look_reads_only_a_registered_look():
    """`drift_look` is `optimum_drift` at the look's levels on exactly that look's seeds; any other seed count or look
    is refused."""
    rng = np.random.default_rng(3)
    first = verdicts.DRIFT_LOOKS[0]
    curves = drifting_seeds(rng, 0.0, first, 0.01)
    found = verdicts.drift_look(curves, AXIS, TAU, 0)
    assert found["bounds"] == verdicts.optimum_drift(curves, AXIS, TAU, verdicts.drift_levels(0))["bounds"]
    assert list(verdicts.drift_seeds(0)) == list(range(2, first + 2))
    for wrong, look in ((drifting_seeds(rng, 0.0, first - 1, 0.01), 0), (drifting_seeds(rng, 0.0, first + 1, 0.01), 0),
                        (curves, 1), (curves, -1), (curves, len(verdicts.DRIFT_LOOKS)),
                        (curves[:-1] + [(GRID, curves[-1][1][:-1])], 0)):
        with pytest.raises(ValueError, match="reads only its registered looks"):
            verdicts.drift_look(wrong, AXIS, TAU, look)


@pytest.mark.parametrize("grid", [tuple(GRID), (0.0, 0.5, 1.25), (0.1, 0.3, 0.8, 1.0), (0.0, 0.35, 0.5, 1.2, 1.3, 2.0)])
def test_pieces_are_the_local_cubics(grid):
    """Exactly: piece j is the cubic through the four points j − 1..j + 2 (shifted inside the grid; at 3 points the
    parabola through all), zero on every other point, so it is continuous at the knots and reproduces quadratics, and
    cubics from 4 points on."""
    x = [Fraction(v) for v in grid]
    pieces = verdicts.exact_pieces(grid)
    stencils = {3: [(0, 1, 2)] * 2, 4: [(0, 1, 2, 3)] * 3,
                6: [(0, 1, 2, 3), (0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5), (2, 3, 4, 5)],
                7: [(0, 1, 2, 3), (0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5), (3, 4, 5, 6), (3, 4, 5, 6)]}[len(x)]
    for j, (rows, stencil) in enumerate(zip(pieces, stencils, strict=True)):
        for g in range(len(x)):
            values = [sum(rows[k][g] * (x[c] - x[j]) ** k for k in range(4)) for c in stencil]
            assert values == [int(c == g) for c in stencil] if g in stencil else all(row[g] == 0 for row in rows)
    for f in (lambda v: 3 * v**2 + 1, lambda v: v**3 - 2 * v)[:2 if len(x) > 3 else 1]:
        y = [f(v) for v in x]
        for j, rows in enumerate(pieces):
            c = [sum(r * v for r, v in zip(row, y)) for row in rows]
            for u in (Fraction(0), Fraction(1, 3), x[j + 1] - x[j]):
                assert sum(c[k] * u**k for k in range(4)) == f(x[j] + u)


def test_argmin_reach_is_the_farthest_point_every_t_test_keeps():
    """Against a 20 001-point scan of the one-sided t's (slope at level / 2, the gap to each grid point at
    level / (2 · points)): never short of a kept scan point, and within the scan's spacing."""
    rng = np.random.default_rng(1)
    xs = np.linspace(GRID[0], GRID[-1], 20001)
    for _ in range(100):
        n, sign = int(rng.integers(2, 10)), int(rng.choice([-1, 1]))
        mean = quartic(rng.uniform(0.3, 1.5) * (np.asarray(GRID) + 8) + rng.uniform(-0.5, 1.5))
        table = mean + rng.normal(0, rng.uniform(0.003, 0.3), (n, len(GRID)))
        spline = table @ basis(GRID, xs).T
        tests = [(sign * table @ basis(GRID, xs, 1).T, LEVEL / 2),
                 *((spline - table[:, [g]], LEVEL / (2 * len(GRID))) for g in range(len(GRID)))]
        kept = np.all([(d.mean(0) <= 0) | (n * d.mean(0) ** 2 <= stats.t.isf(level, n - 1) ** 2 * d.var(0, ddof=1))
                       for d, level in tests], axis=0)
        kept[0 if sign > 0 else -1] = True
        scan = xs[kept].max() if sign > 0 else xs[kept].min()
        reach = verdicts.argmin_reach(GRID, table, sign, LEVEL / 2, LEVEL / 2, 0)
        assert sign * (reach - scan) >= 0 and reach == pytest.approx(scan, abs=2e-4)


@pytest.mark.parametrize("shift", [-0.6, 0.2, 0.9, 1.8])
def test_argmin_reach_passes_the_argmin_at_most_at_its_level_on_a_double_well(shift):
    """A double well (depth gap 0.017, noise sd 0.01) shifted so the interpolant's argmin is the deeper well, the deeper well
    near the right end, the shallower well (the deeper one past the grid) and the right end: the reach toward each
    side falls short of the true argmin at most at the level (`argmin_reach`'s exactness)."""
    rng = np.random.default_rng(2)
    mean = quartic(np.asarray(GRID) + 8 - shift)
    truth = verdicts.interpolant_minimum(GRID, mean)[0]
    for sign in (1, -1):
        for n in (2, 8, 64):
            misses = sum(sign * (verdicts.argmin_reach(GRID, mean + 0.01 * rng.standard_normal((n, len(GRID))), sign,
                                                       LEVEL / 2, LEVEL / 2, 0) - truth) < 0 for _ in range(DRAWS // 3))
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
    """Identical seeds (variance 0): each kept set is the argmin alone, so both bounds are the interpolant optima's
    slope."""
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


@pytest.mark.parametrize("scale", [1e-170, 1e170])
def test_argmin_reach_is_scale_free_at_extreme_scales(scale):
    """The review's case (2026-11-08): squared deviations at 1e-170 underflowed and cut x = 0.6, which every t keeps
    (the reach fell from 0.6714 to 0.4474; at 1e170 they overflowed). Scaled by powers of two, the reaches match."""
    table = 1 + (np.asarray(REVIEW_GRID) - 0.173) ** 2 + 0.4 * np.random.default_rng(21).standard_normal((8, 7))
    spline = table @ basis(REVIEW_GRID, np.array([0.6])).T    # seeds × 1 at x = 0.6
    slope = table @ basis(REVIEW_GRID, np.array([0.6]), 1).T
    n, level = 8, 0.025
    for d, alpha in ((slope, level / 2), *((spline - table[:, [g]], level / 14) for g in range(7))):
        assert d.mean() <= stats.t.isf(alpha, n - 1) * d.std(ddof=1) / math.sqrt(n)    # x = 0.6 is kept
    for sign in (1, -1):
        reach = verdicts.argmin_reach(REVIEW_GRID, table, sign, level / 2, level / 2, 0)
        moved = verdicts.argmin_reach(REVIEW_GRID, scale * table, sign, level / 2, level / 2, 0)
        assert moved == pytest.approx(reach, abs=1e-12)
    assert verdicts.argmin_reach(REVIEW_GRID, scale * table, 1, level / 2, level / 2, 0) >= 0.6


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
    half-octave points, f the double well, noise sd 1e-6: the interpolant optima drift 0.903 per doubling, never
    fixed."""
    rng = np.random.default_rng(7)
    grid = tuple(STEP * i for i in range(-3, 4))
    means = [quartic(-np.asarray(grid)), 1 + np.asarray(grid) ** 2, quartic(grid)]
    curves = [(grid, mean + 1e-6 * rng.standard_normal((seeds, len(grid)))) for mean in means]
    found = verdicts.optimum_drift(curves, [0.0, 1.0, 2.0], TAU)
    assert found["slope"] == pytest.approx(0.903, abs=1e-3) and found["bounds"][1] > 0.85 and not found["fixed"]


def test_sign_tails_and_the_shipped_counts():
    """p38's Lemma 14 tails, and the counts gate 2.1 ships at its looks over W = 4 widths of 7 points: at look k the
    slope test at α_s 2^-(k+1) / (2W) and each gap test at that over 7 need these positive signs of n."""
    assert verdicts.sign_tail(16, 15) == Fraction(17, 65536) and verdicts.sign_tail(16, 14) == Fraction(137, 65536)
    shipped = {24: (21, 22), 34: (28, 29), 48: (38, 39), 68: (51, 53), 96: (69, 71)}
    assert tuple(shipped) == verdicts.DRIFT_LOOKS
    for look, (n, (slope, gap)) in enumerate(shipped.items()):
        level = verdicts.drift_levels(look)["sign"] / 8
        assert verdicts.sign_count(n, level) == slope and verdicts.sign_count(n, level / 7) == gap
        assert verdicts.sign_tail(n, slope) <= level < verdicts.sign_tail(n, slope - 1)
    assert verdicts.sign_count(4, Fraction(1, 20)) == 5    # 2⁻⁴ > 0.05: no count of 4 seeds cuts


def test_a_hidden_high_endpoint_leaves_the_local_argmin_and_no_test_reading_it_certified():
    """p38's Counterexample 1 against the shipped interpolant (`exact_pieces`, exact rationals): on x = 0, ½, …, 3,
    q = (2x)³ and f = q with its last point raised by 9072/11 (above every other) moved the not-a-knot spline's argmin
    from 0 to 3/16 (p38). The local pieces 0..3 never read the last point, so f's equal q's there, and both argmins are
    x = 0. With the last point missing for 16 identical seeds of q the sign tests certify everything but the top two
    pieces, which read it (a low hidden mean could put the argmin there): the reaches are 3 and 0."""
    grid = tuple(Fraction(j, 2) for j in range(7))
    pieces = verdicts.exact_pieces(grid)
    q = [Fraction(j) ** 3 for j in range(7)]
    f = q[:6] + [q[6] + Fraction(9072, 11)]
    for j in range(4):
        assert all(sum(k * v for k, v in zip(row, f)) == sum(k * v for k, v in zip(row, q)) for row in pieces[j])
    floats = [float(x) for x in grid]
    for y in (q, f):
        assert verdicts.interpolant_minimum(floats, [float(v) for v in y]) == (0.0, 0.0)
    table = np.array([[float(y) for y in q[:6]] + [math.inf]] * 16)
    assert [verdicts.argmin_reach(floats, table, sign, 0, 0, Fraction(1, 20)) for sign in (1, -1)] == [3.0, 0.0]


@pytest.mark.parametrize("n", [16, 17])
def test_sign_tests_hold_their_level_at_the_binomial_edge(n):
    """Quadratic means, noise a per-seed tilt only: each seed's slope at the argmin m* is its tilt, so the slope sign test
    cuts m* (and every m past it) exactly when at least `sign_count`(n, level / 2) tilts are positive. The sign reach
    falls short of m* at that binomial rate b_n(k) (0.0106 at 16 seeds, 0.0245 at 17), within four Monte Carlo se on
    both sides: a count off by one (b_16(12) = 0.038) fails it."""
    rng = np.random.default_rng(n)
    x, optimum, draws = np.asarray(GRID), -7.83, 2000
    edge = float(verdicts.sign_tail(n, verdicts.sign_count(n, Fraction(1, 40))))
    band = 4 * math.sqrt(edge * (1 - edge) / draws)
    for sign in (1, -1):
        misses = np.mean([sign * (verdicts.argmin_reach(GRID, 1 + (x - optimum) ** 2 + rng.standard_normal((n, 1))
                                                        * (x - optimum), sign, 0, 0, Fraction(1, 20)) - optimum) < 0
                          for _ in range(draws)])
        assert abs(misses - edge) <= band


def test_sign_tests_hold_their_edge_when_missingness_depends_on_the_signs():
    """The binomial-edge law at 16 seeds with the run at x = −7.5, which every test near m* = −7.83 reads, hidden in
    every seed whose tilt is negative (missing not at random: exactly the seeds that argue against a cut). The shipped
    sign reach, n counting every seed, still falls short of m* at b_16(13) = 0.0106; counting only the complete seeds
    (the hidden ones dropped) every complete seed's slope is positive at m*, so it cuts m* whenever enough tilts are
    positive: well above the level."""
    rng = np.random.default_rng(16)
    x, optimum, draws, n = np.asarray(GRID), -7.83, 2000, 16
    edge = float(verdicts.sign_tail(n, verdicts.sign_count(n, Fraction(1, 40))))
    shipped = dropped = 0
    for _ in range(draws):
        tilt = rng.standard_normal((n, 1))
        table = 1 + (x - optimum) ** 2 + tilt * (x - optimum)
        table[tilt[:, 0] < 0, 4] = math.inf
        shipped += verdicts.argmin_reach(GRID, table, 1, 0, 0, Fraction(1, 20)) < optimum
        dropped += verdicts.argmin_reach(GRID, table[tilt[:, 0] > 0], 1, 0, 0, Fraction(1, 20)) < optimum
    assert abs(shipped / draws - edge) <= 4 * math.sqrt(edge * (1 - edge) / draws)
    assert dropped / draws > 0.5


def test_a_missing_loss_never_helps_a_reach():
    """Completion lifting: with losses hidden (inf or nan), the t reach, the sign reach and the shipped mix are never
    tighter than on the full data or on any completion of the hidden values (huge, tiny or random)."""
    rng = np.random.default_rng(13)
    x = np.asarray(GRID)
    interior = looser = 0
    for _ in range(60):
        n, sign = int(rng.integers(8, 24)), int(rng.choice([-1, 1]))
        table = 1 + 2 * (x + 8 - rng.uniform(-0.5, 0.5)) ** 2 + rng.normal(0, rng.uniform(0.01, 0.3), (n, len(GRID)))
        hidden = rng.random(table.shape) < rng.uniform(0.01, 0.1)
        observed = np.where(hidden, rng.choice([math.inf, math.nan]), table)
        for levels in ((LEVEL / 2, LEVEL / 2, 0), (0, 0, Fraction(1, 20)), (0.02, 0.02, Fraction(1, 100))):
            reach = verdicts.argmin_reach(GRID, observed, sign, *levels)
            full = verdicts.argmin_reach(GRID, table, sign, *levels)
            interior += GRID[0] < full < GRID[-1]
            looser += sign * (reach - full) > 0
            for fill in (table, 1e6, -1e6, table + rng.normal(0, 10, table.shape)):
                assert sign * (reach - verdicts.argmin_reach(GRID, np.where(hidden, fill, table), sign, *levels)) >= 0
    assert interior >= 150 and looser >= 60    # the reaches cut, and hiding costs: the comparison is not vacuous


@pytest.mark.parametrize("sign", [1, -1])
def test_argmin_reach_holds_its_level_at_a_kinked_minimum(sign):
    """Means V-shaped about the knot x₃ = −8: the interpolant's argmin is the knot, its slope −1/6 from the left and
    +1/6 from the right (a kink). The slope test at the knot from the piece past it (+1/6 toward +, toward − the left
    piece's −1/6) cuts it in most draws; the reach falls short of the knot at most at the level, since the piece
    before it keeps it."""
    rng = np.random.default_rng(19 + sign)
    mean = 1 + 0.5 * np.abs(np.asarray(GRID) + 8)
    pieces = verdicts._pieces(tuple(GRID))
    assert verdicts.interpolant_minimum(GRID, mean) == (-8.0, 1.0)
    assert pieces[2][1:] @ mean @ [1, 2 * STEP, 3 * STEP**2] == pytest.approx(-1 / 6)
    assert pieces[3][1] @ mean == pytest.approx(1 / 6)
    misses = far_cuts = 0
    for _ in range(DRAWS // 3):
        table = mean + 0.05 * rng.standard_normal((8, len(GRID)))
        far = sign * table @ (pieces[3][1] if sign > 0 else pieces[2][1:].T @ [1, 2 * STEP, 3 * STEP**2])
        far_cuts += math.sqrt(8) * far.mean() > stats.t.isf(LEVEL / 2, 7) * far.std(ddof=1)
        misses += sign * (verdicts.argmin_reach(GRID, table, sign, LEVEL / 2, LEVEL / 2, Fraction(1, 100)) + 8) < 0
    assert far_cuts / (DRAWS // 3) > 0.5
    assert misses / (DRAWS // 3) <= LEVEL + 4 * math.sqrt(LEVEL * (1 - LEVEL) / (DRAWS // 3))


def test_optimum_drift_leaves_the_slope_undetermined_on_a_width_whose_finite_mean_has_no_interior_minimum():
    """A width whose compared losses are missing at one grid point for every seed has no seed-mean curve: its point
    slope is None and the bounds decide (here: no test reading that point cuts, so not fixed); the same width complete
    but monotone raises (no interior minimum, a FAIL)."""
    curves = drifting_seeds(np.random.default_rng(15), 0.0, 32, 0.01)
    grid, table = curves[1]
    curves[1] = grid, np.where(np.arange(len(grid)) == 0, math.inf, table)
    found = verdicts.optimum_drift(curves, AXIS, TAU)
    assert found["slope"] is None and not found["fixed"]
    curves[1] = grid, np.broadcast_to(1 - np.asarray(grid) / 100, table.shape)
    with pytest.raises(verdicts.NoOptimum, match="no interior minimum"):
        verdicts.optimum_drift(curves, AXIS, TAU)


def test_optimum_drift_reads_a_missing_loss_by_signs_only_in_the_tests_that_read_it():
    """32 seeds, noise 0.01, no drift; one seed's run at width 1's top point diverges. The t tests near the optimum
    never read that point: width 1's reach toward the bottom is the full data's, toward the top no tighter, and the
    reaches with signs are never looser than the t's alone. The t's alone leave the top two pieces, which read it, so
    they do not show the drift fixed; with the slope's certified signs (31 of 32) the gate does."""
    curves = drifting_seeds(np.random.default_rng(14), 0.0, 32, 0.01)
    levels = [float(verdicts.DRIFT_LEVELS[key] / len(AXIS)) for key in ("slope", "gap")]
    sign_level = verdicts.DRIFT_LEVELS["sign"] / len(AXIS)
    grid, table = curves[1]
    hidden = table.copy()
    hidden[3, -1] = math.inf
    for direction in (-1, 1):
        full = verdicts.argmin_reach(grid, table, direction, *levels, 0)
        reach = verdicts.argmin_reach(grid, hidden, direction, *levels, 0)
        assert reach == full if direction < 0 else reach >= full
        assert direction * (verdicts.argmin_reach(grid, hidden, direction, *levels, sign_level) - reach) <= 0
    curves[1] = grid, hidden
    found = verdicts.optimum_drift(curves, AXIS, TAU)
    t_only = verdicts.optimum_drift(curves, AXIS, TAU, {**verdicts.DRIFT_LEVELS, "sign": 0})
    assert found["fixed"] and not t_only["fixed"]


def joint_scan(curves, weights, level, points=161):
    """The kept points of `joint_reach`'s test on a scan of both widths' spans (two widths), kept by a 1e-9 margin:
    T_s = Σ_k w_k S'_{s,k}(m_k), the term dropped at the grid end opposite sign(w_k); their largest Σ w_k m_k."""
    axes, slopes = [], []
    for (grid, table), w in zip(curves, weights):
        xs = np.linspace(grid[0], grid[-1], points)
        slope = w * table @ basis(grid, xs, 1).T    # seeds × points
        slope[:, 0 if w > 0 else -1] = 0
        axes.append(xs)
        slopes.append(slope)
    t = slopes[0][:, :, None] + slopes[1][:, None, :]
    n = len(t)
    kept = np.sqrt(n) * t.mean(axis=0) <= stats.t.isf(level, n - 1) * t.std(axis=0, ddof=1) * (1 - 1e-9)
    return (weights[0] * axes[0][:, None] + weights[1] * axes[1][None, :])[kept].max(initial=-math.inf)


def test_joint_reach_never_falls_short_of_a_kept_scan_point():
    """Two widths of double wells or cubics (an argmin at a grid end too), 3 to 10 seeds: the bound is at least every
    kept point of a 161² scan, and decides a threshold 0.01 above the scan's largest below it."""
    rng = np.random.default_rng(17)
    tight = 0
    for _ in range(40):
        n, level = int(rng.integers(3, 11)), float(rng.choice([0.015, 0.05]))
        weights = rng.choice([-1, 1]) * np.array([-1.0, 1.0]) * rng.uniform(0.2, 0.6, 2)
        curves = []
        for _ in range(2):
            x = np.asarray(GRID) + 8
            mean = quartic(rng.uniform(0.3, 1.5) * x + rng.uniform(-0.5, 1.5)) if rng.random() < 0.5 else cubic(
                GRID, rng.uniform(-10.5, -6), rng.uniform(-0.8, 0.8))
            curves.append((GRID, mean + rng.normal(0, rng.uniform(0.003, 0.3), (n, len(GRID)))))
        scan = joint_scan(curves, weights, level)
        spans = [(GRID[0], GRID[-1])] * 2
        assert verdicts.joint_reach(curves, weights, spans, level, (scan,)) >= scan
        bound = verdicts.joint_reach(curves, weights, spans, level, (scan + 0.01,))
        assert bound >= scan
        tight += bound < scan + 0.01
    assert tight >= 36


def test_joint_reach_cuts_the_argmin_at_its_level():
    """Quadratics at two widths, noise per-seed tilts correlated 0.8 across widths, 8 seeds: T_s(m*) = Σ w_k tilt_{s,k},
    and moving m into Σ w_k m_k ≥ θ only raises T's mean, so the bound falls below θ = Σ w_k m*_k exactly when the
    joint t rejects at m*: at its level, within four Monte Carlo se (a level off by 2× fails), and not by never firing."""
    rng = np.random.default_rng(18)
    x, optima, weights, level, draws = np.asarray(GRID), np.array([-8.2, -7.9]), np.array([-0.5, 0.5]), 0.05, 2000
    tilt = rng.multivariate_normal(np.zeros(2), [[1, 0.8], [0.8, 1]], (draws, 8))
    spans = [(GRID[0], GRID[-1])] * 2
    theta = weights @ optima
    misses = np.mean([verdicts.joint_reach([(GRID, 1 + (x - m) ** 2 + tilt[i, :, k, None] * (x - m))
                                            for k, m in enumerate(optima)], weights, spans, level, (theta,)) < theta
                      for i in range(draws)])
    assert abs(misses - level) <= 4 * math.sqrt(level * (1 - level) / draws)


def joint_t_rejects(slopes, level):
    """The one-sided t of T_s = Σ_k slopes[k][s] > 0 at ``level`` (seeds × widths' slope terms)."""
    t = np.sum(slopes, axis=0)
    return math.sqrt(len(t)) * t.mean() > stats.t.isf(level, len(t) - 1) * t.std(ddof=1)


@pytest.mark.parametrize("scales", [(0.1, 1.0), (1.0, 0.1)])
def test_joint_reach_holds_its_level_at_kinked_minima_at_knots(scales):
    """V-shaped means of two scales at two widths, minima at the knots −8.5 and −7.5 (kinks), 8 seeds, noise 0.05, the
    regions the single point m*: the bound falls below θ only where every piece pair holding m* is cut. The pair the
    joint t reads validly (w_k > 0 the piece before the knot, w_k < 0 the one after) has a negative mean, so the level
    holds; reading one fixed piece per width instead (both after the knot, or both before) rejects in most draws for
    one of the two scale orders, so a one-piece bug fails this test."""
    rng = np.random.default_rng(23)
    x, optima, weights, level, draws = np.asarray(GRID), (-8.5, -7.5), np.array([-0.5, 0.5]), 0.05, 1000
    pieces = verdicts._pieces(tuple(GRID))
    after = [pieces[GRID.index(m)][1] for m in optima]    # slope at t = 0 of the piece after the knot
    before = [pieces[GRID.index(m) - 1][1:].T @ [1, 2 * STEP, 3 * STEP**2] for m in optima]    # at t = h before it
    theta, misses, one_piece = weights @ optima, 0, 0
    for _ in range(draws):
        curves = [(GRID, 1 + c * np.abs(x - m) + 0.05 * rng.standard_normal((8, len(GRID))))
                  for c, m in zip(scales, optima)]
        misses += verdicts.joint_reach(curves, weights, [(m, m) for m in optima], level, (theta,)) < theta
        one_piece += max(joint_t_rejects([w * table @ side[k] for k, (w, (_, table)) in enumerate(zip(weights, curves))],
                                         level) for side in (after, before))
    assert misses / draws <= level + 4 * math.sqrt(level * (1 - level) / draws)
    assert one_piece / draws > 0.5


def test_joint_reach_holds_its_level_with_an_argmin_at_its_dropped_end():
    """Width 0 (w < 0) falls over the whole span, so m*_0 is its top end, where its slope is −1 and w_0·S'_0 > 0; width
    1 is a quadratic with per-seed tilts. With width 0 at its end the joint t drops its term: the bound falls below θ
    only when the t of width 1's tilts rejects, so at most at the level, and it fires (the box holding the end also
    holds points just inside it, so its bounds cover both statistics: conservative); keeping the term rejects in most
    draws."""
    rng = np.random.default_rng(24)
    x, weights, level, draws = np.asarray(GRID), np.array([-0.5, 0.5]), 0.05, 2000
    top, optimum = GRID[-1], -7.9
    theta, misses, kept = weights @ (top, optimum), 0, 0
    slope_at_top = verdicts._pieces(tuple(GRID))[-1][1:].T @ [1, 2 * STEP, 3 * STEP**2]
    for _ in range(draws):
        tilt = rng.standard_normal((8, 1))
        curves = [(GRID, 1 - x + 0.05 * rng.standard_normal((8, len(GRID)))),
                  (GRID, 1 + (x - optimum) ** 2 + tilt * (x - optimum))]
        misses += verdicts.joint_reach(curves, weights, [(top, top), (GRID[0], GRID[-1])], level, (theta,)) < theta
        kept += joint_t_rejects([weights[0] * curves[0][1] @ slope_at_top, weights[1] * tilt[:, 0]], level)
    assert level / 4 <= misses / draws <= level + 4 * math.sqrt(level * (1 - level) / draws)
    assert kept / draws > 0.5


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


def test_an_inaccurate_power_integral_raises_instead_of_steering_the_seed_count(monkeypatch):
    def warns(*args, **kwargs):
        warnings.warn("roundoff", integrate.IntegrationWarning)
        return 0.5, 0.0
    monkeypatch.setattr(verdicts.integrate, "quad", warns)
    with pytest.raises(integrate.IntegrationWarning):
        verdicts.equivalence_power(0.1, 1.0, 100)


def _exact_t_quantile(level, df):
    """Student t(df)'s upper ``level`` quantile at 60 digits (P(T > t) = I_{df/(df + t²)}(df/2, ½) / 2)."""
    from mpmath import mp

    with mp.workdps(60):
        d = mp.mpf(df)
        guess = mp.mpf(float(stats.t.isf(level, df)))
        return mp.findroot(lambda t: mp.betainc(d / 2, mp.mpf(1) / 2, 0, d / (d + t * t), regularized=True) / 2
                           - mp.mpf(level), (guess * (1 - mp.mpf(10) ** -6), guess * (1 + mp.mpf(10) ** -6)),
                           solver="anderson")


@pytest.mark.parametrize("level", [1e-7, 1e-6, 1e-4, 0.025, 0.05])
@pytest.mark.parametrize("df", [1, 2, 3, 7, 30, 1000, 20000])
def test_the_t_cuts_use_an_outward_certified_quantile(level, df):
    """`experiments.quantiles.t_isf` is at least the exact quantile and within 10⁻⁹ of it; `verdicts._kappa` is
    √(n(n − 1)) over it rounded down to a float, so at most the exact κ and within 10⁻⁹ of it."""
    from mpmath import mp

    from experiments.quantiles import t_isf

    found = t_isf(level, df)
    exact = _exact_t_quantile(level, df)
    with mp.workdps(60):
        assert exact <= mp.mpf(found.numerator) / found.denominator <= exact * (1 + mp.mpf(10) ** -9)
        n = df + 1
        (kappa,) = verdicts._kappa(n, [level])
        bound = mp.sqrt(n * (n - 1)) / exact
        assert mp.mpf(float(kappa)) <= mp.sqrt(n * (n - 1)) / (mp.mpf(found.numerator) / found.denominator)
        assert mp.mpf(math.nextafter(float(kappa), math.inf)) > mp.sqrt(n * (n - 1)) / (mp.mpf(found.numerator)
                                                                                           / found.denominator)
        assert bound * (1 - mp.mpf(10) ** -9) <= mp.mpf(float(kappa)) <= bound


WIDTHS = (256, 512, 1024, 2048)
X = [STEP * (i - 3) for i in range(7)]    # 7 half-octave points around the proxy winner, offset 0


def landscape(rng, minima, seeds, noise=1e-4):
    """Per width the curve 2 + (x − m)²/2 (κ = 1) at X with N(0, noise²) per run: {width: {x: {seed: loss}}}."""
    return {width: {x: {seed: 2 + (x - m) ** 2 / 2 + noise * rng.standard_normal() for seed in seeds} for x in X}
            for width, m in zip(WIDTHS, minima)}


def regret_targets(losses, carried):
    """`regret_look`'s targets on the widths above the proxy (512)."""
    return [(losses[width][carried], losses[width]) for width in WIDTHS[2:]]


def test_a_late_monotone_drift_passes_the_slope_but_fails_the_regret():
    """The external review's case (look 0, 24 seeds, minima 0, 0, 0, 0.375, κ = 1, noise 1e-4): the slope test shows the
    drift within ±τ = 0.125 (its bounds ≈ [0.112, 0.113]), yet carrying the proxy's x = 0 to width 2048 costs
    0.375²/2 − 0.125²/2 = 0.0625 against the grid's best x = 0.5, twice Δ = κh²/8. The regret test fails it; with
    every minimum at 0 it passes."""
    rng = np.random.default_rng(0)
    seeds = verdicts.drift_seeds(0)
    late = landscape(rng, (0.0, 0.0, 0.0, 0.375), seeds)
    curves = [(X, [[late[width][x][seed] for x in X] for seed in seeds]) for width in WIDTHS]
    drift = verdicts.drift_look(curves, AXIS, TAU, 0)
    assert drift["fixed"] and 0.11 < drift["bounds"][0] < drift["bounds"][1] < TAU
    delta = tolerance(1.0)
    found = verdicts.regret_look(regret_targets(late, 0.0), delta, 0)
    assert not found["shown"] and found["bounds"][1] == pytest.approx(2 * delta, abs=1e-4)
    still = verdicts.regret_look(regret_targets(landscape(rng, (0.0,) * 4, seeds), 0.0), delta, 0)
    assert still["shown"] and max(still["bounds"]) == pytest.approx(0.0, abs=1e-4)


def test_regret_bound_conditions_a_rival_on_its_finished_seeds():
    """A diverged carried seed: inf. A rival is read on the seeds where it finished (here 2 of 3: d = 0.5, 0.5, bound
    0.5); one finished seed is too few (inf, no pass); with no rival, c against itself: 0."""
    carried = {2: 1.0, 3: 1.1, 4: 0.9}
    worse = {2: 1.2, 3: 1.3, 4: 1.1}
    better = {2: 0.5, 3: INF, 4: 0.4}
    assert verdicts.regret_bound(carried, {0.0: worse}, LEVEL) == 0.0    # c is its own rival
    assert verdicts.regret_bound(carried, {0.0: worse, 0.5: better}, LEVEL) == pytest.approx(0.5)
    assert verdicts.regret_bound({**carried, 3: INF}, {0.0: worse}, LEVEL) == INF
    assert verdicts.regret_bound(carried, {0.5: {**better, 2: INF}}, LEVEL) == INF
    assert verdicts.regret_bound(carried, {}, LEVEL) == 0.0


def test_regret_look_reads_only_a_registered_look():
    seeds = verdicts.drift_seeds(0)
    targets = regret_targets(landscape(np.random.default_rng(1), (0.0,) * 4, seeds), 0.0)
    short = [({seed: carried[seed] for seed in list(seeds)[:-1]}, {x: {seed: by[seed] for seed in list(seeds)[:-1]}
                                                                   for x, by in rivals.items()})
             for carried, rivals in targets]
    for wrong, look in ((targets, 1), (targets, -1), (short, 0)):
        with pytest.raises(ValueError, match="reads only its registered looks"):
            verdicts.regret_look(wrong, 1.0, look)


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("look", [0, len(verdicts.DRIFT_LOOKS) - 1])
def test_regret_size_and_power_against_monte_carlo(look, shared):
    """Two rivals, Gaussian differences of sd 1 at Δ = 1, a look's seeds and level, the rivals' noise ``shared`` or
    independent: at the null's edge (a rival's gap exactly Δ, the other's −Δ) the pass rate is at most the level; at
    gaps (0, −Δ) and (½Δ, −4Δ) it lies between `bounds_power`'s bound and the nearest rival's own power (the test
    passes only if that rival's does)."""
    seeds, level = verdicts.DRIFT_LOOKS[look], look_level(LEVEL, look)
    rng = np.random.default_rng(seeds)
    noise = rng.standard_normal((DRAWS, 1 if shared else 2, seeds))
    zeros = {seed: 0.0 for seed in range(seeds)}

    def rate(gaps):    # rival losses: carried 0, gap = c − g
        rows = [[noise[i, k % len(noise[i])] - gap for k, gap in enumerate(gaps)] for i in range(DRAWS)]
        return sum(verdicts.regret_bound(zeros, {k: dict(enumerate(row)) for k, row in enumerate(draw)}, level) < 1.0
                   for draw in rows) / DRAWS

    assert rate((1.0, -1.0)) <= binomial_interval(level, DRAWS)[1]
    for gaps in ((0.0, -1.0), (0.5, -4.0)):
        measured = rate(gaps)
        assert binomial_interval(verdicts.bounds_power(gaps, 1.0, 1.0, seeds, level), DRAWS)[0] <= measured
        assert measured <= binomial_interval(verdicts.bounds_power(gaps[:1], 1.0, 1.0, seeds, level), DRAWS)[1]


def test_slope_difference_cancels_a_shared_finite_size_drift():
    """Both arms' optima falling 0.3 octave per doubling (a finite-size drift several τ, as below the vocabulary's loaded
    token count): SP's absolute slope reads it falling, the difference does not; SP falling a further 0.25 is shown
    below the Engine (reported lines)."""
    rng = np.random.default_rng(5)
    seeds = verdicts.drift_seeds(0)

    def curves(slope):
        minima = [slope * (x - np.mean(AXIS)) for x in AXIS]    # inside the grid
        losses = landscape(rng, minima, seeds, noise=1e-3)
        return [(X, [[losses[width][x][seed] for x in X] for seed in seeds]) for width in WIDTHS]

    engine, shared, falling = curves(-0.3), curves(-0.3), curves(-0.55)
    assert verdicts.drift_look(shared, AXIS, TAU, 0)["falls"]
    same = verdicts.drift_difference(shared, engine, AXIS, 0)
    assert not same["falls"] and same["bounds"][0] < 0 < same["bounds"][1]
    assert verdicts.drift_difference(falling, engine, AXIS, 0)["falls"]
    with pytest.raises(ValueError, match="reads only its registered looks"):
        verdicts.drift_difference(falling, engine, AXIS, 1)


def read(error, se=0.01, seeds=32, undetermined=None):
    return Check("delta", f"r{error}", 0.0, error, se, seeds, undetermined=undetermined)


def test_step_conformance_is_a_tost_per_read_and_every_read_must_pass():
    """With se 0.01 at 32 seeds the TOST half-width is 0.017: errors 0 and ±0.1 are shown within ±⅛, 0.11 is not; a read
    across a crossover is reported, not tested; no tested read shows nothing."""
    assert verdicts.step_conformance([read(0.0), read(0.1), read(-0.1)])["shown"]
    found = verdicts.step_conformance([read(0.0), read(0.11), read(0.3, undetermined="crossed")])
    assert not found["shown"] and found["failing"] == ["r0.11"] and found["undetermined"] == ["r0.3"]
    assert not verdicts.step_conformance([read(0.0, undetermined="crossed")])["shown"]
    for few in (read(0.0, se=math.nan, seeds=1), read(0.0, se=math.nan, seeds=0)):    # no seed scatter: not shown
        assert not verdicts.step_conformance([few])["shown"] and not verdicts.step_control(few, 0.25)


@pytest.mark.parametrize("planted", [0.25, -0.25])
def test_step_control_fires_beyond_the_margin_on_the_planted_side(planted):
    assert verdicts.step_control(read(planted), planted)
    assert not verdicts.step_control(read(-planted), planted)    # the wrong side
    assert not verdicts.step_control(read(math.copysign(0.14, planted)), planted)    # 0.14 − 0.017 < ⅛


@pytest.mark.parametrize("look", [0, len(verdicts.DRIFT_LOOKS) - 1])
def test_regret_look_against_the_divergence_null(look):
    """The external review's case: the carried lr diverges at width 1024 with probability p and otherwise beats a stable
    rival by Δ; 2048 is clean. At p = `divergence_bound` (the edge of what a pass certifies) the pass rate is at most the
    look's level ((1 − p)^n is exactly it); at p = 0.001, inside the certified range, it passes with (1 − p)^n."""
    seeds, level = verdicts.DRIFT_LOOKS[look], look_level(LEVEL, look)
    rng = np.random.default_rng(look)

    def rate(p, draws=4000):
        passed = 0
        for _ in range(draws):
            rival = {seed: 2.0 + 0.01 * rng.standard_normal() for seed in range(seeds)}
            carried = {seed: INF if rng.random() < p else loss - 1.0 for seed, loss in rival.items()}
            clean = {seed: loss - 1.0 for seed, loss in rival.items()}
            passed += verdicts.regret_look([(carried, {0.5: rival}), (clean, {0.5: rival})], 1.0, look)["shown"]
        return passed / draws

    edge = verdicts.divergence_bound(look)
    assert (1 - edge) ** seeds == pytest.approx(level)
    assert rate(edge) <= binomial_interval(level, 4000)[1]
    assert binomial_interval(0.999**seeds, 4000)[0] <= rate(0.001) <= binomial_interval(0.999**seeds, 4000)[1]


@pytest.mark.parametrize("look", [0, len(verdicts.DRIFT_LOOKS) - 1])
@pytest.mark.parametrize("p", [0.01, 0.2])
def test_regret_look_against_a_diverging_rival_null(look, p):
    """The re-review's case: c always finishes; a rival diverges with probability p and, where it finishes, beats c by
    exactly Δ (the null's edge). Read on its finished seeds it stays in the test: the pass rate is at most the look's
    level (dropping it on its first divergence passed 21.4% at look 0, p = 0.01)."""
    seeds, level = verdicts.DRIFT_LOOKS[look], look_level(LEVEL, look)
    rng = np.random.default_rng(10 * look + int(100 * p))
    passed, draws = 0, 4000
    for _ in range(draws):
        carried = {seed: 2.0 + 0.01 * rng.standard_normal() for seed in range(seeds)}
        rival = {seed: INF if rng.random() < p else loss - 1.0 + 0.01 * rng.standard_normal()
                 for seed, loss in carried.items()}
        passed += verdicts.regret_look([(carried, {0.5: rival}), (carried, {})], 1.0, look)["shown"]
    assert passed / draws <= binomial_interval(level, draws)[1]


@pytest.mark.parametrize("look", [0, len(verdicts.DRIFT_LOOKS) - 1])
@pytest.mark.parametrize(("tail", "inflation"), [("high", 1), ("low", 1.5)])
def test_regret_look_sensitivity_to_a_finish_correlated_with_the_difference(look, tail, inflation):
    """A sensitivity check, not the guarantee: the exact t level assumes Gaussian paired differences conditional on c
    and g both finishing. Here g diverges (p = 0.2) exactly when the seed's latent z is in one tail and d = c − g rises
    with z, so the conditional law is a truncated Gaussian, centred so E[d | both finish] is exactly Δ (the null's
    edge). With the high tail truncated the pass rate stays within the look's level; with the low tail it exceeds it,
    by at most 1.5 times (PROTOCOL "Gate 2.1, transfer regret" reports the rates)."""
    seeds, level = verdicts.DRIFT_LOOKS[look], look_level(LEVEL, look)
    rng = np.random.default_rng(look + 7 + 10 * (tail == "low"))
    cut = stats.norm.ppf(0.8 if tail == "high" else 0.2)
    kept = stats.norm.cdf(cut) if tail == "high" else stats.norm.sf(cut)
    shift = (-1 if tail == "high" else 1) * stats.norm.pdf(cut) / kept    # E[z | z kept]
    passed, draws = 0, 40000
    for _ in range(draws):
        z = rng.standard_normal(seeds)
        noise = 0.5 * rng.standard_normal(seeds)
        out = z > cut if tail == "high" else z < cut
        carried = {seed: 2.0 for seed in range(seeds)}
        rival = {seed: INF if out[seed] else 2.0 - (1.0 + (z[seed] - shift) + noise[seed]) for seed in range(seeds)}
        passed += verdicts.regret_look([(carried, {0.5: rival}), (carried, {})], 1.0, look)["shown"]
    assert passed / draws <= binomial_interval(inflation * level, draws)[1]
