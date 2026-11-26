"""Calibrated verdicts of the transfer experiments (release PROTOCOL "Paired verdicts"): paired tests of two arms that
share their seeds (init and data order) against the tolerance Δ, their power rule, the curvature bound behind Δ, the
equivalence test of an optimum's drift slope and the bound on the regret of carrying the proxy's lr."""

from __future__ import annotations

import math
import statistics
import warnings
from fractions import Fraction
from functools import cache
from typing import NamedTuple

import numpy as np
from scipy import integrate, special, stats

from experiments import quantiles
from experiments.looks import look_level, look_schedule
from tensor_engine.assumptions import GAUSSIAN_DRIFT_SEEDS
from tensor_engine.checks import Fired, Passed, Record
from tensor_engine.claims import DRIFT_LEVEL
from tensor_engine.validate import t_isf

LEVEL = 0.05    # each one-sided test's rate under its null
POWER = 0.95    # the power rule's target, at a true difference of 0 (as gate 1a.1's)
STEP = 0.5      # the lr grid step h, in octaves
LOOKS = (4, 8, 16, 32, 64)    # seeds besides the anchor's chooser at the curvature bound's looks (2 seeds: df 1, no power)
LOOK_LEVEL = LEVEL / len(LOOKS)  # every look's bound holds at once with probability ≥ 1 − LEVEL (Bonferroni)
PRECISION = 1 / math.sqrt(2)     # a look stops once its bound is this close to its estimate: n ∝ Δ⁻², within 2× of plug-in


def tolerance(curvature) -> float:
    """Δ = κh²/8: the largest loss excess the half-octave grid's quantisation leaves at a grid-tuned point
    (L ≈ L* + κ(x − x*)²/2, |x − x*| ≤ h/2), κ in nats per octave²; κ is a lower confidence bound (`analyze`)."""
    if not curvature > 0:
        raise ValueError(f"no tolerance: curvature bound {curvature} is not positive")
    return curvature * STEP**2 / 8


def curvature_bound(table, level) -> tuple[float, float]:
    """(κ̂, κ's one-sided (1 − level) lower bound) from ``table``: seeds × the anchor's three lrs (best ± 1), without the
    seed that chose the anchor. Each seed's second difference is one draw of κ (a per-seed shift or tilt cancels in it,
    and it needs no equal noise across the lrs); the bound is their t interval (df = s − 1)."""
    seeds = len(table)
    if seeds < 2:
        raise ValueError(f"κ needs at least 2 seeds besides the one that chose the anchor, got {seeds}")
    draws = [(row[0] - 2 * row[1] + row[2]) / STEP**2 for row in table]
    estimate = statistics.fmean(draws)
    return estimate, estimate - t_isf(level, seeds - 1) * statistics.stdev(draws) / math.sqrt(seeds)


class NoOptimum(ValueError):
    """The data show no optimum (no interior minimum, a grid under 3 points, or no seed-mean curve): a result, not an
    error."""


class Pending(ValueError):
    """Runs a derived quantity needs are not all in yet (any other ValueError: the data leave it undetermined);
    ``missing`` lists them."""

    def __init__(self, message, missing=()):
        super().__init__(message)
        self.missing = list(missing)


def anchor_table(losses, lrs, seeds, what) -> list[list[float]]:
    """A seeds × lrs table (`curvature_bound`'s, `pooled_spread`'s) from ``losses``, {(lr, seed): loss}; `Pending` while a
    run is absent (``missing``: its (lr, seed) pairs), ValueError when one diverged. ``what`` names the runs."""
    if missing := [(lr, seed) for seed in seeds for lr in lrs if (lr, seed) not in losses]:
        raise Pending(f"{what} lacks runs (lr, seed) {missing}", missing)
    table = [[losses[lr, seed] for lr in lrs] for seed in seeds]
    if not all(math.isfinite(loss) for row in table for loss in row):
        raise ValueError(f"{what}: a diverged seed at its anchor")
    return table


class Walk(NamedTuple):
    bound: float | None    # the largest positive bound walked; None: none positive
    kappa: float | None    # κ̂ of the look that gave ``bound``
    look: int              # that look (1-based; 0: none)
    last: int              # the last look walked (1-based; 0: none)
    due: int | None        # the next look when its runs are absent (``wait`` says which) and the walk is not done
    wait: Pending | None


def look_seeds(look) -> range:
    """The seeds of look ``look`` (1-based): 2.. of the registered looks (seed 1 chose the anchor)."""
    return range(2, 2 + LOOKS[look - 1])


def new_seeds(look) -> range:
    """The seeds look ``look`` adds to the previous look's."""
    return range(2 + (LOOKS[look - 2] if look > 1 else 0), 2 + LOOKS[look - 1])


def walk(table_at) -> Walk:
    """The sequential looks of κ's bound: ``table_at(seeds)`` is a look's table (`curvature_bound`) or raises `Pending`.
    Every look's bound holds at once, so the bound is the largest positive one walked; the walk is done once a look's
    bound is within PRECISION of its estimate or every look is in (bound None then: undetermined)."""
    best = kappa = None
    chosen = 0
    for look in range(1, len(LOOKS) + 1):
        try:
            table = table_at(look_seeds(look))
        except Pending as wait:
            return Walk(best, kappa, chosen, look - 1, look, wait)
        estimate, bound = curvature_bound(table, LOOK_LEVEL)
        if bound > 0:
            if best is None or bound > best:
                best, kappa, chosen = bound, estimate, look
            if bound >= PRECISION * estimate:
                return Walk(best, kappa, chosen, look, None, None)
    return Walk(best, kappa, chosen, len(LOOKS), None, None)


def pooled_spread(table) -> float:
    """σ̂: the across-seed sd of an arm's val loss at the anchor (``table``: seeds × lrs, seed shift included), pooled over
    the lrs (seed 1's selection inflates σ̂² by a few percent; n is a plug-in)."""
    return math.sqrt(sum(statistics.variance(column) for column in zip(*table)) / len(table[0]))


def run_noise(table) -> float:
    """σ̂: the shift-free run noise sd of ``table`` (seeds × lrs): the two-way residual's, where each seed's shift and each
    lr's mean cancel (df = (s − 1)(m − 1) for s seeds, m lrs)."""
    seeds, lrs = len(table), len(table[0])
    column = [sum(row[j] for row in table) / seeds for j in range(lrs)]
    grand = sum(column) / lrs
    squares = sum((row[j] - sum(row) / lrs - column[j] + grand) ** 2 for row in table for j in range(lrs))
    return math.sqrt(squares / ((seeds - 1) * (lrs - 1)))


def difference_spread(*tables) -> float:
    """The per-seed difference's sd √2 max σ̂ of two arms' anchor ``tables`` (independent arms of equal spread)."""
    return math.sqrt(2) * max(pooled_spread(table) for table in tables)


def drift_tolerance(doublings) -> float:
    """τ = h/(2D): an optimum drifting β octaves per doubling, transferred over D doublings, misses by |β|D; its excess
    loss κ(βD)²/2 stays within the grid's own Δ = κh²/8 iff |β|D ≤ h/2."""
    if not doublings > 0:
        raise ValueError(f"no drift tolerance: {doublings} doublings")
    return STEP / (2 * doublings)


def vertex_weight(offset) -> float:
    """A fitted vertex's inverse relative variance, 1/(1 + 12d²/h²), at ``offset`` d from its fit's centre point: the
    parabola's vertex SE grows with d (PROTOCOL "Noise floor and power"). It assumes every fitted point carries the same
    seeds (the seed shift cancels); a fit mixing in seed-1-only points is approximated."""
    return 1 / (1 + 12 * offset**2 / STEP**2)


def drift_slope(axis, optima, offsets) -> float:
    """The weighted least-squares slope of ``optima`` (octaves) against ``axis`` (log₂ size), each point weighted by
    `vertex_weight` of its offset from its fit's centre."""
    weights = [vertex_weight(d) for d in offsets]
    total = sum(weights)
    mean_x = sum(w * x for w, x in zip(weights, axis)) / total
    mean_y = sum(w * y for w, y in zip(weights, optima)) / total
    sxx = sum(w * (x - mean_x) ** 2 for w, x in zip(weights, axis))
    return float(sum(w * (x - mean_x) * (y - mean_y) for w, x, y in zip(weights, axis, optima)) / sxx)


def drift_interval(axis, vertices, offsets, level=LEVEL) -> dict:
    """The per-seed drift slopes of ``vertices`` (seeds × widths; `drift_slope` at ``offsets``, linear in each seed's
    vertices): their mean, sd and two one-sided (1 − level) bounds (`interval`, n − 1 df), exact for Gaussian vertices
    at any cross-width covariance when the vertices and offsets are fixed functionals of the seeds."""
    coefficients = [drift_slope(axis, unit, offsets) for unit in np.eye(len(axis))]
    slopes = np.asarray(vertices, dtype=float) @ coefficients
    return {"slope": float(slopes.mean()), "spread": float(slopes.std(ddof=1)), "bounds": list(interval(slopes, level))}


def drift_tost(axis, vertices, offsets, tolerance, level=LEVEL) -> Record:
    """`drift_interval` and whether it shows the slope within ±``tolerance`` (TOST, each side at ``level``)."""
    record = drift_interval(axis, vertices, offsets, level)
    return {**record, "fixed": within(record["bounds"], tolerance)}


def within(bounds, tolerance) -> Passed:
    """TOST: the (low, high) ``bounds`` lie inside ±``tolerance``."""
    low, high = bounds
    return bool(-tolerance < low and high < tolerance)


@cache
def exact_pieces(grid) -> list:
    """Per piece j of ``grid`` (a tuple of ≥ 3 points), K[j] (4 × points, exact rationals): gate 2.1's interpolant
    through y is Σ_k t^k (K[j] @ y)[k] at grid[j] + t, on each piece the cubic through the four grid points j − 1..j + 2
    (shifted to stay inside the grid; the parabola through all three at 3 points). Local: its value and slope at m read
    at most four losses, so a missing loss leaves the tests elsewhere observed. Continuous, kinked at the knots; it
    reproduces cubics."""
    x = [Fraction(v) for v in grid]
    p = len(x)
    if p < 3:
        raise ValueError(f"the interpolant needs at least 3 grid points, got {p}")
    pieces = []
    for j in range(p - 1):
        start = min(max(j - 1, 0), max(p - 4, 0))
        stencil = range(start, min(start + 4, p))
        rows = [[Fraction(0)] * p for _ in range(4)]
        for c in stencil:
            basis = [Fraction(1)]    # the Lagrange basis of point c in t, ascending powers
            for d in stencil:
                if d != c:
                    root, scale = x[d] - x[j], x[c] - x[d]
                    basis = [(a - root * b) / scale for a, b in zip([Fraction(0), *basis], [*basis, Fraction(0)])]
            for k, value in enumerate(basis):
                rows[k][c] = value
        pieces.append(rows)
    return pieces


@cache
def _pieces(grid) -> np.ndarray:
    """`exact_pieces` in floats, each entry within half an ulp (an exact zero stays 0)."""
    return np.array(exact_pieces(grid), dtype=float)


def interpolant_minimum(grid, curve) -> tuple[float, float]:
    """(argmin, minimum) over [grid ends] of the `exact_pieces` interpolant through ``curve``: the least of its values at
    the knots and at each piece's interior stationary points, the real roots of its slope (a complex pair has none; the
    first on ties)."""
    terms = _pieces(tuple(grid)) @ np.asarray(curve, dtype=float)    # pieces × 4
    points = [(x, float(y)) for x, y in zip(grid, curve)]
    for j, (c0, c1, c2, c3) in enumerate(terms):
        width = grid[j + 1] - grid[j]
        roots = np.roots([3 * c3, 2 * c2, c1])
        points += [(grid[j] + t, c0 + c1 * t + c2 * t**2 + c3 * t**3) for t in np.real(roots[np.isreal(roots)])
                   if 0 < t < width]
    x, y = min(sorted(points), key=lambda point: point[1])
    return float(x), float(y)


def interpolant_optimum(grid, curve) -> float:
    """The argmin of the `exact_pieces` interpolant through ``curve`` on ``grid`` (the argmin itself for a curve cubic over
    the grid); `NoOptimum` unless it is interior (below both grid ends)."""
    if len(grid) < 3:
        raise NoOptimum(f"the seed-mean curve has {len(grid)} finite point(s): no interior minimum")
    x, y = interpolant_minimum(grid, curve)
    if y >= min(curve[0], curve[-1]):
        raise NoOptimum("the seed-mean curve's interpolant has no interior minimum")
    return x


def _gamma(n, points) -> float:
    """Higham's γ covering every rounded sum and product of the reach tests on n seeds and ``points`` grid points."""
    return (2 * n + points + 32) * np.finfo(float).eps


def _piece_tests(grid, table, sign, j) -> tuple:
    """Piece j's tests toward ``sign`` (±1) on ``table`` (seeds × ``grid``, a non-finite loss missing): (the piece's
    width in t, rounded up so it covers the exact piece; the per-seed cubics' terms, tests × 4 × points: the slope
    sign·S'(m), then per grid point x the gap S(m) − S(x); the data differenced to each test's grid point, 0 off its
    support (the points it reads) and where the seed misses a loss there, scaled by 2^−e, tests × seeds × points, so
    the largest is in [½, 1); e per test; the underflow floor; per test and seed whether the seed has every loss of the
    support)."""
    n, points = table.shape
    k = _pieces(tuple(grid))[j]
    width = float(np.nextafter(grid[j + 1] - grid[j], math.inf))
    coefficients = np.stack([sign * np.array([k[1], 2 * k[2], 3 * k[3], np.zeros(points)]), *[k] * points])
    anchors = (j, *range(points))
    support = np.abs(coefficients).sum(axis=1) > 0    # tests × points
    support[np.arange(1 + points), anchors] = True
    finite = np.isfinite(table)
    observed = np.all(finite[None] | ~support[:, None], axis=2)    # tests × seeds
    filled = np.where(finite, table, 0.0)
    delta = np.stack([filled - filled[:, [g]] for g in anchors])
    delta = np.where(support[:, None] & observed[:, :, None], delta, 0.0)
    exponents = np.frexp(np.abs(delta).max(axis=(1, 2)))[1]
    delta = np.ldexp(delta, -exponents[:, None, None])    # exact
    amplified = 1 + np.abs(coefficients).sum() * max(1.0, width) ** 3    # an absolute error's growth downstream
    floor = 2 * (2 * n + points + 32) * 2.0**-1074 * amplified    # every rounded operation's underflow, ≤ 2⁻¹⁰⁷⁵
    return width, coefficients, delta, exponents, floor, observed


def _powers(a, b) -> tuple[np.ndarray, np.ndarray]:
    """t^k (k = 0..3) at the interval ends ``a`` and ``b`` (t ≥ 0, so t^k is increasing): (... × 4) twice."""
    powers = np.arange(4)
    return a[..., None] ** powers, b[..., None] ** powers


def _dot(terms, powers) -> np.ndarray:
    """Σ_k terms[..., k] powers[..., k], broadcast."""
    return np.einsum("...k,...k->...", terms, powers)


def _lower(terms, size, at_a, at_b, floor, gamma) -> np.ndarray:
    """A lower bound on Σ_k terms[..., k] t^k over each interval (`_powers`' ends, broadcast against ``terms``), every
    rounding covered by γ times the bound ``size`` on the terms' absolute values, every underflow by ``floor``."""
    return _dot(np.maximum(terms, 0), at_a) + _dot(np.minimum(terms, 0), at_b) - gamma * _dot(size, at_b) - floor


def _t_terms(coefficients, delta) -> tuple:
    """Per test (``coefficients``: tests × 4 × points; ``delta``: tests × seeds × points) the seed mean's cubic terms
    and a bound on their summands' absolute values (tests × 4), the per-seed deviations' terms and bound (tests × seeds
    × 4)."""
    mean = delta.mean(axis=1)
    size = np.abs(delta).mean(axis=1)
    return (np.einsum("akg,ag->ak", coefficients, mean), np.einsum("akg,ag->ak", np.abs(coefficients), size),
            np.einsum("akg,aig->aik", coefficients, delta - mean[:, None]),
            np.einsum("akg,aig->aik", np.abs(coefficients), np.abs(delta) + size[:, None]))


def _deviation_range(dev, dev_size, at_a, at_b, floor, gamma) -> tuple[np.ndarray, np.ndarray]:
    """(below, above): bounds on each deviation cubic (`_t_terms`' last two, ... × 4) over each interval (`_powers`'
    ends, broadcast against ``dev``), every rounding and underflow covered."""
    error = gamma * _dot(dev_size, at_b) + floor
    up, down = np.maximum(dev, 0), np.minimum(dev, 0)
    return _dot(up, at_a) + _dot(down, at_b) - error, _dot(up, at_b) + _dot(down, at_a) + error


def _t_cut(kappa, low, spread, gamma) -> np.ndarray:
    """Whether κ·mean > ‖deviations‖ is certified, from ``low``, a lower bound on the mean, and ``spread``, upper bounds
    on the deviations' absolute values (seeds on axis −2)."""
    top = np.frexp(spread.max(axis=-2))[1]    # each comparison scaled by a power of two: max in [½, 1)
    norm = np.sqrt((np.ldexp(spread, -top[..., None, :]) ** 2).sum(axis=-2))    # an underflowed square is < 2⁻¹⁰⁰⁰ of it
    certain = np.isfinite(low) & np.isfinite(spread).all(axis=-2)
    return certain & (kappa * np.ldexp(low, -top) * (1 - gamma) > norm * (1 + gamma))


def _kappa(n, levels) -> np.ndarray:
    """κ = √(n(n − 1)) / t_{n−1}(level) per level (shaped as ``levels``): a one-sided t at that level cuts iff
    κ·mean > ‖deviations‖ (`_kappa_at`)."""
    return np.vectorize(lambda level: _kappa_at(n, float(level)), otypes=[float])(np.asarray(levels, dtype=float))


@cache
def _kappa_at(n, level) -> float:
    """The largest float at most √(n(n − 1)) / t, t `quantiles.t_isf`'s certified upper bound on the quantile: the
    float quotient stepped by exact rational checks of κ² t² ≤ n(n − 1); 0 at level 0 (t = ∞: never cuts)."""
    if level == 0:
        return 0.0
    t = quantiles.t_isf(level, n - 1)
    kappa = math.sqrt(n * (n - 1)) / float(t)
    while Fraction(kappa) ** 2 * t ** 2 > n * (n - 1):
        kappa = math.nextafter(kappa, 0)
    while Fraction(up := math.nextafter(kappa, math.inf)) ** 2 * t ** 2 <= n * (n - 1):
        kappa = up
    return kappa


def sign_tail(n, k) -> Fraction:
    """b_n(k) = 2⁻ⁿ Σ_{r ≥ k} C(n, r): P(Bin(n, ½) ≥ k), exact."""
    return Fraction(sum(math.comb(n, r) for r in range(k, n + 1)), 2**n)


@cache
def sign_count(n, level) -> int:
    """The smallest k with `sign_tail`(n, k) ≤ ``level`` (n + 1: no count of n seeds is rare enough)."""
    return next(k for k in range(n + 2) if sign_tail(n, k) <= level)


def argmin_reach(grid, table, sign, slope_level, gap_level, sign_level) -> float:
    """How far toward ``sign`` (±1) the argmin m* of the interpolant through the expected losses on ``grid`` can lie
    (``table``: seeds × grid losses, a non-finite loss missing): the far end of the m surviving the slope test
    (``slope_level``) and the gap test to each grid point (``gap_level`` / points), each a t where every seed has its
    support, else certified signs (``sign_level`` split the same way; a level 0 never cuts); the end opposite ``sign``
    is always kept, a knot by either piece. It errs only outward. Method and level (the signs' `claims.SIGN_REACH_LEVEL`):
    PROTOCOL "Gate 2.1, size and power"."""
    table = np.asarray(table, dtype=float)
    n, points = table.shape
    if n < 2:
        raise ValueError(f"an argmin bound needs at least 2 seeds, got {n}")
    kappa = _kappa(n, [slope_level] + [gap_level / points] * points)[:, None]
    sign_level = Fraction(sign_level)
    counts = np.array([sign_count(n, sign_level / 2)] + [sign_count(n, sign_level / (2 * points))] * points)[:, None]
    gamma = _gamma(n, points)

    def far_end(j) -> float | None:    # the far end of piece j's kept set in t, or None where every part is cut
        width, coefficients, delta, _, floor, observed = _piece_tests(grid, table, sign, j)
        mu, mu_size, dev, dev_size = (terms[..., None, :] for terms in _t_terms(coefficients, delta))
        y = np.einsum("akg,aig->aik", coefficients, delta)[..., None, :]    # tests × seeds × 1 × powers
        size = np.einsum("akg,aig->aik", np.abs(coefficients), np.abs(delta))[..., None, :]
        complete = observed.all(axis=1)[:, None]

        def cut(a, b) -> np.ndarray:    # per interval [a_i, b_i] in t: some test certified on all of it
            at_a, at_b = _powers(a, b)
            low = _lower(mu, mu_size, at_a, at_b, floor, gamma)    # tests × intervals
            below, above = _deviation_range(dev, dev_size, at_a, at_b, floor, gamma)    # tests × seeds × intervals
            by_t = complete & _t_cut(kappa, low, np.maximum(above, -below), gamma)
            signs = (_lower(y, size, at_a, at_b, floor, gamma) > 0) & observed[..., None]    # tests × seeds × intervals
            return np.any(by_t | (signs.sum(axis=1) >= counts), axis=0)

        def search(a, b) -> float | None:    # the far end of the kept set on [a, b] in t, or None: 16 parts, farthest first
            edges = np.linspace(a, b, 17)
            low, high = edges[:-1], edges[1:]
            far = high if sign > 0 else low
            alive = ~cut(np.concatenate([low, far]), np.concatenate([high, far]))    # the parts, then their far ends
            for i in range(15, -1, -1) if sign > 0 else range(16):
                if alive[i] and (alive[16 + i] or high[i] - low[i] <= width * 2.0**-40):
                    return far[i]
                if alive[i] and (t := search(low[i], high[i])) is not None:
                    return t
            return None

        return search(0.0, width)

    for j in range(len(grid) - 2, -1, -1) if sign > 0 else range(len(grid) - 1):
        if (t := far_end(j)) is not None:
            return float(min(max(np.nextafter(grid[j] + t, sign * math.inf), grid[j]), grid[j + 1]))
    return grid[0] if sign > 0 else grid[-1]


def finite_mean(table) -> np.ndarray:
    """Per grid point, the mean of ``table``'s (seeds × points) finite losses; ValueError where a point has none. A point
    estimate, biased where divergence depends on the loss: no decision reads it on a width with a missing loss."""
    table = np.asarray(table, dtype=float)
    finite = np.isfinite(table)
    if not finite.any(axis=0).all():
        raise NoOptimum("every compared run diverged at some grid point: no seed-mean curve")
    return np.where(finite, table, 0.0).sum(axis=0) / finite.sum(axis=0)


def point_optimum(grid, table) -> float | None:
    """`interpolant_optimum` of the `finite_mean` curve: `NoOptimum` on a width with every loss finite, None on a width
    with a missing loss, whose biased mean decides nothing."""
    try:
        return interpolant_optimum(grid, finite_mean(table))
    except NoOptimum:
        if np.isfinite(table).all():
            raise
        return None


def drift_verdicts(bounds, tolerance) -> Record:
    """{"fixed": ``bounds`` within ±``tolerance`` (TOST), "falls": the upper bound below 0}; both False for None."""
    if bounds is None:
        return {"fixed": False, "falls": False}
    return {"fixed": within(bounds, tolerance), "falls": bounds[1] < 0}


JOINT_RESOLUTION = 2.0**-15    # `joint_reach`'s bound errs outward by at most this, in θ's units (octave per doubling)
JOINT_BOXES = 2**16    # `joint_reach`'s evaluation budget: past it, the largest bound of a box not yet cut
JOINT_BATCH = 1024    # boxes `joint_reach` evaluates at once, the largest bounds first


def _joint_parts(grid, table, weight, low, high) -> list[np.ndarray]:
    """Width k's share of `joint_reach` on [``low``, ``high``], per piece j meeting it (arrays over those pieces):
    grid[j]; its t range there, rounded outward; the t range, rounded outward, of the grid end opposite sign(``weight``)
    (+inf where the piece lacks it); |w_k|·2^e; the slope test's `_t_terms` and floor from `_piece_tests`, the data
    scaled by 2^−e; whether every seed has every loss the piece's slope reads."""
    direction = 1 if weight > 0 else -1
    found = []
    for j in range(len(grid) - 1):
        width, coefficients, delta, exponents, floor, observed = _piece_tests(grid, table, direction, j)
        a = max(float(np.nextafter(low - grid[j], -math.inf)), 0.0)
        b = min(float(np.nextafter(high - grid[j], math.inf)), width)
        end = (grid[0] if direction > 0 else grid[-1]) - grid[j]    # in this piece only at j = 0 or the last
        ends = np.nextafter(end, [-math.inf, math.inf]) if 0 <= end <= width else [math.inf, math.inf]
        if a <= b:
            found.append((grid[j], a, b, *ends, np.ldexp(abs(weight), exponents[0]),
                          *(terms[0] for terms in _t_terms(coefficients[:1], delta[:1])), floor, observed[0].all()))
    return [np.array(column) for column in zip(*found)]


def joint_reach(curves, weights, regions, level, thresholds) -> float:
    """An upper bound on Σ w_k m_k over the m in Π_k ``regions``[k] (intervals of the widths' grid spans; ``curves``:
    per width (grid, seeds × grid losses, a non-finite loss missing), the same seeds, every w_k ≠ 0) that survive the
    joint one-sided t at ``level`` of T_s(m) = Σ_k w_k S'_{s,k}(m_k), a width's term dropped at its grid end opposite
    sign(w_k); −inf where every m is cut. Certified branch and bound over boxes of one piece per width, a box cut only
    where every slope support is observed; it stops once the bound is on a known side of each of ``thresholds`` (None:
    at its resolution or budget), erring only outward. Method and level: PROTOCOL "Gate 2.1, size and power"."""
    tables = [np.asarray(table, dtype=float) for _, table in curves]
    n = len(tables[0])
    gamma = _gamma(n, max(len(grid) for grid, _ in curves) + len(curves))
    kappa = _kappa(n, level)
    parts = [_joint_parts(grid, table, w, *region) for (grid, _), table, w, region in zip(curves, tables, weights, regions)]
    w = np.asarray(weights, dtype=float)
    widths = range(len(parts))
    piece = np.array(np.meshgrid(*[range(len(part[0])) for part in parts], indexing="ij")).reshape(len(parts), -1).T
    lo, hi = (np.stack([parts[k][column][piece[:, k]] for k in widths], axis=1) for column in (1, 2))

    def bound(piece, lo, hi) -> np.ndarray:    # Σ w_k m_k at each box's far corner, rounded up
        far = w * (np.stack([parts[k][0][piece[:, k]] for k in widths], axis=1) + np.where(w > 0, hi, lo))
        return far.sum(axis=1) + gamma * np.abs(far).sum(axis=1)

    def cut(piece, lo, hi) -> np.ndarray:    # per box: the joint t certified on all of it
        low, below, above, complete = [], [], [], np.ones(len(lo), dtype=bool)
        for k, (_, _, _, end_lo, end_hi, omega, mu, mu_size, dev, dev_size, floor, observed) in enumerate(parts):
            at, a, b = piece[:, k], lo[:, k], hi[:, k]
            at_a, at_b = _powers(a, b)
            ends = (a <= end_hi[at]) & (b >= end_lo[at])    # the box holds the dropped end: its term may be 0
            low_k = _lower(mu[at], mu_size[at], at_a, at_b, floor[at], gamma)
            below_k, above_k = _deviation_range(dev[at], dev_size[at], at_a[:, None], at_b[:, None], floor[at, None],
                                                gamma)
            low.append(omega[at] * np.where(ends, np.minimum(low_k, 0), low_k))
            below.append(omega[at, None] * np.where(ends[:, None], np.minimum(below_k, 0), below_k))
            above.append(omega[at, None] * np.where(ends[:, None], np.maximum(above_k, 0), above_k))
            complete &= observed[at]
        low, below, above = np.array(low), np.array(below), np.array(above)
        total = low.sum(axis=0) - gamma * np.abs(low).sum(axis=0)
        spread = np.maximum(above.sum(axis=0) + gamma * np.abs(above).sum(axis=0),
                            gamma * np.abs(below).sum(axis=0) - below.sum(axis=0))    # boxes × seeds
        return complete & _t_cut(kappa, total, spread.T, gamma)

    best, evaluated, value = -math.inf, 0, bound(piece, lo, hi)
    while (len(value) and evaluated < JOINT_BOXES
           and (best < value.max() if thresholds is None else any(best < c <= value.max() for c in thresholds))):
        top = np.argpartition(-value, min(JOINT_BATCH, len(value)) - 1)[:JOINT_BATCH]
        take = top[value[top] > best]
        rest = value > best    # the boxes left pending: a box bounded by the best kept one cannot raise it
        rest[take] = False
        alive = take[~cut(piece[take], lo[take], hi[take])]
        centre = (lo[alive] + hi[alive]) / 2    # each alive box's centre: a box of size 0
        kept = ~cut(piece[alive], centre, centre)
        evaluated += len(take) + len(alive)
        done = (np.abs(w) * (hi[alive] - lo[alive])).sum(axis=1) <= JOINT_RESOLUTION
        best = max(best, value[alive[done]].max(initial=-math.inf),
                   bound(piece[alive[kept]], centre[kept], centre[kept]).max(initial=-math.inf))
        split = alive[~done]
        axis = np.argmax(np.abs(w) * (hi[split] - lo[split]), axis=1)
        middle = (lo[split, axis] + hi[split, axis]) / 2
        left_hi, right_lo = hi[split].copy(), lo[split].copy()
        left_hi[np.arange(len(split)), axis] = middle
        right_lo[np.arange(len(split)), axis] = middle
        children = (np.concatenate([piece[split]] * 2), np.concatenate([lo[split], right_lo]),
                    np.concatenate([left_hi, hi[split]]))
        piece, lo, hi = (np.concatenate([old[rest], new]) for old, new in zip((piece, lo, hi), children))
        value = np.concatenate([value[rest], bound(*children)])
    return max(best, value.max(initial=-math.inf))


DRIFT_LEVELS = {share: DRIFT_LEVEL.value(share) for share in ("slope", "gap", "joint", "sign")}
"""Gate 2.1's shares of LEVEL: the per-width t's slope and gap tests (each over the W widths, the gaps over the points
too), the joint t over widths, the per-width sign tests (over the W widths)."""


def optimum_drift(curves, axis, tolerance, levels=DRIFT_LEVELS, optima=None, exact=False) -> Record:
    """Gate 2.1 on ``curves``, per width (its grid, its seeds × grid losses, a non-finite loss missing): {"slope": the OLS
    slope against ``axis`` of the `point_optimum`s (None where one is), "bounds": one-sided bounds on θ = Σ a_k m*_k
    (`joint_reach` over the box from each width's opposite grid end to its `argmin_reach`, at ``levels``' shares, the
    per-width ones over W), "fixed" / "falls": `drift_verdicts` of the bounds, "assumes": the law the level rests on}.
    ``optima``, if supplied, are the `point_optimum` results of these same curves in width order; ``exact`` resolves
    the bounds fully instead of only against ±``tolerance`` and 0.
    Level ≤ LEVEL under any divergence (`claims.DRIFT_LEVEL`) given `assumptions.GAUSSIAN_DRIFT_SEEDS`; method: PROTOCOL
    "Gate 2.1, size and power". `NoOptimum` where a width's grid has fewer than 3 points (seed 1 diverged around its
    best): no interpolant to locate an argmin on."""
    if short := [len(grid) for grid, _ in curves if len(grid) < 3]:
        raise NoOptimum(f"a width's grid has {short[0]} point(s): no interpolant")
    z = np.asarray(axis, dtype=float) - np.mean(axis)
    a = z / (z @ z)
    used = np.flatnonzero(a)
    slope_level, gap_level = (float(levels[key] / len(used)) for key in ("slope", "gap"))
    if optima is None:
        optima = [point_optimum(grid, table) for grid, table in curves]
    elif len(optima) != len(curves):
        raise ValueError(f"{len(optima)} optima for {len(curves)} curves")
    thresholds = {side: None for side in (-1, 1)} if exact else {-1: (tolerance,), 1: (tolerance, 0.0)}    # `drift_verdicts`
    bounds = []
    for side in (-1, 1):
        reach = [argmin_reach(*curves[k], side * np.sign(a[k]), slope_level, gap_level, levels["sign"] / len(used))
                 for k in used]
        regions = [(curves[k][0][0], r) if side * a[k] > 0 else (r, curves[k][0][-1]) for k, r in zip(used, reach)]
        bounds.append(side * joint_reach([curves[k] for k in used], side * a[used], regions, float(levels["joint"]),
                                         thresholds[side]))
    return {"slope": None if None in optima else float(a @ optima), "bounds": bounds,
            **drift_verdicts(bounds, tolerance), "assumes": GAUSSIAN_DRIFT_SEEDS.statement}


DRIFT_LOOKS = tuple(look_schedule(24, 96))
"""PROTOCOL 2.1's registered looks (n0 24, cap 96): each arm's compared seeds 2..n + 1 at look k."""


def drift_levels(look) -> dict:
    """The shares look ``look`` (from 0) spends of each DRIFT_LEVELS share (`looks.look_level`)."""
    return {share: look_level(level, look) for share, level in DRIFT_LEVELS.items()}


def drift_seeds(look) -> range:
    """The compared seeds look ``look`` reads."""
    return range(2, DRIFT_LOOKS[look] + 2)


def drift_look(curves, axis, tolerance, look, optima=None) -> Record:
    """`optimum_drift` at registered look ``look``'s levels (`drift_levels`); ValueError unless every width holds exactly
    that look's DRIFT_LOOKS seeds. ``optima`` may supply the `point_optimum` results of these same curves in width order."""
    if look not in range(len(DRIFT_LOOKS)) or {len(table) for _, table in curves} != {DRIFT_LOOKS[look]}:
        raise ValueError(f"look {look} with {sorted({len(table) for _, table in curves})} seeds: gate 2.1 reads only its "
                         f"registered looks {DRIFT_LOOKS}")
    return optimum_drift(curves, axis, tolerance, drift_levels(look), optima=optima)


STEP_MARGIN = Fraction(1, 8)    # half the planted exponent error: a read within it is nearer no error than a ¼ one
PLANTED = Fraction(1, 4)        # the control's lr exponent error, octaves per width doubling


def step_conformance(checks, level=LEVEL, margin=STEP_MARGIN) -> Record:
    """Gate 2.1's step test on `validate.Check`s of the reads' own-output changes along width: per read with a derived
    exponent, the TOST of its slope's error within ±``margin`` (t on the seeds' slopes, `Check.se`, n − 1 df, each side
    at ``level``); "shown": every read's (intersection-union: no split); "undetermined": the reads measured across a
    crossover of their derived exponent (`Check.undetermined`), whose exponent is only a bound (`Check.bound`) or which
    are uncalibrated, reported only."""
    tested = [c for c in checks if c.undetermined is None and c.bound is None and c.uncalibrated is None]
    shown = {c.name: tost(c.error, c.se, c.seeds, float(margin), level) for c in tested}
    return {"errors": {c.name: c.error for c in tested}, "shown": bool(shown) and all(shown.values()),
            "failing": sorted(name for name, ok in shown.items() if not ok),
            "undetermined": sorted(c.name for c in checks if c not in tested)}


def tost(error, se, seeds, margin, level) -> Passed:
    """The TOST: ``error`` (a mean with standard error ``se`` over ``seeds``) shown inside ±``margin``."""
    half = t_isf(level, seeds - 1) * se
    return -margin < error - half and error + half < margin


def step_control(check, planted, level=LEVEL, margin=STEP_MARGIN) -> Fired:
    """Whether the planted control fires: the read whose lr exponent was moved by ``planted`` octaves per doubling
    shows its slope's error beyond ``margin`` on that side (one-sided t at ``level``)."""
    side = math.copysign(1, planted)
    return side * check.error - t_isf(level, check.seeds - 1) * check.se > float(margin)


def drift_difference(reference, engine, axis, look) -> Record:
    """Gate 2.1's reported slope difference at registered look ``look``: bounds on θ_ref − θ_E from each arm's `optimum_drift`
    (``reference``, ``engine``: their curves on the same seeds) at half the look's shares, so the difference keeps
    them (union bound), resolved fully; "falls": the upper bound below 0. A width-shared finite-size drift (several τ
    at widths below the vocabulary's loaded token count) cancels in it, an absolute slope does not."""
    if look not in range(len(DRIFT_LOOKS)) or {len(table) for _, table in [*reference, *engine]} != {DRIFT_LOOKS[look]}:
        raise ValueError(f"look {look}: gate 2.1 reads only its registered looks {DRIFT_LOOKS}")
    levels = {share: level / 2 for share, level in drift_levels(look).items()}
    ref, eng = (optimum_drift(curves, axis, math.inf, levels, exact=True) for curves in (reference, engine))
    slope = None if None in (ref["slope"], eng["slope"]) else ref["slope"] - eng["slope"]
    bounds = [ref["bounds"][0] - eng["bounds"][1], ref["bounds"][1] - eng["bounds"][0]]
    return {"slope": slope, "bounds": bounds, "falls": bool(bounds[1] < 0), "assumes": GAUSSIAN_DRIFT_SEEDS.statement}


def regret_bound(carried, rivals, level) -> float:
    """A one-sided (1 − ``level``) upper bound on the regret of the carried lr c (``carried``: {seed: loss}) against the
    ``rivals`` g ({lr: {seed: loss}}, the same seeds; a diverged run inf): inf if c diverged on any seed (checked first,
    with or without rivals); else the largest paired t bound on E[L(c) − L(g) | c and g finish], each over the seeds
    where both finished. Valid with no split over the rivals: the regret exceeds it only if the bound of the g attaining
    it does (intersection-union). c is its own rival, so the bound is ≥ 0; a rival finishing with c on fewer than 2
    seeds leaves it inf (no pass). c's divergence rate is bounded separately (`divergence_bound`)."""
    if not all(math.isfinite(loss) for loss in carried.values()):    # c diverged, whatever the rivals
        return math.inf
    bound = 0.0
    for losses in rivals.values():
        joint = [x for x in differences(carried, losses) if math.isfinite(x)]    # −inf: g diverged
        if len(joint) < 2:
            return math.inf
        bound = max(bound, interval(joint, level)[1])
    return bound


def regret_look(targets, tolerance, look) -> Record:
    """Gate 2.1's regret test at registered look ``look`` (``targets``: per target width (carried, rivals) as
    `regret_bound`'s): {"bounds": per width at `looks.look_level` of LEVEL, "shown": every bound below ``tolerance``,
    "divergence": `divergence_bound`, what a pass certifies of the carried lr's divergence rate at each width}.
    Across the widths the test is again an intersection-union one. ValueError unless every width holds exactly the
    look's DRIFT_LOOKS seeds."""
    if look not in range(len(DRIFT_LOOKS)) or {len(carried) for carried, _ in targets} != {DRIFT_LOOKS[look]}:
        raise ValueError(f"look {look} with {sorted({len(carried) for carried, _ in targets})} seeds: gate 2.1 reads "
                         f"only its registered looks {DRIFT_LOOKS}")
    bounds = [regret_bound(carried, rivals, look_level(LEVEL, look)) for carried, rivals in targets]
    return {"bounds": bounds, "shown": all(bound < tolerance for bound in bounds), "divergence": divergence_bound(look)}


def divergence_bound(look) -> float:
    """The one-sided (1 − level) upper bound on a divergence probability that no divergence in look ``look``'s
    DRIFT_LOOKS seeds certifies, 1 − level^(1/n) at `looks.look_level` of LEVEL: what a regret pass, which fails on any
    observed carried divergence, says of that rate. A rate below it can pass, so the infinite-loss regret of a rarer
    divergence is not tested (no finite design tests it with power at rate 0)."""
    return 1 - look_level(LEVEL, look) ** (1 / DRIFT_LOOKS[look])


def bounds_power(gaps, tolerance, spread, seeds, level) -> float:
    """A lower bound on P(every one-sided t upper bound on the means ``gaps`` is below ``tolerance``), per-seed values
    Gaussian with sd ``spread``: 1 − Σ P(a bound ≥ tolerance), each a noncentral t. `regret_bound`'s power (one gap
    per rival); `step_conformance`'s (each read's deviation and its negative)."""
    quantile = t_isf(level, seeds - 1)
    miss = sum(stats.nct.cdf(quantile, seeds - 1, (tolerance - gap) * math.sqrt(seeds) / spread) for gap in gaps)
    return max(0.0, 1 - float(miss))


def differences(losses, reference) -> list[float]:
    """losses[seed] − reference[seed] over their seeds, which must be the same (≥ 2) seeds: a diverged run is inf, so a
    difference is +inf (``losses`` diverged), −inf (only ``reference`` did) or nan (both)."""
    if set(losses) != set(reference):
        raise ValueError(f"unpaired seeds: {sorted(losses)} vs {sorted(reference)}")
    if len(losses) < 2:
        raise ValueError(f"a paired test needs at least 2 seeds, got {sorted(losses)}")
    return [losses[seed] - reference[seed] if math.isfinite(losses[seed]) or math.isfinite(reference[seed])
            else math.nan for seed in sorted(losses)]


def interval(d, level=LEVEL) -> tuple[float, float]:
    """The two one-sided (1 − level) confidence bounds on the mean of the finite differences ``d``."""
    n = len(d)
    mean = sum(d) / n
    half = t_isf(level, n - 1) * math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1) / n)
    return float(mean - half), float(mean + half)


def non_inferior(losses, reference, delta) -> Passed:
    """``losses`` is shown not worse than ``reference`` by Δ: the paired one-sided t-test rejects mean ≥ Δ at LEVEL. A
    diverged ``losses`` seed fails; a seed where only ``reference`` diverged is dropped (`dropped`), and fewer than 2
    pairs left fail (no test)."""
    d = differences(losses, reference)
    if any(not x < math.inf for x in d):    # +inf or nan: ``losses`` diverged
        return False
    finite = [x for x in d if x > -math.inf]
    return len(finite) >= 2 and interval(finite)[1] < delta


def dropped(losses, reference) -> list:
    """The seeds where only ``reference`` diverged, which `non_inferior` drops."""
    return [seed for seed in sorted(losses) if math.isfinite(losses[seed]) and not math.isfinite(reference[seed])]


def equivalent(losses, reference, delta) -> Passed:
    """``losses`` matches ``reference`` within Δ: two one-sided paired t-tests (TOST) reject mean ≤ −Δ and mean ≥ Δ, each
    at LEVEL. A diverged seed fails: its difference is infinite or NaN, so the interval is NaN."""
    low, high = interval(differences(losses, reference))
    return -delta < low and high < delta


def paired(losses, reference, delta=None) -> Record:
    """The paired comparison of ``losses`` with ``reference`` as one record: the per-seed differences (`differences`), the
    seeds where ``losses`` diverged, the seeds `non_inferior` drops, the finite differences, their mean gap and `interval`
    (with at least 2, and none of ``losses`` diverged: the gap of the finite pairs alone would misreport it) and, given
    Δ, the verdicts `equivalent` and `non_inferior`."""
    d = differences(losses, reference)
    finite = [x for x in d if math.isfinite(x)]
    diverged = [seed for seed in sorted(losses) if not math.isfinite(losses[seed])]
    record = {"diffs": d, "diverged": diverged, "dropped": dropped(losses, reference), "finite": finite, "gap": None,
              "interval": None, "equivalent": None, "non_inferior": None}
    if len(finite) >= 2 and not diverged:
        record.update(gap=sum(finite) / len(finite), interval=list(interval(finite)))
    if delta is not None:
        record.update(equivalent=equivalent(losses, reference, delta), non_inferior=non_inferior(losses, reference, delta))
    return record


def gap_text(record) -> str:
    """A `paired` record's gap in words: a diverged seed, too few finite pairs, or the gap and its 90% interval."""
    if record["diverged"]:
        return "a diverged seed"
    if record["gap"] is None:
        return "fewer than 2 finite pairs"
    return "gap {:+.4g}, 90% interval [{:.4g}, {:.4g}]".format(record["gap"], *record["interval"])


def equivalence_power(delta, spread, seeds, level=LEVEL) -> float:
    """P(`equivalent`) at a true mean difference 0, per-seed differences N(0, spread²): the mean's normal law integrated
    over the sample variance's χ² law. It bounds `non_inferior`'s power at 0 from below."""
    df = seeds - 1
    quantile = t_isf(level, df)
    # the χ² cdf; past it the interval exceeds ±Δ
    top = special.gammainc(df / 2, df * (delta * math.sqrt(seeds) / (quantile * spread)) ** 2 / 2)

    def passing(u) -> float:    # u: the χ² law's quantile, so the integrand stays on its bulk at any df
        chi2 = 2 * special.gammaincinv(df / 2, u)    # the χ² quantile, without the frozen-law overhead per call
        margin = (delta - quantile * spread * math.sqrt(chi2 / df / seeds)) * math.sqrt(seeds) / spread
        return 2 * special.ndtr(margin) - 1

    with warnings.catch_warnings():    # an inaccurate integral must not steer `seed_count`'s bisection
        warnings.simplefilter("error", integrate.IntegrationWarning)
        return float(integrate.quad(passing, 0, top, limit=200)[0])


def powered(delta, spread, seeds) -> Passed:
    """The power rule at ``seeds``: `equivalence_power` ≥ POWER."""
    if not (delta > 0 and 0 < spread < math.inf):
        raise ValueError(f"no seed count: Δ {delta}, spread {spread}")
    return equivalence_power(delta, spread, seeds) >= POWER


def seed_count(delta, spread) -> int:
    """The power rule: the smallest seed count ≥ 2 that is `powered`."""
    high = 2    # power rises with the seed count: double, then bisect to the smallest
    while not powered(delta, spread, high):
        high *= 2
    low = high // 2
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if powered(delta, spread, middle) else (middle, high)
    return high
