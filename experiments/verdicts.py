"""Calibrated verdicts of the transfer experiments (release PROTOCOL "Paired verdicts"): paired tests of two arms that
share their seeds (init and data order) against the tolerance Δ, their power rule, the curvature bound behind Δ, and
the equivalence test of an optimum's drift slope."""

from __future__ import annotations

import math
import statistics
import warnings
from fractions import Fraction
from functools import cache
from typing import NamedTuple

import numpy as np
from scipy import integrate, stats
from scipy.interpolate import CubicSpline

from tensor_engine.assumptions import GAUSSIAN_DRIFT_SEEDS
from tensor_engine.claims import DRIFT_LEVEL
from tensor_engine.lp import rref

LEVEL = 0.05    # each one-sided test's rate under its null
POWER = 0.95    # the power rule's target, at a true difference of 0 (as gate 1a.1's)
STEP = 0.5      # the lr grid step h, in octaves
LOOKS = (4, 8, 16, 32, 64)    # seeds besides the anchor's chooser at the curvature bound's looks (2 seeds: df 1, no power)
LOOK_LEVEL = LEVEL / len(LOOKS)  # every look's bound holds at once with probability ≥ 1 − LEVEL (Bonferroni)
PRECISION = 1 / math.sqrt(2)     # a look stops once its bound is this close to its estimate: n ∝ Δ⁻², within 2× of plug-in


def tolerance(curvature):
    """Δ = κh²/8: the largest loss excess the half-octave grid's quantisation leaves at a grid-tuned point
    (L ≈ L* + κ(x − x*)²/2, |x − x*| ≤ h/2), κ in nats per octave²; κ is a lower confidence bound (`analyze`)."""
    if not curvature > 0:
        raise ValueError(f"no tolerance: curvature bound {curvature} is not positive")
    return curvature * STEP**2 / 8


def curvature_bound(table, level):
    """(κ̂, κ's one-sided (1 − level) lower bound) from ``table``: seeds × the anchor's three lrs (best ± 1), without the
    seed that chose the anchor. Each seed's second difference is one draw of κ (a per-seed shift or tilt cancels in it,
    and it needs no equal noise across the lrs); the bound is their t interval (df = s − 1)."""
    seeds = len(table)
    if seeds < 2:
        raise ValueError(f"κ needs at least 2 seeds besides the one that chose the anchor, got {seeds}")
    draws = [(row[0] - 2 * row[1] + row[2]) / STEP**2 for row in table]
    estimate = statistics.fmean(draws)
    return estimate, estimate - float(stats.t.isf(level, seeds - 1)) * statistics.stdev(draws) / math.sqrt(seeds)


class Pending(ValueError):
    """Runs a derived quantity needs are not all in yet (any other ValueError: the data leave it undetermined);
    ``missing`` lists them."""

    def __init__(self, message, missing=()):
        super().__init__(message)
        self.missing = list(missing)


def anchor_table(losses, lrs, seeds, what):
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


def look_seeds(look):
    """The seeds of look ``look`` (1-based): 2.. of the registered looks (seed 1 chose the anchor)."""
    return range(2, 2 + LOOKS[look - 1])


def new_seeds(look):
    """The seeds look ``look`` adds to the previous look's."""
    return range(2 + (LOOKS[look - 2] if look > 1 else 0), 2 + LOOKS[look - 1])


def walk(table_at):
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


def pooled_spread(table):
    """σ̂: the across-seed sd of an arm's val loss at the anchor (``table``: seeds × lrs, seed shift included), pooled over
    the lrs (seed 1's selection inflates σ̂² by a few percent; n is a plug-in)."""
    return math.sqrt(sum(statistics.variance(column) for column in zip(*table)) / len(table[0]))


def run_noise(table):
    """σ̂: the shift-free run noise sd of ``table`` (seeds × lrs): the two-way residual's, where each seed's shift and each
    lr's mean cancel (df = (s − 1)(m − 1) for s seeds, m lrs)."""
    seeds, lrs = len(table), len(table[0])
    column = [sum(row[j] for row in table) / seeds for j in range(lrs)]
    grand = sum(column) / lrs
    squares = sum((row[j] - sum(row) / lrs - column[j] + grand) ** 2 for row in table for j in range(lrs))
    return math.sqrt(squares / ((seeds - 1) * (lrs - 1)))


def difference_spread(*tables):
    """The per-seed difference's sd √2 max σ̂ of two arms' anchor ``tables`` (independent arms of equal spread)."""
    return math.sqrt(2) * max(pooled_spread(table) for table in tables)


def drift_tolerance(doublings):
    """τ = h/(2D): an optimum drifting β octaves per doubling, transferred over D doublings, misses by |β|D; its excess
    loss κ(βD)²/2 stays within the grid's own Δ = κh²/8 iff |β|D ≤ h/2."""
    if not doublings > 0:
        raise ValueError(f"no drift tolerance: {doublings} doublings")
    return STEP / (2 * doublings)


def vertex_weight(offset):
    """A fitted vertex's inverse relative variance, 1/(1 + 12d²/h²), at ``offset`` d from its fit's centre point: the
    parabola's vertex SE grows with d (PROTOCOL "Noise floor and power"). It assumes every fitted point carries the same
    seeds (the seed shift cancels); a fit mixing in seed-1-only points is approximated."""
    return 1 / (1 + 12 * offset**2 / STEP**2)


def drift_slope(axis, optima, offsets):
    """The weighted least-squares slope of ``optima`` (octaves) against ``axis`` (log₂ size), each point weighted by
    `vertex_weight` of its offset from its fit's centre."""
    weights = [vertex_weight(d) for d in offsets]
    total = sum(weights)
    mean_x = sum(w * x for w, x in zip(weights, axis)) / total
    mean_y = sum(w * y for w, y in zip(weights, optima)) / total
    sxx = sum(w * (x - mean_x) ** 2 for w, x in zip(weights, axis))
    return float(sum(w * (x - mean_x) * (y - mean_y) for w, x, y in zip(weights, axis, optima)) / sxx)


def drift_interval(axis, vertices, offsets, level=LEVEL):
    """The per-seed drift slopes of ``vertices`` (seeds × widths; `drift_slope` at ``offsets``, linear in each seed's
    vertices): their mean, sd and two one-sided (1 − level) bounds (`interval`, n − 1 df), exact for Gaussian vertices
    at any cross-width covariance when the vertices and offsets are fixed functionals of the seeds."""
    coefficients = [drift_slope(axis, unit, offsets) for unit in np.eye(len(axis))]
    slopes = np.asarray(vertices, dtype=float) @ coefficients
    return {"slope": float(slopes.mean()), "spread": float(slopes.std(ddof=1)), "bounds": list(interval(slopes, level))}


def drift_tost(axis, vertices, offsets, tolerance, level=LEVEL):
    """`drift_interval` and whether it shows the slope within ±``tolerance`` (TOST, each side at ``level``)."""
    record = drift_interval(axis, vertices, offsets, level)
    low, high = record["bounds"]
    return {**record, "fixed": -tolerance < low and high < tolerance}


@cache
def exact_pieces(grid):
    """Per piece j of ``grid`` (a tuple of ≥ 3 points), K[j] (4 × points, exact rationals): the not-a-knot spline through
    y is Σ_k t^k (K[j] @ y)[k] at grid[j] + t (scipy's `CubicSpline`; a parabola at 3 points)."""
    x = [Fraction(v) for v in grid]
    p = len(x)
    h = [b - a for a, b in zip(x, x[1:])]
    rows = []    # [coefficients of the second derivatives M | of y], from continuity of S'' and not-a-knot
    for j in range(1, p - 1):
        row = [Fraction(0)] * (2 * p)
        row[j - 1:j + 2] = h[j - 1], 2 * (h[j - 1] + h[j]), h[j]
        row[p + j - 1:p + j + 2] = 6 / h[j - 1], -6 / h[j - 1] - 6 / h[j], 6 / h[j]
        rows.append(row)
    for j in sorted({1, p - 2}):    # S''' continuous at the second and second-last knots
        row = [Fraction(0)] * (2 * p)
        row[j - 1:j + 2] = -h[j], h[j - 1] + h[j], -h[j - 1]
        rows.append(row)
    if p == 3:
        rows.append([Fraction(1), Fraction(-1)] + [Fraction(0)] * (2 * p - 2))
    m = [row[p:] for row in rref(rows, p)[0]]
    unit = [[Fraction(int(g == j)) for g in range(p)] for j in range(p)]
    return [[unit[j],
             [(b - a) / h[j] - h[j] * (2 * c + d) / 6 for a, b, c, d in zip(unit[j], unit[j + 1], m[j], m[j + 1])],
             [c / 2 for c in m[j]],
             [(d - c) / (6 * h[j]) for c, d in zip(m[j], m[j + 1])]] for j in range(p - 1)]


@cache
def _pieces(grid):
    """`exact_pieces` in floats, each entry within half an ulp (an exact zero stays 0)."""
    return np.array(exact_pieces(grid), dtype=float)


def spline_optimum(grid, curve):
    """The minimum of the not-a-knot cubic spline through ``curve`` on ``grid`` (the argmin itself for a curve cubic over
    the grid); ValueError unless it is interior (below both grid ends)."""
    if len(grid) < 3:
        raise ValueError(f"the seed-mean curve has {len(grid)} finite point(s): no interior minimum")
    spline = CubicSpline(grid, curve)
    minima = [x for x in spline.derivative().roots(extrapolate=False) if spline(x, 2) > 0]
    if not minima or min(spline(minima)) >= min(curve[0], curve[-1]):
        raise ValueError("the seed-mean curve's spline has no interior minimum")
    return float(min(minima, key=spline))


def _reach(grid, table, sign, tests):
    """The far end in direction ``sign`` (±1) of the kept set of m in [grid ends] (the opposite end always kept), shared
    by `argmin_reach` and `sign_reach`; it errs only outward (PROTOCOL "Gate 2.1, size and power", computation).
    ``tests(coefficients, delta, floor, gamma)`` gets per piece the per-seed cubics' terms (tests × 4 × points: the
    slope sign·S'(m), then per grid point x the gap S(m) − S(x)), the data differenced to each test's grid point and
    scaled by a power of two (tests × seeds × points), the underflow floor and Higham's γ; it returns cut(a, b): per
    interval [a_i, b_i] (0 ≤ a_i ≤ b_i) whether some test certifies a cut on all of it."""
    n, points = table.shape
    gamma = (2 * n + points + 32) * np.finfo(float).eps
    pieces = _pieces(tuple(grid))

    def far_end(j):    # the far end of piece j's kept set in t, or None where every part is cut
        k = pieces[j]
        width = float(np.nextafter(grid[j + 1] - grid[j], math.inf))    # covers the exact piece
        coefficients = np.stack([sign * np.array([k[1], 2 * k[2], 3 * k[3], np.zeros(points)]), *[k] * points])
        delta = np.stack([table - table[:, [g]] for g in (j, *range(points))])    # tests × seeds × points
        delta = np.ldexp(delta, -np.frexp(np.abs(delta).max(axis=(1, 2)))[1][:, None, None])    # exact: max in [½, 1)
        amplified = 1 + np.abs(coefficients).sum() * max(1.0, width) ** 3    # an absolute error's growth downstream
        floor = 2 * (2 * n + points + 32) * 2.0**-1074 * amplified    # every rounded operation's underflow, ≤ 2⁻¹⁰⁷⁵
        cut = tests(coefficients, delta, floor, gamma)
        resolution = width * 2.0**-40

        def search(a, b):    # the far end of the kept set on [a, b] in t, or None: 16 parts, farthest first
            edges = np.linspace(a, b, 17)
            low, high = edges[:-1], edges[1:]
            far = high if sign > 0 else low
            alive = ~cut(np.concatenate([low, far]), np.concatenate([high, far]))    # the parts, then their far ends
            for i in range(15, -1, -1) if sign > 0 else range(16):
                if alive[i] and (alive[16 + i] or high[i] - low[i] <= resolution):
                    return far[i]
                if alive[i] and (t := search(low[i], high[i])) is not None:
                    return t
            return None

        return search(0.0, width)

    for j in range(len(grid) - 2, -1, -1) if sign > 0 else range(len(grid) - 1):
        if (t := far_end(j)) is not None:
            return float(min(max(np.nextafter(grid[j] + t, sign * math.inf), grid[j]), grid[j + 1]))
    return grid[0] if sign > 0 else grid[-1]


def _powers(a, b):
    """t^k (k = 0..3) at the interval ends ``a`` and ``b`` (t ≥ 0, so t^k is increasing): (4 × intervals) twice."""
    powers = np.arange(4)
    return (a[:, None] ** powers).T, (b[:, None] ** powers).T


def _lower(terms, size, at_a, at_b, floor, gamma):
    """A lower bound on Σ_k terms[..., k] t^k over each interval (`_powers`' ends), every rounding covered by γ times
    the bound ``size`` on the terms' absolute values, every underflow by ``floor``."""
    return np.maximum(terms, 0) @ at_a + np.minimum(terms, 0) @ at_b - gamma * size @ at_b - floor


def argmin_reach(grid, table, sign, level):
    """How far in direction ``sign`` (±1) the argmin m* of the spline S through the expected losses on ``grid`` can lie
    (``table``: seeds × grid losses, finite): the extreme m in [grid ends] that survives one-sided t's on per-seed
    splines (n − 1 df), slope sign·S'(m) > 0 at ``level`` / 2 and, per grid point x, gap S(m) − S(x) > 0 at ``level`` /
    (2 · points); the end opposite ``sign`` is always kept. m is cut iff some test has κ·mean(y) > ‖y − mean(y)‖
    (κ = √(n(n − 1)) / critical: the t above its critical value), certified per interval by `_lower` and power-of-two
    scaled deviations. Level: PROTOCOL "Gate 2.1, size and power"."""
    table = np.asarray(table, dtype=float)
    n, points = table.shape
    if n < 2:
        raise ValueError(f"an argmin bound needs at least 2 seeds, got {n}")
    if not np.isfinite(table).all():
        raise ValueError("an argmin bound needs finite losses")
    critical = np.array([stats.t.isf(level / 2, n - 1)] + [stats.t.isf(level / (2 * points), n - 1)] * points)
    kappa = math.sqrt(n * (n - 1)) / critical * (1 - 1e-12)    # lowered past the quantile's error

    def tests(coefficients, delta, floor, gamma):
        mean = delta.mean(axis=1)
        size = np.abs(delta).mean(axis=1)
        mu = np.einsum("akg,ag->ak", coefficients, mean)
        mu_size = np.einsum("akg,ag->ak", np.abs(coefficients), size)
        dev = np.einsum("akg,aig->aik", coefficients, delta - mean[:, None]).reshape(-1, 4)    # (tests · seeds) × 4
        dev_size = np.einsum("akg,aig->aik", np.abs(coefficients), np.abs(delta) + size[:, None]).reshape(-1, 4)

        def cut(a, b):
            at_a, at_b = _powers(a, b)
            low = _lower(mu, mu_size, at_a, at_b, floor, gamma)
            above = np.maximum(dev, 0) @ at_b + np.minimum(dev, 0) @ at_a
            below = np.maximum(dev, 0) @ at_a + np.minimum(dev, 0) @ at_b
            spread = (np.maximum(above, -below) + gamma * dev_size @ at_b + floor).reshape(len(mu), n, -1)
            top = np.frexp(spread.max(axis=1))[1]    # each comparison scaled by a power of two: max in [½, 1)
            norm = np.sqrt((np.ldexp(spread, -top[:, None]) ** 2).sum(axis=1))    # an underflowed square is < 2⁻¹⁰⁰⁰ of it
            certain = np.isfinite(low) & np.isfinite(spread).all(axis=1)
            return np.any(certain & (kappa[:, None] * np.ldexp(low, -top) * (1 - gamma) > norm * (1 + gamma)), axis=0)

        return cut

    return _reach(grid, table, sign, tests)


def sign_tail(n, k):
    """b_n(k) = 2⁻ⁿ Σ_{r ≥ k} C(n, r): P(Bin(n, ½) ≥ k), exact."""
    return Fraction(sum(math.comb(n, r) for r in range(k, n + 1)), 2**n)


@cache
def sign_count(n, level):
    """The smallest k with `sign_tail`(n, k) ≤ ``level`` (n + 1: no count of n seeds is rare enough)."""
    return next(k for k in range(n + 2) if sign_tail(n, k) <= level)


def sign_reach(grid, table, sign, level):
    """`argmin_reach` with certified sign tests for the t's (``table``'s non-finite losses: missing, any real): m is cut
    iff at least `sign_count`(n, the test's level) seeds have y_s(m) certified > 0 (slope at ``level`` / 2, each gap at
    ``level`` / (2 · points), ``level`` exact), n counting every seed. y_s reads all of seed s's losses (the spline is
    global), so a seed with a missing loss certifies nothing. Level: `claims.SIGN_TAIL_DOMINATION`, PROTOCOL "Gate 2.1,
    size and power"."""
    table = np.asarray(table, dtype=float)
    n, points = table.shape
    level = Fraction(level)
    counts = np.array([sign_count(n, level / 2)] + [sign_count(n, level / (2 * points))] * points)
    complete = table[np.isfinite(table).all(axis=1)]
    if len(complete) < counts.min():    # no test can reach its count: nothing is cut
        return grid[-1] if sign > 0 else grid[0]

    def tests(coefficients, delta, floor, gamma):
        y = np.einsum("akg,aig->aik", coefficients, delta)    # tests × seeds × powers
        size = np.einsum("akg,aig->aik", np.abs(coefficients), np.abs(delta))

        def cut(a, b):
            low = _lower(y, size, *_powers(a, b), floor, gamma)    # tests × seeds × intervals
            return np.any((np.isfinite(low) & (low > 0)).sum(axis=1) >= counts[:, None], axis=0)

        return cut

    return _reach(grid, complete, sign, tests)


def finite_mean(table):
    """Per grid point, the mean of ``table``'s (seeds × points) finite losses; ValueError where a point has none. A point
    estimate, biased where divergence depends on the loss: no decision reads it on a width with a missing loss."""
    table = np.asarray(table, dtype=float)
    finite = np.isfinite(table)
    if not finite.any(axis=0).all():
        raise ValueError("every compared run diverged at some grid point: no seed-mean curve")
    return np.where(finite, table, 0.0).sum(axis=0) / finite.sum(axis=0)


def point_optimum(grid, table):
    """`spline_optimum` of the `finite_mean` curve: ValueError (no interior minimum) on a width with every loss finite,
    None on a width with a missing loss, whose biased mean decides nothing."""
    try:
        return spline_optimum(grid, finite_mean(table))
    except ValueError:
        if np.isfinite(table).all():
            raise
        return None


def drift_verdicts(bounds, tolerance):
    """{"fixed": ``bounds`` within ±``tolerance`` (TOST), "falls": the upper bound below 0}; both False for None."""
    if bounds is None:
        return {"fixed": False, "falls": False}
    low, high = bounds
    return {"fixed": -tolerance < low and high < tolerance, "falls": high < 0}


DRIFT_LEVELS = tuple(DRIFT_LEVEL.value(share) for share in ("alpha_t", "alpha_s"))    # the t and sign reaches' shares


def optimum_drift(curves, axis, tolerance):
    """Gate 2.1 on ``curves``, per width (its grid, its seeds × grid losses, a non-finite loss missing): {"slope": the OLS
    slope against ``axis`` of the `point_optimum`s (None where one is), "bounds": one-sided bounds Σ a_k·reach_k on
    θ = Σ a_k m*_k (the expected-loss splines' argmins' OLS slope), reach_k toward sign(±a_k) the tighter of
    `argmin_reach` at α_t / W (only where every loss of the width is finite) and `sign_reach` at α_s / W ((α_t, α_s) =
    DRIFT_LEVELS, W the widths with a_k ≠ 0), "t_bounds" / "sign_bounds": the same from either reach alone (t: None
    where a loss is missing), "fixed" / "falls": `drift_verdicts` of the bounds, "t_alone": of the t bounds}. Level
    ≤ α_t + α_s under any divergence (`claims.DRIFT_LEVEL`, `claims.SIGN_TAIL_DOMINATION`), given the Gaussian law of
    "assumes" (`assumptions.GAUSSIAN_DRIFT_SEEDS`): PROTOCOL "Gate 2.1, size and power"."""
    z = np.asarray(axis, dtype=float) - np.mean(axis)
    a = z / (z @ z)
    widths = np.count_nonzero(a)
    t_level, s_level = float(DRIFT_LEVELS[0] / widths), DRIFT_LEVELS[1] / widths
    optima = [point_optimum(grid, table) for grid, table in curves]
    reaches = {}    # (width, side): (the t reach or None, the sign reach, their direction side · sign(a_k))
    for k, (a_k, (grid, table)) in enumerate(zip(a, curves)):
        for side in (-1, 1) if a_k else ():
            direction = side * np.sign(a_k)
            t = argmin_reach(grid, table, direction, t_level) if np.isfinite(table).all() else None
            reaches[k, side] = t, sign_reach(grid, table, direction, s_level), direction

    def bounds(pick):    # pick(t, s, direction): a width's reach, or None
        picked = {key: pick(*found) for key, found in reaches.items()}
        if None in picked.values():
            return None
        return [float(sum(a[k] * reach for (k, at), reach in picked.items() if at == side)) for side in (-1, 1)]

    low, high = bounds(lambda t, s, d: s if t is None else d * min(d * t, d * s))
    t_bounds = bounds(lambda t, s, d: t)
    return {"slope": None if None in optima else float(a @ optima), "bounds": [low, high], "t_bounds": t_bounds,
            "sign_bounds": bounds(lambda t, s, d: s), **drift_verdicts([low, high], tolerance),
            "t_alone": drift_verdicts(t_bounds, tolerance), "assumes": GAUSSIAN_DRIFT_SEEDS.statement}


def differences(losses, reference):
    """losses[seed] − reference[seed] over their seeds, which must be the same (≥ 2) seeds: a diverged run is inf, so a
    difference is +inf (``losses`` diverged), −inf (only ``reference`` did) or nan (both)."""
    if set(losses) != set(reference):
        raise ValueError(f"unpaired seeds: {sorted(losses)} vs {sorted(reference)}")
    if len(losses) < 2:
        raise ValueError(f"a paired test needs at least 2 seeds, got {sorted(losses)}")
    return [losses[seed] - reference[seed] if math.isfinite(losses[seed]) or math.isfinite(reference[seed])
            else math.nan for seed in sorted(losses)]


def interval(d, level=LEVEL):
    """The two one-sided (1 − level) confidence bounds on the mean of the finite differences ``d``."""
    n = len(d)
    mean = sum(d) / n
    half = float(stats.t.isf(level, n - 1)) * math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1) / n)
    return float(mean - half), float(mean + half)


def non_inferior(losses, reference, delta):
    """``losses`` is shown not worse than ``reference`` by Δ: the paired one-sided t-test rejects mean ≥ Δ at LEVEL. A
    diverged ``losses`` seed fails; a seed where only ``reference`` diverged is dropped (`dropped`), and fewer than 2
    pairs left fail (no test)."""
    d = differences(losses, reference)
    if any(not x < math.inf for x in d):    # +inf or nan: ``losses`` diverged
        return False
    finite = [x for x in d if x > -math.inf]
    return len(finite) >= 2 and interval(finite)[1] < delta


def dropped(losses, reference):
    """The seeds where only ``reference`` diverged, which `non_inferior` drops."""
    return [seed for seed in sorted(losses) if math.isfinite(losses[seed]) and not math.isfinite(reference[seed])]


def equivalent(losses, reference, delta):
    """``losses`` matches ``reference`` within Δ: two one-sided paired t-tests (TOST) reject mean ≤ −Δ and mean ≥ Δ, each
    at LEVEL. Any diverged seed fails."""
    d = differences(losses, reference)
    if not all(math.isfinite(x) for x in d):
        return False
    low, high = interval(d)
    return -delta < low and high < delta


def paired(losses, reference, delta=None):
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


def gap_text(record):
    """A `paired` record's gap in words: a diverged seed, too few finite pairs, or the gap and its 90% interval."""
    if record["diverged"]:
        return "a diverged seed"
    if record["gap"] is None:
        return "fewer than 2 finite pairs"
    return "gap {:+.4g}, 90% interval [{:.4g}, {:.4g}]".format(record["gap"], *record["interval"])


def equivalence_power(delta, spread, seeds, level=LEVEL):
    """P(`equivalent`) at a true mean difference 0, per-seed differences N(0, spread²): the mean's normal law integrated
    over the sample variance's χ² law. It bounds `non_inferior`'s power at 0 from below."""
    df = seeds - 1
    quantile = float(stats.t.isf(level, df))
    top = stats.chi2.cdf(df * (delta * math.sqrt(seeds) / (quantile * spread)) ** 2, df)    # past it the interval exceeds ±Δ

    def passing(u):    # u: the χ² law's quantile, so the integrand stays on its bulk at any df
        margin = (delta - quantile * spread * math.sqrt(stats.chi2.ppf(u, df) / df / seeds)) * math.sqrt(seeds) / spread
        return 2 * stats.norm.cdf(margin) - 1

    with warnings.catch_warnings():    # an inaccurate integral must not steer `seed_count`'s bisection
        warnings.simplefilter("error", integrate.IntegrationWarning)
        return float(integrate.quad(passing, 0, top, limit=200)[0])


def seed_count(delta, spread):
    """The power rule: the smallest seed count ≥ 2 at which `equivalence_power` ≥ POWER."""
    if not (delta > 0 and 0 < spread < math.inf):
        raise ValueError(f"no seed count: Δ {delta}, spread {spread}")

    def enough(seeds):
        return equivalence_power(delta, spread, seeds) >= POWER

    high = 2    # power rises with the seed count: double, then bisect to the smallest
    while not enough(high):
        high *= 2
    low = high // 2
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if enough(middle) else (middle, high)
    return high
