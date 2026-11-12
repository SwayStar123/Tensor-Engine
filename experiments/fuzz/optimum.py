"""Optima and slopes: the measured optimal multiplier of a rendered hyperparameter along a path, and its verdicts."""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.stats import norm

from experiments.reporting import quadratic_vertex
from experiments.fuzz.quadratic import (ACTIVE_EPS, BASE_EPS, Condition, Measure, Quadratic, Rendered,
                                        exponent_along, measured, path, render, stream_seed, variable)
from tensor_engine import Mono
from tensor_engine.calculus import Chain

FINE = np.arange(-2.5, 2.51, 0.5)      # log2 grid around the predicted optimum
COARSE = np.arange(-16.0, 8.01, 1.0)   # log2 grid locating the base optimum
WINDOW = 2                             # parabola half-window (grid points)
BOOT = 200
RECENTRES = 2
SEEDS = 16                             # the calibrated operating point's seeds
EDGE = "optimum at the grid's edge"
LEVEL = 0.05            # per-comparison false-positive level (one-sided: the residual's excess over the band)
FAMILY = 0.05           # family-wise level of a sweep (Holm over its comparisons)
MAX_DEGENERATE = 0.05   # largest fraction of bootstrap draws without an interior vertex before a slope is unresolved
SD_INFLATION = 1.55     # `select_inflation(SGD, calibrated_band(SGD), 12)` (worst: spectrum 2); re-selected in tests


@dataclass(frozen=True)
class Optimum:
    log2_c: float               # the fitted optimum's log2 multiplier on the rendered value
    draws: np.ndarray           # its seed-bootstrap draws, nan where a draw has no interior vertex
    reason: str | None = None   # why it is not an interior optimum (then log2_c is the grid's argmin)


def parabola_vertex(grid: np.ndarray, mean: np.ndarray) -> tuple[float, str | None]:
    finite = np.isfinite(mean) & (mean > 0)
    if not finite.any():
        return math.nan, "every grid point diverged"
    y = np.where(finite, np.log(np.where(finite, mean, 1.0)), np.inf)
    i = int(np.argmin(y))
    if i in (0, len(grid) - 1):
        return float(grid[i]), EDGE
    lo, hi = max(0, i - WINDOW), min(len(grid), i + WINDOW + 1)
    x, w = grid[lo:hi], y[lo:hi]
    keep = np.isfinite(w)
    if keep.sum() < 3:
        return float(grid[i]), "fewer than three finite points around the optimum"
    vertex, a = quadratic_vertex(x[keep], w[keep])
    if a <= 0:
        return float(grid[i]), "loss not convex around the optimum"
    if not x[0] <= vertex <= x[-1]:
        return float(grid[i]), "parabola vertex outside its fit window"
    return float(vertex), None


def fit_optimum(grid: np.ndarray, values: np.ndarray, rng: np.random.Generator) -> Optimum:
    """The parabola optimum of the seed-mean losses, and its seed-bootstrap draws."""
    centre, reason = parabola_vertex(grid, values.mean(1))
    seeds = values.shape[1]
    draws = []
    for _ in range(BOOT):
        vertex, why = parabola_vertex(grid, values[:, rng.integers(0, seeds, seeds)].mean(1))
        draws.append(math.nan if why else vertex)
    return Optimum(centre, np.array(draws), reason)


def optimum(measure: Measure, centre: float, rng: np.random.Generator) -> Optimum:
    """The fine-grid optimum around ``centre``, re-centred where it sits at an edge."""
    for _ in range(RECENTRES + 1):
        grid = centre + FINE
        found = fit_optimum(grid, measure(grid), rng)
        if found.reason != EDGE:
            return found
        centre = found.log2_c
    return found


def base_centre(measure: Measure, quantity: str) -> float:
    """The coarse-grid argmin (where the fine grids start). Beyond lr and eps the grid stops at multiplier 1
    (log2 <= 0, so 1 - beta stays below its rendered value there); a larger optimum is reached only by `optimum`'s
    re-centring (up to (`RECENTRES` + 1) x the fine grid's half-width above 1)."""
    grid = COARSE if quantity in ("lr", "eps") else COARSE[COARSE <= 0]
    mean = measure(grid).mean(1)
    finite = np.isfinite(mean)
    if not finite.any():
        raise ValueError("every coarse grid point diverged")
    return float(grid[np.argmin(np.where(finite, mean, np.inf))])


@dataclass(frozen=True)
class Slope:
    quantity: str
    path: str
    steps: int                      # the base run's
    predicted: Fraction | None      # the engine's exponent along the path (None: undetermined)
    reason: str | None              # the engine's Undetermined reason
    boundary: str | None            # why a condition's optimum is not interior (its slope is then not an exponent)
    residual: float                 # slope of log c* (measured exponent = predicted + residual; raw if undetermined)
    sd: float                       # bootstrap sd of the residual over its non-degenerate draws (raw)
    degenerate: float               # fraction of bootstrap draws in which some condition has no interior vertex
    optima: tuple[float, ...]       # log2 c* per condition

    @property
    def measured(self) -> float:
        return (float(self.predicted) if self.predicted is not None else 0.0) + self.residual

    @property
    def unresolved(self) -> bool:
        return self.degenerate > MAX_DEGENERATE

    def ci(self, level: float = LEVEL) -> tuple[float, float]:
        half = float(norm.ppf(1 - level / 2)) * self.sd * SD_INFLATION
        return self.residual - half, self.residual + half

    def p_value(self, tolerance: float) -> float:
        """Of |residual| <= tolerance: the normal tail of the excess (sd inflated by `SD_INFLATION`) plus every
        degenerate draw (counted as inside)."""
        tail = norm.cdf((tolerance - abs(self.residual)) / (self.sd * SD_INFLATION))
        return min(1.0, float(tail) + self.degenerate)

    def flagged(self, tolerance: float, level: float = LEVEL) -> bool:
        return (self.predicted is not None and self.boundary is None and not self.unresolved
                and self.p_value(tolerance) < level)

    def against(self, exponent: float) -> "Slope":
        """The same measurement read against another predicted exponent."""
        return dataclasses.replace(self, predicted=exponent, residual=self.measured - exponent)


def _slope(quantity: str, kind: str, base: Condition, conditions, optima: list[Optimum], predicted,
           reason) -> Slope:
    x = np.log2([getattr(c, variable(kind)) for c in conditions])
    draws = np.stack([o.draws for o in optima])
    whole = np.isfinite(draws).all(0)
    fits = np.polyfit(x, draws[:, whole], 1)[0] if whole.sum() > 1 else np.array([math.nan])
    boundary = next((f"{c}: {o.reason}" for c, o in zip(conditions, optima) if o.reason), None)
    points = [o.log2_c for o in optima]
    return Slope(quantity, kind, base.steps, predicted, reason, boundary, float(np.polyfit(x, points, 1)[0]),
                 float(np.std(fits, ddof=1)) if fits.size > 1 else math.nan, float(1 - whole.mean()), tuple(points))


def _rng(seed: int, condition: Condition) -> np.random.Generator:
    return np.random.default_rng(stream_seed(seed, "boot", condition.batch, condition.steps) % 2 ** 32)


def _coarse_seeds(seeds: int) -> int:
    return max(8, seeds // 4)


def _held(rendered: Rendered, quad: Quadratic, base: Condition, quantity: str, seeds: int,
          seed: int) -> dict[str, float] | None:
    """The other quantities' multipliers while ``quantity`` is searched: lr at its base optimum unless it is lr."""
    return None if quantity == "lr" else {"lr": 2.0 ** base_optimum(rendered, quad, base, "lr", seeds, seed)}


def base_optimum(rendered: Rendered, quad: Quadratic, base: Condition, quantity: str, seeds: int, seed: int) -> float:
    """log2 of the measured optimal multiplier of ``quantity`` at the base condition (`slope`'s first optimum)."""
    fixed = _held(rendered, quad, base, quantity, seeds, seed)
    centre = base_centre(measured(rendered, quad, base, base, quantity, _coarse_seeds(seeds), seed, fixed), quantity)
    return optimum(measured(rendered, quad, base, base, quantity, seeds, seed, fixed), centre, _rng(seed, base)).log2_c


def slope(chain: Chain, quad: Quadratic, kind: str, base: Condition, quantity: str = "lr", *, seeds: int = SEEDS,
          seed: int = 0, factors=(1, 2, 4), mutant: dict[str, Mono] | None = None,
          base_betas: tuple[float, float] | None = None) -> Slope:
    """The measured slope of ``quantity``'s optimal multiplier along path ``kind``. For a quantity other than lr,
    lr stays at the base condition's optimal multiplier; eps is searched from `ACTIVE_EPS`."""
    conditions = path(kind, base, factors)
    training = quad.training(conditions, base)
    eps = ACTIVE_EPS if quantity == "eps" else BASE_EPS
    rendered = [render(chain, quad, c, base, training, mutant, base_betas, eps) for c in conditions]

    fixed = _held(rendered[0], quad, base, quantity, seeds, seed)
    centre = base_centre(measured(rendered[0], quad, base, base, quantity, _coarse_seeds(seeds), seed, fixed),
                         quantity)
    optima = [optimum(measured(r, quad, c, base, quantity, seeds, seed, fixed), centre, _rng(seed, c))
              for r, c in zip(rendered, conditions)]
    return _slope(quantity, kind, base, conditions, optima, *exponent_along(rendered[0], quantity, kind, mutant))



SCALE_UP = 4            # the larger base run's steps over the smaller's
FUZZ_STEPS = 32         # the smaller base run of `fuzz` (the band is calibrated here and at SCALE_UP x)


@dataclass(frozen=True)
class Band:
    """Per base-run steps: the largest |residual| a correct exponent shows through the estimator."""
    by_steps: tuple[tuple[int, float], ...]

    def __call__(self, steps: int) -> float:
        found = dict(self.by_steps)
        if steps not in found:
            raise ValueError(f"the band is not calibrated at {steps} base steps")
        return found[steps]



@dataclass(frozen=True)
class Comparison:
    """One quantity's slope along one path at base runs of K0 and SCALE_UP x K0 steps; the larger decides."""
    small: Slope
    large: Slope
    band: Band
    level: float = LEVEL

    @property
    def p_value(self) -> float:
        return self.large.p_value(self.band(self.large.steps))

    @property
    def verdict(self) -> str:
        """"undetermined" (the engine's reason in ``large.reason``), "no interior optimum", "unresolved" (more than
        `MAX_DEGENERATE` degenerate draws), else "mismatch" when the larger run's residual leaves the band at
        ``level``, "consistent" otherwise."""
        if self.large.predicted is None:
            return "undetermined"
        if self.large.boundary:
            return "no interior optimum"
        if self.large.unresolved:
            return "unresolved"
        return "mismatch" if self.p_value < self.level else "consistent"

    @property
    def trend(self) -> str | None:
        """A mismatch's "growing" (inside the band at K0) or "persistent"; None when K0 has no resolved optimum."""
        if self.verdict != "mismatch" or self.small.boundary or self.small.unresolved:
            return None
        return "persistent" if self.small.flagged(self.band(self.small.steps), self.level) else "growing"


def compare(chain: Chain, quad: Quadratic, kind: str, steps: int, band: Band, quantity: str = "lr",
            level: float = LEVEL, **kwargs) -> Comparison:
    """`slope` at base runs of ``steps`` and SCALE_UP x ``steps`` (batch 1)."""
    return Comparison(*(slope(chain, quad, kind, Condition(1, k), quantity, **kwargs)
                        for k in (steps, SCALE_UP * steps)), band, level)


def holm(p_values: list[float], family: float = FAMILY) -> list[bool]:
    """Holm's step-down rejections at family-wise level ``family``."""
    rejected = [False] * len(p_values)
    for rank, i in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        if p_values[i] >= family / (len(p_values) - rank):
            break
        rejected[i] = True
    return rejected
