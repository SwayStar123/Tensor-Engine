"""Shared statistics for experiment reports (selection is always on validation)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def quadratic_vertex(xs, losses, *, method="least_squares"):
    """Vertex and quadratic coefficient on supplied fit points; callers select windows and enforce bounds.

    ``interpolate`` solves centered triples in batches; ``equally_spaced`` uses the three-point formula.
    Callers gate on the returned curvature.
    """
    if method == "least_squares":
        a, b, _ = np.polyfit(xs, losses, 2)
        return float(-b / (2 * a)), a
    if method == "interpolate":
        xs, losses = np.asarray(xs, float), np.asarray(losses, float)
        centre = xs[..., 1]
        x = xs - centre[..., None]
        with np.errstate(all="ignore"):
            a, b, _ = np.moveaxis(
                np.linalg.solve(x[..., :, None] ** np.array([2, 1, 0]), losses[..., :, None])[..., 0], -1, 0
            )
            vertex = centre - b / (2 * a)
        return vertex, a
    if method == "equally_spaced":
        low, mid, high = losses
        step = xs[1] - xs[0]
        second = low - 2 * mid + high
        vertex = xs[1] + step * (low - high) / (2 * second) if second != 0 else math.nan
        return vertex, second / (2 * step**2)
    raise ValueError(f"unknown quadratic fit method: {method}")


def fit_optimum(log2_lrs, losses):
    """Fit log loss around the grid minimum, using up to two neighbours each side; None at an edge or nonconvex fit."""
    x, y = np.asarray(log2_lrs, float), np.log(np.asarray(losses, float))
    finite = np.isfinite(y)
    if not finite.any():
        return None
    i = int(np.nanargmin(np.where(finite, y, np.inf)))
    if i == 0 or i == len(x) - 1 or not (finite[i - 1] and finite[i + 1]):
        return None
    keep = [k for k in range(max(0, i - 2), min(len(x), i + 3)) if finite[k]]
    vertex, a = quadratic_vertex(x[keep], y[keep])
    return vertex if a > 0 else None


@dataclass(frozen=True)
class Optimum:
    grid: float
    fit: float | None
    flag: str


def quadratic_optimum(xs, losses) -> Optimum:
    """Grid minimum and local vertex, flagging unbracketed edge or extrapolated fits."""
    finite = [(float(x), float(y)) for x, y in zip(xs, losses) if math.isfinite(y)]
    if not finite:
        raise ValueError("no finite validation losses")
    finite.sort()
    grid = min(finite, key=lambda p: p[1])[0]
    if len(finite) < 3:
        return Optimum(grid, None, "fewer than 3 points")
    i = next(i for i, p in enumerate(finite) if p[0] == grid)
    start = min(max(0, i - 1), len(finite) - 3)
    near = finite[start:start + 3]
    fit, a = quadratic_vertex([p[0] for p in near], [p[1] for p in near])
    if a <= 0:
        return Optimum(grid, None, "flat")
    if not min(p[0] for p in finite) <= fit <= max(p[0] for p in finite):
        return Optimum(grid, fit, "extrapolated")
    return Optimum(grid, fit, "edge" if i in (0, len(finite) - 1) else "")


def select_on_validation(cells, val=lambda x: x["val"]):
    """Return the key selected by the mean held-out validation loss."""
    return min(cells, key=lambda key: np.mean([val(row) for row in cells[key]]))


def regret(grid, chosen, val=lambda x: x):
    """Validation regret relative to the grid point selected on validation."""
    best = select_on_validation(grid, val)
    return float(np.mean([val(row) for row in grid[chosen]]) - np.mean([val(row) for row in grid[best]]))


def drift(xs, optima) -> float | None:
    pairs = [(math.log2(x), o.fit) for x, o in zip(xs, optima) if o.fit is not None and not o.flag]
    return float(np.polyfit(*zip(*pairs), 1)[0]) if len(pairs) >= 2 else None


def bootstrap_optimum(seed_grids, draws=1000, rng_seed=0):
    """68% seed-bootstrap intervals for each fitted optimum and their drift.

    ``seed_grids[value][seed][x]`` is a validation loss. Flagged fits are omitted,
    including values flagged in the original seed mean.
    With three seeds there are few distinct resamples; intervals can be anticonservative.
    """
    values = sorted(seed_grids)
    seeds = sorted(set.intersection(*(set(seed_grids[v]) for v in values)))
    if len(seeds) < 2:
        return {v: None for v in values}, None
    eligible = {}
    for v in values:
        keys = sorted(set.intersection(*(set(seed_grids[v][s]) for s in seeds)))
        try:
            original = quadratic_optimum(keys, [np.mean([seed_grids[v][s][k] for s in seeds]) for k in keys])
            eligible[v] = not original.flag
        except ValueError:
            eligible[v] = False
    rng = np.random.default_rng(rng_seed)
    fits = {v: [] for v in values}
    drifts = []
    for _ in range(draws):
        sample = rng.choice(seeds, len(seeds), replace=True)
        opts = []
        for v in values:
            keys = sorted(set.intersection(*(set(seed_grids[v][int(s)]) for s in sample)))
            losses = [np.mean([seed_grids[v][int(s)][k] for s in sample]) for k in keys]
            try:
                o = quadratic_optimum(keys, losses)
            except ValueError:
                o = Optimum(float("nan"), None, "all diverged")
            if not eligible[v]:
                o = Optimum(o.grid, o.fit, "excluded original fit")
            opts.append(o)
            if o.fit is not None and not o.flag:
                fits[v].append(o.fit)
        d = drift(values, opts)
        if d is not None:
            drifts.append(d)
    interval = lambda a: tuple(float(x) for x in np.quantile(a, (0.16, 0.84))) if a else None
    return {v: interval(fits[v]) for v in values}, interval(drifts)


def mean_spread(values, digits=4, symbol="±") -> str:
    values = list(values)
    mean = f"{np.mean(values):.{digits}f}"
    return mean if len(values) == 1 else f"{mean}{symbol}{np.std(values, ddof=1):.{digits}f}"


def slope(xs, ys) -> float:
    """Least-squares slope of log y against log x."""
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def rms(t) -> float:
    """Root mean square of a tensor's entries, in float64."""
    return t.double().square().mean().sqrt().item()
