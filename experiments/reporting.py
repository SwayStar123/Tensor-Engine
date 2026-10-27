"""Shared statistics for experiment reports (selection is always on validation)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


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
    a, b, _ = np.polyfit([p[0] for p in near], [p[1] for p in near], 2)
    if a <= 0:
        return Optimum(grid, None, "flat")
    fit = float(-b / (2 * a))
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
