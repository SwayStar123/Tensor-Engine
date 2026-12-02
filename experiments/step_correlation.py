"""Seeded Gaussian-pair measurement of a transform's executed correlation map, to check its stated map."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch

SEED = 0
# Interior correlations; the correction to the stated map vanishes at 0 and 1.
GRID = tuple(round(0.05 * k, 2) for k in range(1, 20)) + (0.975, 0.99)
PILOT = 128           # samples whose spread fixes how many the requested standard error needs
MAX_SAMPLES = 50_000


class MeasuredMap:
    """The stated map ``base`` plus the piecewise-linear correction measured on `GRID`; ``values`` are per-sample
    cosines, one column per grid point."""

    def __init__(self, base: Callable[[np.ndarray], np.ndarray], grid: np.ndarray, values: np.ndarray):
        self.base = base
        correction = values.mean(axis=0) - base(grid)
        self.knots = np.concatenate([[0.0], grid, [1.0]])
        self.shift = np.concatenate([[0.0], correction, [0.0]])
        self.standard_error = float(values.std(axis=0, ddof=1).max() / math.sqrt(len(values)))

    @property
    def interpolation_error(self) -> float:
        """Noise-subtracted curvature estimate, not a bound; it can be zero when sampling noise masks curvature."""
        deviation = np.abs(self.shift[1:-1] - 0.5 * (self.shift[:-2] + self.shift[2:]))
        return float(np.max(np.maximum(deviation - 2.45 * self.standard_error, 0.0)) / 4)

    def __call__(self, rho):
        rho = np.asarray(rho, dtype=float)
        return self.base(rho) + np.sign(rho) * np.interp(np.abs(rho), self.knots, self.shift)


def sample_correlations(step: Callable, rows: int, cols: int, grid: np.ndarray, count: int,
                        gen: torch.Generator) -> np.ndarray:
    """Cosine between the executed steps of ``count`` Gaussian pairs of correlation rho, per grid point."""
    def unit(u):
        u = u.double()
        return u / u.norm(dim=(1, 2), keepdim=True)

    batched = torch.func.vmap(step)
    chunks = []
    for start in range(0, count, max(1, 2 ** 21 // (rows * cols))):
        n = min(max(1, 2 ** 21 // (rows * cols)), count - start)
        a, z = torch.randn(n, 2, rows, cols, generator=gen).unbind(1)
        ua = unit(batched(a))
        chunks.append(np.stack([(ua * unit(batched(rho * a + math.sqrt(1 - rho * rho) * z))).sum(dim=(1, 2)).numpy()
                                for rho in grid], axis=1))
    return np.concatenate(chunks)


def measure(transform, rows: int, cols: int, error: float) -> MeasuredMap:
    """``transform``'s stated map corrected by its executed `stateless_step` to standard error ``error`` (at most
    `MAX_SAMPLES` samples; the pilot's spread fixes the count)."""
    grid = np.array(GRID)
    gen = torch.Generator().manual_seed(SEED)
    step = transform.stateless_step()
    values = sample_correlations(step, rows, cols, grid, PILOT, gen)
    wanted = min(MAX_SAMPLES, math.ceil((values.std(axis=0, ddof=1).max() / error) ** 2))
    if wanted > PILOT:
        values = np.concatenate([values, sample_correlations(step, rows, cols, grid, wanted - PILOT, gen)])
    return MeasuredMap(transform.correlation_map(rows, cols), grid, values)
