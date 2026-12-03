"""Seeded Gaussian-pair measurement of a transform's executed correlation map, to check its stated map."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch

# Interior correlations; the correction to the stated map vanishes at 0 and 1.
GRID = tuple(round(0.05 * k, 2) for k in range(1, 20)) + (0.975, 0.99)
CHUNK = 128           # samples per seed; the first chunk's spread fixes how many the requested standard error needs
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


def chunk_seed(chunk: int) -> int:
    """A stable SplitMix64 mix of the chunk's index, within torch's signed seed range."""
    x = (0x9E3779B97F4A7C15 * (chunk + 1)) & ((1 << 64) - 1)
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
    return (x ^ (x >> 31)) & ((1 << 63) - 1)


def sample_correlations(step: Callable, rows: int, cols: int, grid: np.ndarray, chunk: int) -> np.ndarray:
    """Cosine between the executed steps of the `CHUNK` Gaussian pairs seeded by ``chunk``, per grid point."""
    def unit(u):
        u = u.double()
        return u / u.norm(dim=(1, 2), keepdim=True)

    pairs = torch.randn(CHUNK * 2 * rows * cols, generator=torch.Generator().manual_seed(chunk_seed(chunk)))
    pairs = pairs.reshape(CHUNK, 2, rows, cols)
    batched = torch.func.vmap(step)
    size = max(1, 2 ** 21 // (rows * cols))         # samples vmapped at once, bounding the memory
    out = []
    for start in range(0, CHUNK, size):
        a, z = pairs[start:start + size].unbind(1)
        ua = unit(batched(a))
        out.append(np.stack([(ua * unit(batched(rho * a + math.sqrt(1 - rho * rho) * z))).sum(dim=(1, 2)).numpy()
                             for rho in grid], axis=1))
    return np.concatenate(out)


def measure(transform, rows: int, cols: int, error: float) -> MeasuredMap:
    """``transform``'s stated map corrected by its executed `stateless_step` to standard error ``error``: the first
    chunk's spread fixes how many chunks (at most `MAX_SAMPLES`) are drawn."""
    grid = np.array(GRID)
    step = transform.stateless_step()
    values = [sample_correlations(step, rows, cols, grid, 0)]
    wanted = max(CHUNK, math.ceil((values[0].std(axis=0, ddof=1).max() / error) ** 2))
    values += [sample_correlations(step, rows, cols, grid, chunk)
               for chunk in range(1, min(MAX_SAMPLES // CHUNK, math.ceil(wanted / CHUNK)))]
    return MeasuredMap(transform.correlation_map(rows, cols), grid, np.concatenate(values))
