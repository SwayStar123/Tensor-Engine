"""Seeded Gaussian-pair measurement of a transform's executed correlation map, to check its stated map."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch

from tensor_engine.calculus import Elementwise, Orthogonal
from tensor_engine.linear_filter import Filter
from tensor_engine.newton_schulz import Orthogonaliser

# Interior correlations; the correction to the stated map vanishes at 0 and 1.
GRID = tuple(round(0.05 * k, 2) for k in range(1, 20)) + (0.975, 0.99)
CHUNK = 128           # samples per seed; the first chunk's spread fixes how many the requested standard error needs
MAP_ERROR = 5e-4
MAX_SAMPLES = 50_000
BATCH = 2 ** 21       # matrix entries drawn and vmapped at once, bounding the memory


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
        spacings = np.diff(self.knots)
        fraction = spacings[:-1] / (spacings[:-1] + spacings[1:])
        secant = self.shift[:-2] + fraction * (self.shift[2:] - self.shift[:-2])
        deviation = np.abs(self.shift[1:-1] - secant)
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

    generator = torch.Generator().manual_seed(chunk_seed(chunk))
    batched = torch.func.vmap(step)
    size = max(1, BATCH // (rows * cols))
    out = []
    for start in range(0, CHUNK, size):
        a, z = torch.randn(min(size, CHUNK - start), 2, rows, cols, generator=generator).unbind(1)
        ua = unit(batched(a))
        out.append(np.stack([(ua * unit(batched(rho * a + math.sqrt(1 - rho * rho) * z))).sum(dim=(1, 2)).numpy()
                             for rho in grid], axis=1))
    return np.concatenate(out)


def _measure(step, base, rows: int, cols: int) -> MeasuredMap:
    """Measure the residual to the requested standard error, using the first chunk to size the draw."""
    grid = np.array(GRID)
    values = [sample_correlations(step, rows, cols, grid, 0)]
    wanted = max(CHUNK, math.ceil((values[0].std(axis=0, ddof=1).max() / MAP_ERROR) ** 2))
    values += [sample_correlations(step, rows, cols, grid, chunk)
               for chunk in range(1, min(MAX_SAMPLES // CHUNK, math.ceil(wanted / CHUNK)))]
    return MeasuredMap(base, grid, np.concatenate(values))


def _orthogonal_linear_fraction(rows: int, cols: int, orthogonaliser: Orthogonaliser = Orthogonaliser.NEWTON_SCHULZ,
                               points: int = 4001) -> float:
    """First-chaos fraction of a Gaussian orthogonalisation, by Marchenko–Pastur quadrature."""
    m, n = min(rows, cols), max(rows, cols)
    q = m / n
    lo, hi = (1 - math.sqrt(q)) ** 2, (1 + math.sqrt(q)) ** 2
    t = np.linspace(0.0, math.pi, points)
    lam = lo + (hi - lo) * (1 - np.cos(t)) / 2          # removes the edge singularities of the density
    density = np.sqrt(np.clip((hi - lam) * (lam - lo), 0.0, None)) / (2 * math.pi * q * np.maximum(lam, 1e-300))
    weight = density * (hi - lo) * np.sin(t) / 2
    weight /= np.trapezoid(weight, t)
    s = np.sqrt(lam / m)                                 # singular values of A / |A|_F (|A|_F^2 ~ m n)
    p = orthogonaliser.rules.singular_value_map(s)
    return float(m * np.trapezoid(weight * p * s, t) ** 2 / np.trapezoid(weight * p * p, t))


def correlation_for(transform, rows: int, cols: int) -> Callable:
    """Adam's settled-preconditioner map, or Muon's correlation sampled at the operating shape."""
    if type(transform) is Orthogonal:
        c1 = _orthogonal_linear_fraction(rows, cols, transform.orthogonaliser)
        # Third-chaos closure is only an interpolation baseline; the executed map is measured.
        return _measure(transform.orthogonaliser, lambda rho: c1 * rho + (1 - c1) * rho ** 3, rows, cols)
    if type(transform) is Elementwise and transform.damped:
        return lambda rho: rho
    raise ValueError(f"no experiment correlation map for {transform}")


def filter_gram(filt: Filter, start: int, stop: int) -> np.ndarray:
    """Correlations of the inputs the transform sees at steps start..stop-1 (step 0: the filter's first, its state
    starting at zero), for the filter truncated at the first gradient: step k's input is sum_{j <= k} h_j g_{k-j}, so
    for i <= k = i + d, <in_i, in_k> = sum_{m <= i} h_m h_{m+d} (`Filter.truncated_cross`). Stationary limit: the
    filter's autocorrelation."""
    i = np.arange(start, stop)
    lo = np.minimum.outer(i, i)
    d = np.abs(np.subtract.outer(i, i))
    norm = filt.truncated_cross(i, 0)
    return filt.truncated_cross(lo, d) / np.sqrt(np.outer(norm, norm))


def step_gram(filt: Filter, f: Callable[[np.ndarray], np.ndarray], start: int,
              stop: int) -> np.ndarray:
    """E<u_i, u_k> for the unit steps taken on Gaussian gradients at steps start..stop-1: the correlation map f
    applied to the transform's inputs' correlations (`filter_gram`)."""
    gram = np.array(f(filter_gram(filt, start, stop)), dtype=float)
    np.fill_diagonal(gram, 1.0)
    return gram


def decay_correlation_factor(filt: Filter, correlation: Callable[[np.ndarray], np.ndarray], a: float) -> float:
    """Correlation inflation ``K_a`` for a decayed stationary update sequence.

    This is ``1 + 2 sum_(d>=1) a^d f(rho_d)`` from claim ``weight_decay_equilibrium`` (d), with ``correlation`` the
    transform's map f at the shape. rho_d is the filter's autocorrelation under white input:
    i.i.d. mean zero gradients (a mean adds a lag-independent rho_d, and K_a grows like 1/(1-a)). It assumes
    stationary steps: claim (d)'s Toeplitz Gram holds from step 0, after any optimizer burn-in. Terms end when
    geometric decay reaches float resolution. A stated map omits a stateless direction's finite-shape correction;
    the experiment uses a sampled map for Muon (`correlation_for`).
    """
    if abs(a) >= 1:
        raise ValueError("decay contraction must satisfy |a| < 1")
    if a == 0:
        return 1.0
    rho = filt.autocorrelation()
    n = math.ceil(math.log(np.finfo(float).eps) / math.log(abs(a)))
    d = np.arange(1, n + 1)
    total = np.sum(a ** d * correlation(rho(d)))
    return 1 + 2 * float(total)
