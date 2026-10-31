"""Correlations between an optimizer's successive steps on i.i.d. Gaussian gradients: derived, not simulated.

* ``rho_d``: the lag-d autocorrelation of the momentum filter's output. Each transform states its executed filter
  (`calculus.Transform.momentum_filter`) as a leading tap and a geometric tail, h_0 = a, h_k = c r^k (k >= 1), so
  rho_d = kappa r^d with kappa = (a c + c^2 s) / (a^2 + c^2 s), s = r^2 / (1 - r^2) (`lag_correlation`); an EMA
  (a = c = 1 - beta1) has kappa = 1; no first moment: rho_d = 0.
* ``f``: the transform's correlation map (`calculus.Transform.correlation_map`), E<u(A), u(B)> / E|u|^2 for jointly
  Gaussian A, B of entry correlation rho (Mehler: a power series in rho with nonnegative coefficients, f(0) = 0,
  f(1) = 1); each transform states its own, with its approximation. Where the stated map is only adequate at some
  shapes (orthogonalisation), the transform names its stateless step (`calculus.Transform.stateless_step`) and the map
  is measured at the matrix's own shape (`MeasuredMap`, `shape_map`).

The unit steps' correlation at lag d is then f(rho_d). Consumers: the weight-decay equilibrium with correlated steps
(`decay_correlation_factor`, claim `weight_decay_equilibrium` (d)) and the steps' Gram from the first step
(`step_gram`). Preconditioner statistics are taken as constant (Adam's second moment has settled).
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch


def lag_correlation(a: float, c: float, r: float) -> tuple[float, float]:
    """(kappa, r) with rho_d = kappa r^d (d >= 1) for the filter h_0 = a, h_k = c r^k."""
    if r == 0 or c == 0:
        return 0.0, 0.0
    s = r * r / (1 - r * r)
    return (a * c + c * c * s) / (a * a + c * c * s), r


def filter_gram(filt: tuple[float, float, float], start: int, stop: int) -> np.ndarray:
    """Correlations of the inputs the transform sees at steps start..stop-1 (step 0: the filter's first,
    its state starting at zero), for the filter h_0 = a, h_j = c r^j truncated at the first gradient: step
    k's input is sum_{j <= k} h_j g_{k-j}, so for i < k = i + d, with s_i = r^2 (1 - r^(2i)) / (1 - r^2),
    <in_i, in_k> = c r^d (a + c s_i) and |in_i|^2 = a^2 + c^2 s_i. Stationary limit: kappa r^d
    (`lag_correlation`)."""
    a, c, r = filt
    i = np.arange(start, stop, dtype=float)
    if r == 0 or c == 0:
        return np.eye(len(i))
    s = r * r * (1 - r ** (2 * i)) / (1 - r * r)
    norm = a * a + c * c * s
    lo = np.minimum.outer(i, i)
    d = np.abs(np.subtract.outer(i, i))
    cross = c * r ** d * (a + c * r * r * (1 - r ** (2 * lo)) / (1 - r * r))
    gram = np.where(d > 0, cross, np.diag(norm))
    return gram / np.sqrt(np.outer(norm, norm))


def step_gram(filt: tuple[float, float, float], f: Callable[[np.ndarray], np.ndarray], start: int,
              stop: int) -> np.ndarray:
    """E<u_i, u_k> for the unit steps taken on Gaussian gradients at steps start..stop-1: the correlation map f
    applied to the transform's inputs' correlations (`filter_gram`)."""
    gram = np.array(f(filter_gram(filt, start, stop)), dtype=float)
    np.fill_diagonal(gram, 1.0)
    return gram


def decay_correlation_factor(transform, betas, a: float, rows: int, cols: int) -> float:
    """Correlation inflation ``K_a`` for a decayed stationary update sequence.

    This is ``1 + 2 sum_(d>=1) a^d f(kappa r^d)`` from claim ``weight_decay_equilibrium`` (d), using the
    transform's correlation map at this shape (`shape_map`). It assumes stationary steps: claim (d)'s Toeplitz Gram
    holds from step 0, after any optimizer burn-in. Terms end when geometric decay reaches float resolution.
    """
    if abs(a) >= 1:
        raise ValueError("decay contraction must satisfy |a| < 1")
    kappa, r = lag_correlation(*transform.momentum_filter(betas))
    correlation = shape_map(transform, rows, cols)
    if a == 0:
        return 1.0
    n = math.ceil(math.log(np.finfo(float).eps) / math.log(abs(a)))
    d = np.arange(1, n + 1)
    total = np.sum(a ** d * correlation(kappa * r ** d))
    return 1 + 2 * float(total)


# ----- correlation maps measured at a shape ----------------------------------------------------------------------

RANDN_SLICE = 2 ** 20  # multiples of 16 preserve the CPU normal stream, including odd matrix shapes

# input correlations at which the map is measured (the steps' lag correlations kappa r^d sweep (0, kappa];
# the correction to the stated map is interpolated linearly, zero at 0 and 1). The correction is convex at
# small rho (up to 0.03 at 128 x 344), so a sparse grid's chords bias it: at spacing 0.05 the
# interpolation error is ~1e-4.
MAP_GRID = tuple(round(0.05 * k, 2) for k in range(1, 20)) + (0.975, 0.99)
MAP_ERROR = 5e-4      # standard error `shape_map` measures to
MAX_SAMPLES = 50_000  # the most samples a `MeasuredMap.refine` draws


class MeasuredMap:
    """A stateless step's correlation map measured at (rows x cols) on Gaussian pairs (a numerical expectation, no
    data), as a correction to the stated map ``base`` on `MAP_GRID`. Samples are drawn in seeded chunks, so every
    precision reads a fixed prefix of one stream (`refine`): a result does not depend on what was requested before."""

    def __init__(self, direction: Callable, rows: int, cols: int, base: Callable[[np.ndarray], np.ndarray]):
        self.rows, self.cols, self.base = rows, cols, base
        self.batched = torch.func.vmap(direction)       # the executed function, per sample (bit-identical)
        self.grid = np.array(MAP_GRID)
        self.chunk_size = 128                            # also the pilot that fixes every requested count
        self.batch_size = max(1, 2 ** 21 // (rows * cols))
        self._chunks: list[np.ndarray] = []
        self._ensure(self.chunk_size)

    @property
    def values(self) -> np.ndarray:
        return np.concatenate(self._chunks) if self._chunks else np.empty((0, len(self.grid)))

    @staticmethod
    def _chunk_seed(chunk: int) -> int:
        """A stable SplitMix64 mix of the chunk's index, within torch's signed seed range."""
        x = (0x9E3779B97F4A7C15 * (chunk + 1)) & ((1 << 64) - 1)
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
        return (x ^ (x >> 31)) & ((1 << 63) - 1)

    def _draw_chunks(self, chunk_indices: list[int]) -> list[np.ndarray]:
        def unit(u):
            u = u.double()
            return u / u.norm(dim=(1, 2), keepdim=True)

        rows, cols = self.rows, self.cols
        # Chunk lengths are multiples of 16. Splitting their flat CPU randn streams at aligned boundaries
        # preserves the single-draw values; sample boundaries need not be aligned (odd shapes).
        def stream():
            for chunk_index in chunk_indices:
                gen = torch.Generator().manual_seed(self._chunk_seed(chunk_index))
                remaining = self.chunk_size * 2 * rows * cols
                while remaining:
                    size = min(remaining, RANDN_SLICE)
                    yield torch.randn(size, generator=gen)
                    remaining -= size

        draws = iter(stream())
        pending = next(draws)
        offset = 0
        results = []
        total = len(chunk_indices) * self.chunk_size
        for start in range(0, total, self.batch_size):
            count = min(self.batch_size, total - start)
            flat = torch.empty(count * 2 * rows * cols)
            filled = 0
            while filled < flat.numel():
                if offset == pending.numel():
                    pending, offset = next(draws), 0
                size = min(flat.numel() - filled, pending.numel() - offset)
                flat[filled:filled + size].copy_(pending[offset:offset + size])
                filled += size
                offset += size
            batch = flat.reshape(count, 2, rows, cols)
            a, z = batch[:, 0], batch[:, 1]
            ua = unit(self.batched(a))
            results.append(np.stack([(ua * unit(self.batched(rho * a + math.sqrt(1 - rho * rho) * z)))
                                    .sum(dim=(1, 2)).numpy() for rho in self.grid], axis=1))
        values = np.concatenate(results)
        return list(np.split(values, len(chunk_indices)))

    def _ensure(self, count: int) -> None:
        while len(self._chunks) * self.chunk_size < count:
            missing = math.ceil((count - len(self._chunks) * self.chunk_size) / self.chunk_size)
            # as many independent chunks as fit the memory bound, vmapped together
            at_once = max(1, self.batch_size // self.chunk_size)
            indices = list(range(len(self._chunks), len(self._chunks) + min(missing, at_once)))
            self._chunks.extend(self._draw_chunks(indices))

    def refine(self, error: float) -> "MeasuredMapView":
        """The deterministic prefix whose standard error is ``error`` (from the pilot's spread), at most
        `MAX_SAMPLES`."""
        spread = self.values[:self.chunk_size].std(axis=0, ddof=1).max()
        wanted = max(self.chunk_size, math.ceil((spread / error) ** 2))
        count = min(MAX_SAMPLES // self.chunk_size, math.ceil(wanted / self.chunk_size)) * self.chunk_size
        self._ensure(count)
        return MeasuredMapView(self, count)


class MeasuredMapView:
    """Immutable statistics of one exact prefix of a shared `MeasuredMap`."""

    def __init__(self, source: MeasuredMap, count: int):
        self.base, self.grid = source.base, source.grid
        self.values = source.values[:count]
        correction = self.values.mean(axis=0) - self.base(self.grid)
        self.knots = np.concatenate([[0.0], self.grid, [1.0]])
        self.shift = np.concatenate([[0.0], correction, [0.0]])
        self.standard_error = float(self.values.std(axis=0, ddof=1).max() / math.sqrt(len(self.values)))

    @property
    def interpolation_error(self) -> float:
        """Noise-subtracted curvature estimate, not a bound; it can be zero when sampling noise masks curvature."""
        deviation = np.abs(self.shift[1:-1] - 0.5 * (self.shift[:-2] + self.shift[2:]))
        return float(np.max(np.maximum(deviation - 2.45 * self.standard_error, 0.0)) / 4)

    def __call__(self, rho):
        rho = np.asarray(rho, dtype=float)
        return self.base(rho) + np.sign(rho) * np.interp(np.abs(rho), self.knots, self.shift)


_MEASURED: dict = {}


def measured_map(transform, rows: int, cols: int) -> MeasuredMap | None:
    """The `MeasuredMap` of ``transform``'s stateless step at (rows x cols), cached per (transform, shape); None when
    the transform names none (its stated map is used as it is)."""
    key = (transform, rows, cols)
    if key not in _MEASURED:
        step = transform.stateless_step()
        _MEASURED[key] = None if step is None else MeasuredMap(step, rows, cols, transform.correlation_map(rows, cols))
    return _MEASURED[key]


def shape_map(transform, rows: int, cols: int, error: float = MAP_ERROR) -> Callable[[np.ndarray], np.ndarray]:
    """The transform's correlation map at this shape: measured to standard error ``error`` where it names a stateless
    step (`measured_map`), else its stated map."""
    measured = measured_map(transform, rows, cols)
    return transform.correlation_map(rows, cols) if measured is None else measured.refine(error)
