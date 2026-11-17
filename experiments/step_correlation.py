"""Seeded Gaussian-pair correlation measurements for experiments."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch

RANDN_SLICE = 2 ** 20  # multiples of 16 preserve the CPU normal stream, including odd matrix shapes

# Interior correlations; the correction to the interpolation baseline vanishes at 0 and 1.
MAP_GRID = tuple(round(0.05 * k, 2) for k in range(1, 20)) + (0.975, 0.99)
MAX_SAMPLES = 50_000  # the most samples a `MeasuredMap.refine` draws


class MeasuredMap:
    """Seeded Gaussian-pair correlations, interpolated relative to ``base`` on a fixed sample prefix."""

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
