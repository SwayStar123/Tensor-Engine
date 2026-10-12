"""A transform's pure-noise correlation map measured at one matrix shape, for the confinement null.

The anytime confinement test (`torch_optim.EngineOptimizer`, `walk.window_null`) needs each step's
correlation map f(rho) = E<u(A), u(B)> (normalised outputs, A, B jointly Gaussian with entry correlation
rho) to ~1e-4: its statistic's null sd is ~sqrt(2 / D), and an error e in f moves the null mean by up to
(map sensitivity, ~4-6) x e. Most transforms state an exact or adequate map (`calculus.Transform.
correlation_map`). Where a transform's stated map is approximate at a given shape, it names its stateless
direction (`calculus.Transform.null_map_sampler`: orthogonalisation, whose higher-chaos part is tabulated at
one shape and off by 1-3% at 32 x 32, 32 x 96, 128 x 344), and the map is measured here: the executed
function on Gaussian pairs, the null's own input distribution (a numerical expectation, no data).
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch

RANDN_SLICE = 2 ** 20  # multiples of 16 preserve the CPU normal stream, including odd matrix shapes
SAMPLE_DTYPE = torch.float32

# input correlations at which the map is measured (the steps' lag correlations kappa r^d sweep (0, kappa];
# the correction to the stated map is interpolated linearly, zero at 0 and 1). The correction is convex at
# small rho (up to 0.03 at 128 x 344), so a sparse grid's chords bias the walk: at spacing 0.05 the
# interpolation error is ~1e-4.
NULL_MAP_GRID = tuple(round(0.05 * k, 2) for k in range(1, 20)) + (0.975, 0.99)

# Sampling is deterministic and shape-local.  Keep completed chunks when the map-view cache is cleared so callers
# exploring different construction orders do not execute the same transform on the same Gaussian pairs again.
_SAMPLED_CHUNKS: dict[tuple, bytes] = {}


class SampledMap:
    """Prefix-stable sample store for a correlation map; statistics belong to :class:`SampledMapView`."""

    def __init__(self, direction: Callable, rows: int, cols: int, base: Callable[[np.ndarray], np.ndarray],
                 seed: int = 0, device="cpu"):
        self.direction = direction
        self.rows, self.cols, self.base, self.device, self.seed = rows, cols, base, device, seed
        self.batched = torch.func.vmap(direction)       # the executed function, per sample (bit-identical)
        self.grid = np.array(NULL_MAP_GRID)
        # A larger fixed pilot makes the requested precision substantially less sensitive to 32-sample noise.
        self.chunk_size = 128
        self.batch_size = max(1, 2 ** 21 // (rows * cols))
        self._chunks: list[np.ndarray] = []
        self._ensure(self.chunk_size)                    # fixed pilot: also fixes every requested count

    @property
    def values(self) -> np.ndarray:
        return np.concatenate(self._chunks) if self._chunks else np.empty((0, len(self.grid)))

    def _chunk_seed(self, chunk: int) -> int:
        """A stable SplitMix64 mix of (seed, chunk), within torch's signed seed range."""
        x = (self.seed + 0x9E3779B97F4A7C15 * (chunk + 1)) & ((1 << 64) - 1)
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
        return (x ^ (x >> 31)) & ((1 << 63) - 1)

    def _draw_chunks(self, chunk_indices: list[int]) -> list[np.ndarray]:
        def unit(u):
            u = u.double()
            return u / u.norm(dim=(1, 2), keepdim=True)

        rows, cols = self.rows, self.cols
        # Chunk lengths are multiples of 16. Splitting their flat CPU randn streams at aligned boundaries
        # preserves the former single-draw values; sample boundaries need not be aligned (odd shapes).
        def stream():
            for chunk_index in chunk_indices:
                gen = torch.Generator(device=self.device).manual_seed(self._chunk_seed(chunk_index))
                remaining = self.chunk_size * 2 * rows * cols
                while remaining:
                    size = min(remaining, RANDN_SLICE)
                    yield torch.randn(size, generator=gen, device=self.device, dtype=SAMPLE_DTYPE)
                    remaining -= size

        draws = iter(stream())
        pending = next(draws)
        offset = 0
        results = []
        total = len(chunk_indices) * self.chunk_size
        for start in range(0, total, self.batch_size):
            count = min(self.batch_size, total - start)
            flat = torch.empty(count * 2 * rows * cols, device=self.device, dtype=SAMPLE_DTYPE)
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
                                    .sum(dim=(1, 2)).cpu().numpy() for rho in self.grid], axis=1))
        values = np.concatenate(results)
        return list(np.split(values, len(chunk_indices)))

    def _draw_chunk(self, chunk_index: int) -> np.ndarray:
        return self._draw_chunks([chunk_index])[0]

    def _chunk_key(self, chunk_index: int) -> tuple:
        return self.direction, self.rows, self.cols, self.seed, str(torch.device(self.device)), RANDN_SLICE, chunk_index

    def _ensure(self, count: int) -> None:
        while len(self._chunks) * self.chunk_size < count:
            missing = math.ceil((count - len(self._chunks) * self.chunk_size) / self.chunk_size)
            # Concatenate as many independent chunks as fit the memory execution bound and vmap them together.
            at_once = max(1, self.batch_size // self.chunk_size)
            indices = list(range(len(self._chunks), len(self._chunks) + min(missing, at_once)))
            uncached = [index for index in indices if self._chunk_key(index) not in _SAMPLED_CHUNKS]
            if uncached:
                for index, chunk in zip(uncached, self._draw_chunks(uncached)):
                    _SAMPLED_CHUNKS[self._chunk_key(index)] = chunk.tobytes()
            self._chunks.extend(np.frombuffer(_SAMPLED_CHUNKS[self._chunk_key(index)], dtype=np.float64)
                                .reshape(self.chunk_size, len(self.grid)) for index in indices)

    def refine(self, error: float, max_samples: int = 50_000) -> "SampledMapView":
        """Return the deterministic prefix required by ``error``; cache growth cannot change the view."""
        pilot = self.values[:self.chunk_size]
        spread = pilot.std(axis=0, ddof=1).max()
        wanted = max(self.chunk_size, math.ceil((spread / error) ** 2))
        if max_samples < self.chunk_size:
            raise ValueError(f"max_samples {max_samples} is smaller than the fixed pilot {self.chunk_size}")
        cap = (max_samples // self.chunk_size) * self.chunk_size
        count = min(cap, math.ceil(wanted / self.chunk_size) * self.chunk_size)
        self._ensure(count)
        return SampledMapView(self, count)

class SampledMapView:
    """Immutable statistics of one exact prefix of a shared ``SampledMap``."""

    def __init__(self, source: SampledMap, count: int):
        self.rows, self.cols, self.base, self.device = source.rows, source.cols, source.base, source.device
        self.grid = source.grid
        self.values = source.values[:count]
        self._update()

    def _update(self) -> None:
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


def sampled_correlation_map(direction: Callable, rows: int, cols: int, base: Callable[[np.ndarray], np.ndarray],
                            error: float = 1e-3, seed: int = 0, device="cpu") -> SampledMapView:
    """`SampledMap` of ``direction`` at (rows x cols), measured to standard error ``error``."""
    return SampledMap(direction, rows, cols, base, seed, device).refine(error)


class EarlyMap:
    """A transform's stated map plus its first steps' Gram (`calculus.Transform.early_steps`): ``f(rho)`` is the
    stationary map (the steps' correlation once the preconditioner has settled), ``gram(inputs, start)`` the
    correlations of the unit steps taken at steps start .. start + len(inputs) - 1, from the executed
    bias-corrected moments (`walk.step_gram` calls it). ``error`` is what the model leaves."""

    def __init__(self, base, gram, error: float):
        self.base, self._gram, self.error = base, gram, error

    def __call__(self, rho):
        return self.base(rho)

    def gram(self, inputs: np.ndarray, start: int) -> np.ndarray:
        return self._gram(start, start + len(inputs))


_NULL_MAPS: dict = {}


def null_correlation_map(transform, rows: int, cols: int, betas=None, device="cpu") -> Callable[[np.ndarray], np.ndarray]:
    """The correlation map the confinement null uses for ``transform`` at (rows x cols): its stated map, or,
    where it names a stateless direction to measure (`calculus.Transform.null_map_sampler`), the map measured
    at this shape (`SampledMap`, on ``device``; the caller refines it to the precision it needs), or, with the
    group's ``betas``, the stated map with the transform's early-step Gram (`EarlyMap`). Cached per
    (transform, shape, betas)."""
    key = (transform, rows, cols, None if betas is None else tuple(betas), str(torch.device(device)))
    if key not in _NULL_MAPS:
        base = transform.correlation_map(rows, cols)
        sampler = transform.null_map_sampler()
        early = None if betas is None else transform.early_steps(betas)
        if sampler is not None:
            _NULL_MAPS[key] = SampledMap(sampler, rows, cols, base, device=device)
        elif early is not None:
            _NULL_MAPS[key] = EarlyMap(base, *early)
        else:
            _NULL_MAPS[key] = base
    return _NULL_MAPS[key]


def map_error(f) -> float:
    """The error a null map leaves: a measured map's interpolation error, an early-step model's remainder, 0 for a
    stated exact map (`walk.confinement_floor`)."""
    return float(getattr(f, "error", None) or getattr(f, "interpolation_error", 0.0))
