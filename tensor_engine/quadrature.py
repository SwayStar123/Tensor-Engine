"""Composite Gauss-Legendre estimates of Gaussian expectations (not enclosed): the claims' numeric evaluators
(`claims.clt`) and the scalar-map moments (`scalar_maps`) read them; an activation's constants do not (`constants`)."""
from __future__ import annotations

import math

import numpy as np

# Composite Gauss-Legendre over panels that resolve the integrand's own length scale, not a fixed set of nodes in z:
# `GL_ORDER` nodes per panel of width `PANEL` (in units of the length scale of f), on [-TAIL, TAIL],
# panel boundaries also at the declared kinks.
GL_ORDER = 24
PANEL = 1.0
TAIL = 10.0
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(GL_ORDER)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _panel_edges(feature: float, breaks) -> np.ndarray:
    """Panel boundaries on [-TAIL, TAIL]: uniform of width PANEL min(1, feature) (a multiple of the grid through 0, so 0
    is a boundary), plus the given kink locations."""
    width = PANEL * min(1.0, feature)
    half = max(1, math.ceil(TAIL / width))
    edges = np.linspace(-TAIL, TAIL, 2 * half + 1)
    inside = [b for b in breaks if -TAIL < b < TAIL]
    return np.unique(np.concatenate([edges, np.array(inside, dtype=float)])) if inside else edges


def _panel_mean(f, edges: np.ndarray, chunk: int = 4096) -> float:
    """The sum of the panels' Gauss-Legendre rules against the standard normal density, a chunk of panels at a time."""
    total = 0.0
    panels = len(edges) - 1
    for start in range(0, panels, chunk):
        stop = min(start + chunk, panels)
        a, b = edges[start:stop, None], edges[start + 1:stop + 1, None]
        z = 0.5 * (b - a) * _GL_NODES[None, :] + 0.5 * (a + b)
        w = 0.5 * (b - a) * _GL_WEIGHTS[None, :] * np.exp(-0.5 * z * z) * _INV_SQRT_2PI
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(f(z), dtype=float)
        total += float(np.sum(w * values))
    return total


def nodes(feature: float = 1.0, breaks=()) -> tuple[np.ndarray, np.ndarray]:
    """(nodes, weights) of the composite rule against the standard normal density (`gaussian_mean`)."""
    edges = _panel_edges(feature, breaks)
    a, b = edges[:-1, None], edges[1:, None]
    z = 0.5 * (b - a) * _GL_NODES + 0.5 * (a + b)
    w = 0.5 * (b - a) * _GL_WEIGHTS * np.exp(-0.5 * z * z) * _INV_SQRT_2PI
    return z.reshape(-1), w.reshape(-1)


def gaussian_mean(f, feature: float = 1.0, breaks=(), error: bool = False):
    """Composite Gauss-Legendre estimate of E[f(Z)] for Z ~ N(0, 1).

    ``feature`` controls panel width, ``breaks`` are panel boundaries, and ``error=True`` returns the
    h-versus-h/2 difference.
    """
    if not feature > 0:
        raise ValueError(f"feature must be positive, got {feature}")
    value = _panel_mean(f, _panel_edges(feature, breaks))
    if not error:
        return value
    return value, abs(value - _panel_mean(f, _panel_edges(feature / 2, breaks)))


def gaussian_mean_vector(f, covariance) -> float:
    """E[f(U)] for U ~ N(0, covariance) in dimension k: the `gaussian_mean` rule on each coordinate of a standard
    vector Z, U = L Z with L Lᵀ = covariance an eigen-factor (singular covariances allowed). Tensor product, cost
    (panels * GL_ORDER)^k; one slab per first coordinate keeps memory at (panels * GL_ORDER)^(k-1). ``f`` takes an
    array whose last axis is the k coordinates."""
    values, vectors = np.linalg.eigh(np.asarray(covariance, dtype=float))
    if values.min() < -1e-12 * max(abs(values).max(), 1.0):
        raise ValueError(f"covariance is not positive semidefinite (eigenvalue {values.min()})")
    lower = vectors * np.sqrt(np.clip(values, 0, None))
    zs, weights = nodes()
    rest = lower.shape[0] - 1
    grid, mass = np.zeros((1, 0)), np.ones(1)
    for _ in range(rest):
        grid = np.concatenate([np.repeat(grid, len(zs), axis=0), np.tile(zs, len(grid))[:, None]], axis=1)
        mass = np.multiply.outer(mass, weights).reshape(-1)
    total = 0.0
    for z, w in zip(zs, weights):
        points = np.concatenate([np.full((len(grid), 1), z), grid], axis=1) @ lower.T
        total += w * float(np.sum(mass * np.asarray(f(points), dtype=float)))
    return total
