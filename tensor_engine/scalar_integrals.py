"""Scalar Gaussian norm integrals with analytic quadrature and tail bounds."""
from __future__ import annotations

import heapq
import math

import numpy as np


def laplace_root(laplace_log, mean: float, third: float, tolerance: float = 2e-13):
    """Enclose E sqrt(X) from log E exp(-tX), E X and E X³ for nonnegative X.

    Simpson's remainder uses |g''''(v)| <= min(13 E X³, 696/v⁶); the tail lies in
    [1/V - L(V²)/V, 1/V]. Bounds concern real arithmetic, excluding floating point roundoff.
    """
    if mean == 0:
        return 0.0, 0.0
    if mean < 0 or third <= 0 or third < mean ** 3 or not tolerance > 0:
        raise ValueError("positive moments and tolerance are required")
    scale = math.sqrt(mean)
    third /= mean ** 3

    def log_laplace(v):
        return laplace_log(v * v / mean)

    def integrand(v):
        return -math.expm1(log_laplace(v)) / (v * v) if v else 1.0

    def panel(a, b):
        value = (b - a) * (integrand(a) + 4 * integrand((a + b) / 2) + integrand(b)) / 6
        derivative = min(13 * third, 696 / a ** 6) if a else 13 * third
        bound = (b - a) ** 5 * derivative / 2880
        return -bound, a, b, value

    end = 1.0
    edges = [0.0, end]
    budget = tolerance * math.sqrt(math.pi)
    while math.exp(log_laplace(end)) / end > budget / 2:
        end *= 2
        edges.append(end)
    tail = math.exp(log_laplace(end)) / end
    panels = [panel(a, b) for a, b in zip(edges, edges[1:])]
    heapq.heapify(panels)
    bound = math.fsum(-p[0] for p in panels)
    while 2 * bound + tail > 2 * budget:
        old, a, b, _ = heapq.heappop(panels)
        mid = (a + b) / 2
        left, right = panel(a, mid), panel(mid, b)
        bound += old - left[0] - right[0]
        heapq.heappush(panels, left)
        heapq.heappush(panels, right)
    center = math.fsum(p[3] for p in panels) + 1 / end - tail / 2
    factor = scale / math.sqrt(math.pi)
    return center * factor, (bound + tail / 2) * factor


def gaussian_root(covariance, mean=None, *, offset: float = 0.0, error: bool = False):
    """Mean norm of a possibly singular, noncentral Gaussian, with a real-arithmetic error enclosure."""
    covariance = np.asarray(covariance, dtype=float)
    if offset < 0:
        raise ValueError("energy offset must be nonnegative")
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError("a square covariance is required")
    if not np.allclose(covariance, covariance.T, rtol=0, atol=0):
        raise ValueError("covariance must be symmetric")
    shift = np.zeros(len(covariance)) if mean is None else np.asarray(mean, dtype=float)
    if shift.shape != (len(covariance),):
        raise ValueError("mean must have one entry per coordinate")
    scale = max(math.sqrt(float(np.max(np.abs(covariance), initial=0))),
                float(np.max(np.abs(shift), initial=0)), math.sqrt(offset))
    if scale == 0:
        return (0.0, 0.0) if error else 0.0
    covariance = covariance / scale / scale
    shift = shift / scale
    offset = offset / scale / scale
    eigenvalues, vectors = np.linalg.eigh(covariance)
    if eigenvalues.min(initial=0) < -8 * np.finfo(float).eps * np.linalg.norm(covariance):
        raise ValueError("covariance must be positive semidefinite")
    eigenvalues = np.maximum(eigenvalues, 0)
    shift = vectors.T @ shift
    shift2 = shift ** 2
    first = float(np.sum(eigenvalues + shift2)) + offset
    variance = float(np.sum(2 * eigenvalues ** 2 + 4 * eigenvalues * shift2))
    third = first ** 3 + 3 * first * variance + float(np.sum(8 * eigenvalues ** 3 + 24 * eigenvalues ** 2 * shift2))
    if variance == 0:
        return (scale * math.sqrt(first), 0.0) if error else scale * math.sqrt(first)

    def log_laplace(t):
        return float(-t * offset - 0.5 * np.log1p(2 * t * eigenvalues).sum()
                     - np.sum(t * shift2 / (1 + 2 * t * eigenvalues)))

    value, bound = laplace_root(log_laplace, first, third)
    return (scale * value, scale * bound) if error else scale * value


def gaussian_root_variance(covariance, mean=None, *, error: bool = False):
    """Var ||Z|| = E ||Z||² - (E ||Z||)²."""
    root, bound = gaussian_root(covariance, mean, error=True)
    energy = float(np.trace(covariance)) + (0.0 if mean is None else float(np.asarray(mean) @ np.asarray(mean)))
    value = energy - root * root
    return (value, 2 * abs(root) * bound + bound * bound) if error else value
