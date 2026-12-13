"""Gaussian quadrature references and certified engine reads."""
import math

import numpy as np

from tensor_engine.gaussian_quadrature import normal_nodes


def normal_grid(nodes, dims):
    """The tensor grid of `normal_nodes(nodes)` in `dims` dimensions: points (nodes**dims, dims) and weights
    (nodes**dims,), E f(Z) = sum w f(points), Z ~ N(0, I_dims)."""
    z, w = normal_nodes(nodes)
    index = np.meshgrid(*([np.arange(nodes)] * dims), indexing="ij")
    points = np.stack([z[i].flatten() for i in index], axis=1)
    weights = np.ones(nodes ** dims)
    for i in index:
        weights = weights * w[i.flatten()]
    return points, weights


def gauss_avg(f, q, nodes=120):
    """E f(sqrt(q) Z), Z ~ N(0, 1), by Gauss-Hermite (probabilists') quadrature."""
    z, w = normal_nodes(nodes)
    return float(np.sum(w * f(math.sqrt(q) * z)))


def gauss_pair_avg(f, a, c, b, nodes=60):
    """E f(U, U'), (U, U') ~ N(0, [[a, c], [c, b]]), by 2-D Gauss-Hermite (Cholesky form: U = sqrt(a) Z0,
    U' = c/sqrt(a) Z0 + sqrt(b - c²/a) Z1)."""
    z, w = normal_nodes(nodes)
    z0, z1 = np.meshgrid(z, z, indexing="ij")
    w2 = np.outer(w, w)
    u = math.sqrt(max(a, 0.0)) * z0
    alpha = c / math.sqrt(a) if a > 1e-14 else 0.0
    u2 = alpha * z0 + math.sqrt(max(b - alpha ** 2, 0.0)) * z1
    return float(np.sum(w2 * f(u, u2)))


def certified_reads(monkeypatch):
    """Record the core's enclosures in request order, before midpoint and scale conversion."""
    from tensor_engine import gauss_quad
    request = gauss_quad.expectations
    bounds = []

    def record(*args, **kwargs):
        result = request(*args, **kwargs)
        bounds.extend(result)
        return result

    monkeypatch.setattr(gauss_quad, "expectations", record)
    return bounds
