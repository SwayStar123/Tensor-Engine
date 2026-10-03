"""Gauss-Hermite quadrature for the Gaussian expectations the tests compute (probabilists' weight exp(-x²/2))."""
import math

import numpy as np


def normal_nodes(nodes):
    """Nodes z and probability weights w (sum 1) with E f(Z) = sum w f(z), Z ~ N(0, 1)."""
    z, w = np.polynomial.hermite_e.hermegauss(nodes)
    return z, w / w.sum()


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
    z, w = np.polynomial.hermite_e.hermegauss(nodes)
    return float(np.sum(w * f(math.sqrt(q) * z)) / math.sqrt(2 * math.pi))


def gauss_pair_avg(f, a, c, b, nodes=60):
    """E f(U, U'), (U, U') ~ N(0, [[a, c], [c, b]]), by 2-D Gauss-Hermite (Cholesky form: U = sqrt(a) Z0,
    U' = c/sqrt(a) Z0 + sqrt(b - c²/a) Z1)."""
    z, w = np.polynomial.hermite_e.hermegauss(nodes)
    z0, z1 = np.meshgrid(z, z, indexing="ij")
    w2 = np.outer(w, w) / (2 * math.pi)
    u = math.sqrt(max(a, 0.0)) * z0
    alpha = c / math.sqrt(a) if a > 1e-14 else 0.0
    u2 = alpha * z0 + math.sqrt(max(b - alpha ** 2, 0.0)) * z1
    return float(np.sum(w2 * f(u, u2)))
