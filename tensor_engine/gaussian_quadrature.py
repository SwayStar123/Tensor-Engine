"""Shared Gaussian quadrature: Gauss-Hermite nodes and scrambled-Sobol standard normals."""
import math


def normal_nodes(count: int):
    """Return standard-normal quadrature nodes and weights."""
    import numpy as np

    nodes, weights = np.polynomial.hermite_e.hermegauss(count)
    return nodes, weights / weights.sum()


def discrete_nodes(points, probabilities, count: int):
    """Gauss nodes and probability weights of ``count`` points for a discrete law (Stieltjes' recurrence on the
    measure, then Golub-Welsch): exact on polynomials of degree < 2 count against it."""
    import numpy as np

    a, b = np.zeros(count), np.zeros(count)
    previous, current = np.zeros_like(points), np.ones_like(points)
    for i in range(count):
        a[i] = probabilities @ (points * current ** 2)
        following = (points - a[i]) * current - (b[i] if i else 0.0) * previous
        if i + 1 < count:
            b[i + 1] = np.sqrt(probabilities @ following ** 2)
            previous, current = current, following / b[i + 1]
    nodes, vectors = np.linalg.eigh(np.diag(a) + np.diag(b[1:], 1) + np.diag(b[1:], -1))
    return nodes, vectors[0] ** 2


def normal_stream(dim: int, seed: int):
    """A scrambled Sobol sequence in ``dim`` dimensions (scrambling ``seed``) mapped to independent standard normals by
    the inverse CDF: ``draw(count)`` returns its next ``count`` points, a float64 torch tensor of shape (count, dim)."""
    import torch

    sobol = torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed)
    return lambda count: math.sqrt(2.0) * torch.erfinv(2.0 * sobol.draw(count, dtype=torch.float64) - 1.0)


def scrambled_normals(dim: int, count: int, seed: int):
    """The first ``count`` points of `normal_stream`."""
    return normal_stream(dim, seed)(count)
