"""Shared Gaussian quadrature: Gauss-Hermite nodes and scrambled-Sobol standard normals."""
import math


def normal_nodes(count: int):
    """Return standard-normal quadrature nodes and weights."""
    import numpy as np

    nodes, weights = np.polynomial.hermite_e.hermegauss(count)
    return nodes, weights / weights.sum()


def normal_stream(dim: int, seed: int):
    """A scrambled Sobol sequence in ``dim`` dimensions (scrambling ``seed``) mapped to independent standard normals by
    the inverse CDF: ``draw(count)`` returns its next ``count`` points, a float64 torch tensor of shape (count, dim)."""
    import torch

    sobol = torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed)
    return lambda count: math.sqrt(2.0) * torch.erfinv(2.0 * sobol.draw(count, dtype=torch.float64) - 1.0)


def scrambled_normals(dim: int, count: int, seed: int):
    """The first ``count`` points of `normal_stream`."""
    return normal_stream(dim, seed)(count)
