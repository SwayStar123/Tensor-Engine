"""Shared Gaussian quadrature nodes and probability weights."""


def normal_nodes(count: int):
    """Probabilists' Gauss-Hermite nodes for a standard normal expectation."""
    import numpy as np

    nodes, weights = np.polynomial.hermite_e.hermegauss(count)
    return nodes, weights / weights.sum()
