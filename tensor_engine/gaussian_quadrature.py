"""Shared Gaussian quadrature nodes and probability weights."""


def normal_nodes(count: int):
    """Return standard-normal quadrature nodes and weights."""
    import numpy as np

    nodes, weights = np.polynomial.hermite_e.hermegauss(count)
    return nodes, weights / weights.sum()
