"""Shared Gaussian quadrature nodes and probability weights."""


def normal_nodes(count: int):
    """Return standard-normal quadrature nodes and weights."""
    import numpy as np

    nodes, weights = np.polynomial.hermite_e.hermegauss(count)
    return nodes, weights / weights.sum()


def gamma_nodes(count: int, shape: float):
    """Gauss nodes and probability weights of Gamma(shape, 1), from the generalised Laguerre Jacobi matrix (Golub-Welsch:
    stable at large shapes, where the weights' closed form overflows)."""
    import numpy as np

    i = np.arange(1, count)
    off = np.sqrt(i * (i + shape - 1))
    nodes, vectors = np.linalg.eigh(np.diag(2 * np.arange(count) + shape) + np.diag(off, 1) + np.diag(off, -1))
    return nodes, vectors[0] ** 2
