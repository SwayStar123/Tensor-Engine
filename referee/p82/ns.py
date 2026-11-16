"""Shared numerics for the P82 referee checks: the executed quintic, batched, in float64 (numpy only)."""
import numpy as np

A, B, C = 3.4445, -4.7750, 2.0315
K = 5
C0, Q0, T0 = 17 / 25, 121 / 100, 1 / 500


def p(t):
    return A * t + B * t ** 3 + C * t ** 5


def q(t):
    for _ in range(K):
        t = p(t)
    return t


def dq(t):
    """q'(t) by the chain rule."""
    d = np.ones_like(t)
    for _ in range(K):
        d = d * (A + 3 * B * t ** 2 + 5 * C * t ** 4)
        t = p(t)
    return d


def phi(g, eps=0.0):
    """The executed map on a batch (N, m, n): X0 = G / (|G|_F + eps), K quintic steps on the short side."""
    tr = g.shape[-2] > g.shape[-1]
    x = np.swapaxes(g, -1, -2) if tr else g
    x = x / (np.linalg.norm(x, axis=(-2, -1), keepdims=True) + eps)
    for _ in range(K):
        s = x @ np.swapaxes(x, -1, -2)
        x = A * x + (B * s + C * s @ s) @ x
    return np.swapaxes(x, -1, -2) if tr else x


def stein_j(sigma_half, shape, n, eps=0.0, rng=None, chunk=20000):
    """Monte Carlo J = E[vec Phi(G) (Sigma^-1 vec G)^T] for vec G = sigma_half w (row-major), Sigma = S S^T, S
    invertible; returns (sym J mean, per-entry SE matrix)."""
    rng = rng or np.random.default_rng(0)
    d = sigma_half.shape[0]
    inv = np.linalg.inv(sigma_half)
    tot = np.zeros((d, d))
    tot2 = np.zeros((d, d))
    done = 0
    while done < n:
        k = min(chunk, n - done)
        w = rng.standard_normal((k, d))
        g = w @ sigma_half.T
        f = phi(g.reshape(k, *shape), eps).reshape(k, d)
        score = w @ inv            # Sigma^-1 g = S^-T w
        prod = f[:, :, None] * score[:, None, :]
        tot += prod.sum(0)
        tot2 += (prod ** 2).sum(0)
        done += k
    mean = tot / n
    se = np.sqrt(np.maximum(tot2 / n - mean ** 2, 0) / n)
    return (mean + mean.T) / 2, se
