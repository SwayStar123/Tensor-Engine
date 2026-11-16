"""Shared: full derivative D Phi_eps(G) on a batch by central differences of the executed map, in the row-major E_ij
basis, and ray averages E_w[D Phi_0(F w)] over the unit sphere of R^k."""
import numpy as np
from math import gamma, sqrt
from ns import phi


def dphi(g, eps=0.0, rel=1e-5, chunk=4096):
    """(N, d, d) with [:, :, j] = D Phi(g)[E_j]; g is (N, m, n)."""
    N, m, n = g.shape
    d = m * n
    E = np.eye(d).reshape(d, m, n)
    out = np.empty((N, d, d))
    h = rel * np.linalg.norm(g, axis=(1, 2))
    for s in range(0, N, max(1, chunk // d)):
        gb, hb = g[s:s + max(1, chunk // d)], h[s:s + max(1, chunk // d)]
        x = gb[:, None] + hb[:, None, None, None] * E[None]
        y = gb[:, None] - hb[:, None, None, None] * E[None]
        diff = (phi(x.reshape(-1, m, n), eps) - phi(y.reshape(-1, m, n), eps)).reshape(len(gb), d, d)
        out[s:s + len(gb)] = np.swapaxes(diff, 1, 2) / (2 * hb[:, None, None])
    return out


def e_k1(k):
    return 2 ** -0.5 * gamma((k - 1) / 2) / gamma(k / 2)


def ray_average(F, shape, W, rng, halves=False):
    """e_{k,1} E_w[D Phi_0(F w)] with W sphere samples (antithetic +-w is redundant: D Phi_0 is even)."""
    k = F.shape[1]
    w = rng.standard_normal((W, k))
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    D = dphi((w @ F.T).reshape(W, *shape))
    J = e_k1(k) * D.mean(0)
    if halves:
        return J, e_k1(k) * D[: W // 2].mean(0), e_k1(k) * D[W // 2:].mean(0)
    return J


def lmin(J):
    return np.linalg.eigvalsh((J + J.T) / 2)[0]
