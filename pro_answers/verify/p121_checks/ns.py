"""Newton-Schulz-5 (the executed quintic), its matrix iteration, and the exact partial divergence of the normalised map
(Daleckii-Krein with composed divided differences, answer eq. (32), (37), (38)). Independent of tensor_engine."""
import numpy as np

A, B, C = 3.4445, -4.7750, 2.0315
EPS = 1e-7


def q(t):
    return A * t + B * t ** 3 + C * t ** 5


def dq(t):
    return A + 3 * B * t ** 2 + 5 * C * t ** 4


def p(t, steps=5):
    for _ in range(steps):
        t = q(t)
    return t


def dp(t, steps=5):
    d = np.ones_like(t)
    for _ in range(steps):
        d = d * dq(t)
        t = q(t)
    return d


def qdd(x, y):
    """q[x, y] = (q(x) - q(y)) / (x - y), no subtraction."""
    return A + B * (x * x + x * y + y * y) + C * (x ** 4 + x ** 3 * y + x * x * y * y + x * y ** 3 + y ** 4)


def pdd(x, y, steps=5):
    out = np.ones(np.broadcast(x, y).shape)
    for _ in range(steps):
        out = out * qdd(x, y)
        x, y = q(x), q(y)
    return out


def ns_matrix(g, steps=5, eps=EPS):
    """The executed iteration on a matrix (float64), normalised by ||G||_F + eps."""
    x = g / (np.linalg.norm(g) + eps)
    for _ in range(steps):
        a = x @ x.T
        x = A * x + (B * a + C * a @ a) @ x
    return x


def divergence_coeffs(s, m, n, f=p, df=dp, fdd=pdd, normalised=True):
    """Batched c (..., n) of D = V diag(c) V^T for F(G) = U f(S/||G||) V^T (normalised) or U f(S) V^T, for G of shape
    m x n with singular values s (..., r), r = min(m, n), all positive (full rank). Units: per unit s."""
    r = s.shape[-1]
    norm = np.linalg.norm(s, axis=-1, keepdims=True) if normalised else np.ones(s.shape[:-1] + (1,))
    t = s / norm
    ft, dft = f(t), df(t)
    tk, tl = t[..., :, None], t[..., None, :]
    # (t_l f_l - t_k f_k) / (t_l^2 - t_k^2) = (t_l f[t_l, t_k] + f_k) / (t_l + t_k), symmetrised
    dd = fdd(tl, tk)
    term = ((tl * dd + ft[..., :, None]) + (tk * dd + ft[..., None, :])) / (2 * (tl + tk))
    eye = np.eye(r, dtype=bool)
    off = np.where(eye, 0.0, term).sum(-1)
    ck = dft + off + (m - r) * ft / t
    if normalised:
        ck = ck - t ** 2 * dft
    c = np.zeros(s.shape[:-1] + (n,))
    c[..., :r] = ck
    if n > r:
        c[..., r:] = (ft / t).sum(-1, keepdims=True)
    return c / norm


def divergence(g, **kw):
    m, n = g.shape
    _, s, vt = np.linalg.svd(g, full_matrices=True)
    c = divergence_coeffs(s[None, :min(m, n)], m, n, **kw)[0]
    return vt.T @ np.diag(c) @ vt


def divergence_fd(g, h=1e-6, fn=ns_matrix):
    m, n = g.shape
    d = np.zeros((n, n))
    for i in range(m):
        for l in range(n):
            e = np.zeros_like(g)
            e[i, l] = h
            d[:, l] += (fn(g + e)[i, :] - fn(g - e)[i, :]) / (2 * h)
    return d
