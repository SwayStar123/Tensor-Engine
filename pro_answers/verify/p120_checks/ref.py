"""High-precision mpmath reference for E[q_1^l1..q_s^ls c^e] through the Laplace reduction (adaptive tanh-sinh,
breakpoints at the double-exponential cliff), plus direct references that do not use the reduction (n = 1 logistic,
n = 2 sech forms, small-n Monte Carlo elsewhere)."""
from functools import lru_cache

import mpmath as mp
import numpy as np
from scipy.special import logsumexp

mp.mp.dps = 30


@lru_cache(maxsize=None)
def G(a, u, sigma):
    """G_a(u) = E exp(a(u + sigma Z) - e^{u + sigma Z}) by adaptive quadrature in x = sigma Z on |x| <= 40 sigma; for
    a = 0 returns (G_0, H) with H = 1 - G_0 integrated directly (no cancellation). e^{-e^y} is set to 0 past y = 300
    (below e^{-10^130})."""
    u, sigma = mp.mpf(u), mp.mpf(sigma)
    norm = 1 / (sigma * mp.sqrt(2 * mp.pi))
    phi = lambda x: mp.exp(-(x / sigma) ** 2 / 2) * norm
    c = -u
    lim = 40 * sigma
    centre = min(a * sigma ** 2, mp.log(a) - u) if a else mp.mpf(0)    # the tilted Gaussian's bulk (cut by the cliff)
    near = [centre + j * sigma for j in range(-10, 11)] + [j * sigma for j in range(-10, 11)]
    pts = sorted(set(p for p in [c - 8, c, c + 4, mp.log(a) - u if a else c] + near if -lim < p < lim))
    pts = [-lim] + pts + [lim]
    if a:
        f = lambda x: mp.exp(a * (u + x) - mp.exp(u + x)) * phi(x) if u + x < 300 else mp.mpf(0)
        return mp.quad(f, pts)
    f = lambda x: -mp.expm1(-mp.exp(u + x)) * phi(x) if u + x < 300 else phi(x)
    h = mp.quad(f, pts)
    if h > 0.5:     # G_0 small: integrate it directly too
        g = lambda x: mp.exp(-mp.exp(u + x)) * phi(x) if u + x < 300 else mp.mpf(0)
        return mp.quad(g, pts), h
    return 1 - h, h


def _log_w64(u, n, D, sigma, parts, e):
    """float64 log of the outer integrand on a fine inner lattice: only to locate the support."""
    z = np.arange(-40, 40, 0.05 / max(sigma, 1))
    lw = -z * z / 2
    lw -= logsumexp(lw)
    x = u[:, None] + sigma * z[None, :]
    ex = np.exp(np.minimum(x, 700))
    h = np.exp(logsumexp(lw[None, :] + np.log(-np.expm1(-ex) + 1e-300), axis=1))
    out = e * u - np.exp(np.minimum(u, 700)) * D + (n - len(parts)) * np.log1p(-np.minimum(h, 1 - 1e-16))
    for a in parts:
        out += logsumexp(lw[None, :] + a * x - ex, axis=1)
    return out


def support(n, D, sigma, parts, e, drop=130.0):
    u = np.arange(-np.log(n) - 20 * sigma - 80, 20 * sigma + 40, 0.25)
    lw = np.concatenate([_log_w64(c, n, D, sigma, parts, e) for c in np.array_split(u, max(1, len(u) // 64))])
    keep = u[lw > lw.max() - drop]
    return float(keep.min()) - 1, float(keep.max()) + 1


def _log_g0(g0, h):
    return mp.log1p(-h) if h <= 0.5 else mp.log(g0)


def _node(args):
    u, sigma, parts = args
    return u, G(0, u, sigma), [G(a, u, sigma) for a in sorted(set(parts))]


def moment(n, C, B, sigma, parts, e, h=0.125, workers=4):
    """Gamma(m)^-1 int e^{e u - e^u D} prod G_l(u) G_0(u)^{n-s} du (eq. 2): outer trapezoid in u with step h on the
    located support (the outer integrand is analytic on |Im u| < pi/2 with relative strip bound cos^-m, so h = 1/8
    gives relative error <= 2 cos(1.2)^-m / (e^{2 pi 1.2 / h} - 1) < 1e-29), each G_a by adaptive mpmath quadrature."""
    from multiprocessing import Pool
    D = mp.mpf(C) + mp.mpf(B)
    m = sum(parts) + e
    s = len(parts)
    lo, hi = support(n, float(D), float(sigma), parts, e)
    nodes = [lo + i * h for i in range(int((hi - lo) / h) + 1)]
    with Pool(workers) as pool:
        rows = pool.map(_node, [(u, sigma, tuple(parts)) for u in nodes], chunksize=8)
    total = mp.mpf(0)
    for u, hh, gs in rows:
        g = dict(zip(sorted(set(parts)), gs))
        val = mp.exp(e * mp.mpf(u) - mp.exp(mp.mpf(u)) * D + (n - s) * _log_g0(*hh))
        for l in parts:
            val *= g[l]
        total += val
    return total * h / mp.gamma(m)


def one_key(D, sigma, L, e):
    """n = 1 directly (eq. 50): D^-e E[Q^L (1-Q)^e], Q = logistic(sigma Z - log D)."""
    D, sigma = mp.mpf(D), mp.mpf(sigma)
    f = lambda z: (1 / (1 + mp.exp(-(sigma * z - mp.log(D))))) ** L * (1 / (1 + mp.exp(sigma * z - mp.log(D)))) ** e \
        * mp.exp(-z * z / 2) / mp.sqrt(2 * mp.pi)
    z0 = mp.log(D) / sigma
    return D ** -e * mp.quad(f, [-mp.inf, z0 - 1 / sigma, z0, z0 + 1 / sigma, mp.inf])


def sech_moment(sigma, k, scale):
    """E sech^{2k}(sigma Z / scale) directly."""
    sigma = mp.mpf(sigma)
    f = lambda z: mp.sech(sigma * z / scale) ** (2 * k) * mp.exp(-z * z / 2) / mp.sqrt(2 * mp.pi)
    return mp.quad(f, [-mp.inf, -1 / sigma, 0, 1 / sigma, mp.inf])


def _node_all(args):
    u, sigma, degree = args
    return u, G(0, u, sigma), [G(a, u, sigma) for a in range(1, degree + 1)]


def moments(n, C, B, sigma, keys, h=0.125, workers=4):
    """{(parts, e): moment} for one row, sharing the G_a evaluations; support = union over ``keys``."""
    from multiprocessing import Pool
    D = mp.mpf(C) + mp.mpf(B)
    spans = [support(n, float(D), float(sigma), p, e) for p, e in keys]
    lo, hi = min(s[0] for s in spans), max(s[1] for s in spans)
    degree = max((max(p) if p else 0) for p, _ in keys)
    nodes = [lo + i * h for i in range(int((hi - lo) / h) + 1)]
    with Pool(workers) as pool:
        rows = pool.map(_node_all, [(u, sigma, degree) for u in nodes], chunksize=8)
    out = {}
    for parts, e in keys:
        m, s = sum(parts) + e, len(parts)
        total = mp.mpf(0)
        for u, hh, gs in rows:
            val = mp.exp(e * mp.mpf(u) - mp.exp(mp.mpf(u)) * D + (n - s) * _log_g0(*hh))
            for l in parts:
                val *= gs[l - 1]
            total += val
        out[parts, e] = total * h / mp.gamma(m)
    return out
