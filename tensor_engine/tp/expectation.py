"""Gaussian expectations with rigorous error bounds.

* `isserlis`: exact, the sum over pairings of covariance products.
* Every quadrature is the trapezoid rule on the line, bounded by Trefethen & Weideman 2014, Thm 5.1:
  |Q_h - I| <= 2M / (e^{2 pi b / h} - 1) for g analytic on |Im| < b with int |g(x + iy)| dx <= M there.
* `trapezoid`: product rule in whitened coordinates Z (G = L Z, L L^T = cov, any rank); Q - I telescopes into
  sum_j Q_1..Q_{j-1} (Q_j - I_j) I_{j+1}..I_k, term j bounded per node of its outer sums. M is closed form:
  |e^{-(x+iy)^2/2}| = e^{y^2/2} e^{-x^2/2} times the factors' polynomial envelope in |x_k| + |y_k|, whose moments
  are E(|Z| + b)^p. Outer node sums of f = |x|^p phi (unimodal) are <= E|Z|^p + h (f(0) + 4 sup f); the nodes
  past T >= sqrt(p) (f decreasing) sum to <= 2 int_T^inf f, an incomplete Gaussian moment.
* `damped_derivative_mean`, `inverse_sqrt_mean`, `sign_gain`: integrals over (0, inf) mapped by s = e^u to the
  line, M from an explicit bound on |g| in the strip, discarded nodes by monotone envelopes summed as geometric
  series.
* Rounding: every bound adds (16 + log2 nodes) eps sum |terms|, covering float64 weights, products and numpy's
  pairwise sum when the callables are accurate to a few ulp (not checked).
"""
from __future__ import annotations

import math
from functools import lru_cache, wraps

import numpy as np
from scipy.special import erfc, gammaln

from ..errors import KernelRefused

_PHI0 = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT_PI = math.sqrt(math.pi)


def _pairings(idx):
    if not idx:
        yield ()
        return
    for i in range(1, len(idx)):
        for rest in _pairings(idx[1:i] + idx[i + 1:]):
            yield ((idx[0], idx[i]),) + rest


def isserlis(cov: np.ndarray) -> np.ndarray:
    """E[prod_k G_k] for G ~ N(0, cov), batched over cov's leading axes (0 for odd k)."""
    cov = np.asarray(cov, dtype=float)
    out = np.zeros(cov.shape[:-2])
    for pairing in _pairings(tuple(range(cov.shape[-1]))):
        out = out + math.prod((cov[..., i, j] for i, j in pairing), start=np.ones(cov.shape[:-2]))
    return out


def _abs_moments(n):
    """E|Z|^p for p = 0..n."""
    p = np.arange(n + 1)
    return np.exp(p / 2 * math.log(2.0) + gammaln((p + 1) / 2)) / _SQRT_PI


def _shifted_moments(n, b):
    """E(|Z| + b)^p for p = 0..n, batched over b."""
    e = _abs_moments(n)
    return np.stack([sum(math.comb(p, i) * b ** (p - i) * e[i] for i in range(p + 1)) for p in range(n + 1)], -1)


def _upper_moments(n, t):
    """int_t^inf x^p phi(x) dx for p = 0..n (J_p = t^{p-1} phi(t) + (p - 1) J_{p-2})."""
    phi = _PHI0 * math.exp(-t * t / 2)
    out = [0.5 * erfc(t / math.sqrt(2.0)), phi]
    for p in range(2, n + 1):
        out.append(t ** (p - 1) * phi + (p - 1) * out[p - 2])
    return np.array(out[:n + 1])


def _contract(c, vecs):
    """sum over exponents p of c[..., p_1, .., p_k] prod_j vecs[j][..., p_j]."""
    for r, v in zip(range(len(vecs), 0, -1), reversed(vecs)):
        c = (c * np.expand_dims(v, tuple(range(-r, -1)))).sum(-1)
    return c


def _sum(terms, axes):
    """(sum of ``terms`` over ``axes``, bound on its float64 rounding)."""
    count = math.prod(terms.shape[a] for a in axes)
    return terms.sum(axes), (16 + math.log2(count)) * np.finfo(float).eps * np.abs(terms).sum(axes)


def _whiten(cov):
    """L with L L^T = cov (eigen-factor, any rank)."""
    lam, u = np.linalg.eigh(cov)
    return u * np.sqrt(np.clip(lam, 0.0, None))[..., None, :]


def trapezoid(factors, cov, tol=1e-12):
    """(E[prod_j f_j(G_j)], bound on its error) for G ~ N(0, cov); ``factors[j] = (f_j, (a_j, (c0_j, c1_j)))``:
    f_j analytic on |Im w| < a_j with |f_j(w)| <= c0_j + c1_j |w|. The bound is <= tol * the envelope's E."""
    cov = np.asarray(cov, dtype=float)
    k = cov.shape[-1]
    if len(factors) != k:
        raise ValueError(f"{len(factors)} factors for a {k}-dimensional Gaussian")
    lmat = _whiten(cov)
    absl = np.abs(lmat)
    a, c0, c1 = (np.array(v, dtype=float) for v in zip(*((s[0], *s[1]) for _, s in factors)))
    poly_axes = tuple(range(-k, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        strip = np.where(absl.sum(-1) > 0, a / absl.sum(-1), np.inf).min(-1)
    # |F| <= prod_j (c0_j + c1_j sum_i |L_ji| r_i), r_i = |x_i| + |y_i|, as coefficients of prod_i r_i^{p_i}
    env = np.zeros(cov.shape[:-2] + (k + 1,) * k)
    env[(...,) + (0,) * k] = 1.0
    for j in range(k):
        env = c0[j] * env + sum(c1[j] * np.expand_dims(absl[..., j, i], poly_axes)
                                * np.roll(env, 1, axis=env.ndim - k + i) for i in range(k))
    mom = _abs_moments(k)
    p = np.arange(k + 1)
    peak = _PHI0 * np.where(p > 0, (p / math.e) ** (p / 2), 1.0)
    scale = _contract(env, [mom] * k)

    def node_sums(h):
        return mom + h * (np.where(p == 0, _PHI0, 0.0) + 4 * peak)

    def disc(h):
        b = np.minimum(strip, 2 * math.pi / h)
        terms = sum(_contract(env, [node_sums(h)] * j + [_shifted_moments(k, b)] + [mom] * (k - j - 1))
                    for j in range(k))
        return 2 * np.exp(b * b / 2 - 2 * math.pi * b / h) / -np.expm1(-2 * math.pi * b / h) * terms

    def tails(h, n):
        out = 2 * _upper_moments(k, n * h)
        return sum(_contract(env, [node_sums(h)] * j + [out] + [node_sums(h)] * (k - j - 1)) for j in range(k))

    h = 1.0
    while np.any(disc(h) > tol * scale / 2):
        h *= 0.8
        if h < 1e-4:
            raise KernelRefused(f"trapezoid over a {k}-dimensional Gaussian: the factors' analyticity strip is too "
                                "narrow for this covariance (step below 1e-4)")
    n = math.ceil(max(math.sqrt(k), 3.0) / h)
    while np.any(tails(h, n) > tol * scale / 2):
        n = math.ceil(1.25 * n)
    x = h * np.arange(-n, n + 1)
    grids = np.meshgrid(*[x] * k, indexing="ij")
    integrand = np.prod(np.meshgrid(*[h * _PHI0 * np.exp(-x * x / 2)] * k, indexing="ij"), axis=0)
    for j, (f, _) in enumerate(factors):
        integrand = integrand * f(sum(np.expand_dims(lmat[..., j, i], poly_axes) * grids[i] for i in range(k)))
    value, rounding = _sum(integrand, poly_axes)
    return value, disc(h) + tails(h, n) + rounding


def _line(g, c, bound, strip, left, right, tol):
    """h sum_n g(c + n h) and its error: discretisation <= tol * bound / 2 by the choice of h, plus the
    ``left`` / ``right`` bounds on the discarded nodes beyond a cut."""
    h = 2 * math.pi * strip / math.log1p(4 / tol)
    n = 8

    def tails(n):
        return left(c - (n + 1) * h, h) + right(c + (n + 1) * h, h)

    while np.any(tails(n) > tol * bound / 2):
        n *= 2
    value, rounding = _sum(h * g(c[..., None] + h * np.arange(-n, n + 1)), (-1,))
    return value, 2 * bound / np.expm1(2 * math.pi * strip / h) + tails(n) + rounding


def damped_derivative_mean(v, eps, tol=1e-12):
    """(E[psi'(sqrt(v) Z)], error bound) for psi(g) = g / (|g| + eps), batched.

    With e = eps / sqrt(v), it is K(e) / sqrt(v), K(e) = int 2 x e / (x + e)^2 phi(x) du at x = e^u. On |Im u| <= pi/8:
    |e^{u+iy} + e|^2 >= (x + e)^2 (1 + cos y) / 2 and |phi(e^{u+iy})| <= phi(x sqrt(cos pi/4)), so
    M = 2 / (1 + cos pi/8) K(e sqrt(cos pi/4)) with K(e') <= min(2 phi(0), 1/e'). Discarded nodes: the integrand
    is <= 2 phi(0) x / e and <= 2 e phi(x) / x."""
    v, eps = np.broadcast_arrays(np.asarray(v, dtype=float), np.asarray(eps, dtype=float))
    general = (v > 0) & (eps > 0)
    s = np.sqrt(np.where(general, v, 1.0))
    e = np.where(general, eps / s, 1.0)

    def g(u):
        x = np.exp(u)
        return 2 * x * e[..., None] / (x + e[..., None]) ** 2 * _PHI0 * np.exp(-x * x / 2)

    bound = 2 / (1 + math.cos(math.pi / 8)) * np.minimum(2 * _PHI0, 1 / (e * math.sqrt(math.cos(math.pi / 4))))
    k, err = _line(g, np.log(np.minimum(e, 1.0)), bound, math.pi / 8,
                   lambda u, h: 2 * _PHI0 / e * h * np.exp(u) / -np.expm1(-h),
                   lambda u, h: 2 * e * _PHI0 * np.exp(-np.exp(2 * u) / 2) * h * np.exp(-u) / -np.expm1(-h), tol)
    with np.errstate(divide="ignore"):
        degenerate = np.where(eps > 0, 1 / eps, math.sqrt(2 / math.pi) / np.sqrt(v))  # eps = 0: psi' = 2 delta
    return np.where(general, k / s, degenerate), np.where(general, err / s, 0.0)


class _Value:
    """An array hashed and compared by value: a memo key."""

    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)
        self.key = (self.a.shape, self.a.tobytes())

    def __hash__(self):
        return hash(self.key)

    def __eq__(self, other):
        return self.key == other.key


def _by_value(fn):
    """``fn`` of arrays (and a float tolerance) memoised by their values (one law read by many held-out seeds: the
    kernel's b, `tp.kernel._tangents`); its results read only."""
    cached = lru_cache(maxsize=256)(lambda *keys: fn(*(k.a if isinstance(k, _Value) else k for k in keys)))

    @wraps(fn)
    def memoised(*args):
        return cached(*(a if isinstance(a, float) else _Value(a) for a in args))
    return memoised


def _envelope(lam, mu):
    """(log K, m) of the tightest envelope w <= K s^-m from a subset of w's factors: the j largest lam (each
    (2 lam s^2)^{-1/2}) and mu's (2 mu s^2)^{-1} or not, m = j + 2 [mu kept] >= 2, minimising I's bound
    K^{1/m} m / (m - 1). Dropped factors are <= 1 on the line and, for |Im u| <= pi/4 (Re 2 lam w^2 >= 0), on the
    strip."""
    top = -np.sort(-lam, axis=-1)
    logs = np.concatenate([np.zeros(lam.shape[:-1] + (1,)),
                           np.cumsum(-0.5 * np.log(2 * np.where(top > 0, top, 0.5)), -1)], -1)[..., None, :]
    j = np.arange(lam.shape[-1] + 1)
    usable = j <= (lam > 0).sum(-1)[..., None, None]
    best = None
    for kept in (0, 1):
        m = np.broadcast_to(j + 2 * kept, logs.shape[:-2] + (mu.shape[-1], len(j))).astype(float)
        log_k = np.broadcast_to(logs - kept * np.log(2 * np.where(mu > 0, mu, 0.5))[..., None], m.shape)
        ok = usable & (m >= 2) & ((mu > 0)[..., None] | (kept == 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.where(ok, log_k / m + np.log(m / (m - 1)), np.inf)
        pick = score.argmin(-1)[..., None]
        found = tuple(np.take_along_axis(x, pick, -1)[..., 0] for x in (score, log_k, m))
        best = found if best is None else tuple(np.where(found[0] < best[0], f, b) for f, b in zip(found, best))
    return best[1], best[2]


@_by_value
def _mixture(lam, mu, tol):
    """(int_0^inf prod_j (1 + 2 s^2 lam_j)^{-1/2} (1 + 2 s^2 mu)^{-1} ds, error) for lam (..., k), mu (..., q).

    With `_envelope`'s w <= min(1, K s^-m), m >= 2, I <= K^{1/m} m / (m - 1). On |Im u| <= pi/4,
    |1 + 2 lam e^{2(u+iy)}| >= (1 + 2 lam e^{2u}) / sqrt 2 for the kept factors, the rest <= 1, so
    M = 2^{m/4} K^{1/m} m / (m - 1). Discarded nodes: e^u w(e^u) <= e^u and <= K e^{(1-m) u}."""
    log_k, m = _envelope(lam, mu)
    c = log_k / m

    def g(u):
        s2 = np.exp(2 * u)
        return np.exp(u - 0.5 * np.log1p(2 * s2[..., None] * lam[..., None, None, :]).sum(-1)
                      - np.log1p(2 * s2 * mu[..., None]))

    return _line(g, c, 2 ** (m / 4) * np.exp(c) * m / (m - 1), math.pi / 4,
                 lambda u, h: h * np.exp(u) / -np.expm1(-h),
                 lambda u, h: h * np.exp(log_k + (1 - m) * u) / -np.expm1(-(m - 1) * h), tol)


@_by_value
def _whitened(B, Pi, B_err, Pi_err):
    """(lam, band, R): g = R z' with z' ~ N(0, I), g^T B g = sum_i lam_i z'_i^2 (lam clipped at 0), each true eigenvalue
    within ``band`` of lam (Weyl). M = L^T B L shares its eigenvalues with B^(1/2) Pi B^(1/2), so B's and Pi's entry
    errors move them by <= tr Pi |dB|_F + |B|_F |dPi|_F + |dB|_F |dPi|_F; whitening, forming M and eigh add
    (16 + 2k) eps tr Pi |B|_F (rounding: estimate, not derived). A Gram B negative beyond the band is refused."""
    B, Pi = np.asarray(B, dtype=float), np.asarray(Pi, dtype=float)
    k = B.shape[-1]
    lmat = _whiten(Pi)
    lam, q = np.linalg.eigh(np.swapaxes(lmat, -1, -2) @ B @ lmat)
    norm_b, norm_db, norm_dpi = (np.linalg.norm(np.broadcast_to(x, B.shape), axis=(-2, -1))
                                 for x in (B, B_err, Pi_err))
    trace = np.abs(np.trace(Pi, axis1=-2, axis2=-1))
    band = (trace * norm_db + norm_b * norm_dpi + norm_db * norm_dpi
            + (16 + 2 * k) * np.finfo(float).eps * trace * norm_b)[..., None]
    if np.any(lam < -band):
        raise KernelRefused(f"a Gram B negative on Pi's range (eigenvalue {lam.min():.3g}) beyond its error band "
                            f"{band.max():.3g}: B's entries' error is not resolved")
    return np.maximum(lam, 0.0), band, lmat @ q


def _resolved(B, Pi, B_err, Pi_err, what):
    """`_whitened`, refused unless >= 2 eigenvalues exceed their band: E[(g^T B g)^(-1/2)] is infinite at rank < 2
    (E|w.g|^{-1} diverges), and an eigenvalue within its band may be 0. For a rank-1 B, ``what``'s value is finite only
    when g^T A g has exactly no weight on B's null space, which a band > 0 does not resolve either."""
    lam, band, r = _whitened(B, Pi, B_err, Pi_err)
    if np.any((lam > band).sum(-1) < 2):
        raise KernelRefused(f"{what}: g^T B g has rank < 2 or an eigenvalue within its error band "
                            f"{band.max():.3g} decides it (E|w.g|^{{-1}} diverges at rank 1)")
    return lam, band, r


def _bracketed(lam, band, mu, tol):
    """`_mixture` at lam (``mu(lam)`` its mu), its error the distance to the ends of the bracket [I(lam + band),
    I(lam - band)] widened by their quadrature errors (each integral decreases in every lam and mu)."""
    value, _ = _mixture(lam, mu(lam), tol)
    high, high_error = _mixture(lam + band, mu(lam + band), tol)
    top, top_error = _mixture(np.maximum(lam - band, 0.0), mu(np.maximum(lam - band, 0.0)), tol)
    return value, np.maximum(top + top_error - value, value - high + high_error)


def inverse_sqrt_mean(B, Pi, B_err, Pi_err, tol=1e-12):
    """(E[(g^T B g)^{-1/2}], error bound) for g ~ N(0, Pi), B and Pi within entrywise ``B_err``, ``Pi_err``:
    (2 / sqrt pi) int_0^inf prod (1 + 2 s^2 lam)^{-1/2} ds."""
    lam, band, _ = _resolved(B, Pi, B_err, Pi_err, "E[(g^T B g)^{-1/2}]")
    value, error = _bracketed(lam, band, lambda x: np.zeros(x.shape[:-1] + (1,)), tol)
    return 2 / _SQRT_PI * value[..., 0], 2 / _SQRT_PI * error[..., 0]


def _rotation(a_hat, lam, band, r, B, B_err, Pi_err, tol):
    """Bound on the change of `sign_gain`'s integral as B's eigenbasis rotates, (2 / sqrt pi) int P tr(A^ D) ds with
    P = prod_k (1 + 2 s^2 lam_k)^(-1/2), D = (I + 2 s^2 M)^(-1) diagonal in R's basis. B's whitened error
    E = R^T dB R, |E_ij| <= (|R|^T |dB| |R|)_ij plus Pi's part of the band (|B|_F |dPi|_F + |dB|_F |dPi|_F), moves it at
    first order by sum_(i != j) A^_ij E_ij c_ij, c_ij = int P 2 s^2 d_i d_j ds, d_i = (1 + 2 s^2 lam_i)^(-1); c_ij
    decreases in every lam, so it is taken at lam - band; with mu = lam_j the larger, 2 s^2 d_j = (1 - d_j) / mu:
    c_ij = (int P d_i - int P d_i d_j) / mu. A pair both within the band (mu = 0: c_ij may be infinite) is bounded at
    zero order instead: D stays a contraction, so its new off-diagonal |D_ij| <= 1, giving |A^_ij| int P ds."""
    k = lam.shape[-1]
    i, j = np.triu_indices(k, 1)
    absr = np.abs(r)
    norm_b, norm_db, norm_dpi = (np.linalg.norm(np.broadcast_to(x, B.shape), axis=(-2, -1)) for x in (B, B_err, Pi_err))
    entries = (np.swapaxes(absr, -1, -2) @ np.abs(np.broadcast_to(B_err, B.shape)) @ absr
               + (norm_b * norm_dpi + norm_db * norm_dpi)[..., None, None])
    coupling = np.abs(a_hat[..., i, j]) + np.abs(a_hat[..., j, i])
    weight = np.abs(a_hat[..., i, j]) * entries[..., i, j] + np.abs(a_hat[..., j, i]) * entries[..., j, i]
    lo = np.maximum(lam - band, 0.0)
    small, big = np.minimum(lo[..., i], lo[..., j]), np.maximum(lo[..., i], lo[..., j])
    pairs = np.broadcast_to(lo[..., None, :], lo.shape[:-1] + (len(i), k))
    single, single_error = _mixture(lo, small, tol)
    double, double_error = _mixture(np.concatenate([pairs, small[..., None], small[..., None]], -1), big[..., None],
                                    tol)
    whole, whole_error = _mixture(lo, np.zeros(lo.shape[:-1] + (1,)), tol)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(big > 0, (single - double[..., 0] + single_error + double_error[..., 0]) / big, 0.0)
    within = np.where((big == 0) & (weight > 0), coupling, 0.0)
    return (weight * c).sum(-1) + within.sum(-1) * (whole + whole_error)[..., 0]


def sign_gain(A, B, Pi, B_err, Pi_err, tol=1e-12):
    """(E[(g^T A g) (g^T B g)^{-1/2}], error bound) for g ~ N(0, Pi), B and Pi within entrywise ``B_err``,
    ``Pi_err``: with A^ = R^T A R in B's whitened eigenbasis, (2 / sqrt pi) sum_i A^_ii int_0^inf
    prod_j (1 + 2 s^2 lam_j)^{-1/2} (1 + 2 s^2 lam_i)^{-1} ds. The eigenvalues' band enters the error, and the
    eigenbasis's rotation at first order in it (zero order within the band, `_rotation`); higher orders are dropped
    (`KERNEL_FIRST_ORDER_ERROR`).
    Pi's error also moves A^, which is not bounded here (`limits._sign` adds it as an estimate)."""
    lam, band, r = _resolved(B, Pi, B_err, Pi_err, "E[(g^T A g)(g^T B g)^{-1/2}]")
    a_hat = np.swapaxes(r, -1, -2) @ np.asarray(A, dtype=float) @ r
    d = np.diagonal(a_hat, axis1=-2, axis2=-1)
    value, error = _bracketed(lam, band, lambda x: x, tol)
    rotation = _rotation(a_hat, lam, band, r, np.asarray(B, dtype=float), B_err, Pi_err, tol)
    return 2 / _SQRT_PI * (d * value).sum(-1), 2 / _SQRT_PI * ((np.abs(d) * error).sum(-1) + rotation)
