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


@_by_value
def _mixture(lam, mu, tol):
    """(int_0^inf prod_j (1 + 2 s^2 lam_j)^{-1/2} (1 + 2 s^2 mu)^{-1} ds, error) for lam (..., k), mu (..., q).

    With m = rank + 2 [mu > 0] >= 2 and K = prod_{lam_j > 0} (2 lam_j)^{-1/2} (2 mu)^{-[mu > 0]}, w <= min(1, K s^-m),
    so I <= K^{1/m} m / (m - 1). On |Im u| <= pi/4, |1 + 2 lam e^{2(u+iy)}| >= (1 + 2 lam e^{2u}) / sqrt 2, so
    M = 2^{m/4} K^{1/m} m / (m - 1). Discarded nodes: e^u w(e^u) <= e^u and <= K e^{(1-m) u}."""
    pos = lam > 0
    m = pos.sum(-1)[..., None] + 2 * (mu > 0)
    log_k = (-0.5 * np.log(2 * np.where(pos, lam, 0.5)).sum(-1)[..., None]
             - np.log(2 * np.where(mu > 0, mu, 0.5)))
    c = log_k / m

    def g(u):
        s2 = np.exp(2 * u)
        return np.exp(u - 0.5 * np.log1p(2 * s2[..., None] * lam[..., None, None, :]).sum(-1)
                      - np.log1p(2 * s2 * mu[..., None]))

    return _line(g, c, 2 ** (m / 4) * np.exp(c) * m / (m - 1), math.pi / 4,
                 lambda u, h: h * np.exp(u) / -np.expm1(-h),
                 lambda u, h: h * np.exp(log_k + (1 - m) * u) / -np.expm1(-(m - 1) * h), tol)


@_by_value
def _whitened(B, Pi):
    """(lam, R): g = R z' with z' ~ N(0, I) and g^T B g = sum_i lam_i z'_i^2; lam at rounding level set to 0. A Gram B
    negative beyond that carries rounding of its entries (rows of large, cancelling coefficients) the whitening does
    not resolve: refused."""
    lmat = _whiten(np.asarray(Pi, dtype=float))
    lam, q = np.linalg.eigh(np.swapaxes(lmat, -1, -2) @ np.asarray(B, dtype=float) @ lmat)
    thr = lam.shape[-1] * np.finfo(float).eps * np.abs(lam).max(-1, keepdims=True)
    if np.any(lam < -thr):
        raise KernelRefused(f"a Gram B negative on Pi's range (eigenvalue {lam.min():.3g} against its largest "
                            f"{np.abs(lam).max():.3g}) beyond the eigensolver's rounding: the rounding of B's entries "
                            f"(largest {np.abs(B).max():.3g}) is not resolved")
    return np.where(lam > thr, lam, 0.0), lmat @ q


def inverse_sqrt_mean(B, Pi, tol=1e-12):
    """(E[(g^T B g)^{-1/2}], error bound) for g ~ N(0, Pi): (2 / sqrt pi) int_0^inf prod (1 + 2 s^2 lam)^{-1/2} ds."""
    lam, _ = _whitened(B, Pi)
    if np.any((lam > 0).sum(-1) < 2):
        raise KernelRefused("E[(g^T B g)^{-1/2}] is infinite when g^T B g has rank < 2 (E|w.g|^{-1} diverges)")
    value, error = _mixture(lam, np.zeros(lam.shape[:-1] + (1,)), tol)
    return 2 / _SQRT_PI * value[..., 0], 2 / _SQRT_PI * error[..., 0]


def sign_gain(A, B, Pi, tol=1e-12):
    """(E[(g^T A g) (g^T B g)^{-1/2}], error bound) for g ~ N(0, Pi): with A^ = R^T A R in B's whitened eigenbasis,
    (2 / sqrt pi) sum_i A^_ii int_0^inf prod_j (1 + 2 s^2 lam_j)^{-1/2} (1 + 2 s^2 lam_i)^{-1} ds."""
    lam, r = _whitened(B, Pi)
    a = np.swapaxes(r, -1, -2) @ np.asarray(A, dtype=float) @ r
    a = (a + np.swapaxes(a, -1, -2)) / 2
    pos = lam > 0
    rank = pos.sum(-1)
    null = ~pos[..., :, None] & ~pos[..., None, :]
    thr = 8 * lam.shape[-1] * np.finfo(float).eps * np.abs(a).max((-2, -1))
    if np.any((rank == 0) | (rank < 2) & (np.where(null, np.abs(a), 0.0).max((-2, -1)) > thr)):
        raise KernelRefused("E[(g^T A g)(g^T B g)^{-1/2}] is infinite: g^T B g has rank < 2 and g^T A g weighs its "
                         "null space (E|w.g|^{-1} diverges)")
    keep = pos | (rank >= 2)[..., None]
    d = np.where(keep, np.diagonal(a, axis1=-2, axis2=-1), 0.0)
    value, error = _mixture(lam, np.where(keep, lam, lam.max(-1, keepdims=True)), tol)
    return 2 / _SQRT_PI * (d * value).sum(-1), 2 / _SQRT_PI * (np.abs(d) * error).sum(-1)
