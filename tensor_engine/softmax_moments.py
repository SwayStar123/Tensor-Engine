"""Exact softmax moments under i.i.d. Gaussian scores, each with a certified error bound.

A row's weights are p_k = e^{s_k} / Z, Z = sum_k e^{s_k} + C + B: Gaussian scores s ~ N(0, sigma^2) i.i.d., C constant
keys (score 0, common weight c = 1 / Z) and an optional sink B = e^beta (in Z, its weight dropped). With
1 / Z^m = Gamma(m)^-1 int_0^inf t^{m-1} e^{-tZ} dt and independence,

    E[q_1^l_1 .. q_s^l_s c^e] = Gamma(m)^-1 int_R e^{mu - e^u (C + B)} prod_i F_l_i(e^u) F_0(e^u)^{n-s} du,

m = sum l + e, F_a(t) = E e^{a s - t e^s}: a 1-D outer integral of powers of 1-D Gaussian integrals (`row_moments`).
Two rows whose logits are rho-correlated entry by entry give a 2-D outer integral (`overlap`).

Certified bound (Trefethen & Weideman 2014, Thm 5.1: the trapezoid rule's error on R is <= 2M / (e^{2 pi b / h} - 1)
for f analytic on |Im| < b with int |f(x + iy)| dx <= M there):
* Inner: the trapezoid in z = s / sigma on nodes |z| <= `REACH`, normalised to a probability measure. On
  sigma |Im z| <= `THETA` a factor's modulus is the factor at t cos THETA: the moment with that key's exponential
  scaled by cos THETA, whose denominator is >= cos THETA Z. Over the n keys' factors the propagated error is
  <= cos(THETA)^-m n (1 + d')^{n-1} ((2d + T) M + T) / (1 - d - T): d the per-factor bound, T <= erfc(REACH / sqrt 2)
  the mass beyond the nodes (where the integrand prod q^l c^e <= 1), d' = (1 + d) / (1 - d - T) - 1. Relative,
  uniform in sigma and n.
* Outer: the inner-discretised integrand is a positive combination of e^{mu - e^u Z(w)}, so its modulus on
  |Im u| <= `BETA` is <= cos(BETA)^-m times itself shifted: relative error 2 cos(BETA)^-m / (e^{2 pi BETA / h} - 1).
  Every Z(w) lies in [n e^{-R} + C + B, n e^{R} + C + B] (R the largest node score) and
  t^m e^{l.s} e^{-tZ} <= (tZ)^m e^{-tZ} (C >= 1 when e > 0), so the cut nodes on either side sum to at most a
  regularised incomplete gamma function (`TAIL` each).
* Rounding: a node score is j times an exact step (one rounding, read as an argument error); each term's relative
  rounding error is bounded from its arguments' sizes (float64, elementary functions accurate to 1 ulp: not checked),
  sums add (16 + log2 terms) eps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import erfc, gammainc, gammaincc, gammaln, logsumexp

from .errors import DerivationError

THETA = 1.0         # inner strip half-width in score units: each key's exponential scaled by cos THETA there
BETA = 1.2          # outer strip half-width in u = ln t
STEP = 3 / 16       # outer step in u (exact in binary)
INNER = 1e-22       # per-factor inner discretisation bound d
REACH = 14.0        # inner nodes |z| <= REACH
TAIL = 1e-40        # outer truncation bound per side
RTOL, ATOL = 1e-10, 1e-30     # what every moment must certify
REFINE = 64         # the finest outer-lattice refinement `overlap` aligns its shared nodes to
RHO_SLACK = 1e-12   # how far a correlation may pass 1 by rounding
EPS = np.finfo(float).eps


@dataclass(frozen=True)
class Certified:
    """A value and a bound on its distance to the exact one."""
    value: float
    bound: float


def _certify(what: str, value: float, bound: float) -> Certified:
    if not bound <= RTOL * abs(value) + ATOL:
        raise DerivationError(f"{what}: the quadrature certifies only {bound:.3g} about {value:.6g}")
    return Certified(value, bound)


def _gamma(z):
    """sum over terms of rounding: (16 + log2 count) eps, for a sum of count positive terms."""
    return (16 + math.log2(max(z, 2))) * EPS


@dataclass(frozen=True)
class _Inner:
    """A normalised trapezoid rule for E f(sigma z), z ~ N(0, 1): the nodes' scores sigma z_j, log nu_j and
    a bound on its rounding, the per-factor discretisation bound d and the mass T beyond the nodes."""
    scaled: np.ndarray
    log_nu: np.ndarray
    log_nu_err: np.ndarray
    d: float
    tail: float


POINT = _Inner(np.zeros(1), np.zeros(1), np.zeros(1), 0.0, 0.0)       # sigma = 0: one node, exact


def _discretisation(sigma: float, k: float) -> float:
    """d for step k in z at score RMS sigma: strip b = min(THETA / sigma, 2 pi / k) (the Gaussian's growth balanced)."""
    b = min(THETA / sigma, 2 * math.pi / k)
    return 2 * math.exp(b * b / 2) / math.expm1(2 * math.pi * b / k)


def _rule(k: float, scaled_step: float, d: float) -> _Inner:
    """Nodes z_j = j k, |j| <= REACH / k, with scores j ``scaled_step`` (exact: a power of 2 times an exact step)."""
    j = math.ceil(REACH / k)
    index = np.arange(-j, j + 1)
    z = k * index
    log_s = float(logsumexp(-z * z / 2))
    err = 2 * EPS * (z * z / 2 + abs(log_s) + 1) + _gamma(len(z))
    return _Inner(scaled_step * index, -z * z / 2 - log_s, err, d, float(erfc(j * k / math.sqrt(2))))


@lru_cache(maxsize=None)
def _inner(sigma: float) -> _Inner:
    """The rule at score RMS sigma, its step the largest power of 2 with d <= `INNER`."""
    if sigma == 0:
        return POINT
    k = 1.0
    while _discretisation(sigma, k) > INNER:
        k /= 2
    return _rule(k, sigma * k, _discretisation(sigma, k))       # sigma k: exact (k a power of 2)


CHUNK = 1 << 21     # grid entries per block


def _blocks(rows: int, columns: int):
    size = max(1, CHUNK // columns)
    return (slice(i, min(i + size, rows)) for i in range(0, rows, size))


def _factors(inner: _Inner, u: np.ndarray, degree: int, hat: bool = False) -> dict:
    """{a: (log F_a(e^u), bound on its rounding)} for a = 0..degree, F_a(t) = sum_j nu_j e^{a s_j - t e^{s_j}} (``hat``:
    times t^a, i.e. e^{a v - e^v} at v = u + s_j); F_0 as log1p(-H), H = sum nu (1 - e^{-e^v}) a positive sum, where
    H <= 1/2, else the direct log-sum."""
    s = inner.scaled
    out = {a: (np.empty(len(u)), np.empty(len(u))) for a in range(degree + 1)}
    nu = np.exp(inner.log_nu)
    for b in _blocks(len(u), len(s)):
        ub = u[b]
        v = np.minimum(ub[:, None] + s[None, :], 600.0)     # beyond, e^{-e^v} underflows: the term is 0 either way
        ev = np.exp(v)
        # an argument's rounding: log nu, a s (or a v), e^v (relative eps (|v| + 1))
        base = inner.log_nu_err + EPS * ev * (np.abs(ub)[:, None] + 2 * np.abs(s) + 2)
        for a in range(degree + 1):
            shift = a * (v if hat else s[None, :])
            arg = inner.log_nu[None, :] + shift - ev
            err = base + EPS * (np.abs(shift) * 2 + 3 * np.abs(arg)) + EPS
            top = arg.max(axis=1, keepdims=True)
            w = np.exp(arg - top)
            total = w.sum(axis=1)
            # an underflowed term is below 1e-300 of the largest
            out[a][0][b] = np.log(total) + top[:, 0]
            out[a][1][b] = (w * err).sum(axis=1) / total + _gamma(len(s)) + 2 * EPS + len(s) * 1e-300
        term = nu[None, :] * -np.expm1(-ev)
        h = term.sum(axis=1)
        rho = (term * (inner.log_nu_err + EPS * (np.abs(v) + 4))).sum(axis=1) / np.where(h > 0, h, 1.0) + _gamma(len(s))
        small = h <= 0.5
        clipped = np.minimum(h, 0.5)
        log_h = np.log1p(-clipped)
        out[0][0][b] = np.where(small, log_h, out[0][0][b])
        out[0][1][b] = np.where(small, rho * clipped / (1 - clipped) + EPS * (np.abs(log_h) + clipped), out[0][1][b])
    return out


def _span(n: int, flat: float, reach: float, m: int) -> tuple[int, int, float]:
    """(first, last outer node index, the cut nodes' bound) for degree-m moments of rows of n Gaussian keys whose node
    scores lie within +-``reach``, and constant mass ``flat`` = C + B: Z in [n e^{-reach} + flat, n e^{reach} + flat]."""
    log_sup = math.log(n) + reach + math.log1p(flat / n * math.exp(-reach))
    log_inf = float(np.logaddexp(math.log(n) - reach, math.log(flat) if flat else -np.inf))
    # left: P(m, e^u Z_sup) <= (e^u Z_sup)^m / m!, also within the rising part (e^u Z_sup <= m)
    x = min(math.exp((math.log(TAIL) + gammaln(m + 1)) / m), float(m))
    first = math.floor((math.log(x) - log_sup) / STEP)
    # right: Q(m, e^u Z_inf), within the falling part
    y = float(m)
    while gammaincc(m, y) > TAIL:
        y *= 1.25
    last = math.ceil((math.log(y) - log_inf) / STEP)
    left = gammainc(m, math.exp(first * STEP + log_sup))
    right = gammaincc(m, math.exp(last * STEP + log_inf))
    return first, last, float(left + right)


def _inner_bound(inner: _Inner, factors: int, m: int) -> tuple[float, float]:
    """(relative, absolute) parts of the propagated inner error for ``factors`` factors of a degree-m moment."""
    d, t = inner.d, inner.tail
    grow = (1 + d) / (1 - d - t)
    scale = math.cos(THETA) ** -m * factors * grow ** max(factors - 1, 0) / (1 - d - t)
    return scale * (2 * d + t), scale * t


def _outer_bound(m: int) -> float:
    return 2 * math.cos(BETA) ** -m / math.expm1(2 * math.pi * BETA / STEP)


def _close(value: float, rounding: float, cut: float, m: int, rel: float, absolute: float) -> float:
    """The total bound from the computed sum's rounding, the cut nodes, the outer and the inner errors."""
    outer = _outer_bound(m)
    exact_inner = (value + rounding + cut) / (1 - outer)              # bounds the inner-discretised integral
    exact = (exact_inner + absolute) / (1 - rel)                     # bounds the moment
    return rounding + cut + outer * exact_inner + rel * exact + absolute


def _loss(r):
    """A bound on |log x - log x~| when |x - x~| <= r x~ (infinite at r >= 1)."""
    return np.where(r < 1, -np.log1p(-np.minimum(r, 1 - EPS)), np.inf)


def _partitions(n: int, largest: int | None = None):
    """Every partition of ``n`` into parts, descending."""
    if n == 0:
        yield ()
        return
    for first in range(min(n, largest or n), 0, -1):
        for rest in _partitions(n - first, first):
            yield (first,) + rest


@lru_cache(maxsize=None)
def row_moments(gaussian: int, constant: int, score_rms: float, degree: int,
                sink: float | None = None) -> dict:
    """{(l descending, e): Certified E[q_1^l_1 .. q_s^l_s c^e]} up to ``degree``: q the weights of distinct Gaussian keys,
    c the constant keys' common weight; 0 where the row has fewer than s Gaussian keys or no constant key."""
    if sink is not None and sink > 700:
        raise DerivationError(f"softmax moments: a sink logit {sink} overflows e^sink")
    flat = constant + (0.0 if sink is None else math.exp(sink))
    keys = [(parts, e) for total in range(degree + 1) for e in range(total + 1) for parts in _partitions(total - e)]
    out = {}
    live = []
    for parts, e in keys:
        if len(parts) > gaussian or (e and not constant):
            out[parts, e] = Certified(0.0, 0.0)
        elif not parts and not e:
            out[parts, e] = Certified(1.0, 0.0)
        elif score_rms == 0 or gaussian == 1 and not flat:       # uniform weights, or one weight 1
            z = gaussian + flat
            value = z ** -(sum(parts) + e)
            out[parts, e] = Certified(value, 8 * EPS * value)
        else:
            live.append((parts, e))
    if not live:
        return out
    if gaussian == 0:       # no Gaussian key: c = 1 / (C + B) exactly
        for parts, e in live:
            value = flat ** -e
            out[parts, e] = Certified(value, 8 * EPS * value)
        return out
    inner = _inner(float(score_rms))
    spans = [_span(gaussian, flat, float(np.abs(inner.scaled).max()), sum(p) + e) for p, e in live]
    first, last = min(s[0] for s in spans), max(s[1] for s in spans)
    u = STEP * np.arange(first, last + 1)
    logs = _factors(inner, u, degree)
    spread = np.exp(np.minimum(u, 700.0)) * flat if flat else np.zeros_like(u)   # e^u (C + B); u > 700 only when flat = 0
    for (parts, e), (_, _, cut) in zip(live, spans):
        m, rest = sum(parts) + e, gaussian - len(parts)
        log_w = m * u - spread - gammaln(m) + rest * logs[0][0]
        err = rest * logs[0][1] + EPS * (m * np.abs(u) + 2 * spread + 2 * abs(gammaln(m)) + 4 * np.abs(log_w))
        for a in parts:
            log_w = log_w + logs[a][0]
            err = err + logs[a][1] + EPS * np.abs(logs[a][0])
        top = log_w.max()
        w = np.exp(log_w - top)
        value = math.exp(top) * STEP * float(w.sum())
        rounding = math.exp(top) * STEP * float((w * np.expm1(np.minimum(err, 700.0))).sum()) + _gamma(len(u)) * value
        rel, absolute = _inner_bound(inner, gaussian, m)
        out[parts, e] = _certify(f"softmax moment {parts, e} of {gaussian} + {constant} keys at score RMS {score_rms}",
                                 value, _close(value, rounding, cut, m, rel, absolute))
    return out


def sum_p2(keys: int, score_rms: float) -> Certified:
    """E sum_k p_k^2 over a row of ``keys`` i.i.d. Gaussian scores."""
    m = row_moments(keys, 0, score_rms, 2)[(2,), 0]
    return Certified(keys * m.value, keys * m.bound)


@lru_cache(maxsize=None)
def overlap(n: int, score_rms: float, rho: float) -> Certified:
    """E sum_e p_e p'_e for two rows of n Gaussian logits of RMS ``score_rms`` correlated ``rho`` entry by entry: logits
    sigma_w w + sigma_y y and sign(rho) sigma_w w + sigma_y y' (sigma_w^2 = |rho| sigma^2, sigma_y^2 = (1 - |rho|) sigma^2),
    w shared per entry. Per entry, K_a(t, t') = E_w[B_a(t e^{sigma_w w}) B_a(t' e^{sign sigma_w w})] with B_a 1-D in y,
    tabulated once at the distinct u + w scores (few when the w nodes' scores lie on the outer lattice STEP / M, as they
    do unless M would pass `REFINE`), so K is a matrix product. |rho| may pass 1 by `RHO_SLACK` (rounding)."""
    if not abs(rho) <= 1 + RHO_SLACK:
        raise DerivationError(f"softmax overlap: correlation {rho} is not in [-1, 1]")
    rho = max(-1.0, min(1.0, rho))
    if n == 1:
        return Certified(1.0, 0.0)
    if score_rms == 0:
        return Certified(1.0 / n, EPS / n)
    sw, sy = score_rms * math.sqrt(abs(rho)), score_rms * math.sqrt(1.0 - abs(rho))
    sign = 1 if rho >= 0 else -1
    shared = POINT if sw == 0 else _inner(sw)
    for refine in (2 ** i for i in range(REFINE.bit_length()) if sw):
        if _discretisation(sw, STEP / (refine * sw)) <= INNER:
            shared = _rule(STEP / (refine * sw), STEP / refine, _discretisation(sw, STEP / (refine * sw)))
            break
    own = _inner(sy)
    first, last, cut = _span(n, 0.0, float(np.abs(shared.scaled).max() + np.abs(own.scaled).max()), 1)
    u = STEP * np.arange(first, last + 1)[:, None]
    points, index = np.unique(np.concatenate([u + shared.scaled, u + sign * shared.scaled]), return_inverse=True)
    mine, theirs = np.split(index.reshape(2 * len(u), -1), 2)
    tables = _factors(own, points, 1, hat=True)                 # log B_0 and log of e^v B_1 at v = u + w score
    log_b0, err_b0 = tables[0]
    log_b1, err_b1 = tables[1]
    nu = np.exp(shared.log_nu)
    gamma = _gamma(len(nu)) + 4 * EPS                                      # a matrix product of positive terms

    def entries(log, err):
        """(the table's entries at mine, theirs, and bounds on their absolute errors)."""
        value = np.exp(log)
        miss = value * np.expm1(np.minimum(err, 700.0))
        return value[mine], value[theirs], miss[mine], miss[theirs]

    def product(a, b, da, db):
        """sum_j nu_j a_ij b_kj and a bound on its error (a, b >= 0 with errors da, db)."""
        value = (a * nu) @ b.T
        return value, (da * nu) @ (b + db).T + (a * nu) @ db.T + gamma * value

    b1, b1t, d1, d1t = entries(log_b1, err_b1)
    hat, hat_err = product(b1, b1t, d1, d1t)                               # e^{u + u'} K_1
    b0, b0t, d0, d0t = entries(log_b0, err_b0)
    empty = -np.expm1(log_b0)                                              # H_B = 1 - B_0: from the positive sum
    cross, cross_err = product(b0, empty[theirs], d0, d0t)
    h_k = (empty[mine] * nu).sum(axis=1)[:, None] + cross
    h_err = ((d0 * nu).sum(axis=1) + gamma * (empty[mine] * nu).sum(axis=1))[:, None] + cross_err + EPS * h_k
    direct, direct_err = product(b0, b0t, d0, d0t)
    small = h_k <= 0.25
    clipped = np.minimum(h_k, 0.25)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_k0 = np.where(small, np.log1p(-clipped), np.log(direct))
        rel_k0 = np.where(small, h_err / (1 - clipped - np.minimum(h_err, 0.5)), _loss(direct_err / direct))
        log_w = np.log(hat) + (n - 1) * log_k0
        err = _loss(hat_err / hat) + (n - 1) * (rel_k0 + EPS * np.abs(log_k0))
    err = np.where(np.isfinite(log_w), err + 4 * EPS * np.abs(np.where(np.isfinite(log_w), log_w, 0.0)), 0.0)
    top = log_w[np.isfinite(log_w)].max()
    w = np.exp(log_w - top)
    scale = math.exp(top) * STEP * STEP
    value = scale * float(w.sum())
    rounding = scale * float((w * np.expm1(np.minimum(err, 700.0))).sum()) + _gamma(w.size) * value
    d, t = max(shared.d, own.d), max(shared.tail, own.tail)
    grow = ((1 + d) / (1 - d - t)) ** 3
    level = (2 * d + t) / (1 - d - t)
    scaled = math.cos(THETA) ** -4 * n * grow ** n
    one = _outer_bound(1)
    outer = one * (2 + one)
    exact_inner = (value + rounding + 2 * (1 + STEP / math.e) * cut) / (1 - outer)
    rel, absolute = scaled * level * 3, scaled * 3 * t / (1 - d - t)
    exact = (exact_inner + absolute) / (1 - rel)
    bound = rounding + 2 * (1 + STEP / math.e) * cut + outer * exact_inner + rel * exact + absolute
    return _certify(f"softmax overlap of {n} logits at RMS {score_rms}, correlation {rho}", n * value, n * bound)
