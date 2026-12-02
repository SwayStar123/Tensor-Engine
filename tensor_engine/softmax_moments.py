"""Exact moments of softmax rows under the score-row law: ``gaussian`` keys with i.i.d. N(0, sigma^2) scores, ``constant``
keys of score 0 and an optional sink logit, weights q_i = e^s_i / Z over the row's sum of exponentials Z (the sink's
weight dropped from the row), each moment with a certified error bound; and the expectations of polynomials in the
row's weighted power sums, which reduce to them.

Route (the Gamma identity): 1 / Z^m = Gamma(m)^-1 int t^(m-1) e^(-tZ) dt factorises over the keys, and completing the
square gives E[x^l e^(-tx)] = e^(l^2 sigma^2 / 2) F(log t + l sigma^2) for x = e^(sigma z), F(v) = E exp(-e^(v + sigma z)),
z standard normal. With t = e^u, K = constant + e^sink, m = Sum l_i + e and r distinct Gaussian keys,

    E[prod_i q_i^l_i Z^-e] = Gamma(m)^-1 e^(sigma^2 Sum l_i^2 / 2) int e^(m u - K e^u) prod_i F(u + l_i sigma^2) F(u)^(G - r) du.

Every integral is a trapezoid sum on R, certified by Trefethen & Weideman (SIAM Review 56, 2014), Thm 5.1: for f
analytic in the strip |Im x| < d, decaying in it, with int |f(x + iy)| dx <= M for |y| < d, |T_h - I| <= 2M / (e^(2 pi d / h)
- 1). Each strip majorant (`_tilted`, `_complement`, `moment`) is relative to the integral itself. The nodes left out
are bounded under tangent lines of the log-concave integrands (Prekopa: F, 1 - F and the outer integrand are
log-concave), the outer ones under closed-form majorants. Roundoff is an a-priori allowance inside every bound: the
standard model (Higham, Accuracy and Stability of Numerical Algorithms, 2002, ch. 2-4) with each of numpy's exp, log,
expm1 and log1p within `ULPS` ulps, and (n - 1) u Sum x for any summation order of n non-negative terms."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy.special import log_ndtr

from .errors import QuadratureRefused

UNIT = np.finfo(float).eps / 2      # unit roundoff
ULPS = 4                            # the allowance's premise: numpy's exp, log, expm1, log1p within 4 ulps
TOLERANCE = 1e-10                   # the largest relative bound a reading returns; above it the reading refuses
STEP = 1 / 8                        # the outer lattice's step in u = log t
INNER = 1e-15                       # each inner integral's target relative discretisation error
TAIL = 1e-17                        # each truncation's target relative error
MAX_NODES = 1 << 14                 # the most nodes of one inner integral before refusing
MAX_RMS = 64.0                      # the largest score RMS tried (beyond, the inner steps exceed `MAX_NODES` anyway)
_LOG_ROOT_2PI = 0.5 * math.log(2 * math.pi)


@dataclass(frozen=True)
class Certified:
    """A value and a bound on its distance from the exact one."""
    value: float
    bound: float

    def checked(self, what: str) -> float:
        """The value, refused when its bound exceeds `TOLERANCE` of it."""
        if not self.bound <= TOLERANCE * abs(self.value):
            raise QuadratureRefused(f"{what}: certified bound {self.bound:.3g} exceeds {TOLERANCE:g} of {self.value:.6g}")
        return self.value


@dataclass(frozen=True)
class Row:
    """A softmax row's law: ``gaussian`` keys with i.i.d. N(0, score_rms^2) scores, ``constant`` keys of score 0, a sink
    logit (None: no sink)."""
    gaussian: int
    constant: int
    score_rms: float
    sink: float | None = None

    @property
    def mass(self) -> float:
        """K: the constant keys' and the sink's part of Z."""
        return self.constant + (0.0 if self.sink is None else math.exp(self.sink))


# ----- the inner integrals: log F and its log-error -------------------------------------------------------------------

def _omega(log_x: np.ndarray) -> np.ndarray:
    """Lambert W(e^log_x) by Newton on w + log w = log_x; only a tilt, so any positive value keeps the bounds valid."""
    w = np.where(log_x > 1, log_x - np.log(np.maximum(log_x, 1.0)), np.exp(np.minimum(log_x, 1.0)))
    for _ in range(12):
        w = np.maximum(w * (1 + log_x - np.log(w)) / (1 + w), 1e-300)
    return w


def _strip_step(log_ratio, half_width: float) -> tuple[float, float]:
    """(d, h): a strip half-width d < ``half_width`` and the largest step h with 2 e^R / (e^(2 pi d / h) - 1) <= `INNER`,
    R = ``log_ratio(d)``."""
    steps = [(d, 2 * math.pi * d / (log_ratio(d) + math.log(2 / INNER + 1))) for d in half_width * np.linspace(0.05, 0.95, 19)]
    return max(steps, key=lambda step: step[1])


def _strip_error(log_ratio, d: float, h: float):
    """2 e^R / (e^(2 pi d / h) - 1), R = ``log_ratio``."""
    return 2 * np.exp(log_ratio - 2 * math.pi * d / h) / -math.expm1(-2 * math.pi * d / h)


def _tail(log_end, slope, h: float):
    """Log of a bound on Sum_{k >= 1} f(x_end + k h) for f log-concave with log f(x_end) = ``log_end`` and log-slope
    ``slope`` there (both away from the kept nodes): the tangent line's geometric sum, inf unless ``slope`` < 0."""
    slope = np.asarray(slope) * (1 - 1e-9)        # toward 0: a larger bound, covering the slope's roundoff
    with np.errstate(over="ignore", divide="ignore"):
        log_sum = log_end + slope * h - np.log(-np.expm1(np.minimum(slope, -1e-300) * h))
    return np.where(slope < 0, log_sum, np.inf)


def _positive_sum(x, axis=-1):
    """(Sum x along ``axis``, its roundoff bound) for x >= 0: (n - 1) u Sum x over the n terms above 1e-20 of the largest,
    the rest summed apart (an addition of a zero is exact, so a term's error compounds once per inexact addition)."""
    big = x > 1e-20 * x.max(axis=axis, keepdims=True)
    large, small = np.where(big, x, 0.0).sum(axis=axis), np.where(big, 0.0, x).sum(axis=axis)
    count = big.sum(axis=axis)
    return large + small, UNIT * ((count + 1) * large + (x.shape[axis] + 1) * small)


def _sum(log_terms, rel, h: float, outside, strip, floor):
    """(log of h Sum e^log_terms, its log-error) for an integral with lower bound e^``floor``: ``rel`` each term's relative
    error, ``outside`` the log of the left-out nodes' sum and ``strip`` the discretisation's relative bound."""
    top = log_terms.max(axis=-1, keepdims=True)
    x = np.exp(log_terms - top)
    total, summed = _positive_sum(x)
    roundoff = ((x * rel).sum(axis=-1) * (1 + 1e-6) + summed) / total
    log_sum = top[..., 0] + np.log(total) + math.log(h)
    error = roundoff + h * np.exp(outside - floor) + strip
    with np.errstate(divide="ignore", invalid="ignore"):
        log_error = np.where(error < 0.5, -np.log1p(-error), np.inf)
    return log_sum, log_error + ULPS * UNIT * (2 + np.abs(log_sum) + np.abs(top[..., 0]))


def _tilted(sigma: float, u: np.ndarray, l: int, reach: float = 10.0):
    """(log phi_l(e^u), log-error), phi_l(t) = E[x^l e^(-tx)] = E exp(l sigma z - e^(u + sigma z)). Shifting z = w + c:
    phi_l = e^(c (l sigma - c / 2)) J, J = E exp(-a w - e^(y + sigma w)), a = c - l sigma, y = u + sigma c, the shift
    near the Jensen optimum of F(u + l sigma^2) = e^(-l^2 sigma^2 / 2) phi_l. Strip: |integrand(w + i d)| integrates to
    e^(d^2/2) J(y + log cos sigma d) <= e^R J, R = d^2/2 + b (sigma^2/2 - log cos sigma d) + (a + sigma b)^2 / 2, b =
    e^(y + sigma^2/2): J(y') <= e^(-b (1 + y' - log b) + (a + sigma b)^2 / 2) under the tangent e^s >= b (1 + s - log b),
    and J >= e^-b by Jensen."""
    pull = l * sigma
    c = pull - _omega(2 * math.log(sigma) + u + l * sigma ** 2 + sigma ** 2 / 2) / sigma
    a, y = c - pull, u + sigma * c
    b = np.exp(y + sigma ** 2 / 2)
    shift = (a + sigma * b) ** 2 / 2

    def log_ratio(d):
        return d * d / 2 + b * (sigma ** 2 / 2 - math.log(math.cos(sigma * d))) + shift
    d, h = _strip_step(lambda d: float(log_ratio(d).max()), min(math.pi / (2 * sigma), 12.0))
    w = np.arange(math.floor(-reach / h), math.ceil((sigma / 2 + reach) / h) + 1) * h
    if len(w) > MAX_NODES:
        raise QuadratureRefused(f"softmax moments at score RMS {sigma:g}: {len(w)} inner nodes (step {h:.3g})")
    a_, y_ = a[:, None], y[:, None]
    grow = np.exp(y_ + sigma * w)
    log_terms = -w * w / 2 - a_ * w - grow - _LOG_ROOT_2PI
    # the exponent's rounding (a's and y's, each part's, then the sum's), then exp's
    rel = (ULPS + 4 + 5 * w * w / 2 + np.abs(w) * (4 * np.abs(a_) + pull + np.abs(c[:, None]))
           + grow * (7 + ULPS + np.abs(y_) + 2 * np.abs(sigma * w) + sigma * np.abs(c[:, None]))) * UNIT
    slope = -w - a_ - sigma * grow
    outside = np.logaddexp(_tail(log_terms[:, 0], -slope[:, 0], h), _tail(log_terms[:, -1], slope[:, -1], h))
    if not np.all(outside + math.log(h) <= math.log(TAIL) - b):
        if reach < 40:
            return _tilted(sigma, u, l, 2 * reach)
        raise QuadratureRefused(f"softmax moments at score RMS {sigma:g}: inner tails beyond reach {reach:g}")
    log_j, error = _sum(log_terms, rel, h, outside, _strip_error(log_ratio(d), d, h), -b)
    prefactor = c * (pull - c / 2)
    return log_j + prefactor, error + ULPS * UNIT * (2 + np.abs(log_j) + np.abs(prefactor) + 2 * np.abs(c) * (pull + np.abs(c)))


def _log_capped(u: np.ndarray, sigma: float, cap: float) -> np.ndarray:
    """log E min(cap, e^(u + sigma z))."""
    zc = (math.log(cap) - u) / sigma
    return np.logaddexp(u + sigma ** 2 / 2 + log_ndtr(zc - sigma), math.log(cap) + log_ndtr(-zc))


def _complement(sigma: float, u: np.ndarray, reach: float = 10.0):
    """(log(1 - F(u)), log-error): 1 - F = E[-expm1(-e^(u + sigma z))]. Strip: |1 - e^-c| <= min(|c|, 2) for Re c >= 0, so
    |integrand(z + i d)| integrates to <= e^(d^2/2) E min(2, e^(u + sigma z)); 1 - F >= (1 - 1/e) E min(1, e^(u + sigma z))."""
    floor = math.log(-math.expm1(-1.0)) + _log_capped(u, sigma, 1.0)
    ratio = _log_capped(u, sigma, 2.0) - floor
    d, h = _strip_step(lambda d: d * d / 2 + float(ratio.max()), min(math.pi / (2 * sigma), 12.0))
    z = np.arange(math.floor(-reach / h), math.ceil((sigma + reach) / h) + 1) * h
    if len(z) > MAX_NODES:
        raise QuadratureRefused(f"softmax moments at score RMS {sigma:g}: {len(z)} inner nodes (step {h:.3g})")
    s = u[:, None] + sigma * z
    grow = np.exp(s)
    log_terms = np.log(-np.expm1(-grow)) - z * z / 2 - _LOG_ROOT_2PI
    # s's rounding moves -expm1(-e^s) by at most its relative size (d log(1 - e^-y) / d log y <= 1)
    rel = (3 * ULPS + 4 + 2 * (np.abs(s) + np.abs(sigma * z)) + 3 * z * z / 2) * UNIT
    with np.errstate(over="ignore"):
        slope = -z + sigma * np.where(grow > 1e-8, grow / np.expm1(grow), 1 - grow / 2)
    outside = np.logaddexp(_tail(log_terms[:, 0], -slope[:, 0], h), _tail(log_terms[:, -1], slope[:, -1], h))
    if not np.all(outside + math.log(h) <= math.log(TAIL) + floor):
        if reach < 40:
            return _complement(sigma, u, 2 * reach)
        raise QuadratureRefused(f"softmax moments at score RMS {sigma:g}: inner tails beyond reach {reach:g}")
    return _sum(log_terms, rel, h, outside, _strip_error(d * d / 2 + ratio, d, h), floor)


class _Lattice:
    """log phi_l(e^u) at u = k `STEP` per power l >= 1 and log F(u) for the other keys' power (l = 0, through 1 - F where
    that bounds it closer), with log-errors, over lattice indices k, extended on demand: one per score RMS."""

    def __init__(self, sigma: float):
        self.sigma = sigma
        self.parts: dict = {}

    def _compute(self, l: int, ks: np.ndarray):
        u = ks * STEP
        log_f, f_error = _tilted(self.sigma, u, l)
        if l:
            return log_f, f_error
        log_q, q_error = _complement(self.sigma, u)
        q = np.exp(log_q)
        upper = q * np.exp(q_error)
        # |log(1 - q') - log(1 - q)| <= |q' - q| / (1 - max(q, q'))
        with np.errstate(divide="ignore", invalid="ignore"):
            via_q = np.where(upper < 1, upper * np.expm1(q_error) / (1 - upper), np.inf)
        log_q_f = np.log1p(-np.minimum(q, 0.5))
        via_q = via_q + ULPS * UNIT * np.abs(log_q_f)
        use_q = (q <= 0.5) & (via_q < f_error)
        return np.where(use_q, log_q_f, log_f), np.where(use_q, via_q, f_error)

    def read(self, l: int, lo: int, hi: int):
        """(log values, log-errors) at lattice indices lo..hi."""
        if l not in self.parts:
            self.parts[l] = (lo, *self._compute(l, np.arange(lo, hi + 1)))
        start, values, errors = self.parts[l]
        end = start + len(values) - 1
        if lo < start or hi > end:
            below = self._compute(l, np.arange(lo, start)) if lo < start else (values[:0], errors[:0])
            above = self._compute(l, np.arange(end + 1, hi + 1)) if hi > end else (values[:0], errors[:0])
            start = min(lo, start)
            values = np.concatenate([below[0], values, above[0]])
            errors = np.concatenate([below[1], errors, above[1]])
            self.parts[l] = (start, values, errors)
        return values[lo - start:hi - start + 1], errors[lo - start:hi - start + 1]


@lru_cache(maxsize=None)
def _lattice(sigma: float) -> _Lattice:
    return _Lattice(sigma)


# ----- the outer integral ---------------------------------------------------------------------------------------------

def _upper_log_f(v: float, sigma: float) -> tuple[float, float]:
    """(a bound on log F at v, its slope -b): F(v') <= exp(-b (1 + v' - log b) + sigma^2 b^2 / 2) for every v' (the tangent
    e^s >= b (1 + s - log b)), b optimal at v."""
    b = float(_omega(np.array(2 * math.log(sigma) + v))) / sigma ** 2
    return -b * (1 + v - math.log(b)) + sigma ** 2 * b * b / 2, -b


@lru_cache(maxsize=None)
def moment(row: Row, powers: tuple[int, ...], e: int = 0) -> Certified:
    """E[q_1^l_1 ... q_r^l_r Z^-e] over r distinct Gaussian keys (``powers`` = l, each >= 1; 0 if r exceeds the row's
    Gaussian keys). Outer strip: |integrand(u + iy)| <= (cos y)^-m integrand(u + log cos y) (|E x^l e^(-tx)| <= E x^l
    e^(-Re(t) x)), so the discretisation error is at most 2 (cos d)^-m I / (e^(2 pi d / STEP) - 1)."""
    if any(l < 1 for l in powers) or e < 0:
        raise ValueError(f"powers {powers} must be positive and e {e} non-negative")
    g, sigma, k = row.gaussian, row.score_rms, row.mass
    m, r = sum(powers) + e, len(powers)
    if not 0 <= sigma < math.inf:
        raise ValueError(f"score RMS {sigma} must be finite and non-negative")
    if g + k == 0:
        raise ValueError("a row of no key and no sink has no weights")
    if r > g:
        return Certified(0.0, 0.0)
    if m == 0:
        return Certified(1.0, 0.0)
    if sigma == 0 or g == 0:            # every weight fixed: 1 / Z = 1 / (G + K)
        return Certified(float((g + k) ** -m), (m + 1) * UNIT * (g + k) ** -m)
    if g == 1 and k == 0 and e == 0:    # the lone key's weight is 1
        return Certified(1.0, 0.0)
    if sigma > MAX_RMS:
        raise QuadratureRefused(f"softmax moments at score RMS {sigma:g}: beyond the quadrature's reach {MAX_RMS:g}")
    n = g - r
    lattice = _lattice(sigma)
    constant = -math.lgamma(m)

    def logs(lo, hi):
        u = np.arange(lo, hi + 1) * STEP
        mass = k * np.exp(u)
        value, error, size = constant + m * u - mass, np.zeros_like(u), abs(constant) + np.abs(m * u) + mass
        for l, count in ((l, powers.count(l)) for l in sorted(set(powers))):
            part, part_error = lattice.read(l, lo, hi)
            value, error, size = value + count * part, error + count * part_error, size + count * np.abs(part)
        if n:
            part, part_error = lattice.read(0, lo, hi)
            value, error, size = value + n * part, error + n * part_error, size + n * np.abs(part)
        return value, error + (ULPS + 2 * (r + 4)) * UNIT * size

    def right_tail(hi):
        """Log of the left-out outer nodes past index hi under a majorant linear in u: a geometric sum."""
        u = hi * STEP
        level, slope = constant + m * u - k * math.exp(u), m - k * math.exp(u)
        for l in powers:
            bound, rate = _upper_log_f(u + l * sigma ** 2, sigma)
            level, slope = level + l * l * sigma ** 2 / 2 + bound, slope + rate
        if n:
            bound, rate = _upper_log_f(u, sigma)
            level, slope = level + n * bound, slope + n * rate
        return math.log(STEP) + float(_tail(level, slope, STEP))

    def left_tail(lo):
        """Log of the left-out outer nodes before index lo: the integrand is at most e^(constant + m u) prod_i E x^l_i."""
        return math.log(STEP) + float(_tail(constant + sigma ** 2 * sum(l * l for l in powers) / 2 + m * lo * STEP, -m,
                                            STEP))

    centre = round(-math.log(g * math.exp(sigma ** 2 / 2) + k) / STEP)
    lo, hi = centre - 64, centre + 64
    while True:
        value, error = logs(lo, hi)
        floor = math.log(STEP) + float(value.max())        # an estimate of the integral's log, to place the ends
        if left_tail(lo) > math.log(TAIL) + floor:
            lo -= 64
        elif right_tail(hi) > math.log(TAIL) + floor:
            hi += 64
        else:
            break
        if hi - lo > 1 << 13 or hi * STEP > 700:           # beyond, t = e^u overflows
            raise QuadratureRefused(f"moment {powers, e} of {row}: no decaying majorant of the outer tails")
    top = float(value.max())
    x = np.exp(value - top)
    relative = np.expm1(error) + ULPS * UNIT * (2 + np.abs(value - top))
    if not np.all(relative < 0.5):
        raise QuadratureRefused(f"moment {powers, e} of {row}: inner bound {float(relative.max()):.3g}")
    total, summed = _positive_sum(x)
    total, summed = STEP * float(total), STEP * float(summed)
    scale = math.exp(top)
    known = STEP * float((x * relative / (1 - relative)).sum()) + summed
    known += math.exp(left_tail(lo) - top) + math.exp(right_tail(hi) - top)
    strip = min(2 * math.cos(d) ** -m / math.expm1(2 * math.pi * d / STEP) for d in np.linspace(0.05, 1.5, 30))
    bound = known + strip * (total + known) / (1 - strip) + ULPS * UNIT * total
    return Certified(total * scale, bound * scale)


# ----- polynomials in power sums --------------------------------------------------------------------------------------

def set_partitions(items: tuple):
    """Every set partition of ``items``, as tuples of blocks."""
    if not items:
        yield ()
        return
    for rest in set_partitions(items[1:]):
        for i, block in enumerate(rest):
            yield rest[:i] + ((items[0],) + block,) + rest[i + 1:]
        yield ((items[0],),) + rest


def mobius(groups) -> int:
    """mu(pi, sigma) on the partition lattice: prod over ``groups`` (the pi blocks each sigma block holds) of
    (-1)^(k - 1) (k - 1)!, k the group's size."""
    return math.prod((-1) ** (len(g) - 1) * math.factorial(len(g) - 1) for g in groups)


@dataclass(frozen=True)
class PowerSums:
    """A polynomial in a row's weighted power sums P_k(w) = Sum_i w_i p_i^k over its keys (Gaussian then constant ones):
    ``terms`` (coefficient, factors), a factor (k, w), w a tuple of one weight per key or None for 1 at every key."""
    terms: tuple = ()

    def __call__(self, p) -> np.ndarray:
        """The polynomial at weights ``p`` (keys along the last axis)."""
        p = np.asarray(p, dtype=float)
        return sum(c * math.prod((p ** k if w is None else np.asarray(w) * p ** k).sum(axis=-1) for k, w in factors)
                   for c, factors in self.terms)

    def __add__(self, other: PowerSums) -> PowerSums:
        return PowerSums(self.terms + other.terms)

    def __sub__(self, other: PowerSums) -> PowerSums:
        return self + -1 * other

    def __mul__(self, other) -> PowerSums:
        if isinstance(other, PowerSums):
            return PowerSums(tuple((a * b, f + g) for (a, f), (b, g) in itertools.product(self.terms, other.terms)))
        return PowerSums(tuple((other * c, f) for c, f in self.terms))

    __rmul__ = __mul__

    def expect(self, row: Row) -> Certified:
        """Its expectation over ``row``'s law (`_expected`)."""
        return _expected(row, self)


def power_sum(k: int, weights=None) -> PowerSums:
    """P_k(``weights``) = Sum_i w_i p_i^k (None: 1 at every key)."""
    return PowerSums(((1.0, ((k, None if weights is None else tuple(map(float, weights))),)),))


def _patterns(row: Row, factors) -> dict:
    """E prod_j P_kj(w_j) as {(Gaussian powers, e): exact coefficient} over `moment`s: each factor (k, Gaussian weights or
    None for ones, constant part) takes its constant keys (their common weight 1/Z) or its Gaussian ones; the latter
    expand over partitions pi into distinct keys with D(pi), the sum over distinct keys of prod_blocks prod_j w_j(key),
    by Moebius inversion of the unconstrained sums N(tau)."""
    g = row.gaussian
    found: dict = {}
    for gaussian in itertools.product((False, True), repeat=len(factors)):
        on = tuple(j for j, x in enumerate(gaussian) if x)
        common = math.prod((factors[j][2] for j, x in enumerate(gaussian) if not x), start=Fraction(1))
        if common == 0:
            continue
        e = sum(k for (k, _, _), x in zip(factors, gaussian) if not x)
        for pi in set_partitions(on):
            def unconstrained(blocks):
                weighted = [factors[j][1] for b in blocks for j in b if factors[j][1] is not None]
                return sum(math.prod(w) for w in zip(*weighted)) if weighted else g
            distinct = sum(mobius(tau) * math.prod(unconstrained([pi[i] for i in t]) for t in tau)
                           for tau in set_partitions(tuple(range(len(pi)))))
            key = (tuple(sorted((sum(factors[j][0] for j in b) for b in pi), reverse=True)), e)
            found[key] = found.get(key, 0) + common * distinct
    return found


@lru_cache(maxsize=None)
def _expected(row: Row, poly: PowerSums) -> Certified:
    """E ``poly`` over ``row``'s law (the sink's weight is no key's). Each term is first made homogeneous of the top degree
    D by the factor H^(D - d), H = Sum_i q_i + K / Z = 1, and the coefficients of each moment collected exactly: a
    polynomial positive on the simplex then reads moments with no cancellation between them."""
    g, top = row.gaussian, max((sum(k for k, _ in f) for _, f in poly.terms), default=0)
    one = (1, None, Fraction(row.mass))
    coefficients: dict = {}
    for coefficient, factors in poly.terms:
        expanded = []
        for k, w in factors:
            if w is not None and len(w) != g + row.constant:
                raise ValueError(f"power sum weights of {len(w)} keys against {g + row.constant}")
            weights = None if w is None else tuple(map(Fraction, w))
            expanded.append((k, None if w is None else weights[:g], Fraction(row.constant) if w is None
                             else sum(weights[g:], Fraction(0))))
        degree = sum(k for k, _ in factors)
        for key, value in _patterns(row, (*expanded, *[one] * (top - degree))).items():
            coefficients[key] = coefficients.get(key, 0) + Fraction(coefficient) * value
    value = bound = scale = 0.0
    for (parts, e), coefficient in coefficients.items():
        if coefficient:
            found, c = moment(row, parts, e), float(coefficient)
            value += c * found.value
            bound += abs(c) * found.bound
            scale += abs(c * found.value)
    return Certified(value, bound + (len(coefficients) + 2) * UNIT * scale)
