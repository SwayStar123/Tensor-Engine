"""Exact moments of softmax rows under the score-row law: ``gaussian`` keys with i.i.d. N(0, sigma^2) scores, ``constant``
keys of score 0 and an optional sink logit, weights q_i = e^s_i / Z over the row's sum of exponentials Z (the sink's
weight dropped from the row), each enclosed in a certified interval; and the expectations of polynomials in the row's
weighted power sums, which reduce to them.

Route (the Gamma identity): 1 / Z^m = Gamma(m)^-1 int t^(m-1) e^(-tZ) dt factorises over the keys, and completing the
square gives phi_l(t) = E[x^l e^(-tx)] = e^(l^2 sigma^2 / 2) F(log t + l sigma^2) for x = e^(sigma z), F(v) = E exp(-e^(v +
sigma z)), z standard normal. With t = e^u, K = constant + e^sink, m = Sum l_i + e and r distinct Gaussian keys,

    E[prod_i q_i^l_i Z^-e] = Gamma(m)^-1 int e^(m u - K e^u) prod_i phi_l_i(e^u) F(u)^(G - r) du.

Every integral is a trapezoid sum on R, bounded by Trefethen & Weideman (SIAM Review 56, 2014), Thm 5.1: for f analytic
in the strip |Im x| < d, decaying in it, with int |f(x + iy)| dx <= M for |y| < d, |T_h - I| <= 2M / (e^(2 pi d / h) -
1). Each strip majorant (`_tilted`, `_complement`, `moment`) is M <= rho I, so I lies in [T / (1 + s), T / (1 - s)], s =
2 rho / (e^(2 pi d / h) - 1). The nodes left out are bounded under tangent lines of the log-concave integrands (Prekopa:
phi_l, 1 - F and the outer integrand are log-concave), the outer ones under closed-form majorants. Everything is
evaluated in outward-rounded interval arithmetic (`float_intervals`), so each moment's interval encloses it."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np

from .errors import QuadratureRefused
from .float_intervals import (PI, TINY, UNIT, Box, down, log_one_minus, LOG1P_REACH, one_minus_exp, positive_sum, up,
                              where)

BUDGET = 1e-10                      # the relative half-width a reading guarantees; past it the reading refuses
STEP = 1 / 8                        # the outer lattice's step in u = log t
INNER = 1e-15                       # each inner integral's target relative discretisation bound
TAIL = 1e-17                        # each truncation's target relative bound
NODES = 48                          # an inner integral's nodes on each side of its centre, doubled until its tails fit
MAX_NODES = 1 << 13                 # the most nodes on each side before refusing
MAX_RMS = 64.0                      # the largest score RMS tried: a set reach, not derived (past it, a typed refusal)
LOG_ROOT_2PI = (Box.of(2.0) * PI).log() * 0.5
ONE_MINUS_E = 1.0 - Box.of(-1.0).exp()


@dataclass(frozen=True)
class Certified:
    """An interval [lo, hi] enclosing an exact value (outward-rounded interval arithmetic end to end)."""
    lo: float
    hi: float

    @property
    def value(self) -> float:
        return float(self.lo / 2 + self.hi / 2)

    def box(self) -> Box:
        return Box(np.array(self.lo), np.array(self.hi))

    @property
    def bound(self) -> float:
        """A bound on the exact value's distance from `value`."""
        return 0.0 if self.lo == self.hi else float(max(up(self.hi - self.value), up(self.value - self.lo)))

    def checked(self, what: str) -> float:
        """`value`, refused when `bound` exceeds `BUDGET` of it."""
        if not self.bound <= BUDGET * abs(self.value):
            raise QuadratureRefused(f"{what}: certified half-width {self.bound:.3g} exceeds {BUDGET:g} of "
                                    f"{self.value:.6g}")
        return self.value


@dataclass(frozen=True)
class Row:
    """A softmax row's law: ``gaussian`` keys with i.i.d. N(0, score_rms^2) scores, ``constant`` keys of score 0, a sink
    logit (None: no sink)."""
    gaussian: int
    constant: int
    score_rms: float
    sink: float | None = None

    def log_mass(self, keys: int = 0) -> Box | None:
        """log(``keys`` + K) enclosed, K = constant + e^sink the fixed part of Z (None for an empty sum): the larger
        part's log plus log(1 + the other's ratio), finite for every finite sink."""
        count = keys + self.constant
        if self.sink is None:
            return Box.of(float(count)).log() if count else None
        sink = Box.of(self.sink)
        if not count:
            return sink
        log_count = Box.of(float(count)).log()
        top, low = (sink, log_count) if self.sink >= log_count.hi else (log_count, sink)
        return top + (1.0 + (low - top).exp()).log()

    def sink_weight(self) -> Box:
        """e^sink enclosed (0 without a sink)."""
        return Box.of(0.0) if self.sink is None else Box.of(self.sink).exp()


# ----- the inner integrals: log phi_l and log F, enclosed --------------------------------------------------------------

def _omega(log_x: np.ndarray) -> np.ndarray:
    """Lambert W(e^log_x) by Newton on w + log w = log_x; only a tilt or tangent point, so any positive value keeps the
    enclosures valid."""
    w = np.where(log_x > 1, log_x - np.log(np.maximum(log_x, 1.0)), np.maximum(np.exp(np.minimum(log_x, 1.0)), 1e-300))
    for _ in range(12):
        w = np.maximum(w * (1 + log_x - np.log(w)) / (1 + w), 1e-300)
    return w


def _relative_strip(log_ratio: Box, d, h) -> Box:
    """2 e^R / (e^x - 1), x = 2 pi d / h, enclosed as 2 e^(R - x) / (1 - e^-x) (no overflow where R and x are large)."""
    x = Box.of(2.0 * np.asarray(d)) * PI / h
    return 2.0 * (log_ratio - x).exp() / one_minus_exp(x)


def _tail(log_end: Box, slope: np.ndarray, h) -> np.ndarray:
    """An upper bound on log Sum_{k >= 1} f(x_end + k h) for f log-concave with log f(x_end) in ``log_end`` and log-slope at
    most ``slope`` there (away from the kept nodes): under the tangent line, a geometric sum; inf unless ``slope`` < 0."""
    step = Box.of(np.minimum(slope, -1e-300)) * h
    found = Box(log_end.hi, log_end.hi) + step - one_minus_exp(-step).log()
    return np.where(slope < 0, found.hi, np.inf)


def _log_sum(a, b) -> np.ndarray:
    """An upper bound on log(e^a + e^b): max + log(1 + e^(min - max)), enclosed (inf where either is)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    top, low = np.maximum(a, b), np.minimum(a, b)
    finite = np.isfinite(top) & (low > -np.inf)
    top_, low_ = np.where(finite, top, 0.0), np.where(finite, low, 0.0)
    found = (Box.of(top_) + (1.0 + (Box.of(low_) - top_).exp()).log()).hi
    return np.where(finite, found, top)


def _enclosed(log_terms: Box, h, log_outside: np.ndarray, strip: Box) -> tuple[Box, np.ndarray]:
    """(log of the integral, per row whether the left-out nodes are within `TAIL` of the sum) from the kept nodes'
    trapezoid sum (terms e^log_terms, rows along axis 0), the left-out nodes' log bound and the strip bound: [T / (1 +
    s), (T + h outside) / (1 - s)], scaled by each row's largest term."""
    top = np.max(log_terms.hi, axis=-1)
    total = positive_sum((log_terms - top[..., None]).exp()) * h
    outside = up((Box.of(log_outside) - top).exp().hi * h)
    s = strip.hi
    if not np.all(s < 1):
        raise QuadratureRefused("softmax moments: a strip bound of 1 or more")
    scaled = Box(np.maximum(down(total.lo / up(1.0 + s)), 0.0), up(up(total.hi + outside) / down(1.0 - s)))
    return scaled.log() + top, outside <= TAIL * total.lo


def _per_row(rows: int, attempt, what: str) -> Box:
    """Each row's enclosure from ``attempt(rows, count)`` at the first node count (`NODES`, doubling) whose left-out
    nodes fit that row: a function of the row's own arguments, whatever rows it is computed beside."""
    lo, hi = np.empty(rows), np.empty(rows)
    pending, count = np.arange(rows), NODES
    while pending.size:
        if count > MAX_NODES:
            raise QuadratureRefused(f"{what}: inner tails beyond {MAX_NODES} nodes")
        found, fits = attempt(pending, count)
        lo[pending[fits]], hi[pending[fits]] = found.lo[fits], found.hi[fits]
        pending, count = pending[~fits], count * 2
    return Box(lo, hi)


def _nodes(centre: np.ndarray, h: np.ndarray, count: int) -> Box:
    """The exact nodes centre + k h, |k| <= count, enclosed (rows along axis 0)."""
    k = np.arange(-count, count + 1, dtype=float)
    return Box.of(centre[:, None]) + Box.of(k) * Box.of(h[:, None])


def _rms(sigma) -> tuple[Box, float]:
    """(the score RMS enclosed, a float inside it for the free choices)."""
    s_box = sigma if isinstance(sigma, Box) else Box.of(float(sigma))
    return s_box, float(s_box.lo / 2 + s_box.hi / 2)


def _tilted(sigma, u: np.ndarray, l: int, scale: Box | None = None) -> Box:
    """log phi_l(e^u S) enclosed, log S = ``scale`` (None: 0), ``sigma`` a float or an enclosure. Shifting z = w + c:
    phi_l = e^(c (l sigma - c / 2)) J, J = E exp(-a w - e^(y + sigma w)), a = c - l sigma, y = u + sigma c, the shift c
    near the Jensen optimum. Strip: |integrand(w + i d)| integrates to e^(d^2/2) J(y + log cos sigma d) <= e^R J, R =
    d^2/2 + b (sigma^2/2 - log(1 - sigma^2 d^2 / 2)) + (a + sigma b)^2 / 2, b = e^(y + sigma^2/2): J(y') <= e^(-b (1 +
    y' - log b) + (a + sigma b)^2 / 2) under the tangent e^s >= b (1 + s - log b), cos x >= 1 - x^2/2, and J >= e^-b by
    Jensen. At sigma 0, x = 1: phi_l = e^(-e^u S)."""
    s_box, sf = _rms(sigma)
    shift = Box.of(0.0) if scale is None else scale
    if s_box.hi == 0:
        return -(Box.of(u) + shift).exp()
    pull = Box.of(float(l)) * s_box
    c = l * sf - _omega(2 * math.log(sf) + u + shift.hi + l * sf ** 2 + sf ** 2 / 2) / sf
    a, y = Box.of(c) - pull, Box.of(u) + s_box * c + shift
    half_var = s_box.square() * 0.5
    b = (y + half_var).exp()
    excess = (a + s_box * b).square() * 0.5
    # the strip half-width and step per row, chosen in floats (any choice is valid)
    # (strip widths up to 12, and ones near the optimum 1 / sqrt(1 + sigma^2 b) where sigma^2 b is large)
    theta = np.linspace(0.05, 1.35, 27)
    b_f, shift_f = b.hi[:, None], excess.hi[:, None]
    d = np.concatenate([np.broadcast_to(np.minimum(theta / sf, 12.0), b_f.shape[:1] + theta.shape),
                        np.minimum(theta * (12.0 / 1.35) / np.sqrt(1.0 + sf * sf * b_f), theta / sf)], axis=1)
    ratio = d * d / 2 + b_f * (sf ** 2 / 2 - np.log1p(-(sf * d) ** 2 / 2)) + shift_f
    steps = 2 * math.pi * d / (ratio + math.log(2 / INNER + 1))
    best = np.argmax(steps, axis=1)
    d, h = d[np.arange(len(best)), best], steps[np.arange(len(best)), best]
    log_ratio = Box.of(d).square() * 0.5 + b * (half_var - (1.0 - (s_box * d).square() * 0.5).log()) + excess
    strip = _relative_strip(log_ratio, d, h)
    # the integrand's mode: g(w) = -w - a - sigma e^(y + sigma w) = 0, g concave and decreasing, so Newton from a point
    # where g <= 0 (where the exponential alone is -a, or 0) converges monotonically
    with np.errstate(divide="ignore"):
        centre = np.maximum((np.log(np.maximum(-a.hi, 0.0) / sf) - y.hi) / sf, 0.0)
    for _ in range(30):
        grow = np.exp(np.minimum(y.hi + sf * centre, 700.0))
        centre = centre + (-centre - a.hi - sf * grow) / (1 + sf * sf * grow)

    def attempt(rows, count):
        w = _nodes(centre[rows], h[rows], count)
        a_, y_ = a[rows][:, None], y[rows][:, None]
        grow = (y_ + s_box * w).exp()
        log_terms = -(w.square() * 0.5) - a_ * w - grow - LOG_ROOT_2PI
        slope = -w - a_ - s_box * grow
        outside = _log_sum(_tail(log_terms[:, 0], (-slope[:, 0]).hi, h[rows]),
                           _tail(log_terms[:, -1], slope[:, -1].hi, h[rows]))
        return _enclosed(log_terms, h[rows], outside, strip[rows])
    log_j = _per_row(len(u), attempt, f"softmax moments at score RMS {sf:g}")
    return log_j + Box.of(c) * (pull - Box.of(c) * 0.5)


def _complement(sigma, u: np.ndarray) -> Box:
    """log(1 - F(u)) = E[1 - exp(-e^(u + sigma z))] enclosed, ``sigma`` a float or an enclosure. Strip: |1 - e^-c| <=
    min(|c|, 2) for Re c >= 0 (|sigma d| < pi/2), so |integrand(z + i d)| integrates to <= e^(d^2/2) E min(2, e^(u +
    sigma z)) <= rho (1 - F), rho = 2 e^(d^2/2) / (1 - 1/e), as 1 - e^-y >= (1 - 1/e) min(1, y). At sigma 0: log(1 -
    e^(-e^u))."""
    s_box, sf = _rms(sigma)
    if s_box.hi == 0:
        return one_minus_exp(Box.of(u).exp()).log()
    candidates = np.minimum(np.linspace(0.05, 0.95, 19) * math.pi / (2 * float(s_box.hi)), 12.0)
    steps = 2 * math.pi * candidates / (candidates ** 2 / 2 + math.log(4 / 0.632) + math.log(2 / INNER + 1))
    d, h = float(candidates[np.argmax(steps)]), float(steps.max())
    log_ratio = Box.of(d).square() * 0.5 + (Box.of(2.0) / ONE_MINUS_E).log()
    strip = _relative_strip(log_ratio, d, h)
    centre = np.full_like(u, sf)
    for _ in range(30):                     # the mode: -z + sigma g(e^(u + sigma z)) = 0, g(x) = x / (e^x - 1)
        x = np.exp(np.minimum(u + sf * centre, 700.0))
        with np.errstate(over="ignore", invalid="ignore"):          # 0 / 0 where x underflows: masked
            g = np.where(x > 1e-8, x / np.expm1(x), 1 - x / 2)
        centre = centre + (-centre + sf * g) / (1 + sf * sf * g)

    def attempt(rows, count):
        z = _nodes(centre[rows], np.full(len(rows), h), count)
        grow = (Box.of(u[rows][:, None]) + s_box * z).exp()
        rest = one_minus_exp(grow)
        log_terms = rest.log() - z.square() * 0.5 - LOG_ROOT_2PI
        # d log f / dz = -z + sigma x / (e^x - 1), e^x - 1 = (1 - e^-x) e^x; x / (e^x - 1) in (0, 1] where that underflows
        den = rest * grow.exp()
        safe = den.lo > 0
        ratio = grow / Box(np.where(safe, den.lo, 1.0), np.where(safe, den.hi, 1.0))
        slope = -z + s_box * where(safe, ratio, Box(np.zeros(safe.shape), np.ones(safe.shape)))
        outside = _log_sum(_tail(log_terms[:, 0], (-slope[:, 0]).hi, h), _tail(log_terms[:, -1], slope[:, -1].hi, h))
        return _enclosed(log_terms, h, outside, Box(np.full(len(rows), strip.lo), np.full(len(rows), strip.hi)))
    return _per_row(len(u), attempt, f"softmax moments at score RMS {sf:g}")


def inner(sigma, u: np.ndarray, l: int) -> Box:
    """log phi_l(e^u) (`_tilted`); for l = 0, log F(u) also through log(1 - q) where q = 1 - F is small, the tighter end
    of each kept."""
    found = _tilted(sigma, u, l)
    if l:
        return found
    q = _complement(sigma, u).exp()
    small = q.hi <= LOG1P_REACH
    via_q = log_one_minus(Box(np.where(small, q.lo, 0.0), np.where(small, q.hi, 0.0)))
    return Box(np.where(small, np.maximum(via_q.lo, found.lo), found.lo),
               np.where(small, np.minimum(via_q.hi, found.hi), found.hi))


class Table:
    """Enclosures ``compute(l, w)`` on the lattice w = index ``unit``, computed on demand: each a function of its own
    arguments (`_per_row`), so a reading never depends on what was read before it."""

    def __init__(self, compute, unit: float):
        self.compute, self.unit = compute, unit
        self.known: dict = {}

    def read(self, l: int, index: np.ndarray) -> Box:
        """The enclosures at the lattice ``index`` (an integer array of any shape)."""
        keys, lo, hi = self.known.get(l, (np.empty(0, dtype=np.int64), np.empty(0), np.empty(0)))
        new = np.setdiff1d(np.unique(index), keys)
        if new.size:
            found = self.compute(l, new * self.unit)
            keys, lo, hi = np.concatenate([keys, new]), np.concatenate([lo, found.lo]), np.concatenate([hi, found.hi])
            order = np.argsort(keys)
            keys, lo, hi = keys[order], lo[order], hi[order]
            self.known[l] = (keys, lo, hi)
        at = np.searchsorted(keys, index)
        return Box(lo[at], hi[at])


@lru_cache(maxsize=16)   # a reading's tables (any evicted one recomputes to the same bits)
def _lattice(sigma: float) -> Table:
    """log phi_l(e^u) at u = k `STEP` (`inner`), one per score RMS."""
    return Table(lambda l, u: inner(sigma, u, l), STEP)


# ----- the outer integral ---------------------------------------------------------------------------------------------

def _upper_log_f(v: float, sigma: float) -> tuple[Box, float]:
    """(an enclosure of a bound on log F at v, its slope -b): F(v') <= exp(-b (1 + v' - log b) + sigma^2 b^2 / 2) for every
    v' (the tangent e^s >= b (1 + s - log b)), b a float near v's optimum."""
    b = float(_omega(np.array(2 * math.log(sigma) + v))) / sigma ** 2
    log_b = Box.of(b).log()
    return -(Box.of(b) * (1.0 + Box.of(v) - log_b)) + Box.of(sigma).square() * Box.of(b).square() * 0.5, -b


def _closed(row: Row, m: int) -> Certified:
    """(G + K)^-m: every weight fixed at 1 / (G + K)."""
    return _finite((-(row.log_mass(row.gaussian) * float(m))).exp(), row, (), m)


def _finite(found: Box, row: Row, powers: tuple, e: int) -> Certified:
    """``found`` as a `Certified`, refused past the largest float (Z^-e of a row whose Z is below 1 / max float)."""
    if not found.hi < math.inf:
        raise QuadratureRefused(f"moment {powers, e} of {row}: beyond the largest float")
    return Certified(float(found.lo), float(found.hi))


def flat(point: Box, first: float, second: float, sigma: float) -> Certified | None:
    """A moment f(s) whose log moves at most ``slope`` |s_i| per score, ``point`` its value at equal scores, enclosed
    over the scores' law by E e^(-L) and E e^L, L = Sum_i slope sigma |z_i| (z i.i.d. standard normal): E e^(t |z|) = 2
    e^(t^2/2) Phi(t) <= e^(t sqrt(2/pi) + t^2/2) (log Phi concave), E e^(-t |z|) >= e^(-t sqrt(2/pi)) (Jensen);
    ``first`` = Sum of the slopes, ``second`` the bound's Sum of their squares over 2. None unless log E e^L is within a
    rounding unit."""
    spread = Box.of(float(first)) * sigma * (2.0 / PI).sqrt()
    log_high = spread + Box.of(float(second)) * Box.of(sigma).square()
    if not log_high.hi <= UNIT:
        return None
    found = point * Box((-spread).exp().lo, log_high.exp().hi)
    return Certified(float(found.lo), float(found.hi))


@lru_cache(maxsize=None)
def moment(row: Row, powers: tuple[int, ...], e: int = 0) -> Certified:
    """E[q_1^l_1 ... q_r^l_r Z^-e] over r distinct Gaussian keys (``powers`` = l, each >= 1; 0 if r exceeds the row's
    Gaussian keys), enclosed. Outer strip: |integrand(u + iy)| <= (cos y)^-m integrand(u + log cos y) (|E x^l e^(-tx)|
    <= E x^l e^(-Re(t) x)), so rho = (cos d)^-m <= (1 - d^2 / 2)^-m."""
    if any(l < 1 for l in powers) or e < 0:
        raise ValueError(f"powers {powers} must be positive and e {e} non-negative")
    g, sigma = row.gaussian, row.score_rms
    m, r = sum(powers) + e, len(powers)
    if not 0 <= sigma < math.inf:
        raise ValueError(f"score RMS {sigma} must be finite and non-negative")
    log_mass = row.log_mass()
    if g == 0 and log_mass is None:
        raise ValueError("a row of no key and no sink has no weights")
    if r > g:
        return Certified(0.0, 0.0)
    if m == 0 or g == 1 and log_mass is None and e == 0:      # the lone key's weight is 1
        return Certified(1.0, 1.0)
    if sigma == 0 or g == 0:
        return _closed(row, m)
    if log_mass is not None:            # q_i <= x_i / K, 1 / Z <= 1 / K, E x^l = e^(l^2 sigma^2 / 2)
        bound = (Box.of(float(sum(l * l for l in powers))) * Box.of(sigma).square() * 0.5 - log_mass * float(m)).exp()
        if bound.hi <= TINY:            # below the least float: [0, the bound]
            return Certified(0.0, float(bound.hi))
    # log of the weights' product moves by l_i - m q_i, at most m, per Gaussian score
    near = flat(_closed(row, m).box(), g * m, g * m * m / 2, sigma)
    if near is not None:
        return near
    if sigma > MAX_RMS or m > 18:
        raise QuadratureRefused(f"softmax moments at score RMS {sigma:g}, degree {m}: beyond the quadrature's reach")
    n = g - r
    lattice = _lattice(sigma)
    constant = -Box.of(float(math.factorial(m - 1))).log()           # -log Gamma(m), (m - 1)! exact below 2^53

    def fixed(u: Box) -> Box:
        """K e^u, the fixed part's exponent."""
        return Box.of(np.zeros(np.shape(u.lo))) if log_mass is None else (log_mass + u).exp()

    def logs(lo, hi) -> Box:
        u = Box.of(np.arange(lo, hi + 1) * STEP)
        value = constant + u * float(m) - fixed(u)
        for l in sorted(set(powers)):
            value = value + lattice.read(l, np.arange(lo, hi + 1)) * float(powers.count(l))
        return value + lattice.read(0, np.arange(lo, hi + 1)) * float(n) if n else value

    def right_tail(hi) -> float:
        """Log of a bound on the outer nodes past index hi, under a majorant linear in u: a geometric sum."""
        u = hi * STEP
        grow = fixed(Box.of(u))
        level, slope = constant + Box.of(u) * float(m) - grow, (float(m) - grow).hi
        for l in powers:
            # the bound decreases in its point: read it at the enclosed point's lower end
            bound, rate = _upper_log_f(float((Box.of(u) + Box.of(float(l)) * Box.of(sigma).square()).lo), sigma)
            level, slope = level + Box.of(float(l * l)) * Box.of(sigma).square() * 0.5 + bound, up(slope + rate)
        if n:
            bound, rate = _upper_log_f(u, sigma)
            level, slope = level + bound * float(n), (Box.of(slope) + Box.of(rate) * float(n)).hi
        return float(_tail(level, np.array(slope), STEP))

    def left_tail(lo) -> float:
        """Log of a bound on the outer nodes before index lo: the integrand is at most e^(constant + m u) prod E x^l."""
        level = constant + Box.of(float(sum(l * l for l in powers))) * Box.of(sigma).square() * 0.5 \
            + Box.of(lo * STEP * m)
        return float(_tail(level, np.array(-float(m)), STEP))

    centre = round(-np.logaddexp(math.log(g) + sigma ** 2 / 2, -np.inf if log_mass is None else log_mass.hi) / STEP)
    lo, hi = centre - 160, centre + 96
    while True:
        value = logs(lo, hi)
        floor = math.log(STEP) + float(value.lo.max())         # a lower estimate of the integral's log, to place ends
        if left_tail(lo) + math.log(STEP) > math.log(TAIL) + floor:
            lo -= 64
        elif right_tail(hi) + math.log(STEP) > math.log(TAIL) + floor:
            hi += 64
        else:
            break
        if hi - lo > 1 << 13 or hi * STEP > 700:           # beyond, t = e^u overflows
            raise QuadratureRefused(f"moment {powers, e} of {row}: no decaying majorant of the outer tails")
    outside = _log_sum(left_tail(lo), right_tail(hi))
    d = float(np.linspace(0.05, 1.35, 27)[np.argmin([2 * (1 - x * x / 2) ** -m / math.expm1(2 * math.pi * x / STEP)
                                                      for x in np.linspace(0.05, 1.35, 27)])])
    rho = Box.of(1.0)
    for _ in range(m):
        rho = rho / (1.0 - Box.of(d).square() * 0.5)
    strip = _relative_strip(rho.log(), d, STEP)
    return _finite(_enclosed(value, STEP, outside, strip)[0].exp(), row, powers, e)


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
    """E prod_j P_kj(w_j) as {(Gaussian powers, e, power of E = e^sink): exact coefficient} over `moment`s: each factor (k,
    Gaussian weights or None for ones, constant part (rational, multiple of E)) takes its constant keys and sink (their
    common weight 1/Z) or its Gaussian keys; the latter expand over partitions pi into distinct keys with D(pi), the sum
    over distinct keys of prod_blocks prod_j w_j(key), by Moebius inversion of the unconstrained sums N(tau)."""
    g = row.gaussian
    found: dict = {}
    for gaussian in itertools.product((False, True), repeat=len(factors)):
        on = tuple(j for j, x in enumerate(gaussian) if x)
        common = {0: Fraction(1)}               # a polynomial in E
        for j, x in enumerate(gaussian):
            if not x:
                product: dict = {}
                for p, c in common.items():
                    for i, f in enumerate(factors[j][2]):       # (rational, multiple of E)
                        product[p + i] = product.get(p + i, 0) + c * f
                common = {p: c for p, c in product.items() if c}
        if not common:
            continue
        e = sum(k for (k, _, _), x in zip(factors, gaussian) if not x)
        for pi in set_partitions(on):
            def unconstrained(blocks):
                weighted = [factors[j][1] for b in blocks for j in b if factors[j][1] is not None]
                return sum(math.prod(w) for w in zip(*weighted)) if weighted else g
            distinct = sum(mobius(tau) * math.prod(unconstrained([pi[i] for i in t]) for t in tau)
                           for tau in set_partitions(tuple(range(len(pi)))))
            parts = tuple(sorted((sum(factors[j][0] for j in b) for b in pi), reverse=True))
            for power, c in common.items():
                key = (parts, e, power)
                found[key] = found.get(key, 0) + c * distinct
    return found


@lru_cache(maxsize=None)
def _expected(row: Row, poly: PowerSums) -> Certified:
    """E ``poly`` over ``row``'s law (the sink's weight is no key's), enclosed. Each term is first made homogeneous of the
    top degree D by the factor H^(D - d), H = Sum_i q_i + (C + E) / Z = 1 (E = e^sink), and the coefficients of each
    moment collected exactly as polynomials in E: a polynomial positive on the simplex then reads moments with little
    cancellation between them."""
    g, top = row.gaussian, max((sum(k for k, _ in f) for _, f in poly.terms), default=0)
    one = (1, None, (Fraction(row.constant), Fraction(int(row.sink is not None))))
    coefficients: dict = {}
    for coefficient, factors in poly.terms:
        expanded = []
        for k, w in factors:
            if w is not None and len(w) != g + row.constant:
                raise ValueError(f"power sum weights of {len(w)} keys against {g + row.constant}")
            weights = None if w is None else tuple(map(Fraction, w))
            constant = Fraction(row.constant) if w is None else sum(weights[g:], Fraction(0))
            expanded.append((k, None if w is None else weights[:g], (constant, Fraction(0))))
        degree = sum(k for k, _ in factors)
        for key, value in _patterns(row, (*expanded, *[one] * (top - degree))).items():
            coefficients[key] = coefficients.get(key, 0) + Fraction(coefficient) * value
    sink = row.sink_weight()
    total = Box.of(0.0)
    for (parts, e, power), coefficient in coefficients.items():
        if coefficient:
            found = moment(row, parts, e)
            term = Box.rational(coefficient) * Box(np.array(found.lo), np.array(found.hi))
            for _ in range(power):
                term = term * sink
            total = total + term
    return Certified(float(total.lo), float(total.hi))
