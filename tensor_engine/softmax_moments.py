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
from .float_intervals import PI, Box, down, log_one_minus, LOG1P_REACH, one_minus_exp, positive_sum, up, where

TOLERANCE = 1e-10                   # the largest relative half-width a reading returns; above it the reading refuses
STEP = 1 / 8                        # the outer lattice's step in u = log t
INNER = 1e-15                       # each inner integral's target relative discretisation bound
TAIL = 1e-17                        # each truncation's target relative bound
NODES = 48                          # an inner integral's nodes on each side of its centre, doubled until its tails fit
MAX_NODES = 1 << 13                 # the most nodes on each side before refusing
MAX_RMS = 64.0                      # the largest score RMS tried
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

    @property
    def bound(self) -> float:
        """A bound on the exact value's distance from `value`."""
        return 0.0 if self.lo == self.hi else float(max(up(self.hi - self.value), up(self.value - self.lo)))

    def checked(self, what: str, tolerance: float = TOLERANCE) -> float:
        """`value`, refused when `bound` exceeds ``tolerance`` of it."""
        if not self.bound <= tolerance * abs(self.value):
            raise QuadratureRefused(f"{what}: certified half-width {self.bound:.3g} exceeds {tolerance:g} of "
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

    @property
    def mass(self) -> float:
        """K, the constant keys' and the sink's part of Z, to float precision (the enclosure reads `sink_weight`)."""
        return self.constant + (0.0 if self.sink is None else math.exp(self.sink))

    def sink_weight(self) -> Box:
        """e^sink enclosed (0 without a sink)."""
        return Box.of(0.0) if self.sink is None else Box.of(self.sink).exp()


# ----- the inner integrals: log phi_l and log F, enclosed --------------------------------------------------------------

def _omega(log_x: np.ndarray) -> np.ndarray:
    """Lambert W(e^log_x) by Newton on w + log w = log_x; only a tilt or tangent point, so any positive value keeps the
    enclosures valid."""
    w = np.where(log_x > 1, log_x - np.log(np.maximum(log_x, 1.0)), np.exp(np.minimum(log_x, 1.0)))
    for _ in range(12):
        w = np.maximum(w * (1 + log_x - np.log(w)) / (1 + w), 1e-300)
    return w


def _relative_strip(log_ratio: Box, d, h) -> Box:
    """2 e^R / (e^(2 pi d / h) - 1), enclosed."""
    return 2.0 * log_ratio.exp() / ((Box.of(2.0 * np.asarray(d)) * PI / h).exp() - 1.0)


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


def _enclosed(log_terms: Box, h, log_outside: np.ndarray, strip: Box) -> tuple[Box, bool]:
    """(log of the integral, whether the left-out nodes are within `TAIL` of the sum) from the kept nodes' trapezoid sum
    (terms e^log_terms, rows along axis 0), the left-out nodes' log bound and the strip bound: [T / (1 + s), (T + h
    outside) / (1 - s)], scaled by each row's largest term."""
    top = np.max(log_terms.hi, axis=-1)
    total = positive_sum((log_terms - top[..., None]).exp()) * h
    outside = up((Box.of(log_outside) - top).exp().hi * h)
    s = strip.hi
    if not np.all(s < 1):
        raise QuadratureRefused("softmax moments: a strip bound of 1 or more")
    scaled = Box(np.maximum(down(total.lo / up(1.0 + s)), 0.0), up(up(total.hi + outside) / down(1.0 - s)))
    return scaled.log() + top, bool(np.all(outside <= TAIL * total.lo))


def _nodes(centre: np.ndarray, h: np.ndarray, count: int) -> Box:
    """The exact nodes centre + k h, |k| <= count, enclosed (rows along axis 0)."""
    k = np.arange(-count, count + 1, dtype=float)
    return Box.of(centre[:, None]) + Box.of(k) * Box.of(h[:, None])


def _tilted(sigma: float, u: np.ndarray, l: int, scale: Box | None = None) -> Box:
    """log phi_l(e^u S) enclosed, log S = ``scale`` (None: 0). Shifting z = w + c: phi_l = e^(c (l sigma - c / 2)) J, J = E exp(-a w - e^(y + sigma w)),
    a = c - l sigma, y = u + sigma c, the shift c near the Jensen optimum. Strip: |integrand(w + i d)| integrates to
    e^(d^2/2) J(y + log cos sigma d) <= e^R J, R = d^2/2 + b (sigma^2/2 - log(1 - sigma^2 d^2 / 2)) + (a + sigma b)^2 / 2,
    b = e^(y + sigma^2/2): J(y') <= e^(-b (1 + y' - log b) + (a + sigma b)^2 / 2) under the tangent e^s >= b (1 + s - log
    b), cos x >= 1 - x^2/2, and J >= e^-b by Jensen."""
    s_box = Box.of(sigma)
    pull = Box.of(float(l)) * sigma
    shift = Box.of(0.0) if scale is None else scale
    c = l * sigma - _omega(2 * math.log(sigma) + u + shift.hi + l * sigma ** 2 + sigma ** 2 / 2) / sigma
    a, y = Box.of(c) - pull, Box.of(u) + s_box * c + shift
    half_var = s_box.square() * 0.5
    b = (y + half_var).exp()
    excess = (a + s_box * b).square() * 0.5
    # the strip half-width and step per row, chosen in floats (any choice is valid)
    theta = np.linspace(0.05, 1.35, 27)
    d = np.minimum(theta / sigma, 12.0)
    b_f, shift_f = b.hi[:, None], excess.hi[:, None]
    ratio = d * d / 2 + b_f * (sigma ** 2 / 2 - np.log1p(-(sigma * d) ** 2 / 2)) + shift_f
    steps = 2 * math.pi * d / (ratio + math.log(2 / INNER + 1))
    best = np.argmax(steps, axis=1)
    d, h = d[best], steps[np.arange(len(best)), best]
    log_ratio = Box.of(d).square() * 0.5 + b * (half_var - (1.0 - (s_box * d).square() * 0.5).log()) + excess
    strip = _relative_strip(log_ratio, d, h)
    centre = np.zeros_like(u)
    for _ in range(30):                     # the integrand's mode: -w - a - sigma e^(y + sigma w) = 0, decreasing in w
        grow = np.exp(np.minimum(y.hi + sigma * centre, 700.0))
        centre = centre + (-centre - a.hi - sigma * grow) / (1 + sigma * sigma * grow)
    count = NODES
    while True:
        w = _nodes(centre, h, count)
        a_, y_ = a[:, None], y[:, None]
        grow = (y_ + s_box * w).exp()
        log_terms = -(w.square() * 0.5) - a_ * w - grow - LOG_ROOT_2PI
        slope = -w - a_ - s_box * grow
        outside = _log_sum(_tail(log_terms[:, 0], (-slope[:, 0]).hi, h), _tail(log_terms[:, -1], slope[:, -1].hi, h))
        log_j, fits = _enclosed(log_terms, h, outside, strip)
        if fits:
            return log_j + Box.of(c) * (pull - Box.of(c) * 0.5)
        count *= 2
        if count > MAX_NODES:
            raise QuadratureRefused(f"softmax moments at score RMS {sigma:g}: inner tails beyond {MAX_NODES} nodes")


def _complement(sigma: float, u: np.ndarray) -> Box:
    """log(1 - F(u)) = E[1 - exp(-e^(u + sigma z))] enclosed. Strip: |1 - e^-c| <= min(|c|, 2) for Re c >= 0 (|sigma d| < pi/2),
    so |integrand(z + i d)| integrates to <= e^(d^2/2) E min(2, e^(u + sigma z)) <= rho (1 - F), rho = 2 e^(d^2/2) / (1 -
    1/e), as 1 - e^-y >= (1 - 1/e) min(1, y)."""
    s_box = Box.of(sigma)
    candidates = np.minimum(np.linspace(0.05, 0.95, 19) * math.pi / (2 * sigma), 12.0)
    steps = 2 * math.pi * candidates / (candidates ** 2 / 2 + math.log(4 / 0.632) + math.log(2 / INNER + 1))
    d, h = float(candidates[np.argmax(steps)]), float(steps.max())
    log_ratio = Box.of(d).square() * 0.5 + (Box.of(2.0) / ONE_MINUS_E).log()
    strip = _relative_strip(log_ratio, d, h)
    centre = np.full_like(u, sigma)
    for _ in range(30):                     # the mode: -z + sigma g(e^(u + sigma z)) = 0, g(x) = x / (e^x - 1)
        x = np.exp(np.minimum(u + sigma * centre, 700.0))
        with np.errstate(over="ignore"):
            g = np.where(x > 1e-8, x / np.expm1(x), 1 - x / 2)
        centre = centre + (-centre + sigma * g) / (1 + sigma * sigma * g)
    count = NODES
    while True:
        z = _nodes(centre, np.full_like(u, h), count)
        grow = (Box.of(u[:, None]) + s_box * z).exp()
        rest = one_minus_exp(grow)
        log_terms = rest.log() - z.square() * 0.5 - LOG_ROOT_2PI
        # d log f / dz = -z + sigma x / (e^x - 1), e^x - 1 = (1 - e^-x) e^x; x / (e^x - 1) in (0, 1] where that underflows
        den = rest * grow.exp()
        safe = den.lo > 0
        ratio = grow / Box(np.where(safe, den.lo, 1.0), np.where(safe, den.hi, 1.0))
        slope = -z + s_box * where(safe, ratio, Box(np.zeros(safe.shape), np.ones(safe.shape)))
        outside = _log_sum(_tail(log_terms[:, 0], (-slope[:, 0]).hi, h), _tail(log_terms[:, -1], slope[:, -1].hi, h))
        log_q, fits = _enclosed(log_terms, h, outside, strip)
        if fits:
            return log_q
        count *= 2
        if count > MAX_NODES:
            raise QuadratureRefused(f"softmax moments at score RMS {sigma:g}: inner tails beyond {MAX_NODES} nodes")


class _Lattice:
    """log phi_l(e^u) at u = k `STEP` per power l >= 1 and log F(u) for the other keys' power (l = 0, through log(1 - q)
    where q = 1 - F is small), enclosed, over lattice indices k, extended on demand: one per score RMS."""

    def __init__(self, sigma: float):
        self.sigma = sigma
        self.parts: dict = {}

    def _compute(self, l: int, ks: np.ndarray) -> Box:
        u = ks * STEP
        found = _tilted(self.sigma, u, l)
        if l:
            return found
        q = _complement(self.sigma, u).exp()
        small = q.hi <= LOG1P_REACH
        via_q = log_one_minus(Box(np.where(small, q.lo, 0.0), np.where(small, q.hi, 0.0)))
        return Box(np.where(small, np.maximum(via_q.lo, found.lo), found.lo),
                   np.where(small, np.minimum(via_q.hi, found.hi), found.hi))

    def read(self, l: int, lo: int, hi: int) -> Box:
        """The enclosures at lattice indices lo..hi."""
        if l not in self.parts:
            self.parts[l] = (lo, self._compute(l, np.arange(lo, hi + 1)))
        start, values = self.parts[l]
        end = start + len(values.lo) - 1
        if lo < start or hi > end:
            pieces = [self._compute(l, np.arange(lo, start))] if lo < start else []
            pieces.append(values)
            if hi > end:
                pieces.append(self._compute(l, np.arange(end + 1, hi + 1)))
            start = min(lo, start)
            values = Box(np.concatenate([p.lo for p in pieces]), np.concatenate([p.hi for p in pieces]))
            self.parts[l] = (start, values)
        return values[lo - start:hi - start + 1]


@lru_cache(maxsize=None)
def _lattice(sigma: float) -> _Lattice:
    return _Lattice(sigma)


# ----- the outer integral ---------------------------------------------------------------------------------------------

def _upper_log_f(v: float, sigma: float) -> tuple[Box, float]:
    """(an enclosure of a bound on log F at v, its slope -b): F(v') <= exp(-b (1 + v' - log b) + sigma^2 b^2 / 2) for every
    v' (the tangent e^s >= b (1 + s - log b)), b a float near v's optimum."""
    b = float(_omega(np.array(2 * math.log(sigma) + v))) / sigma ** 2
    log_b = Box.of(b).log()
    return -(Box.of(b) * (1.0 + Box.of(v) - log_b)) + Box.of(sigma).square() * Box.of(b).square() * 0.5, -b


def _closed(row: Row, m: int) -> Certified:
    """(G + K)^-m: every weight fixed at 1 / (G + K)."""
    weight = 1.0 / (Box.of(float(row.gaussian + row.constant)) + row.sink_weight())
    value = Box.of(1.0)
    for _ in range(m):
        value = value * weight
    return Certified(float(value.lo), float(value.hi))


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
    if g + row.mass == 0:
        raise ValueError("a row of no key and no sink has no weights")
    if r > g:
        return Certified(0.0, 0.0)
    if m == 0 or g == 1 and row.mass == 0 and e == 0:      # the lone key's weight is 1
        return Certified(1.0, 1.0)
    if sigma == 0 or g == 0:
        return _closed(row, m)
    if sigma > MAX_RMS or m > 18:
        raise QuadratureRefused(f"softmax moments at score RMS {sigma:g}, degree {m}: beyond the quadrature's reach")
    n = g - r
    lattice = _lattice(sigma)
    mass = Box.of(float(row.constant)) + row.sink_weight()
    constant = -Box.of(float(math.factorial(m - 1))).log()           # -log Gamma(m), (m - 1)! exact below 2^53

    def logs(lo, hi) -> Box:
        u = Box.of(np.arange(lo, hi + 1) * STEP)
        value = constant + u * float(m) - mass * u.exp()
        for l in sorted(set(powers)):
            value = value + lattice.read(l, lo, hi) * float(powers.count(l))
        return value + lattice.read(0, lo, hi) * float(n) if n else value

    def right_tail(hi) -> float:
        """Log of a bound on the outer nodes past index hi, under a majorant linear in u: a geometric sum."""
        u = hi * STEP
        grow = mass * Box.of(u).exp()
        level, slope = constant + Box.of(u) * float(m) - grow, (float(m) - grow).hi
        for l in powers:
            # the bound decreases in its point: read it at the enclosed point's lower end
            bound, rate = _upper_log_f(float((Box.of(u) + Box.of(float(l)) * Box.of(sigma).square()).lo), sigma)
            level, slope = level + Box.of(float(l * l)) * Box.of(sigma).square() * 0.5 + bound, up(slope + rate)
        if n:
            bound, rate = _upper_log_f(u, sigma)
            level, slope = level + bound * float(n), up(slope + n * rate)
        return float(_tail(level, np.array(slope), STEP))

    def left_tail(lo) -> float:
        """Log of a bound on the outer nodes before index lo: the integrand is at most e^(constant + m u) prod E x^l."""
        level = constant + Box.of(float(sum(l * l for l in powers))) * Box.of(sigma).square() * 0.5 \
            + Box.of(lo * STEP * m)
        return float(_tail(level, np.array(-float(m)), STEP))

    centre = round(-np.logaddexp(math.log(g) + sigma ** 2 / 2, math.log(row.mass) if row.mass else -np.inf) / STEP)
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
    found = _enclosed(value, STEP, outside, strip)[0].exp()
    return Certified(float(found.lo), float(found.hi))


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
