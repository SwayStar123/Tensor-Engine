"""Outward-rounded float interval arithmetic on numpy arrays. Under IEEE round-to-nearest each +, -, x, / is within half
an ulp of the exact result (subnormals included; past the largest float it is inf), so one `np.nextafter` step outward
encloses it. Plain floats and arrays taken as operands are exact values. exp, log and 1 - e^-y are enclosed by series
with proved remainders evaluated in this arithmetic (directed rounding for series of positive terms), never by libm's
accuracy; their argument reductions are exact (`np.ldexp`, `np.frexp`, Sterbenz) or enclosed. Round-to-nearest is
checked at import (`check_round_to_nearest`)."""
from __future__ import annotations

import operator
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .errors import RoundingModeError

_EXP_TERMS = 18         # e^t = Sum_{j <= 18} t^j / j! + R, 0 <= R <= 2 t^19 / 19! for 0 <= t <= 0.35 (e^t < 2)
_EXP_REMAINDER = 2.0 ** -84         # 2 t^19 / 19! at t = 0.35: 3.6e-26
_EXPM1_REMAINDER = 2.0 ** -82       # the same over t (`_exp_minus_one`'s relative remainder): 1.02e-25
_ATANH_TERMS = 12       # the atanh series' terms (`_log_point`)
_ATANH_REMAINDER = 2.0 ** -70       # |s|^26 / (27 (1 - s^2)) at |s| = 0.172: 5.1e-22
_LOG1P_TERMS = 14       # the log(1 - q) series' terms (`log_one_minus`)
_LOG1P_REMAINDER = 2.0 ** -59       # q^14 / (15 (1 - q)) at q = 1/16: 9.9e-19
LOG1P_REACH = 1 / 16    # the largest q `log_one_minus` takes


def down(x):
    with np.errstate(over="ignore"):
        return np.nextafter(x, -np.inf)


def up(x):
    with np.errstate(over="ignore"):            # past the largest float: inf, still an upper bound
        return np.nextafter(x, np.inf)


@dataclass(frozen=True)
class Box:
    """Arrays lo <= hi enclosing exact real values (an infinite end: unbounded). The indeterminate end forms take their
    interval values: inf - inf any real, 0 x inf 0, inf / inf any real of its sign; a NaN operand is refused."""
    lo: np.ndarray
    hi: np.ndarray

    @staticmethod
    def of(x) -> Box:
        """The exact float(s) ``x``."""
        x = np.asarray(x, dtype=float)
        return Box(x, x)

    @staticmethod
    def rational(q: Fraction) -> Box:
        """A rational: float() is correctly rounded, so one step either side encloses it."""
        x = float(q)
        return Box.of(x) if Fraction(x) == q else Box(down(x), up(x))

    def __add__(self, other) -> Box:
        other = _operand(self, other, "+")
        with np.errstate(invalid="ignore"):
            lo, hi = self.lo + other.lo, self.hi + other.hi
        return Box(down(np.where(np.isnan(lo), -np.inf, lo)), up(np.where(np.isnan(hi), np.inf, hi)))

    __radd__ = __add__

    def __neg__(self) -> Box:
        return Box(-self.hi, -self.lo)

    def __sub__(self, other) -> Box:
        return self + -_box(other)

    def __rsub__(self, other) -> Box:
        return _box(other) - self

    def __mul__(self, other) -> Box:
        other = _operand(self, other, "x")
        with np.errstate(over="ignore", invalid="ignore"):
            products = [np.nan_to_num(x * y, nan=0.0, posinf=np.inf, neginf=-np.inf)
                        for x in (self.lo, self.hi) for y in (other.lo, other.hi)]
        return Box(down(np.minimum.reduce(products)), up(np.maximum.reduce(products)))

    __rmul__ = __mul__

    def __truediv__(self, other) -> Box:
        other = _operand(self, other, "/")
        if not (np.all(other.lo > 0) or np.all(other.hi < 0)):
            raise ValueError("interval division by an interval that may hold 0")
        low, high = [], []
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for x in (self.lo, self.hi):
                for y in (other.lo, other.hi):
                    q, positive = x / y, (x > 0) == (y > 0)
                    low.append(np.where(np.isnan(q), np.where(positive, 0.0, -np.inf), q))
                    high.append(np.where(np.isnan(q), np.where(positive, np.inf, 0.0), q))
        return Box(down(np.minimum.reduce(low)), up(np.maximum.reduce(high)))

    def __rtruediv__(self, other) -> Box:
        return _box(other) / self

    def __getitem__(self, index) -> Box:
        return Box(self.lo[index], self.hi[index])

    def square(self) -> Box:
        """x^2, the tighter enclosure of an interval holding 0."""
        low = np.where((self.lo <= 0) & (self.hi >= 0), 0.0, np.minimum(self.lo * self.lo, self.hi * self.hi))
        return Box(np.where(low == 0, 0.0, down(low)), up(np.maximum(self.lo * self.lo, self.hi * self.hi)))

    def exp(self) -> Box:
        _refuse_nan(self, "exp")
        return Box(_exp_point(self.lo, lower=True), _exp_point(self.hi, lower=False))

    def log(self) -> Box:
        """log on positive values (-inf at a lower end 0)."""
        _refuse_nan(self, "log")
        if np.any(self.lo < 0):
            raise ValueError("log of an interval reaching below 0")
        return Box(_log_point(self.lo, lower=True), _log_point(self.hi, lower=False))

    def sqrt(self) -> Box:
        """sqrt on non-negative values: IEEE sqrt is correctly rounded, so one step outward encloses it."""
        if np.any(self.lo < 0):
            raise ValueError("sqrt of an interval reaching below 0")
        return Box(np.maximum(down(np.sqrt(self.lo)), 0.0), np.where(self.hi == 0, 0.0, up(np.sqrt(self.hi))))

    def __pow__(self, k: int) -> Box:
        """x^k for an integer k >= 0 by repeated squaring."""
        result, base = Box.of(np.ones_like(self.lo)), self
        while k:
            if k & 1:
                result = result * base
            base, k = base.square(), k >> 1
        return result

    def clamped(self) -> Box:
        """The part at or above 0 (both ends raised to 0)."""
        return Box(np.maximum(self.lo, 0.0), np.maximum(self.hi, 0.0))

    def width(self) -> np.ndarray:
        return up(self.hi - self.lo)


def _box(x) -> Box:
    return x if isinstance(x, Box) else Box.of(x)


def _refuse_nan(x: Box, what: str) -> None:
    if np.any(np.isnan(x.lo) | np.isnan(x.hi)):
        raise ValueError(f"{what} of a NaN end: no enclosure")


def _operand(x: Box, other, what: str) -> Box:
    """``other`` as a Box, both operands refused with a NaN end."""
    other = _box(other)
    _refuse_nan(x, what)
    _refuse_nan(other, what)
    return other


def where(mask, a: Box, b: Box) -> Box:
    return Box(np.where(mask, a.lo, b.lo), np.where(mask, a.hi, b.hi))


def positive_sum(x: Box, axis: int = -1) -> Box:
    """Sum of non-negative terms along ``axis``: any summation order of n terms is within (n - 1) u Sum x of the exact sum
    (Higham, Accuracy and Stability of Numerical Algorithms, 2002, eq. 4.4), so fl(Sum lo) and fl(Sum hi) move outward by
    n u (1 + 1e-6) of themselves, then one step."""
    _refuse_nan(x, "positive_sum")
    if np.any(x.lo < 0):
        raise ValueError("positive_sum of an interval reaching below 0")
    n = x.lo.shape[axis]
    slack = n * np.finfo(float).eps / 2 * (1 + 1e-6)
    with np.errstate(over="ignore", invalid="ignore"):
        lo, hi = x.lo.sum(axis=axis), x.hi.sum(axis=axis)
        # a lower sum past the largest float: the largest term is still below the exact sum
        low = np.where(np.isinf(lo), x.lo.max(axis=axis, initial=0.0), down(lo - up(lo * slack)))
    return Box(np.maximum(low, 0.0), up(hi + up(hi * slack)))


def positive_inner(a: Box, b: Box) -> Box:
    """The matrix of inner products of a's rows with b's rows, boxes of non-negative values (a lower end below 0 read as
    0): each end's float sum of products within gamma_k of its exact one (Higham 2002, eq. 3.13; any order), plus k
    halves of the least subnormal for underflowing products (a subnormal sum is exact). numpy's own loops, not BLAS."""
    k = a.lo.shape[-1]
    gamma = k * UNIT * (1 + 1e-6)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        lo = np.einsum("ik,jk->ij", np.maximum(a.lo, 0.0), np.maximum(b.lo, 0.0))
        hi = np.einsum("ik,jk->ij", a.hi, b.hi)
        low = np.where(np.isinf(lo), 0.0, down(down(lo - up(lo * gamma)) - k * TINY))     # past the largest float: 0
    return Box(np.maximum(low, 0.0), up(up(hi + up(hi * gamma)) + k * TINY))


# ----- constants and elementary functions ----------------------------------------------------------------------------

UNIT = np.finfo(float).eps / 2
TINY = np.finfo(float).smallest_subnormal
LN2 = Box(down(0.6931471805599453), up(0.6931471805599453))     # the correctly rounded literal, one step either side
PI = Box(down(3.141592653589793), up(3.141592653589793))
# ln 2 = LN2_HIGH + [LN2_LOW]: LN2_HIGH has 21 trailing zero bits, so k LN2_HIGH is exact for |k| < 2^21
LN2_HIGH = 0.693147180369123816490
LN2_LOW = Box(down(1.90821492927058770002e-10), up(1.90821492927058770002e-10))


def _positive_series(t: np.ndarray, coefficient, terms: int):
    """(fl(p), relative error bound) of p(t) = Sum_{j <= terms} t^j / coefficient(j) for t >= 0 and
    integer-valued coefficients below 2^53, by Horner h <- fl(1 / c_j) + t h: every quantity is non-negative, so each
    step's two roundings and the reciprocal's multiply by (1 + delta), |delta| <= u, and fl(p) lies within (1 +- u)^(3n +
    2) of p, n the steps (Higham 2002, sec. 5.1); (3n + 2) u (1 + 1e-6) bounds that for n u < 1e-6."""
    h = np.full_like(t, 1.0 / coefficient(terms))
    for j in range(terms - 1, -1, -1):
        h = 1.0 / coefficient(j) + t * h
    return h, (3 * terms + 2) * UNIT * (1 + 1e-6)


def _widened(value: np.ndarray, slack, remainder=0.0) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) bounds on x + R, given fl(x) = ``value`` within relative ``slack`` of x >= 0 (the 1e-6 margin of
    `_positive_series` covers slack^2) and 0 <= R <= ``remainder``: each added before its outward step."""
    margin = up(value * slack)
    return down(value - margin), up(up(value + margin) + remainder)


def _exp_positive(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) bounds on e^t for 0 <= t <= 0.35: the Taylor sum to t^18 / 18! (`_positive_series`), plus for the
    upper bound the Lagrange remainder (`_EXP_REMAINDER`)."""
    value, slack = _positive_series(t, _FACTORIAL, _EXP_TERMS)
    return _widened(value, slack, _EXP_REMAINDER)


def _FACTORIAL(j):
    return float(np.prod(np.arange(1, j + 1), dtype=float))


def _reduced(x: np.ndarray) -> tuple[np.ndarray, Box]:
    """(k, r) with x = k ln 2 + r, |r| <= 0.35 (x - k LN2_HIGH enclosed, k [LN2_LOW] enclosed)."""
    with np.errstate(invalid="ignore", over="ignore"):
        k = np.rint(np.clip(np.nan_to_num(x * 1.4426950408889634), -1100, 1100))
        head = np.nan_to_num(x - k * LN2_HIGH)       # an infinite x is set by `_exp_point`'s range
    return k, Box(down(head), up(head)) - Box.of(k) * LN2_LOW


def _exp_point(x: np.ndarray, lower: bool) -> np.ndarray:
    """A lower (``lower``) or upper bound on e^x: e^r from `_exp_positive` (1 / e^-r for r < 0), then the exact scaling
    by 2^k (one step outward covers a subnormal result)."""
    x = np.asarray(x, dtype=float)
    k, r = _reduced(x)
    t = r.lo if lower else r.hi
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):     # out-of-range ends: set below
        positive = t >= 0
        small, large = _exp_positive(np.abs(t))
        magnitude = np.where(positive == lower, small, large)
        e_r = np.where(positive, magnitude, (down if lower else up)(1.0 / magnitude))
        value = np.ldexp(e_r, k.astype(int))
        value = np.maximum(down(value), 0.0) if lower else up(value)      # e^x > 0
    value = np.where(x <= -746, 0.0 if lower else 5e-324, value)
    return np.where(x >= 710, np.finfo(float).max if lower else np.inf, value)


def _odd(j):
    return float(2 * j + 1)


def _log_point(y: np.ndarray, lower: bool) -> np.ndarray:
    """A bound on log y, y > 0: y = m 2^e exactly with m in [1/sqrt 2, sqrt 2), log y = e ln 2 + 2 atanh s, s = (m - 1) /
    (m + 1) bounded by directed division (m - 1 exact, Sterbenz), atanh |s| = |s| Sum_{j <= 12} s^2j / (2j + 1) + R,
    0 <= R <= |s|^27 / (27 (1 - s^2)) <= `_ATANH_REMAINDER` |s| for |s| <= 0.172."""
    y = np.asarray(y, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        m, e = np.frexp(np.where(y > 0, y, 1.0))
        small = m < 0.7071067811865476
        m, e = np.where(small, 2 * m, m), np.where(small, e - 1, e).astype(float)
        num = m - 1.0
        s_low = down(num / np.where(num >= 0, up(m + 1.0), down(m + 1.0)))
        s_high = up(num / np.where(num >= 0, down(m + 1.0), up(m + 1.0)))
        s = s_low if lower else s_high
        a = np.abs(s)
        series, slack = _positive_series(a * a, _odd, _ATANH_TERMS)
        # atanh |s| = a Sum + R: fl(a series) within slack + u of a Sum
        small_end, large_end = _widened(a * series, slack + UNIT, up(a * _ATANH_REMAINDER))
        # odd: a lower bound of atanh s is the small end for s >= 0, minus the large end for s < 0
        half = np.where(s >= 0, small_end if lower else large_end, -(large_end if lower else small_end))
        scaled = Box.of(e) * LN2_HIGH + Box.of(e) * LN2_LOW
        step = down if lower else up
        value = step(step(2.0 * half) + (scaled.lo if lower else scaled.hi))
    value = np.where(y == np.inf, np.inf, value)
    return np.where(y > 0, value, -np.inf)


def _exp_minus_one(t: np.ndarray, lower: bool) -> np.ndarray:
    """A bound on e^t - 1 = t Sum_{j <= 17} t^j / (j + 1)! + R for 0 <= t <= 0.35, 0 <= R <= 2 t^19 / 19! <=
    `_EXPM1_REMAINDER` t."""
    series, slack = _positive_series(t, lambda j: _FACTORIAL(j + 1), _EXP_TERMS - 1)
    return _widened(t * series, slack + UNIT, up(t * _EXPM1_REMAINDER))[0 if lower else 1]


def one_minus_exp(y: Box) -> Box:
    """1 - e^-y for y >= 0 (increasing): e^-y (e^y - 1) by the positive series where y <= 0.35, else 1 - e^-y."""
    _refuse_nan(y, "one_minus_exp")
    if np.any(y.lo < 0):
        raise ValueError("one_minus_exp of an interval reaching below 0")
    def point(v, lower):
        near = Box(_exp_minus_one(np.minimum(v, 0.35), True), _exp_minus_one(np.minimum(v, 0.35), False)) \
            * Box.of(-v).exp()
        far = 1.0 - Box.of(-v).exp()
        chosen = where(v <= 0.35, near, far)
        return np.maximum(chosen.lo, 0.0) if lower else chosen.hi
    return Box(point(np.minimum(y.lo, 1e300), True), point(np.minimum(y.hi, 1e300), False))


def _integer(j):
    return float(j + 1)


def log_one_minus(q: Box) -> Box:
    """log(1 - q) for 0 <= q <= `LOG1P_REACH` (decreasing): -(q Sum_{j <= 13} q^j / (j + 1) + R), 0 <= R <= q^15 / (15 (1 -
    q)) <= `_LOG1P_REMAINDER` q."""
    if np.any((q.lo < 0) | (q.hi > LOG1P_REACH)):
        raise ValueError(f"log_one_minus beyond [0, {LOG1P_REACH}]")

    def series(v, lower):
        h, slack = _positive_series(v, _integer, _LOG1P_TERMS - 1)
        return _widened(v * h, slack + UNIT, up(v * _LOG1P_REMAINDER))[0 if lower else 1]
    return Box(-series(q.hi, False), -series(q.lo, True))


def check_round_to_nearest(add=np.add, multiply=np.multiply, divide=np.divide) -> None:
    """Raise `RoundingModeError` unless each operation's result on probes of both signs whose exact values lie between
    floats, nearer the one above or the one below (or halfway), is a float nearest it, compared in exact arithmetic."""
    signs, e = np.array([1.0, -1.0, 1.0, -1.0]), np.ldexp(1.0, -52)
    probes = [(add, operator.add, np.ones(6), np.ldexp(np.array([1.0, -1.0, 2.0, -2.0, 3.0, -3.0]), -54)),
              (multiply, operator.mul, signs * (1 + e), np.array([1 + e, 1 + e, 1 - e, 1 - e])),
              (divide, operator.truediv, signs, np.array([3.0, 3.0, 10.0, 10.0]))]
    for operation, exactly, x, y in probes:
        for a, b, r in zip(x, y, operation(x, y)):
            exact = exactly(Fraction(a), Fraction(b))
            if any(abs(Fraction(n) - exact) < abs(Fraction(r) - exact)
                   for n in (np.nextafter(r, -np.inf), np.nextafter(r, np.inf))):
                raise RoundingModeError(f"float arithmetic does not round to nearest ({a!r}, {b!r} -> {r!r})")


check_round_to_nearest()
