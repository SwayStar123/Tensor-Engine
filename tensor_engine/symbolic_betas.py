"""Exact orders of a momentum filter's coefficients on beta clocks.

A transform's declared filter (`linear_filter.Filter`) is evaluated at symbolic betas beta_i = 1 - g_i: every
coefficient comes out an exact rational function of the gaps g_i with rational coefficients (`Gaps`), kept in lowest
terms (a multivariate gcd cancels common factors, so an order is never that of a removable pole). On clocks
g_i = c_i t^p_i (t = B/D, the base constants c_i = 1 - beta_i in (0, 1]) a polynomial's order is the least k . p over
its monomials, and its leading part the polynomial in the c_i of the monomials tying there: never identically zero (the
monomials differ), so the order holds for every base constant off the zero set of that polynomial. Its sign is read
exactly: at the executed base constants where they are given (a leading part vanishing there is refused,
`VanishingLead`), else certified on all of (0, 1)^n by its Bernstein coefficients, else left open (`lead`).
"""
from __future__ import annotations

import itertools
import math
import numbers
import operator
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

MAX_DEGREE = 64     # a gap power above this is refused (its expansion is not worth certifying)


class VanishingLead(ValueError):
    """A leading part vanishing at the given base betas: the order there is higher and is not read."""


class NotEvaluated(ValueError):
    """A filter not evaluated at symbolic betas: the stated refusal `sde` reports."""


class NotRational(NotEvaluated):
    """A filter coefficient that is not a rational function of the betas (a root, a float power, a branch on one, ...)."""


class ZeroGap(NotEvaluated):
    """A division by an identically zero gap function."""


def _add(p: dict, q: dict) -> dict:
    out = dict(p)
    for k, a in q.items():
        out[k] = out.get(k, 0) + a
    return {k: a for k, a in out.items() if a}


def _mul(p: dict, q: dict) -> dict:
    out: dict = {}
    for (k, a), (j, b) in itertools.product(p.items(), q.items()):
        key = tuple(x + y for x, y in zip(k, j))
        out[key] = out.get(key, 0) + a * b
    return {k: a for k, a in out.items() if a}


def _pow(p: dict, n: int) -> dict:
    if n * max((sum(k) for k in p), default=0) > MAX_DEGREE:
        raise NotEvaluated(f"a gap power of degree above {MAX_DEGREE}")
    out = {tuple(0 for _ in next(iter(p))): Fraction(1)}
    for _ in range(n):
        out = _mul(out, p)
    return out


def _degree(p: dict, x: int) -> int:
    return max(k[x] for k in p)


def _coefficient(p: dict, x: int, d: int) -> dict:
    """p's coefficient of g_x^d, a polynomial in the other gaps."""
    return {k[:x] + (0,) + k[x + 1:]: a for k, a in p.items() if k[x] == d}


def _monic(p: dict) -> dict:
    return _mul(p, {(0,) * len(next(iter(p))): 1 / p[max(p)]})


def _divide(p: dict, d: dict) -> dict:
    """The exact quotient p / d (lex-order division; d divides p)."""
    quotient, rest, top = {}, dict(p), max(d)
    while rest:
        m = max(rest)
        shift = tuple(a - b for a, b in zip(m, top))
        if min(shift) < 0:
            raise ArithmeticError(f"{d} does not divide {p}")
        term = {shift: rest[m] / d[top]}
        quotient = _add(quotient, term)
        rest = _add(rest, _mul(term, {k: -a for k, a in d.items()}))
    return quotient


def _pseudo_remainder(a: dict, b: dict, x: int) -> dict:
    """a reduced below b's degree in g_x by subtracting polynomial multiples of b (a's degree >= b's)."""
    db = _degree(b, x)
    lb, negative_b = _coefficient(b, x, db), {k: -c for k, c in b.items()}
    while a and _degree(a, x) >= db:
        da = _degree(a, x)
        shift = {tuple(int(i == x) * (da - db) for i in range(len(next(iter(a))))): Fraction(1)}
        a = _add(_mul(lb, a), _mul(_mul(_coefficient(a, x, da), shift), negative_b))
    return a


def _content(p: dict, x: int) -> dict:
    """The gcd of p's coefficients in g_x."""
    content = None
    for d in {k[x] for k in p}:
        content = _coefficient(p, x, d) if content is None else _gcd(content, _coefficient(p, x, d), x)
    return _monic(content)


def _gcd(p: dict, q: dict, v: int) -> dict:
    """The monic gcd of polynomials in g_0..g_{v-1}: contents and a primitive pseudo-remainder sequence in g_{v-1}."""
    if not p or not q:
        return _monic(p or q)
    if v == 0:
        return {next(iter(p)): Fraction(1)}
    x = v - 1
    cp, cq = _content(p, x), _content(q, x)
    a, b = _divide(p, cp), _divide(q, cq)
    if _degree(a, x) < _degree(b, x):
        a, b = b, a
    while b:
        r = _pseudo_remainder(a, b, x)
        a, b = b, (_divide(r, _content(r, x)) if r else {})
    return _monic(_mul(_gcd(cp, cq, x), a))


_OPERATORS = {np.add: operator.add, np.subtract: operator.sub, np.multiply: operator.mul,
              np.true_divide: operator.truediv, np.power: operator.pow, np.negative: operator.neg}


class Gaps:
    """An exact rational function num / den of the gaps g_1..g_n (polynomials as {exponents: Fraction}) in lowest
    terms, its denominator's lex-leading coefficient 1."""
    __slots__ = ("num", "den", "size")

    def __init__(self, num: dict, den: dict | None = None, size: int = 2):
        self.size = size
        one = {(0,) * size: Fraction(1)}
        num = {k: Fraction(a) for k, a in num.items() if a}
        den = one if den is None or not num else {k: Fraction(a) for k, a in den.items() if a}
        if den != one:
            common = _gcd(num, den, size)
            num, den = _divide(num, common), _divide(den, common)
            scale = {(0,) * size: 1 / den[max(den)]}
            num, den = _mul(num, scale), _mul(den, scale)
        self.num, self.den = num, den

    @classmethod
    def betas(cls, size: int = 2) -> tuple[Gaps, ...]:
        """beta_i = 1 - g_i."""
        one = (0,) * size
        return tuple(cls({one: 1, tuple(int(j == i) for j in range(size)): -1}, size=size) for i in range(size))

    def _lift(self, other) -> Gaps:
        return as_gaps(other, self.size) if isinstance(other, (Gaps, numbers.Real)) else NotImplemented

    def __add__(self, other):
        other = self._lift(other)
        if other is NotImplemented:
            return other
        return Gaps(_add(_mul(self.num, other.den), _mul(other.num, self.den)), _mul(self.den, other.den), self.size)

    __radd__ = __add__

    def __neg__(self):
        return Gaps({k: -a for k, a in self.num.items()}, self.den, self.size)

    def __sub__(self, other):
        return self + (-self._lift(other))

    def __rsub__(self, other):
        return self._lift(other) + (-self)

    def __mul__(self, other):
        other = self._lift(other)
        if other is NotImplemented:
            return other
        return Gaps(_mul(self.num, other.num), _mul(self.den, other.den), self.size)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._lift(other)
        if other is NotImplemented:
            return other
        if not other.num:
            raise ZeroGap("division by an identically zero gap function")
        return Gaps(_mul(self.num, other.den), _mul(self.den, other.num), self.size)

    def __rtruediv__(self, other):
        return self._lift(other) / self

    def __pow__(self, n: int):
        if not isinstance(n, numbers.Integral):
            raise NotRational(f"a gap function to the power {n!r} is not rational in the betas")
        if n < 0:
            if not self.num:
                raise ZeroGap("a negative power of an identically zero gap function")
            return Gaps(self.den, self.num, self.size) ** -n
        return Gaps(_pow(self.num, n), _pow(self.den, n), self.size)

    def __eq__(self, other):
        other = self._lift(other)
        if other is NotImplemented:
            return other
        return (self.num, self.den) == (other.num, other.den)

    def __hash__(self):
        # lowest terms are canonical: a constant hashes as its value (as an equal number does)
        zero = (0,) * self.size
        if set(self.num) <= {zero} and set(self.den) == {zero}:
            return hash(self.num.get(zero, Fraction(0)))
        return hash((frozenset(self.num.items()), frozenset(self.den.items())))

    def __bool__(self):
        raise NotRational(f"{self} has no truth value: a filter branching on symbolic betas is not rational in them")

    def __float__(self):
        raise NotRational(f"{self} has no float value: a filter at symbolic betas is not evaluated numerically")

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """numpy arithmetic on scalars is the exact arithmetic; any other ufunc (sqrt, exp, ...) is not rational."""
        if method == "__call__" and not kwargs and ufunc in _OPERATORS \
                and not any(isinstance(x, np.ndarray) for x in inputs):
            return _OPERATORS[ufunc](*(x.item() if isinstance(x, np.generic) else x for x in inputs))
        raise NotRational(f"numpy's {ufunc.__name__} of {self} is not rational in the betas")

    def __array_function__(self, func, types, args, kwargs):
        """Every numpy function (where, sum, ...) over a gap function is refused: only arithmetic is exact."""
        raise NotRational(f"numpy's {func.__name__} of a gap function is not rational in the betas")

    def __getattr__(self, name):
        # an object array's ufunc loop calls the element's method of the ufunc's name (np.sqrt -> x.sqrt())
        if isinstance(getattr(np, name, None), np.ufunc):
            def refused(*args, **kwargs):
                raise NotRational(f"numpy's {name} of {self} is not rational in the betas")
            return refused
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")

    def evaluate(self, gaps):
        """Its value at numeric gaps (any number type closed under + * /, e.g. mpmath's)."""
        def at(p):
            return sum(a * math.prod(g ** x for g, x in zip(gaps, k)) for k, a in p.items())
        return at(self.num) / at(self.den)

    def __repr__(self):
        return f"Gaps({self.num} / {self.den})"


@dataclass(frozen=True)
class Lead:
    """A quantity's leading order in t = B/D and the sign of its leading part: +1, -1 or None (it depends on base
    constants that were not given)."""
    order: Fraction
    sign: int | None


def _bernstein_sign(group: dict) -> int | None:
    """+1 / -1 where the polynomial is positive / negative on the open unit box (all Bernstein coefficients of one
    sign, not all zero), else None."""
    degrees = [max(k[i] for k in group) for i in range(len(next(iter(group))))]
    coefficients = []
    for j in itertools.product(*(range(d + 1) for d in degrees)):
        coefficients.append(sum(a * math.prod(Fraction(math.comb(ji, ki), math.comb(di, ki))
                                              for ji, ki, di in zip(j, k, degrees))
                                for k, a in group.items() if all(ki <= ji for ki, ji in zip(k, j))))
    if all(c >= 0 for c in coefficients):
        return 1
    if all(c <= 0 for c in coefficients):
        return -1
    return None


def _poly_lead(p: dict, powers, constants) -> Lead:
    orders = {k: sum(Fraction(x) * q for x, q in zip(k, powers)) for k in p}
    least = min(orders.values())
    group = {k: a for k, a in p.items() if orders[k] == least}
    if constants is None:
        return Lead(least, _bernstein_sign(group))
    value = sum(a * math.prod(c ** x for c, x in zip(constants, k)) for k, a in group.items())
    return Lead(least, (value > 0) - (value < 0))


def lead(x: Gaps, powers, constants=None) -> Lead | None:
    """``x``'s leading order and sign on clocks g_i = c_i t^powers_i, the c_i the ``constants`` if given; None: zero.
    Raises `VanishingLead` where its numerator's or denominator's leading part vanishes at the given constants."""
    if not x.num:
        return None
    top, bottom = _poly_lead(x.num, powers, constants), _poly_lead(x.den, powers, constants)
    if 0 in (top.sign, bottom.sign):
        raise VanishingLead(f"the leading part of {x} vanishes at the given betas")
    sign = None if None in (top.sign, bottom.sign) else top.sign * bottom.sign
    return Lead(top.order - bottom.order, sign)


def as_gaps(x, size: int = 2) -> Gaps:
    """A filter coefficient as a gap function: a real one is a constant, read exactly."""
    if isinstance(x, Gaps):
        return x
    if not isinstance(x, numbers.Real):
        raise TypeError(f"a filter coefficient {x!r} is neither real nor a gap function")
    return Gaps({(0,) * size: Fraction(x)}, size=size)


def depends_on(x: Gaps, i: int) -> bool:
    return any(k[i] for k in (*x.num, *x.den))
