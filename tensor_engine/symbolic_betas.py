"""Exact orders of a momentum filter's coefficients on beta clocks.

A transform's declared filter (`linear_filter.Filter`) is evaluated at symbolic betas beta_i = 1 - g_i: every
coefficient comes out an exact rational function of the gaps g_i with rational coefficients (`Gaps`). On clocks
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
from dataclasses import dataclass
from fractions import Fraction

MAX_DEGREE = 64     # a gap power above this is refused (its expansion is not worth certifying)


class VanishingLead(ValueError):
    """A leading part vanishing at the given base betas: the order there is higher and is not read."""


class NotRational(ValueError):
    """A filter coefficient that is not a rational function of the betas (a root, a float power, ...)."""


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
        raise ValueError(f"a gap power of degree above {MAX_DEGREE}")
    out = {tuple(0 for _ in next(iter(p))): Fraction(1)}
    for _ in range(n):
        out = _mul(out, p)
    return out


class Gaps:
    """An exact rational function num / den of the gaps g_1..g_n (polynomials as {exponents: Fraction})."""
    __slots__ = ("num", "den", "size")

    def __init__(self, num: dict, den: dict | None = None, size: int = 2):
        self.size = size
        self.num = {k: Fraction(a) for k, a in num.items() if a}
        self.den = den if den is not None else {(0,) * size: Fraction(1)}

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
            raise ZeroDivisionError("division by an identically zero gap function")
        return Gaps(_mul(self.num, other.den), _mul(self.den, other.num), self.size)

    def __rtruediv__(self, other):
        return self._lift(other) / self

    def __pow__(self, n: int):
        if not isinstance(n, numbers.Integral):
            raise NotRational(f"a gap function to the power {n!r} is not rational in the betas")
        if n < 0:
            if not self.num:
                raise ZeroDivisionError("a negative power of an identically zero gap function")
            return Gaps(self.den, self.num, self.size) ** -n
        return Gaps(_pow(self.num, n), _pow(self.den, n), self.size)

    def __eq__(self, other):
        other = self._lift(other)
        if other is NotImplemented:
            return other
        return _mul(self.num, other.den) == _mul(other.num, self.den)

    def __hash__(self):
        # no canonical form: a constant hashes as its value (as an equal number does), any other function alike
        reference = next(iter(self.den))
        value = self.num.get(reference, Fraction(0)) / self.den[reference]
        return hash(value) if _mul(self.den, {(0,) * self.size: value}) == self.num else 0

    def __float__(self):
        raise NotRational(f"{self} has no float value: a filter at symbolic betas is not evaluated numerically")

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
