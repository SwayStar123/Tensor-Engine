"""Outward-rounded real intervals: `decimal` at `PREC` digits, + - * / rounded down for a lower end and up for an
upper one, exp / ln (correctly rounded to nearest, `decimal`'s contract) widened by one unit in the last place. A float
search proposes points; these bounds certify what it reads at them."""
from __future__ import annotations

import decimal
from decimal import Decimal
from fractions import Fraction
from typing import NamedTuple

PREC = 60
_RANGE = {"Emax": 10 ** 9, "Emin": -10 ** 9, "traps": [decimal.InvalidOperation, decimal.DivisionByZero]}
DOWN = decimal.Context(prec=PREC, rounding=decimal.ROUND_FLOOR, **_RANGE)
UP = decimal.Context(prec=PREC, rounding=decimal.ROUND_CEILING, **_RANGE)
_NEAR = decimal.Context(prec=PREC, rounding=decimal.ROUND_HALF_EVEN, **_RANGE)
ZERO, ONE, INF = Decimal(0), Decimal(1), Decimal("Infinity")
SMALL = Decimal("1e-20")        # below it expm1 and -log(1 - q) are read by their two-term bounds (no cancellation)


class I(NamedTuple):
    """A closed interval [lo, hi] of reals (ends may be infinite)."""
    lo: Decimal
    hi: Decimal

    @classmethod
    def of(cls, x) -> I:
        """The tightest interval holding a float, int or Fraction."""
        f = Fraction(x)
        n, d = Decimal(f.numerator), Decimal(f.denominator)
        return cls(DOWN.divide(n, d), UP.divide(n, d))

    def __add__(self, other: I) -> I:
        return I(DOWN.add(self.lo, other.lo), UP.add(self.hi, other.hi))

    def __neg__(self) -> I:
        return I(self.hi.copy_negate(), self.lo.copy_negate())      # exact (unary - rounds to the default context)

    def __sub__(self, other: I) -> I:
        return self + (-other)

    def __mul__(self, other: I) -> I:
        ends = [(x, y) for x in self for y in other]
        return I(min(_mul(DOWN, x, y) for x, y in ends), max(_mul(UP, x, y) for x, y in ends))

    def magnitude(self) -> Decimal:
        """An upper bound on |x| over the interval."""
        return max(self.lo.copy_abs(), self.hi.copy_abs())

    def distance(self) -> Decimal:
        """A lower bound on |x| over the interval (0 where it holds 0)."""
        return ZERO if self.lo <= 0 <= self.hi else min(self.lo.copy_abs(), self.hi.copy_abs())


def _mul(ctx: decimal.Context, x: Decimal, y: Decimal) -> Decimal:
    return ZERO if x == 0 or y == 0 else ctx.multiply(x, y)     # 0 * inf: a zero factor of a bounded product


def exp_bounds(x: Decimal) -> I:
    """e^x at a point."""
    if x.is_infinite():
        return I(ZERO, ZERO) if x < 0 else I(INF, INF)
    if x == 0:
        return I(ONE, ONE)
    r = _NEAR.exp(x)
    return I(max(DOWN.next_minus(r), ZERO), UP.next_plus(r))


def exp(x: I) -> I:
    return I(exp_bounds(x.lo).lo, exp_bounds(x.hi).hi)


def ln_bounds(x: Decimal) -> I:
    """log x at a point x > 0."""
    if x.is_infinite():
        return I(INF, INF)
    r = _NEAR.ln(x)
    return I(DOWN.next_minus(r), UP.next_plus(r))


def expm1_bounds(x: Decimal) -> I:
    """e^x - 1 at a point x >= 0 (x <= e^x - 1 <= x + x^2 for x <= 1)."""
    if x == 0:
        return I(ZERO, ZERO)
    if x < SMALL:
        return I(x, UP.add(x, UP.multiply(x, x)))
    e = exp_bounds(x)
    return I(DOWN.subtract(e.lo, ONE), UP.subtract(e.hi, ONE))


def neg_log1m_bounds(q: Decimal) -> I:
    """-log(1 - q) at a point 0 <= q (inf from q >= 1; q <= -log(1 - q) <= q + q^2 for q <= 1/2)."""
    if q == 0:
        return I(ZERO, ZERO)
    if q < SMALL:
        return I(q, UP.add(q, UP.multiply(q, q)))
    low_gap, high_gap = DOWN.subtract(ONE, q), UP.subtract(ONE, q)
    return I(ln_bounds(high_gap).hi.copy_negate() if high_gap > 0 else INF,
             ln_bounds(low_gap).lo.copy_negate() if low_gap > 0 else INF)


def divide(a: I, b: I) -> I:
    """a / b for b away from zero."""
    if b.lo <= 0 <= b.hi:
        raise ValueError("interval denominator contains zero")
    return a * I(DOWN.divide(ONE, b.hi), UP.divide(ONE, b.lo))


def _sqrt(a: I) -> I:
    """sqrt over a >= 0: `Decimal.sqrt` rounds to nearest, so an end is kept only where its square is exactly the end
    (decided in Fraction), else widened one unit."""
    lo, hi = DOWN.sqrt(a.lo), UP.sqrt(a.hi)

    def exact(root: Decimal, end: Decimal) -> bool:
        return root.is_finite() and Fraction(root) ** 2 == Fraction(end)
    return I(lo if exact(lo, a.lo) else max(ZERO, DOWN.next_minus(lo)), hi if exact(hi, a.hi) else UP.next_plus(hi))


def power(a: I, exponent: Fraction) -> I:
    """a^exponent for a >= 0: repeated squaring, square roots for a power-of-two denominator, else exp / ln."""
    if exponent == 0:
        return I(ONE, ONE)
    if exponent < 0:
        return divide(I(ONE, ONE), power(a, -exponent))
    if exponent.denominator & (exponent.denominator - 1) == 0:
        for _ in range(exponent.denominator.bit_length() - 1):
            a = _sqrt(a)
        out, n = I(ONE, ONE), exponent.numerator
        while n:
            out, a, n = (out * a if n % 2 else out), a * a, n // 2
        return out
    return I(ZERO if a.lo == 0 else exp(ln_bounds(a.lo) * I.of(exponent)).lo,
             ZERO if a.hi == 0 else exp(ln_bounds(a.hi) * I.of(exponent)).hi)
