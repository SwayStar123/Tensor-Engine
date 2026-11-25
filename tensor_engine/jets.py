"""Exact truncated power series in one tensor u at u = 0: an entrywise function's value and its executed pullback.

A `Jet` holds phi(u) and d(u), the factor the executed backward multiplies an output gradient by, as exact rationals
up to degree `DEGREE`. d is phi' except where a stop-gradient cuts a path. Primitives build them by their `jet` rules
(`entrywise_cones`). A coefficient is None where it is not known: a function stated to a rational prefix only (gelu's
next coefficient is irrational) is usable to the degree its prefix fixes. The executed float constants are read as
the exact reals they are: the series of the real function, not of its rounded floats.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

DEGREE = 6

Series = tuple[Fraction | None, ...]


def _padded(coefficients, rest=Fraction(0)) -> Series:
    out = tuple(None if c is None else Fraction(c) for c in coefficients[:DEGREE + 1])
    return out + (rest,) * (DEGREE + 1 - len(out))


def _product(a, b):
    """a b where either may be unknown (None): an exact 0 times anything is 0."""
    if a == 0 or b == 0:
        return Fraction(0)
    return None if a is None or b is None else a * b


def _sum(terms):
    out = Fraction(0)
    for t in terms:
        if t is None:
            return None
        out += t
    return out


def plus(a: Series, b: Series) -> Series:
    return tuple(_sum(pair) for pair in zip(a, b))


def times(a: Series, b: Series) -> Series:
    return tuple(_sum(_product(a[i], b[k - i]) for i in range(k + 1)) for k in range(DEGREE + 1))


def order(series: Series) -> int | None:
    """The degree of the first nonzero coefficient; None where an unknown one precedes it or it vanishes to DEGREE."""
    for k, c in enumerate(series):
        if c != 0:
            return None if c is None else k
    return None


ONE, ZERO = _padded((1,)), _padded(())


@dataclass(frozen=True)
class Jet:
    value: Series
    pullback: Series

    @staticmethod
    def source() -> Jet:
        return Jet(_padded((0, 1)), ONE)

    @staticmethod
    def constant(c) -> Jet:
        return Jet(_padded((c,)), ZERO)

    def __add__(self, other: Jet) -> Jet:
        return Jet(plus(self.value, other.value), plus(self.pullback, other.pullback))

    def __mul__(self, other: Jet) -> Jet:
        return Jet(times(self.value, other.value),
                   plus(times(self.pullback, other.value), times(self.value, other.pullback)))

    def scaled(self, c) -> Jet:
        return self * Jet.constant(c)

    def detached(self) -> Jet:
        return Jet(self.value, ZERO)

    def composed(self, f: tuple[Fraction, ...] | None) -> Jet | None:
        """f(self) for f's Taylor coefficients at 0 (``f``; those past its length unknown); None unless self vanishes
        at 0."""
        if f is None or self.value[0] != 0:
            return None
        f = _padded(f, rest=None) + (Fraction(f[DEGREE + 1]) if len(f) > DEGREE + 1 else None,)
        derivative = tuple(None if c is None else k * c for k, c in enumerate(f) if k)

        def at(coefficients):
            out, power = ZERO, ONE
            for c in coefficients:
                out = plus(out, times(_padded((c,)), power))
                power = times(power, self.value)
            return out
        return Jet(at(f[:DEGREE + 1]), times(at(derivative), self.pullback))
