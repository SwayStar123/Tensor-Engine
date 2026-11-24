"""Exact truncated power series in one tensor u at u = 0: an entrywise function's value and its executed pullback.

A `Jet` holds phi(u) and d(u), the factor the executed backward multiplies an output gradient by, as exact rationals
up to degree `DEGREE`. d is phi' except where a stop-gradient cuts a path. Primitives build them by their `jet` rules
(`entrywise_cones`); a function with no exact expansion there, or a growing factor, has none (None). The executed
float constants are read as the exact reals they are: the series of the real function, not of its rounded floats.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

DEGREE = 6


def _padded(coefficients) -> tuple[Fraction, ...]:
    out = tuple(Fraction(c) for c in coefficients[:DEGREE + 1])
    return out + (Fraction(0),) * (DEGREE + 1 - len(out))


def _times(a, b) -> tuple[Fraction, ...]:
    return tuple(sum((a[i] * b[k - i] for i in range(k + 1)), Fraction(0)) for k in range(DEGREE + 1))


@dataclass(frozen=True)
class Jet:
    value: tuple[Fraction, ...]
    pullback: tuple[Fraction, ...]

    @staticmethod
    def source() -> Jet:
        return Jet(_padded((0, 1)), _padded((1,)))

    @staticmethod
    def constant(c) -> Jet:
        return Jet(_padded((c,)), _padded(()))

    def __add__(self, other: Jet) -> Jet:
        return Jet(tuple(map(sum, zip(self.value, other.value))), tuple(map(sum, zip(self.pullback, other.pullback))))

    def __mul__(self, other: Jet) -> Jet:
        return Jet(_times(self.value, other.value),
                   tuple(map(sum, zip(_times(self.pullback, other.value), _times(self.value, other.pullback)))))

    def scaled(self, c) -> Jet:
        return self * Jet.constant(c)

    def detached(self) -> Jet:
        return Jet(self.value, _padded(()))

    def composed(self, f: tuple[Fraction, ...] | None) -> Jet | None:
        """f(self) for f's Taylor coefficients at 0 (``f``); None unless self vanishes at 0 and f's are known to
        DEGREE + 1 (its derivative's to DEGREE)."""
        if f is None or self.value[0] != 0 or len(f) < DEGREE + 2:
            return None
        derivative = tuple(k * f[k] for k in range(1, DEGREE + 2))

        def at(coefficients):
            out, power = _padded(()), _padded((1,))
            for c in coefficients[:DEGREE + 1]:
                out = tuple(o + c * p for o, p in zip(out, power))
                power = _times(power, self.value)
            return out
        return Jet(at(f), _times(at(derivative), self.pullback))

    def order(self) -> int | None:
        """The degree of d's first nonzero coefficient; None if d vanishes to DEGREE."""
        return next((k for k, c in enumerate(self.pullback) if c), None)
