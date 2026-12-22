"""One tensor's exact truncated value and executed pullback series at zero.

`Core/ScalarSeries` computes all operations and the first nonzero pullback order.
The Taylor data are the registered coefficients of the real activation, not of its rounded evaluations.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

DEGREE = 6


def _padded(coefficients) -> tuple[Fraction, ...]:
    out = tuple(Fraction(c) for c in coefficients[:DEGREE + 1])
    return out + (Fraction(0),) * (DEGREE + 1 - len(out))


@dataclass(frozen=True)
class Jet:
    value: tuple[Fraction, ...]
    pullback: tuple[Fraction, ...]
    order: int | None

    @staticmethod
    def source() -> Jet:
        return Jet(_padded((0, 1)), _padded((1,)), 0)

    @staticmethod
    def constant(c) -> Jet:
        return Jet(_padded((c,)), _padded(()), None)
