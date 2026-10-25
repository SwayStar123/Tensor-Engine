"""Number formats as exact spec constants (IEEE 754, OCP FP8 / MX v1.0); nothing here is measured."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Format:
    """A binary floating-point format: ``significand_bits`` t counts the implicit bit, so round-to-nearest has
    relative error at most the unit roundoff u = 2^-t on normal numbers."""
    name: str
    significand_bits: int
    max: Fraction
    min_normal: Fraction
    min_subnormal: Fraction

    @property
    def unit_roundoff(self) -> Fraction:
        return Fraction(1, 2 ** self.significand_bits)

    def ulp(self, x: Fraction) -> Fraction:
        """Spacing of the grid at |x| (the subnormal spacing below ``min_normal``)."""
        x = abs(Fraction(x))
        if x < self.min_normal:
            return self.min_subnormal
        exponent = x.numerator.bit_length() - x.denominator.bit_length()
        if Fraction(2) ** exponent > x:
            exponent -= 1
        return Fraction(2) ** (exponent - self.significand_bits + 1)


def _ieee(name: str, t: int, exponent_bits: int) -> Format:
    emax = 2 ** (exponent_bits - 1) - 1
    return Format(name, t, (2 - Fraction(2) ** (1 - t)) * Fraction(2) ** emax, Fraction(2) ** (1 - emax),
                  Fraction(2) ** (2 - emax - t))


FP32 = _ieee("fp32", 24, 8)
BF16 = _ieee("bf16", 8, 8)
FP16 = _ieee("fp16", 11, 5)
# OCP FP8: E4M3 drops infinities and keeps one NaN pattern (max 1.75 * 2^8); E5M2 is IEEE-like.
E4M3 = Format("e4m3", 4, Fraction(448), Fraction(2) ** -6, Fraction(2) ** -9)
E5M2 = _ieee("e5m2", 3, 5)
FORMATS = {f.name: f for f in (FP32, BF16, FP16, E4M3, E5M2)}

