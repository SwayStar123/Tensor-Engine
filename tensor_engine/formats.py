"""Number formats as exact spec constants (IEEE 754, OCP FP8 / MX v1.0); nothing here is measured."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


def floor_log2(x: Fraction) -> int:
    """The exponent e with 2^e <= x < 2^(e+1), for x > 0."""
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    return exponent - 1 if Fraction(2) ** exponent > x else exponent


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
        return Fraction(2) ** (floor_log2(x) - self.significand_bits + 1)

    def round(self, x) -> Fraction:
        """``x`` rounded to nearest, ties to even; from `overflow` up the encoding (inf, NaN or saturation) decides."""
        x = Fraction(x)
        if abs(x) >= self.overflow:
            raise ValueError(f"{self.name}: {float(x):g} overflows")
        if x < 0:
            return -self.round(-x)
        s = self.ulp(x)
        q, r = divmod(x, s)
        return (q + 1) * s if 2 * r > s or (2 * r == s and q % 2) else q * s

    @property
    def emax(self) -> int:
        """Exponent of the largest normal number."""
        return floor_log2(self.max)

    # Round-to-nearest-even boundaries on magnitudes (a tie at each goes to the even neighbour, the one named).
    @property
    def overflow(self) -> Fraction:
        """From here up, magnitudes leave ``max`` (inf, NaN or saturation, per the format's encoding). As `round`
        reads it: E4M3's tie here has the even neighbour ``max``, so nearest-even would keep it."""
        return self.max + self.ulp(self.max) / 2

    @property
    def normal(self) -> Fraction:
        """From here up, magnitudes round to normal numbers; smaller ones round to a subnormal or zero."""
        return self.min_normal - self.min_subnormal / 2

    @property
    def flush(self) -> Fraction:
        """Up to here, magnitudes round to zero."""
        return self.min_subnormal / 2


def _ieee(name: str, t: int, exponent_bits: int) -> Format:
    emax = 2 ** (exponent_bits - 1) - 1
    return Format(name, t, (2 - Fraction(2) ** (1 - t)) * Fraction(2) ** emax, Fraction(2) ** (1 - emax),
                  Fraction(2) ** (2 - emax - t))


FP64 = _ieee("fp64", 53, 11)       # IEEE binary64: the format of float64 states
FP32 = _ieee("fp32", 24, 8)
BF16 = _ieee("bf16", 8, 8)
FP16 = _ieee("fp16", 11, 5)
# OCP FP8: E4M3 drops infinities and keeps one NaN pattern (max 1.75 * 2^8); E5M2 is IEEE-like.
E4M3 = Format("e4m3", 4, Fraction(448), Fraction(2) ** -6, Fraction(2) ** -9)
E5M2 = _ieee("e5m2", 3, 5)
FORMATS = {f.name: f for f in (FP32, BF16, FP16, E4M3, E5M2)}


@dataclass(frozen=True)
class BlockScaled:
    """An MX format converted by the OCP MX v1.0 section 6.3 recipe (arXiv 2310.10537 Algorithm 1): each block of
    ``block`` entries (32: spec Table 1) shares the scale X = 2^(floor(log2 amax) - emax), emax the element's
    `Format.emax`; elements V / X are rounded to nearest-even in ``element``, normal numbers clamped at its max. The
    shared exponent is an E8M0 value in [-127, 127] (spec Table 7). Anchors: `docs/papers/mx.md`."""
    element: Format
    block: int = 32
    scale_min_exponent: int = -127
    scale_max_exponent: int = 127


MXFP8_E4M3 = BlockScaled(E4M3)
MXFP8_E5M2 = BlockScaled(E5M2)
