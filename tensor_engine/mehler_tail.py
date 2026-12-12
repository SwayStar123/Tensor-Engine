"""Enclosure of h(rho) = sum_k a_k rho^k from the leading coefficients' intervals (Mehler's formula, a_k >= 0).

Parseval (classical, cited, not formalised) gives sum_k a_k = ``unit`` and, from the Hermite coefficients of the
derivative, sum_k k a_k = ``slope`` (None where unavailable). After truncating at d, the tail T = sum_(k > d) a_k rho^k
has R0 = unit - sum_(k <= d) a_k >= 0 and R1 = slope - sum_(k <= d) k a_k >= 0, and lies, for rho in [0, 1], between
max(0, R0 - (1 - rho) R1) (rho^k >= 1 - k (1 - rho)) and rho^(d+1) R0, and for rho < 0 within |rho|^(d+1) R0 of 0.
"""
from __future__ import annotations

from fractions import Fraction

Interval = tuple[Fraction, Fraction]


def square(x: Interval) -> Interval:
    """The image of the interval under x -> x^2."""
    lo, hi = x
    return (min(lo * lo, hi * hi) if lo * hi > 0 else Fraction(0)), max(lo * lo, hi * hi)


def enclose(coefficients, unit: Interval, slope: Interval | None, rho: Fraction) -> Interval:
    """An interval holding h(rho): the tightest over every truncation degree of ``coefficients``' intervals."""
    lowest, highest = -unit[1], unit[1]                                    # Cauchy-Schwarz
    low = high = captured_lo = captured_hi = slope_lo = Fraction(0)
    for k, (lo, hi) in enumerate(coefficients):
        weight = rho ** k
        low, high = low + min(lo * weight, hi * weight), high + max(lo * weight, hi * weight)
        captured_lo, captured_hi, slope_lo = captured_lo + lo, captured_hi + hi, slope_lo + k * lo
        tail = abs(rho) ** (k + 1) * max(unit[1] - captured_lo, Fraction(0))
        tail_low = -tail
        if rho >= 0:
            tail_low = Fraction(0)
            if slope is not None:
                tail_low = max(unit[0] - captured_hi - (1 - rho) * (slope[1] - slope_lo), Fraction(0))
        lowest, highest = max(lowest, low + tail_low), min(highest, high + tail)
    return lowest, highest


def correlation(coefficients, unit: Interval, slope: Interval | None, rho: Fraction) -> Interval:
    """`enclose` over h(1) = ``unit``, within [-1, 1] (Cauchy-Schwarz); exactly 1 at rho = 1."""
    if rho == 1:
        return Fraction(1), Fraction(1)
    low, high = enclose(coefficients, unit, slope, rho)
    corners = [x / y for x in (low, high) for y in unit]
    return max(min(corners), Fraction(-1)), min(max(corners), Fraction(1))
