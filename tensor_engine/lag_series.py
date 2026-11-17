"""Exact geometric sums for polynomial maps of normalised momentum lags."""
from fractions import Fraction
from decimal import Decimal, localcontext
from numbers import Rational
import math

from .errors import DerivationError


def polynomial_value(coefficients, x):
    value = x * 0
    for coefficient in reversed(coefficients):
        value = value * x + coefficient
    return value


def polynomial_lag_count(coefficients, leading, tail, ratio, uses, steps=None):
    """Sum q(h_k²/(R sum h²)) / q(1/R), with h_0=a and h_k=c mu^k for k>=1."""
    exact = all(isinstance(x, Rational) for x in (leading, tail, ratio, uses))
    a, c, mu, r = map(Fraction, (leading, tail, ratio, uses))
    if r <= 0:
        raise ValueError("lag directions must be positive")
    if c and abs(mu) >= 1:
        raise DerivationError("momentum lag energy is not summable")
    if not a and (not c or not mu):
        raise DerivationError("the momentum filter has zero energy")
    if coefficients is None:
        if c and mu and steps is None:
            raise DerivationError("a nonzero constant response on infinitely many lags is not summable")
        return Fraction(steps if c and mu else 1)
    if coefficients[0] != 0:
        raise DerivationError("a polynomial lag map with a nonzero constant term is not summable")
    if not exact:
        magnitude = max((abs(x.numerator).bit_length() - x.denominator.bit_length()
                         for x in coefficients if x), default=0)
        gap = 1 - abs(mu)
        gap_digits = max(0, int((gap.denominator.bit_length() - abs(gap.numerator).bit_length()) * math.log10(2)))
        precision = max(80, int(magnitude * math.log10(2) + len(coefficients) * max(0, -math.log10(float(r))))) + gap_digits + 80
        with localcontext() as context:
            context.prec = precision

            def decimal(x):
                return Decimal(x.numerator) / Decimal(x.denominator)

            return float(_polynomial_lag_sum(tuple(map(decimal, coefficients)), *map(decimal, (a, c, mu, r)), steps))
    return _polynomial_lag_sum(coefficients, a, c, mu, r, steps)


def _polynomial_lag_sum(coefficients, a, c, mu, r, steps):
    def geometric(power):
        q = mu ** (2 * power)
        if not q or not c:
            return a * 0
        return c ** (2 * power) * (q if steps is None else q - q ** steps) / (1 - q)

    energy = a * a + geometric(1)
    if energy == 0:
        raise DerivationError("the momentum filter has zero energy")
    total = sum(coefficient * (a ** (2 * j) + geometric(j)) / (r * energy) ** j
                for j, coefficient in enumerate(coefficients) if coefficient and j)
    first = polynomial_value(coefficients, 1 / r)
    if first == 0:
        raise DerivationError("the first lag response vanishes")
    return total / first
