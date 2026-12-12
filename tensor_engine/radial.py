"""Chi-square row energies by the Gamma Laplace transform (Tricomi integral).

For m of shape k and mean u, e > 0, r = u/(u+e), p = 1-r, the expectation of m^j/(m+e)^l is
  (u+e)^(j-l) r^j prod_{i<j}(1+i/k) / (l-1)! times the integral over x of
  F(x) = s^l exp(-p s) (1+r s/k)^(-k-j), s = exp(x).
This is the positive Laplace kernel for (m+e)^-l with j marked powers of m.

For k >= 1/2, 0 <= j <= 2 and 1 <= l <= 3, the integral is at least exp(-5)/3 (0 < s < 1).
On |Im x| <= 1, |F| <= cos(1)^-l F(Re x + log cos(1)); the infinite trapezoid at step 1/8
therefore misses by at most 16/(exp(16 pi)-1) relative (as in softmax_moments). The omitted
left sum below -56 is at most exp(-56). Beyond 64, if r >= 1/2 and k >= 4, F <= s^3 (1+s/8)^-4
<= 4096/s. Otherwise extend until p s >= 3 x + 56: F <= exp(-56) there and its log slope
is below -1 thereafter. Both right sums are thus below 4096 exp(-64) + exp(-56). Together
the three errors are below 1e-18 relative; arithmetic on the grid rounds outward.
"""
from __future__ import annotations

import math
import sys
from fractions import Fraction
from functools import lru_cache

from .certified import Arithmetic
from .errors import FirstStepRefused


@lru_cache(maxsize=16384)
def _node(i: int):
    a = Arithmetic(40)
    return a.exp(a.value(Fraction(i, 8)))


@lru_cache(maxsize=2048)
def chi2_interval(ms: float, dof: float, eps: float, j: int, l: int) -> tuple[Fraction, Fraction]:
    """Enclose E[m^j/(m+eps)^l], m = ms chi²_dof / dof, for forward and backward norm moments."""
    if not (all(map(math.isfinite, (ms, dof, eps))) and ms > 0 and dof >= 1 and eps >= 0
            and 0 <= j <= 2 and 1 <= l <= 3 and l - j in (0, 1)):
        raise FirstStepRefused("chi-square row outside the positive mean, dof >= 1 or supported moment orders")
    u, k, e = Fraction(ms), Fraction(dof) / 2, Fraction(eps)
    if not e:
        if j < l and k <= 1:
            raise FirstStepRefused(f"E 1/m of the mean square of {dof:g} Gaussian entries is infinite under the chi^2 law")
        value = Fraction(1) if j == l else k / ((k - 1) * u)
        return value, value
    r, p = u / (u + e), e / (u + e)
    end = 64
    if r < Fraction(1, 2) or k < 4:
        while Fraction(_node(8 * end)[0]) * p < 3 * end + 56:
            end += 8
    a = Arithmetic(40)
    decay, scale, shape = map(a.value, (p, r / k, k + j))
    total = a.value(Fraction(0))
    for i in range(-56 * 8, end * 8 + 1):
        s = _node(i)
        loss = a.add(a.mul(decay, s), a.mul(shape, a.log1p(a.mul(scale, s))))
        total = a.add(total, a.exp(a.sub(a.value(Fraction(i * l, 8)), loss)))
    factor = (u + e) ** (j - l) * r ** j * math.prod(1 + i / k for i in range(j)) / (8 * math.factorial(l - 1))
    error = Fraction(1, 10 ** 18)
    return Fraction(total[0]) * factor / (1 + error), Fraction(total[1]) * factor / (1 - error)


def _midpoint(low, high):
    if not sys.float_info.min <= low <= high <= sys.float_info.max or high - low > Fraction(1, 10 ** 12) * low:
        raise FirstStepRefused("insufficient precision for the chi-square row statistic")
    return float((low + high) / 2)


def chi2_mean(ms: float, dof: float, eps: float, degree: int = 0) -> float:
    """E[(m/(m+eps))^degree / (m+eps)], the three coefficients of a quadratic in the passed share."""
    return _midpoint(*chi2_interval(ms, dof, eps, degree, degree + 1))


def passed(ms: float, dof: int, eps: float, tolerance: float):
    """E[m/(m+eps)]. Keep the Jensen upper end when 1 - eps E[1/m] already gives the requested accuracy."""
    if dof > 2:
        ratio = Fraction(eps) / Fraction(ms)
        high = 1 / (1 + ratio)
        low = 1 - ratio * dof / (dof - 2)
        if high - low <= Fraction(tolerance) * low:
            return low, high, None
    low, high = chi2_interval(ms, dof, eps, 1, 1)
    return low, high, _midpoint(low, high)
