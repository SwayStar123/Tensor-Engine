"""Certified enclosures of E <F(s), F(t)> for two softmax rows of n i.i.d. N(0, sigma^2) logits correlated by rho.

With p = softmax(s), F a vector or matrix of polynomials in p (`Component`s), Mehler's formula and Stein's lemma give
h(rho) = sum_k a_k rho^k, a_k >= 0 (Hermite basis of L2(N(0, 1)); classical, cited, not formalised), with
a_k = sigma^(2k) / k! sum_{j_1..j_k} sum_components (E d_j1..jk F_comp)^2.
d_j p_i = p_i (delta_ij - p_j), so d_j of a monomial M of degree |a| is M (a_j - |a| p_j): every derivative is a
polynomial in p, whose expectation is an exact row moment (`softmax_moments.row_moments`, each within its bound).
The sum over the n^k index tuples is grouped by exchangeability: which derivative letters equal a component's letters, and
the integer partition of the others, counted in closed form.

Parseval gives sum_k a_k = h(1) = E |F|^2 and sum_k k a_k = sigma^2 E sum_j |d_j F|^2 (cited), so the truncation after
degree d leaves R0 = h(1) - sum_(k <= d) a_k >= 0 and R1 = sum_k k a_k - sum_(k <= d) k a_k >= 0, and the tail T of
h(rho) lies, for rho in [0, 1], between max(0, R0 - (1 - rho) R1) (rho^k >= 1 - k (1 - rho)) and rho^(d+1) R0, and for
rho < 0 within |rho|^(d+1) R0 of 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .errors import DerivationError
from .softmax_moments import integer_partitions, row_moments

Interval = tuple[Fraction, Fraction]


@dataclass(frozen=True)
class Component:
    """One entry of F: a polynomial in the weights of ``letters`` distinct keys, {exponents per letter: coefficient},
    the entry's index pattern repeated over every ordered choice of distinct keys."""
    letters: int
    poly: tuple


FORWARD = (Component(1, (((1,), 1),)),)
BACKWARD = (Component(1, (((1,), 1), ((2,), -1))), Component(2, (((1, 1), -1),)))     # diag(p) - p p^T


def _falling(n: int, count: int) -> int:
    return math.prod(range(n, n - count, -1)) if count <= n else 0


def _derivative(poly: dict, letter: int) -> dict:
    out = {}
    for exponents, c in poly.items():
        if exponents[letter]:
            out[exponents] = out.get(exponents, 0) + c * exponents[letter]
        raised = exponents[:letter] + (exponents[letter] + 1,) + exponents[letter + 1:]
        out[raised] = out.get(raised, 0) - c * sum(exponents)
    return {m: c for m, c in out.items() if c}


def _product(a: dict, b: dict) -> dict:
    out = {}
    for x, c in a.items():
        for y, d in b.items():
            key = tuple(i + j for i, j in zip(x, y))
            out[key] = out.get(key, 0) + c * d
    return {m: c for m, c in out.items() if c}


def _counts(letters: int, order: int):
    """Every tuple of ``letters`` nonnegative counts summing to at most ``order``."""
    if letters == 0:
        yield ()
        return
    for first in range(order + 1):
        for rest in _counts(letters - 1, order - first):
            yield (first,) + rest


def _patterns(n: int, letters: int, order: int):
    """(weight, derivative count of each key) for each equality pattern of an ``order``-tuple of keys against a
    component's ``letters`` keys: some positions equal a letter, the rest form blocks (an integer partition) on other
    keys. The weight is the number of such tuples per key choice, over order!: k! / (prod m_i! prod lambda_r! prod
    mult!) falling(n - letters, blocks) / k!."""
    for taken in _counts(letters, order):
        for rest in integer_partitions(order - sum(taken)):
            if len(rest) > n - letters:
                continue
            multiplicity = math.prod(math.factorial(rest.count(size)) for size in set(rest))
            yield (Fraction(_falling(n - letters, len(rest)), math.prod(map(math.factorial, taken + rest)) * multiplicity),
                   taken + rest)


def _expectation(poly: dict, moments) -> Interval:
    """E of a polynomial in the weights of distinct keys, as an interval from the row moments' bounds."""
    value = error = Fraction(0)
    for exponents, c in poly.items():
        key = (tuple(sorted((e for e in exponents if e), reverse=True)), 0)
        value += c * Fraction(moments.table[key])
        error += abs(c) * Fraction(moments.bound[key])
    return value - error, value + error


def _square(x: Interval) -> Interval:
    lo, hi = x
    return (min(lo * lo, hi * hi) if lo * hi > 0 else Fraction(0)), max(lo * lo, hi * hi)


def _energy(n: int, components, order: int, moments, squared: bool) -> Interval:
    """sum over the components' keys and the ``order``-tuples of keys of (d^order F_comp's expectation)^2 / order!
    (``squared`` False: the expectation of its square)."""
    low = high = Fraction(0)
    for component in components:
        for weight, counts in _patterns(n, component.letters, order):
            pad = (0,) * (len(counts) - component.letters)
            poly = {exponents + pad: c for exponents, c in component.poly}
            for letter, count in enumerate(counts):
                for _ in range(count):
                    poly = _derivative(poly, letter)
            lo, hi = _square(_expectation(poly, moments)) if squared else _expectation(_product(poly, poly), moments)
            scale = weight * _falling(n, component.letters)
            low, high = low + scale * lo, high + scale * hi
    return low, high


class MehlerSeries:
    """The coefficient intervals a_k of h(rho), extended on demand, with h(1) = `unit` and sum_k k a_k = `slope`
    (sigma^2 E sum_j |d_j F|^2)."""

    def __init__(self, n: int, sigma: float, components: tuple):
        self.n, self.sigma, self.components = n, sigma, components
        self.variance = Fraction(sigma) ** 2
        self.top = max(sum(e) for c in components for e, _ in c.poly)         # F's degree in the weights
        self.coefficients: list[Interval] = []
        moments = row_moments(n, 0, sigma, 2 * (self.top + 1))
        self.unit = _energy(n, components, 0, moments, squared=False)
        slope = _energy(n, components, 1, moments, squared=False)
        self.slope = (self.variance * slope[0], self.variance * slope[1])
        if self.unit[0] <= 0:
            raise DerivationError(f"E |F|^2 of two softmax rows of {n} logits at RMS {sigma:g} is not certified positive: "
                                  "the correlation map is undefined")

    def extend(self, degree: int):
        """The coefficients through ``degree``."""
        if len(self.coefficients) > degree:
            return
        moments = row_moments(self.n, 0, self.sigma, max(2 * (self.top + 1), self.top + degree))
        for k in range(len(self.coefficients), degree + 1):
            lo, hi = _energy(self.n, self.components, k, moments, squared=True)
            self.coefficients.append((self.variance ** k * lo, self.variance ** k * hi))

    def enclose(self, rho: Fraction, degree: int) -> Interval:
        """An interval holding h(rho): the tightest over every truncation degree up to ``degree``."""
        self.extend(degree)
        lowest, highest = -self.unit[1], self.unit[1]                      # Cauchy-Schwarz
        low = high = captured_lo = captured_hi = slope_lo = Fraction(0)
        for k, (lo, hi) in enumerate(self.coefficients[:degree + 1]):
            weight = rho ** k
            low, high = low + min(lo * weight, hi * weight), high + max(lo * weight, hi * weight)
            captured_lo, captured_hi, slope_lo = captured_lo + lo, captured_hi + hi, slope_lo + k * lo
            remainder = max(self.unit[1] - captured_lo, Fraction(0))
            if rho >= 0:
                first = max(self.unit[0] - captured_hi, Fraction(0))
                tail_low = max(first - (1 - rho) * (self.slope[1] - slope_lo), Fraction(0))
                lowest, highest = max(lowest, low + tail_low), min(highest, high + rho ** (k + 1) * remainder)
            else:
                tail = abs(rho) ** (k + 1) * remainder
                lowest, highest = max(lowest, low - tail), min(highest, high + tail)
        return lowest, highest

    def correlation(self, rho: Fraction, degree: int) -> Interval:
        """`enclose` over h(1)'s interval, within [-1, 1]; exactly 1 at rho = 1."""
        if rho == 1:
            return Fraction(1), Fraction(1)
        low, high = self.enclose(rho, degree)
        corners = [x / y for x in (low, high) for y in self.unit]
        return max(min(corners), Fraction(-1)), min(max(corners), Fraction(1))
