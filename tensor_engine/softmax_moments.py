"""Certified softmax moments over i.i.d. Gaussian scores.

A row has G Gaussian keys (scores i.i.d. N(0, sigma^2)), C constant keys (score 0, common weight c) and an optional sink
logit b whose weight is dropped, so Z = sum_i e^(s_i) + K with K = C + e^b. For distinct Gaussian keys 1..k and
L = sum_j l_j + e >= 1, Z^-L = Gamma(L)^-1 int_0^inf t^(L-1) e^(-tZ) dt and independence give
    E[q_1^l_1 ... q_k^l_k c^e] = Gamma(L)^-1 int_0^inf t^(L-1) prod_j phi_l_j(t) phi_0(t)^(G-k) e^(-tK) dt,
    phi_l(t) = E exp(l s - t e^s),
a 1-D integral with one Gaussian mean per distinct power, independent of G in number.

The program substitutes t = exp(sigma v), absorbing one factor t per power into each key's kernel.
The Laplace identity is external to the core; both quadrature levels are certified by Nest.translated_sound.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from statistics import NormalDist

import numpy as np

from .errors import DerivationError


def integer_partitions(n: int, largest: int | None = None):
    """Every partition of ``n`` into parts, descending."""
    if n == 0:
        yield ()
        return
    for first in range(min(n, largest or n), 0, -1):
        for rest in integer_partitions(n - first, first):
            yield (first,) + rest


def _keys(degree: int):
    return [(parts, e) for total in range(degree + 1) for e in range(total + 1)
            for parts in integer_partitions(total - e)]


def homogeneous(powers, gaussian):
    """Raise lower degrees by sum p = 1, grouping new and repeated keys. Only for full Gaussian rows."""
    terms = dict(powers)
    degree = max(map(sum, terms), default=0)
    for d in range(min(map(sum, terms), default=0), degree):
        for parts in [p for p in terms if sum(p) == d]:
            coefficient = terms.pop(parts)
            if not coefficient:
                continue
            for i, power in enumerate(parts):
                raised = tuple(sorted(parts[:i] + (power + 1,) + parts[i + 1:], reverse=True))
                terms[raised] = terms.get(raised, 0) + coefficient
            if len(parts) < gaussian:
                raised = parts + (1,)
                terms[raised] = terms.get(raised, 0) + (gaussian - len(parts)) * coefficient
    return {(k, 0): c for k, c in terms.items() if c}


@dataclass(frozen=True)
class Moments:
    """Lazy row table: (descending powers of distinct Gaussian keys, constant power) → rational endpoints."""
    gaussian: int
    constant: int
    sigma: float
    degree: int
    sink: float | None

    def keys(self):
        return _keys(self.degree)

    def bounds(self, terms, level=0):
        """Enclose a linear combination before making any midpoint read."""
        from .gauss_quad import linear_range
        return linear_range((coefficient, _entry(self.gaussian, self.constant, self.sigma, self.sink, parts, e, level))
                            for (parts, e), coefficient in terms.items() if coefficient)

    def read(self, terms) -> float:
        from .gauss_quad import refined

        def enclosure(level):
            if level and not self.constant and self.sink is None:
                # Use the simplex relation to cancel terms before paying for finer entries.
                raised = homogeneous({p: c for (p, e), c in terms.items() if not e}, self.gaussian)
                if raised.keys() <= terms.keys():
                    return self.bounds(raised, level)
            return self.bounds(terms, level)

        return refined(f"{self}: {terms}", enclosure)


@lru_cache(maxsize=4096)
def row_moments(gaussian: int, constant: int, sigma: float, degree: int, sink: float | None = None) -> Moments:
    # Limit the size of the exact integers in the inner and outer exponentials.
    varies = gaussian and (gaussian + constant > 1 or sink is not None)
    if not math.isfinite(sigma) or (varies and abs(sigma) > 128) or (sink is not None and not abs(sink) <= 1024):
        raise DerivationError(f"softmax RMS {sigma} or sink {sink} exceeds the nested exponential budget")
    return Moments(gaussian, constant, abs(float(sigma)), degree, sink)


@lru_cache(maxsize=32768)
def _entry(g, c, s, sink, parts, e, level):
    if len(parts) > g or (e and not c):
        return Fraction(0), Fraction(0)
    degree = sum(parts) + e
    if not degree:
        return Fraction(1), Fraction(1)
    if not s or not g or (g == 1 and not c and sink is None):
        weight = _fixed_weight(g + c, sink)
        return weight[0] ** degree, weight[1] ** degree
    if sink is None and degree == 1 and parts:
        # Keep the two means on the simplex. Independent midpoints would move even an exact row sum.
        low, high = _entry(g, c, s, sink, (), 1, level) if c else (0, 0)
        return (1 - c * high) / Fraction(g), (1 - c * low) / Fraction(g)
    return _laplace(g, c, s, sink, parts, e, level)


@lru_cache(maxsize=256)
def _fixed_weight(n, sink):
    if not sink:
        value = Fraction(1, n + int(sink is not None))
        return value, value
    from .gauss_quad import Program, expectations
    b = Program()
    mass, = expectations(b, [b.exp(b.rat(sink))])
    return 1 / (n + mass[1]), 1 / (n + mass[0])


def _boost(g, c, s, sink, parts, e):
    """Bits to move a tiny product up from the core's 2^-64 floor (uniform-weight scale)."""
    mass = max(math.log2(g + c), (sink or 0) / math.log(2))
    bits = math.ceil((mass - 4) * (sum(parts) + e) - sum(j * (j - 1) for j in parts) * s ** 2 / (2 * math.log(2)))
    return 0 if bits <= 24 else min(128, 2 ** (bits - 24).bit_length())


def _kernel(j, s, boost):
    from .gauss_quad import Program, exp_slopes
    b = Program()
    y = b.scaled(s, b.add(b.var(), b.param(0)))
    w = b.exp(y)
    if not j:
        return b, b.sub(b.rat(1), b.power(b.exp(b.scaled(Fraction(-1, 4), w)), 4)), 0, 0, 0
    # Split the outer exp to keep its argument variation within the series rule's radius.
    power = boost or 2 ** max(2, (j - 1).bit_length())
    root = b.exp(b.scaled(Fraction(1, power), b.sub(b.scaled(j, y), w)))
    return b, b.power(b.scaled(2, root) if boost else root, power), *exp_slopes(j, s)


def _program(g, c, s, sink, parts, e):
    from .gauss_quad import Program
    b = Program()
    boost = _boost(g, c, s, sink, parts, e)
    inner = []
    slot = None
    others = g - len(parts)
    for j in sorted(set(parts)) + ([0] if others else []):
        x = b.param(len(inner))
        inner.append(_kernel(j, s, boost if parts and j == parts[0] else 0))
        if not j and others >= 256:
            # Nest.complement_power. Split the product to avoid rounding a tiny power before rescaling.
            base = b.sub(b.rat(1), b.sq(x))
            log = b.log1p(x)
            for n in (others // 2, others - others // 2):
                factor = b.exp(b.scaled(-n, log))
                slot = b.mul(factor if slot is None else b.mul(slot, factor), b.power(base, n))
            continue
        factor = b.power(x, parts.count(j)) if j else b.power(b.sub(b.rat(1), x), others)
        slot = factor if slot is None else b.mul(slot, factor)
    if c or sink is not None:
        y = b.scaled(s, b.var())
        u = b.scaled(e, y)
        if c:
            u = b.sub(u, b.scaled(c, b.exp(y)))
        if sink is not None:
            u = b.sub(u, b.exp(b.add(y, b.rat(sink))))
        power = boost if boost and not parts else 8
        root = b.exp(b.scaled(Fraction(1, power), u))
        slot = b.mul(slot, b.power(b.scaled(2, root) if boost and not parts else root, power))
    return dict(inner=inner, outer=b, slot=slot, right=e + 2 if c else 0)


def _grid(g, c, s, sink, parts, e, level):
    from .gauss_quad import translated_grid
    if s < 1 / 64 or (g - len(parts) < 256 and s < 6):
        return translated_grid(s, level)
    # Centre log t near minus the typical log normalizer (sum or maximum regime).
    if s < 1:
        centre = math.log((sum(parts) + e) / (g + c)) / s - s / 2
        spread = 1 / s
    else:
        centre = NormalDist().inv_cdf(1 / max(2, g))
        if s < abs(centre):
            centre -= 0.8
        spread = 1 / max(1, abs(centre))
    return translated_grid(s, level, (centre, spread))


def _laplace(g, c, s, sink, parts, e, level):
    from .gauss_quad import nested
    bits = _boost(g, c, s, sink, parts, e) * (parts.count(parts[0]) if parts else 1)
    scale = Fraction(s) / (math.factorial(sum(parts) + e - 1) << bits)
    grid = _grid(g, c, s, sink, parts, e, level)
    lo, hi = nested(**_program(g, c, s, sink, parts, e), **grid)
    return lo * scale, hi * scale


def set_partitions(items: tuple):
    """Every set partition of ``items``, as tuples of blocks."""
    if not items:
        yield ()
        return
    for rest in set_partitions(items[1:]):
        for i, block in enumerate(rest):
            yield rest[:i] + ((items[0],) + block,) + rest[i + 1:]
        yield ((items[0],),) + rest


def mobius(groups) -> int:
    """mu(pi, sigma) on the partition lattice: prod over ``groups`` (the pi blocks each sigma block holds) of
    (-1)^(k - 1) (k - 1)!, k the group's size."""
    return math.prod((-1) ** (len(g) - 1) * math.factorial(len(g) - 1) for g in groups)


class KeyPoly:
    """A polynomial in one key's weight p (and a per-key weight v) times products of row sums sum_k v_k^j p_k^r: the
    claims' fixed-weight formulas run on it unchanged (`KEY`, `VARIANCE`), and `expect` averages a summed one exactly.
    Terms are keyed ((r, j) of the key's p^r v^j, sorted (r, j) of each row sum)."""

    __array_ufunc__ = None      # numpy scalars defer to the reflected operators

    def __init__(self, terms: dict):
        self.terms = {k: c for k, c in terms.items() if c}

    def _lift(self, other) -> KeyPoly:
        return other if isinstance(other, KeyPoly) else KeyPoly({((0, 0), ()): float(other)})

    def __add__(self, other):
        terms = dict(self.terms)
        for k, c in self._lift(other).terms.items():
            terms[k] = terms.get(k, 0.0) + c
        return KeyPoly(terms)

    __radd__ = __add__

    def __neg__(self):
        return KeyPoly({k: -c for k, c in self.terms.items()})

    def __sub__(self, other):
        return self + -self._lift(other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        terms = {}
        for ((r, j), sums), c in self.terms.items():
            for ((r2, j2), sums2), c2 in self._lift(other).terms.items():
                key = ((r + r2, j + j2), tuple(sorted(sums + sums2)))
                terms[key] = terms.get(key, 0.0) + c * c2
        return KeyPoly(terms)

    __rmul__ = __mul__

    def __pow__(self, n: int):
        return math.prod([self] * n, start=KeyPoly({((0, 0), ()): 1.0}))

    def sum(self, axis=-1, keepdims=False) -> KeyPoly:
        """Summed over the keys: the key's factor becomes a row sum."""
        return KeyPoly({((0, 0), tuple(sorted(sums + (key,)))): c for (key, sums), c in self.terms.items()})


KEY = KeyPoly({((1, 0), ()): 1.0})
VARIANCE = KeyPoly({((0, 1), ()): 1.0})


def expect(poly: KeyPoly, gaussian: int, constant: int, sigma: float, sink: float | None = None,
           v: np.ndarray | None = None) -> float:
    """Read the expectation of a summed polynomial after cancellation."""
    if not poly.terms:
        return 0.0
    terms = coefficients(poly, gaussian, constant, v)
    degree = max((sum(parts) + e for parts, e in terms), default=0)
    return row_moments(gaussian, constant, sigma, degree, sink).read(terms)


def coefficients(poly: KeyPoly, gaussian: int, constant: int, v=None) -> dict:
    """Distinct-key coefficients of a summed polynomial. Gaussian keys precede constant keys in ``v``."""
    @lru_cache(maxsize=None)
    def power_sum(is_constant, j):
        if not j or v is None:
            return constant if is_constant else gaussian
        values = v[gaussian:] if is_constant else v[:gaussian]
        return sum(Fraction(float(x)) ** j for x in values)

    @lru_cache(maxsize=None)
    def injective(powers, is_constant):
        # Möbius inversion over coarsenings; exact even when large terms cancel.
        return sum(mobius(partition) * math.prod(power_sum(is_constant, sum(powers[i] for i in block))
                                                  for block in partition)
                   for partition in set_partitions(tuple(range(len(powers)))))

    if any(key[0] != (0, 0) for key in poly.terms):
        raise ValueError("expect reads a polynomial summed over the keys")
    terms = {}
    choices = ([False] if gaussian else []) + ([True] if constant else [])
    for key, coefficient in poly.terms.items():
        sums = key[1]
        for blocks in set_partitions(tuple(range(len(sums)))):
            for classes in itertools.product(choices, repeat=len(blocks)):
                merged = [(sum(sums[i][0] for i in b), sum(sums[i][1] for i in b), c) for b, c in zip(blocks, classes)]
                parts = tuple(sorted((r for r, _, c in merged if not c and r), reverse=True))
                e = sum(r for r, _, c in merged if c)
                count = (injective(tuple(j for _, j, c in merged if not c), False)
                         * injective(tuple(j for _, j, c in merged if c), True))
                if count:
                    terms[parts, e] = terms.get((parts, e), 0) + Fraction(coefficient) * count
    return terms
