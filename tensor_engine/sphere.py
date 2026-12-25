"""One coordinate of a uniform direction through a scalar program. With z in [-1,1] and angle
theta = pi z/2 its value is sin(theta), density proportional to cos(theta)^(n-2). Cancel the
Gaussian density in the core's finite integral by exp(z²/2); the remaining constant cancels
in the ratio. At n = 1 average the two poles instead."""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache

from . import core
from .constants import MOMENT_TOLERANCE
from .errors import DerivationError
from .gauss_quad import Program, _activation


def _program(fn, r, n):
    b = Program()
    z = b.var()
    half = Fraction(1, 2)
    weight = b.exp(b.scaled(half, b.sq(z)))
    if n == 1:
        a, c = (_activation(fn, b, b.rat(x)) for x in (r, -r))
        mean = b.scaled(half, b.add(a, c))
        square = b.scaled(half, b.add(b.sq(a), b.sq(c)))
    else:
        theta = b.mul(b.scaled(half, b.pi()), z)
        if n > 2:
            cos = b.sub(b.rat(1), b.scaled(2, b.sq(b.sin(b.scaled(half, theta)))))
            weight = b.mul(weight, b.power(cos, n - 2))
        x = b.mul(b.scaled(r, b.sqrt(b.rat(n))), b.sin(theta))
        mean = _activation(fn, b, x)
        square = b.sq(mean)
    return b, (weight, b.mul(weight, mean), b.mul(weight, square))


def _integrals(program, slots, level):
    steps = 1 << level
    text = " ".join(["quad.cells", str(len(program.instructions)), *program.instructions, str(len(slots)),
                     *map(str, slots), str(level), str(2 * steps + 1), *map(str, range(-steps, steps + 1))])
    values = iter(map(int, core.ask(text).split()))
    return [(Fraction(a, b), Fraction(c, d)) for a, b, c, d in zip(*[values] * 4)]


@lru_cache(maxsize=4096)
def _bounds(fn, r, n):
    program, slots = _program(fn, r, n)
    for level in range(6, 14):
        (lo, hi), *nums = _integrals(program, slots, level)
        if lo > 0:
            pairs = [(min(a / lo, a / hi), max(b / lo, b / hi)) for a, b in nums]
            if all(b - a <= MOMENT_TOLERANCE * max(1, abs(a), abs(b)) for a, b in pairs):
                return pairs
    return None


def enclosed(fn, r, n, candidates):
    """The quadrature's mean and mean square, read only within their certified intervals."""
    try:
        bounds = _bounds(fn, r, n) if core.available() and abs(r) * math.sqrt(n) <= 4096 else None
    except core.CoreError as error:
        raise DerivationError(f"{fn}: no certified sphere integral: {error}") from error
    if not bounds or not all(a <= value <= b for value, (a, b) in zip(candidates, bounds, strict=True)):
        raise DerivationError(f"{fn}: no certified sphere moments at RMS {r:g} in dimension {n}")
    return [(math.nextafter(float(a), -math.inf), value, math.nextafter(float(b), math.inf))
            for value, (a, b) in zip(candidates, bounds, strict=True)]
