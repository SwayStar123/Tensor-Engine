"""Rounding against exact rational evaluation. Product comparisons are proved by `signLog_sound`."""
import random
from fractions import Fraction

import pytest

from tensor_engine.certified import product


def product_of(x, g):
    return product([(x, g)])


def endpoints(seed, count=300):
    """Random (x, y, g) with x y^g = 1: b a small rational, g = p / q in lowest terms, y = b^q, x = b^-p."""
    rng = random.Random(seed)
    while count:
        b = Fraction(rng.randint(1, 50), rng.randint(1, 50))
        p, q = rng.randint(-7, 7), rng.randint(1, 5)
        if b != 1 and p and Fraction(p, q).denominator == q:
            count -= 1
            yield b ** -p, b ** q, Fraction(p, q)


def test_rounding_matches_exact_evaluation():
    """Rational powers around one and at random scales."""
    rng = random.Random(1)
    for _, y, g in endpoints(2):
        g = Fraction(g.numerator)
        x = y ** -g
        for factor in (1 - Fraction(1, 10 ** 40), 1 + Fraction(1, 10 ** 40), Fraction(rng.randint(1, 99), 100)):
            exact = x * factor * y ** g
            assert product([(x * factor, Fraction(1)), (y, g)]) == float(exact)


def test_a_float_is_returned_only_when_certified():
    """Review 5: values 1e-120 either side of a float midpoint (2^-1075, between 0 and the least subnormal, and
    1 - 2^-54, between 1 and its predecessor) round to different floats, each the correctly rounded one; a value
    exactly at a midpoint is decided exactly and rounded half-even."""
    tiny = Fraction(2.0 ** -1074)
    for midpoint, y in ((Fraction(1, 2), tiny), ((1 - Fraction(1, 2 ** 54)) / 2, Fraction(2))):
        for side in (1, -1):
            x = midpoint * (1 + side * Fraction(1, 10 ** 120))
            assert product([(x, Fraction(1)), (y, Fraction(1))]) == float(x * y)
        assert product([(midpoint, Fraction(1)), (y, Fraction(1))]) == float(midpoint * y)
    assert [product([(Fraction(1, 2), Fraction(1)), (tiny, Fraction(1))]),
            product([((1 - Fraction(1, 2 ** 54)) / 2, Fraction(1)), (Fraction(2), Fraction(1))])] == [0.0, 1.0]


def test_a_power_is_the_correctly_rounded_float():
    """x^g at integer g against exact rational evaluation; exact midpoints (2^53 + 1, the overflow threshold) round
    half-even."""
    rng = random.Random(3)
    for _ in range(200):
        x, g = Fraction(rng.randint(1, 10 ** 6), rng.randint(1, 10 ** 6)), Fraction(rng.randint(-40, 40))
        assert product_of(x, g) == float(x ** g)
    assert product_of(Fraction(2 ** 53 + 1), Fraction(1)) == float(2 ** 53)
    assert product_of(Fraction(1, 4), Fraction(-1, 2)) == 2.0
    with pytest.raises(ValueError, match="float range"):       # the overflow threshold rounds half-even to inf
        product_of(Fraction(2 ** 1024 - 2 ** 970), Fraction(1))
    assert product_of(Fraction(2 ** 1024 - 2 ** 970 - 1), Fraction(1)) == 1.7976931348623157e308
