"""`rational_power`: x y^g = 1 decided exactly (y = b^q and x = b^-p for g = p / q in lowest terms), and the value's
comparison with 1 by ball arithmetic, against exact rational evaluation where it is cheap."""
import random
from fractions import Fraction

import pytest

from tensor_engine.rational_power import at_most_one, equals_one


def endpoints(seed, count=300):
    """Random (x, y, g) with x y^g = 1: b a small rational, g = p / q in lowest terms, y = b^q, x = b^-p."""
    rng = random.Random(seed)
    while count:
        b = Fraction(rng.randint(1, 50), rng.randint(1, 50))
        p, q = rng.randint(-7, 7), rng.randint(1, 5)
        if b != 1 and p and Fraction(p, q).denominator == q:
            count -= 1
            yield b ** -p, b ** q, Fraction(p, q)


def test_equality_is_exact():
    """Every constructed endpoint is equal; moving x, y or g by a 1e-50 part is not."""
    small = Fraction(1, 10 ** 50)
    for x, y, g in endpoints(0):
        assert equals_one(x, y, g)
        assert not any(equals_one(*case) for case in ((x * (1 + small), y, g), (x, y * (1 + small), g),
                                                      (x, y, g + small)))


def test_the_value_and_its_side_of_one_match_exact_evaluation():
    """Integer g (exact powers are cheap): above 1 is None, else the float of the exact value, at points 1e-40 from
    the endpoints on either side."""
    rng = random.Random(1)
    for x, y, g in endpoints(2):
        g = Fraction(g.numerator)
        for factor in (1 - Fraction(1, 10 ** 40), 1 + Fraction(1, 10 ** 40), Fraction(rng.randint(1, 99), 100)):
            exact = x * factor * y ** g if g >= 0 else x * factor / y ** -g
            value = at_most_one(x * factor, y, g)
            assert value is None if exact > 1 else value == pytest.approx(float(exact), rel=1e-15, abs=0)


def test_fractional_g_matches_exact_powers():
    """Fractional g (the series branch where y is within 1/4 of 1): x y^(p/q) <= 1 iff x^q y^p <= 1, and the value is
    the float of the q-th root, at points 1e-40 from the endpoints and at random scales."""
    rng = random.Random(3)
    for x, y, g in endpoints(4):
        for factor in (1 - Fraction(1, 10 ** 40), 1 + Fraction(1, 10 ** 40), Fraction(rng.randint(1, 99), 100)):
            p, q = g.numerator, g.denominator
            power = (x * factor) ** q * (y ** p if p >= 0 else 1 / y ** -p)
            value = at_most_one(x * factor, y, g)
            assert (value is None) == (power > 1)
            if value is not None:
                assert value == pytest.approx(float(power) ** (1 / q), rel=1e-13, abs=0)
