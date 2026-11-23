"""`rational_power`: x y^g = 1 decided exactly (y = b^q and x = b^-p for g = p / q in lowest terms), and the value's
comparison with 1 by ball arithmetic, against exact rational evaluation where it is cheap."""
import decimal
import math
import random
from fractions import Fraction

import pytest

from tensor_engine.rational_power import at_most_one, equals_one, log_float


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
    """Integer g, x reset to the endpoint y^-g (exact powers are cheap): above 1 is None, else exactly the correctly
    rounded float of the exact value, at points 1e-40 from the endpoint on either side and at random scales."""
    rng = random.Random(1)
    for _, y, g in endpoints(2):
        g = Fraction(g.numerator)
        x = y ** -g
        for factor in (1 - Fraction(1, 10 ** 40), 1 + Fraction(1, 10 ** 40), Fraction(rng.randint(1, 99), 100)):
            exact = x * factor * y ** g
            value = at_most_one(x * factor, y, g)
            assert value is None if exact > 1 else value == float(exact)


def test_a_float_is_returned_only_when_certified():
    """Review 5: values 1e-120 either side of a float midpoint (2^-1075, between 0 and the least subnormal, and
    1 - 2^-54, between 1 and its predecessor) round to different floats, each the correctly rounded one; a value
    exactly at a midpoint is decided exactly and rounded half-even."""
    tiny = Fraction(2.0 ** -1074)
    for midpoint, y in ((Fraction(1, 2), tiny), ((1 - Fraction(1, 2 ** 54)) / 2, Fraction(2))):
        for side in (1, -1):
            x = midpoint * (1 + side * Fraction(1, 10 ** 120))
            assert at_most_one(x, y, Fraction(1)) == float(x * y)
        assert at_most_one(midpoint, y, Fraction(1)) == float(midpoint * y)
    assert [at_most_one(Fraction(1, 2), tiny, Fraction(1)),
            at_most_one((1 - Fraction(1, 2 ** 54)) / 2, Fraction(2), Fraction(1))] == [0.0, 1.0]


def test_log_float_is_the_correctly_rounded_log():
    """ln of rationals far from and near 1 against a 400-digit Decimal reference rounded to float; exactly 0 at 1."""
    reference = decimal.Context(prec=400)     # enough to survive the 1 - 1e-300 cancellation
    for x in (Fraction(2), Fraction(3, 7), Fraction(2 ** 900), Fraction(1, 2 ** 1074), 1 + Fraction(1, 10 ** 12),
              1 - Fraction(1, 10 ** 12), 1 - Fraction(1, 10 ** 300)):
        exact = reference.subtract(*(reference.ln(decimal.Decimal(n)) for n in (x.numerator, x.denominator)))
        assert log_float(x, Fraction(1), Fraction(0)) == float(exact), x
    assert log_float(1 + Fraction(1, 10 ** 59), Fraction(1), Fraction(0)) == 1e-59
    assert log_float(Fraction(5), Fraction(1, 5), Fraction(1)) == 0.0
    below_subnormal = log_float(1 - Fraction(1, 10 ** 400), Fraction(1), Fraction(0))
    assert below_subnormal == 0.0 and math.copysign(1, below_subnormal) == -1       # -1e-400 rounds to -0.0
