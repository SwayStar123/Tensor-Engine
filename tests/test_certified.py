"""`certified` on the depth law's queries x y^g: equality with 1 decided exactly (over a coprime base), and the
value's comparison with 1 and its float by interval arithmetic, against exact rational evaluation where it is cheap.
`tests/test_certified_differential.py` checks the rounding against an independent reference."""
import random
from fractions import Fraction

import pytest

from tensor_engine.certified import product, product_is_one, sign_of_log


def equals_one(x, y, g):
    return product_is_one([(x, Fraction(1)), (y, g)])


def at_most_one(x, y, g):
    terms = [(x, Fraction(1)), (y, g)]
    return None if sign_of_log(terms) > 0 else product(terms)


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


def test_equality_needs_no_root():
    """Review 6: 3^-1 (3^2001)^(1/2001) = 1; review 7: 2^1000 is no 10000th power, False; equality where both roots
    would cost past ROOT_BUDGET is decided too (a coprime base takes no root)."""
    assert equals_one(Fraction(1, 3), Fraction(3 ** 2001), Fraction(1, 2001))
    assert equals_one(Fraction(3 ** 2001), Fraction(1, 3), Fraction(2001))
    assert equals_one(Fraction(1, 2 ** 1000), Fraction(2 ** 3500), Fraction(10000, 2001)) is False     # review 7
    assert equals_one(Fraction(1, 3 ** 2001), Fraction(3 ** 2003), Fraction(2001, 2003)) is True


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
