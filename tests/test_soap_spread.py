"""SOAP's spread from random-matrix theory (`gradient_spectrum`, `calculus.Rotated(decay=...)`): the derived values."""
from fractions import Fraction

import pytest

from tensor_engine import gradient_spectrum as gs
from tensor_engine.calculus import Rotated
from tensor_engine.exponents import Mono

def test_spread_exponent_of_a_power_law_spectrum():
    values = {0: 1, Fraction(3, 10): 1, Fraction(1, 2): 1, Fraction(5, 8): Fraction(3, 4), Fraction(9, 10): Fraction(1, 5),
              1: 0, Fraction(3, 2): 0}
    for a, s in values.items():
        assert gs.spread_exponent(a) == s
    with pytest.raises(ValueError):
        gs.spread_exponent(-1)


def test_rotated_derives_its_spread_from_the_decay():
    derived = Rotated(rank="one", decay=(Fraction(5, 8), Fraction(9, 10)))
    stated = Rotated(rank="one", spread=(Fraction(3, 4), Fraction(1, 5)))
    assert derived._spreads == stated._spreads
    for fi, fo in ((Mono.of(width=1), Mono.of(width=1)), (Mono.of(width=1), Mono.of(width=2))):
        g = Mono.of(width=-1)
        assert derived.entry(g, fi, fo) == stated.entry(g, fi, fo)
        assert derived.eps(g, fi, fo) == stated.eps(g, fi, fo)
    assert gs.GAUSSIAN_GRADIENT in derived.assumes and gs.GAUSSIAN_GRADIENT not in stated.assumes
    assert derived.transposed().decay == (Fraction(9, 10), Fraction(5, 8))
    assert derived.transposed()._spreads == (Fraction(1, 5), Fraction(3, 4))
    assert Rotated(rank="one", decay=Fraction(3, 2))._spreads == (0, 0)             # a >= 1: the rank-one model
    with pytest.raises(ValueError):
        Rotated(rank="one", decay=1, spread=Fraction(1, 2))


def test_few_samples_flatten_the_energy():
    """One sample per step and a short memory: the eigenbasis is poorly identified, and the participation
    ratio exceeds the population basis' (it can only rise)."""
    lam, mu = gs.power_law(256, 0.8), gs.power_law(256, 1.3)
    pop = gs.participation(lam, mu, 1, 0.9, population_basis=True)
    few = gs.participation(lam, mu, 1, 0.9, steps=60)
    many = gs.participation(lam, mu, 8, 0.99)
    assert few > 1.2 * pop
    assert gs.participation(lam, mu, 8, 0.99, population_basis=True) <= many
    assert gs.identification(lam, 1000) > gs.identification(lam, 10)

