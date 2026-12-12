"""SOAP's spread from random-matrix theory (`gradient_spectrum`, `calculus.Rotated(decay=...)`): the derived values."""
from fractions import Fraction

import numpy as np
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


@pytest.mark.parametrize("a", [0.3, 0.625, 0.8, 1.3])
def test_population_participation_grows_like_the_derived_exponent(a):
    """sum lam, sum lam^2 are power sums: over a wide range of fans the log-slope of PR tends to clip(2 (1 - a), 0, 1)
    (slowly near a = 1 and 1/2: the corrections are logarithmic)."""
    pr = [(lambda lam: lam.sum() ** 2 / (lam ** 2).sum())(gs.power_law(n, a)) for n in (10 ** 4, 10 ** 6)]
    slope = np.log(pr[1] / pr[0]) / np.log(100)
    assert slope == pytest.approx(float(gs.spread_exponent(a)), abs=0.06)


def test_local_exponent_over_a_finite_range_exceeds_the_asymptote():
    """Over widths 128-512 the log-slope of PR is well above clip(2 (1 - a), 0, 1) for a >= 0.7: a = 1 has PR ~
    (ln n + 0.577)^2 (slope ~ 2 / (ln n + 0.577) ~ 0.33, asymptote 0), a = 1.3 a constant plus a power-law tail. So a spread read off
    over one octave range is not the asymptotic spread."""
    def slope(a, widths=(128, 256, 512)):
        pr = [(lambda lam: lam.sum() ** 2 / (lam ** 2).sum())(gs.power_law(n, a)) for n in widths]
        return np.polyfit(np.log(widths), np.log(pr), 1)[0]

    assert slope(1.0) == pytest.approx(2 / (np.log(256) + 0.5772), abs=0.02)
    assert 0.05 < slope(1.3) < 0.2
    assert slope(0.8) > float(gs.spread_exponent(0.8)) + 0.1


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


def test_many_samples_recover_the_population_eigenbasis():
    lam = gs.power_law(48, 0.7)
    total, squares = gs.sample_overlaps(lam, np.ones(20_000))
    assert squares == pytest.approx((lam ** 2).sum(), rel=0.02)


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

