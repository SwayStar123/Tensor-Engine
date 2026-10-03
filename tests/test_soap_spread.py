"""SOAP's spread from random-matrix theory (`gradient_spectrum`, `calculus.Rotated(decay=...)`): derived values vs
simulation of the shipped transform. CPU, float64, small matrices (experiments/soap_spread_theory.py has the full
tables: 4 seeds, widths to 512)."""
from fractions import Fraction

import numpy as np
import pytest
import torch

from experiments.soap_spread_theory import measure, theory
from tensor_engine import gradient_spectrum as gs
from tensor_engine.calculus import Rotated
from tensor_engine.exponents import Mono


@pytest.fixture(autouse=True)
def two_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(threads)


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
    derived = Rotated(decay=(Fraction(5, 8), Fraction(9, 10)))
    stated = Rotated(spread=(Fraction(3, 4), Fraction(1, 5)))
    assert derived._spreads == stated._spreads
    for fi, fo in ((Mono.of(width=1), Mono.of(width=1)), (Mono.of(width=1), Mono.of(width=2))):
        g = Mono.of(width=-1)
        assert derived.entry(g, fi, fo) == stated.entry(g, fi, fo)
        assert derived.eps(g, fi, fo) == stated.eps(g, fi, fo)
    assert gs.GAUSSIAN_GRADIENT in derived.assumes and gs.GAUSSIAN_GRADIENT not in stated.assumes
    assert derived.transposed().decay == (Fraction(9, 10), Fraction(5, 8))
    assert derived.transposed()._spreads == (Fraction(1, 5), Fraction(3, 4))
    assert Rotated(decay=Fraction(3, 2))._spreads == (0, 0)             # a >= 1: the rank-one model
    with pytest.raises(ValueError):
        Rotated(decay=1, spread=Fraction(1, 2))


def test_sample_overlaps_match_sampled_eigenvectors():
    """sum_i d_i^2 for d_i = q_i^T S q_i, q_i the eigenvectors of a sample covariance: the deterministic
    equivalent is within 3% of the average over draws (n = 64, 200 samples, 100 samples: both with and without
    a null space), and never above the population eigenbasis' sum lam^2 (majorisation)."""
    rng = np.random.default_rng(0)
    n = 64
    lam = gs.power_law(n, 0.7)
    for count in (200, 50):
        squares = []
        for _ in range(30):
            z = rng.standard_normal((n, count)) * np.sqrt(lam)[:, None]
            q = np.linalg.eigh(z @ z.T / count)[1]
            d = np.einsum("ji,j,ji->i", q, lam, q)
            squares.append((d ** 2).sum())
        total, derived = gs.sample_overlaps(lam, np.ones(count))
        assert total == pytest.approx(lam.sum())
        assert derived == pytest.approx(np.mean(squares), rel=0.03)
        assert derived < (lam ** 2).sum()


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


@pytest.mark.parametrize("a_out,a_in,positions,beta", [(0.6, 1.2, 8, 0.99), (0.3, 0.3, 4, 0.99)])
def test_participation_matches_the_shipped_transform(a_out, a_in, positions, beta):
    """The shipped SOAP step (statistics, eigenbases refreshed every 10 steps, damping) on gradients from the model:
    the fresh gradient's energy participation per side, 3 seeds, vs the derivation (ratio of expectations; the basis's draw makes PR vary by 10-15% across seeds; the experiment's 4-seed tables are tighter)."""
    n, steps = 40, 400
    runs = np.array([measure(n, n, a_out, a_in, positions, beta, steps, seed, reps=30) for seed in range(3)])
    left, right = theory(n, n, a_out, a_in, positions, beta, steps)
    spread = runs.std(axis=0, ddof=1) / np.sqrt(3)
    assert runs[:, 0].mean() == pytest.approx(left, abs=max(4 * spread[0], 0.2 * left))
    assert runs[:, 1].mean() == pytest.approx(right, abs=max(4 * spread[1], 0.2 * right))
