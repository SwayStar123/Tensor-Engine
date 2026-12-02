"""`softmax_pairs`: the exact two-row moments of softmax rows whose logits are correlated rho entry by entry, each enclosed
by outward-rounded interval arithmetic. Exact reductions inside the enclosures (rho = 0: independent rows; rho = 1: one
row; rho = -1 over two entries: q_1 = p_2), an independent mpmath reference (direct integration over the score
differences) inside them, a planted fault the check fires on, and Monte Carlo as a check only."""

import mpmath as mp
import numpy as np
import pytest

from tensor_engine import softmax_pairs
from tensor_engine.errors import QuadratureRefused
from tensor_engine.float_intervals import Box
from tensor_engine.softmax_moments import TOLERANCE, Certified, Row, moment
from tensor_engine.softmax_pairs import OVERLAP, PAIR_TOLERANCE, SAME, SPREAD, pair_moment, pair_moments
from tests import bands


def _overlaps(a: Certified, b: Certified) -> bool:
    return a.lo <= b.hi and b.lo <= a.hi


@pytest.mark.parametrize("n, sigma", [(4, 1.0), (8, 2.0)])
def test_independent_rows_are_products_of_one_rows_moments(n, sigma):
    """rho = 0: E[p_1 q_1] = (1/n)^2, E[p_1 q_1 p_2 q_2] = E[p_1 p_2]^2 = E[p_1 q_1 p_2 q_3], each inside the enclosure."""
    single = moment(Row(n, 0, sigma), (1, 1))
    found = pair_moment(n, sigma, 0.0, OVERLAP)
    assert found.lo <= 1 / n ** 2 <= found.hi
    square = Box(np.array(single.lo), np.array(single.hi)).square()
    for pattern in (SAME, SPREAD):
        assert _overlaps(pair_moment(n, sigma, 0.0, pattern), Certified(float(square.lo), float(square.hi)))


@pytest.mark.parametrize("rho, powers", [(1.0, (2,)), (-1.0, (1, 1))])
def test_the_degenerate_correlations_are_one_rows_moments(rho, powers):
    """Two entries at logit RMS 0.5: rho = 1 gives q = p, so E[p_1 q_1] = E[p_1^2]; rho = -1 gives q_1 = p_2, so E[p_1 q_1]
    = E[p_1 p_2]. The general (Mehler) path's enclosure meets the one row's."""
    found = pair_moment.__wrapped__(2, 0.5, rho, OVERLAP)
    assert _overlaps(found, moment(Row(2, 0, 0.5), powers))
    assert found.bound <= TOLERANCE * found.value


def _difference_pair(sigma, rho, f):
    """E f(D, D') for (D, D') = (s_2 - s_1, s_2' - s_1') / sigma-scaled: bivariate normal, variance 2 sigma^2, correlation rho,
    as a 2-D 20-digit integral over standard normals (y, w): D = sigma sqrt 2 y, D' = sigma sqrt 2 (rho y + sqrt(1 -
    rho^2) w)."""
    with mp.workdps(20):
        scale, cross = sigma * mp.sqrt(2), mp.sqrt(1 - mp.mpf(rho) ** 2)
        return mp.quad(lambda y, w: mp.npdf(y) * mp.npdf(w) * f(scale * y, scale * (rho * y + cross * w)),
                       [-mp.inf, 0, mp.inf], [-mp.inf, 0, mp.inf], error=True)


@pytest.mark.slow
@pytest.mark.parametrize("rho", [-0.5, 0.3, 0.9])
def test_two_entry_moments_enclose_a_direct_integral(rho):
    """Two entries: p_1 = 1 / (1 + e^D), q_1 = 1 / (1 + e^D'), so E[p_1 q_1] and E[p_1 q_1 p_2 q_2] are 2-D integrals over the
    score differences, inside the enclosures."""
    sigma = 1.0
    for pattern, f in ((OVERLAP, lambda d, e: 1 / ((1 + mp.exp(d)) * (1 + mp.exp(e)))),
                       (SAME, lambda d, e: mp.exp(d + e) / ((1 + mp.exp(d)) * (1 + mp.exp(e))) ** 2)):
        value, error = _difference_pair(sigma, rho, f)
        found = pair_moment(2, sigma, rho, pattern)
        assert mp.mpf(found.lo) - error <= value <= mp.mpf(found.hi) + error, (pattern, found, value)


def _drawn(n, sigma, rho, rows, seed):
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((rows, n))
    t = rho * s + np.sqrt(1 - rho * rho) * rng.standard_normal((rows, n))
    p, q = np.exp(sigma * (s - s.max(1, keepdims=True))), np.exp(sigma * (t - t.max(1, keepdims=True)))
    p, q = p / p.sum(1, keepdims=True), q / q.sum(1, keepdims=True)
    overlap = (p * q).sum(1)
    return overlap, (p * q * (1 - p - q + overlap[:, None])).sum(1)


@pytest.mark.slow
@pytest.mark.parametrize("rho", [-0.5, 0.3, 0.9])
def test_monte_carlo_agrees_within_its_band(rho):
    """A check only: 2 * 10^6 drawn row pairs over four seeds at n = 4, logit RMS 1."""
    draws = [_drawn(4, 1.0, rho, 500_000, seed) for seed in range(4)]
    for value, drawn in zip(pair_moments(4, 1.0, rho), (np.concatenate(d) for d in zip(*draws))):
        assert abs(value - drawn.mean()) <= bands.mean(drawn, tests=6)


def test_a_reading_beyond_its_bound_refuses():
    """Logit RMS 2, rho 0.99 over 8 entries: the Mehler truncation leaves a half-width of ~5e-6 relative, beyond
    `PAIR_TOLERANCE`: refused, naming the cause."""
    with pytest.raises(QuadratureRefused, match="rho. near 1 at large logit RMS"):
        pair_moments(8, 2.0, 0.99)
    with pytest.raises(ValueError, match="pair moment"):
        pair_moment(2, 1.0, 1.5, OVERLAP)


def test_the_reduction_check_fires_on_a_dropped_mehler_remainder(monkeypatch):
    """Planted fault: the expansion cut at k <= 3 with its Parseval rest set to 0 (the remainder bound dropped)."""
    monkeypatch.setattr(softmax_pairs, "_pair_lattice", softmax_pairs._PairLattice)
    clean = pair_moment.__wrapped__(2, 0.5, -1.0, OVERLAP)
    assert _overlaps(clean, moment(Row(2, 0, 0.5), (1, 1)))
    monkeypatch.setattr(softmax_pairs, "TERMS", 3)
    real = softmax_pairs._hermite
    monkeypatch.setattr(softmax_pairs, "_hermite",
                        lambda sigma, u, i, terms=None: (real(sigma, u, i, terms)[0], np.zeros(len(u))))
    assert not _overlaps(pair_moment.__wrapped__(2, 0.5, -1.0, OVERLAP), moment(Row(2, 0, 0.5), (1, 1)))


@pytest.mark.slow
@pytest.mark.parametrize("n, sigma, rho", [(4, 2.0, 0.9), (32, 0.125, 0.015625)])
def test_the_formerly_refused_readings_agree_with_monte_carlo(n, sigma, rho):
    """The readings refused at 1e-10 (logit RMS 2 at rho 0.9; 32 entries at RMS 0.125) are within `PAIR_TOLERANCE`, and a
    2 * 10^6-pair Monte Carlo (a check only) lies within its band of them."""
    draws = [_drawn(n, sigma, rho, 250_000, seed) for seed in range(8)]
    for value, drawn in zip(pair_moments(n, sigma, rho), (np.concatenate(d) for d in zip(*draws))):
        assert abs(value - drawn.mean()) <= bands.mean(drawn, tests=4)
    assert pair_moment(n, sigma, rho, OVERLAP).bound <= PAIR_TOLERANCE * pair_moment(n, sigma, rho, OVERLAP).value
