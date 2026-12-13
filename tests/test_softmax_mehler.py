"""Boundary tests of the softmax correlation enclosures (`softmax_mehler`, `feature_softmax.pair_correlation`,
`feature_softmax._root_enclosure`): they hold closed-form and independently quadratured values, and refuse where the
series cannot reach the tolerance."""
from fractions import Fraction

import numpy as np
import pytest

from tensor_engine.constants import MOMENT_TOLERANCE
from tensor_engine.errors import DerivationError
from tensor_engine.primitives import feature_softmax
from tensor_engine.softmax_mehler import BACKWARD, FORWARD, MehlerSeries
from tensor_engine.softmax_moments import row_moments


def _two_key_value(sigma: float, rho: float, backward: bool) -> float:
    """E <F(s), F(t)> for n = 2 by tensor Gauss-Hermite quadrature: p_1 = logistic(d), d = s_1 - s_2 ~ N(0, 2 sigma^2),
    F = p (forward: 2 L L' - L - L' + 1 over both entries) or diag(p) - p p^T (trace of the product: 4 m m', m = p_1 p_2)."""
    x, w = np.polynomial.hermite_e.hermegauss(120)
    w = w / w.sum()
    a, b = np.meshgrid(x, x, indexing="ij")
    scale = sigma * np.sqrt(2.0)
    first, second = scale * a, scale * (rho * a + np.sqrt(1 - rho * rho) * b)
    L, M = 1 / (1 + np.exp(-first)), 1 / (1 + np.exp(-second))
    f = 4 * L * (1 - L) * M * (1 - M) if backward else 2 * L * M - L - M + 1
    return float(w @ f @ w)


@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("rho", [-0.7, 0.0, 0.5, 0.9])
def test_the_enclosure_holds_the_two_key_quadrature(backward, rho):
    series = MehlerSeries(2, 1.0, BACKWARD if backward else FORWARD)
    low, high = series.correlation(Fraction(rho), 16)
    value = _two_key_value(1.0, rho, backward) / _two_key_value(1.0, 1.0, backward)
    assert low - Fraction(1e-11) <= Fraction(value) <= high + Fraction(1e-11)
    assert high - low < 1e-4


def test_uncorrelated_rows_overlap_by_the_mean_weights_and_equal_ones_by_one():
    """h(0) = n E[p]^2 = 1 / n, so the correlation is 1 / (n h(1)), h(1) = n E p_1^2; rho = 1 is exactly 1; sigma = 0
    (p fixed) and one key give the constant map 1 at every rho."""
    n = 8
    series = MehlerSeries(n, 1.0, FORWARD)
    unit = sum(row_moments(n, 0, 1.0, 2).bounds({((2,), 0): n}, 1)) / 2
    low, high = series.correlation(Fraction(0), 8)
    assert low <= Fraction(1 / (n * unit)) <= high
    assert series.correlation(Fraction(1), 8) == (1, 1)
    for n, sigma in ((8, 0.0), (1, 1.0)):
        assert MehlerSeries(n, sigma, FORWARD).correlation(Fraction(1, 3), 4) == (1, 1)


@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("n", [3, 5])
def test_the_coefficients_sum_to_the_parseval_totals_from_below(n, backward):
    """The exchangeability weights of three or more distinct keys (two or more blocks) enter a_k for k >= 2 only:
    sum_(k <= d) a_k must rise to h(1) and sum_(k <= d) k a_k to the slope (each total read from the orders 0 and 1,
    no blocks), never above, closing the gap to 1e-8 (1e-6 for the slope) of them by degree 12."""
    series = MehlerSeries(n, 0.5, BACKWARD if backward else FORWARD)
    series.extend(12)
    total = slope = Fraction(0)
    for k, (low, high) in enumerate(series.coefficients):
        before = (total, slope)
        total, slope = total + low, slope + k * low
        assert before[0] <= total <= series.unit[1] and before[1] <= slope <= series.slope[1]
    assert total + series.unit[0] * Fraction(1e-8) >= series.unit[0] and slope + series.slope[0] * Fraction(1e-6) >= series.slope[0]


def test_one_key_has_no_backward_map():
    with pytest.raises(DerivationError, match="not certified positive"):
        MehlerSeries(1, 1.0, BACKWARD)


def test_a_correlation_the_series_cannot_resolve_is_refused():
    """Near rho = 1 at a large logit RMS the tail bound stalls above the tolerance at the largest degree."""
    with pytest.raises(DerivationError, match="enclosed only in"):
        feature_softmax.pair_correlation(8, 2.0, 0.99)
    reference = _two_key_value(2.0, 0.5, False) / _two_key_value(2.0, 1.0, False)
    assert feature_softmax.pair_correlation(2, 2.0, 0.5) == pytest.approx(reference, abs=MOMENT_TOLERANCE * min(reference, 1 - reference))


def test_the_root_enclosure_holds_equal_weights_exactly():
    """sigma = 0: p = 1/n, w_e = (1 - 1/n) / n^2, E Sum sqrt(w) = sqrt(1 - 1/n); the series tail constants are 1/2 and
    5/16 at degrees 1 and 3."""
    assert [feature_softmax._sqrt_series_tail(d) for d in (1, 3)] == [Fraction(1, 2), Fraction(5, 16)]
    for n in (2, 8):
        assert feature_softmax._root(n, 0.0) == np.sqrt(1 - 1 / n)
        low, high = feature_softmax._root_enclosure(n, 0.0, 3)
        assert low <= Fraction(np.sqrt(1 - 1 / n)) + Fraction(1e-15) and Fraction(np.sqrt(1 - 1 / n)) - Fraction(1e-15) <= high


def test_a_root_the_series_cannot_resolve_is_refused():
    with pytest.raises(DerivationError, match="certified only"):
        feature_softmax.member_moments(4, 2.0)
