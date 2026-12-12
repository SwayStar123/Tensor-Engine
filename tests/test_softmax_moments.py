"""`softmax_moments`: the Gamma-identity quadrature against independent references, inside its stated bound."""
import math
from unittest import mock

import mpmath
import numpy as np
import pytest
from scipy.special import expit

from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT, WEIGHTED_SUM_FOURTH_MOMENT
from tensor_engine.errors import DerivationError
from tensor_engine.primitives import feature_softmax
from tensor_engine.primitives.feature_softmax import (_taylor, correlation_map, member_moments, pair_correlation,
                                                      pair_moments)
from tensor_engine.softmax_moments import (KEY, SCORE_RMS_LIMIT, SINK_LIMIT, TOLERANCE, VARIANCE, expect,
                                           interpolated_pairs, pair_overlap, row_moments)
from tests import bands


def _evaluate(poly, p, v=None):
    """A summed `KeyPoly` at weights ``p`` (draws, keys) and per-key ``v``."""
    v = np.ones(p.shape[-1]) if v is None else v
    return sum(c * math.prod((v ** j * p ** r).sum(axis=-1) for r, j in key[1]) for key, c in poly.terms.items())


def _gaussian_mean(f, sd):
    mpmath.mp.dps = 30
    return mpmath.quad(lambda x: f(x) * mpmath.npdf(x, 0, sd), [-mpmath.inf, -20 * sd, -5 * sd, 0, 5 * sd, 20 * sd,
                                                               mpmath.inf])


def _logistic(x):
    return 1 / (1 + mpmath.e ** -x)


@pytest.mark.parametrize("sigma", [0.3, 1.0, 3.0, 8.0])
def test_two_key_rows_match_their_one_dimensional_integrals(sigma):
    """One Gaussian key beside a constant one: q = logistic(s), c = logistic(-s); two Gaussian keys: q_1 =
    logistic(s_1 - s_2). Both are 1-D integrals mpmath evaluates to 30 digits; the engine is within its bound, which
    meets `TOLERANCE`."""
    mixed = row_moments(1, 1, sigma, 4)
    pair = row_moments(2, 0, sigma, 4)
    for (parts, e), m in (*(((p, e), mixed) for p, e in (((1,), 0), ((2,), 2), ((3,), 1), ((), 4), ((1,), 3))),
                          *(((p, 0), pair) for p in ((2,), (1, 1), (3, 1), (2, 2), (4,)))):
        if m is mixed:
            l = parts[0] if parts else 0
            exact = _gaussian_mean(lambda x: _logistic(x) ** l * _logistic(-x) ** e, sigma)
        else:
            a, b = parts[0], parts[1] if len(parts) > 1 else 0
            exact = _gaussian_mean(lambda x: _logistic(x) ** a * _logistic(-x) ** b, sigma * math.sqrt(2))
        assert abs(m.table[parts, e] - float(exact)) <= m.bound[parts, e], (parts, e)
        assert m.bound[parts, e] <= TOLERANCE * m.table[parts, e]


@pytest.mark.parametrize("gaussian, constant, sigma, sink", [(7, 0, 2.0, None), (5, 3, 0.7, None), (6, 2, 1.5, 0.5),
                                                              (50000, 0, 1.0, None)])
def test_row_sums_are_exact_identities(gaussian, constant, sigma, sink):
    """Sum p = 1 and (Sum p)^2 = 1 without a sink; with one, Sum p = 1 - e^b / Z, e^b / Z the dropped sink's weight
    (e^b times a constant key's weight c = 1 / Z)."""
    total, error = expect(KEY.sum(), gaussian, constant, sigma, sink)
    square, square_error = expect(KEY.sum() ** 2, gaussian, constant, sigma, sink)
    if sink is None:
        assert abs(total - 1) <= error and abs(square - 1) <= square_error
    else:
        m = row_moments(gaussian, constant, sigma, 2, sink)
        assert abs(total - (1 - math.exp(sink) * m.table[(), 1])) <= error + math.exp(sink) * m.bound[(), 1]
        c2 = m.table[(), 2] * math.exp(2 * sink)
        slack = square_error + math.exp(2 * sink) * m.bound[(), 2] + 2 * math.exp(sink) * m.bound[(), 1]
        assert abs(square - (1 - 2 * math.exp(sink) * m.table[(), 1] + c2)) <= slack


def test_moments_match_independent_draws_within_their_band():
    """A row of 5 Gaussian keys at RMS 1.5, 2 constant keys and a sink of logit 0.5, against 400 000 fresh draws per
    moment, the band calibrated on the draws' own spread (8 moments tested)."""
    gaussian, constant, sigma, sink = 5, 2, 1.5, 0.5
    s = np.random.default_rng(11).standard_normal((400_000, gaussian)) * sigma
    z = np.exp(s).sum(1) + constant + math.exp(sink)
    q, c = np.exp(s) / z[:, None], 1 / z
    m = row_moments(gaussian, constant, sigma, 4, sink)
    draws = {((1,), 0): q[:, 0], ((), 1): c, ((2,), 0): q[:, 0] ** 2, ((1, 1), 0): q[:, 0] * q[:, 1],
             ((1,), 1): q[:, 0] * c, ((4,), 0): q[:, 0] ** 4, ((2, 2), 0): q[:, 0] ** 2 * q[:, 1] ** 2, ((), 4): c ** 4}
    for key, x in draws.items():
        assert abs(m.table[key] - x.mean()) <= bands.mean(x, tests=len(draws)), key


def test_degenerate_rows_are_uniform():
    m = row_moments(3, 2, 0.0, 4)
    assert m.table[(2, 1), 1] == pytest.approx(5.0 ** -4) and m.table[(1, 1, 1, 1), 0] == 0.0
    assert m.table[(1,), 3] == pytest.approx(5.0 ** -4) and max(m.bound.values()) == 0.0
    assert row_moments(3, 0, 1.0, 2).table[(1,), 1] == 0.0         # no constant key


def test_key_polynomials_evaluate_the_claims_formulas():
    """The claims' fixed-weight formulas run on `KEY` and `VARIANCE` give the same values as on arrays."""
    rng = np.random.default_rng(3)
    p, v = rng.dirichlet(np.ones(6), size=5), rng.uniform(0.5, 2.0, 6)
    np.testing.assert_allclose(_evaluate(SOFTMAX_BACKWARD_SECOND_MOMENT.formula(KEY), p),
                               SOFTMAX_BACKWARD_SECOND_MOMENT.formula(p), rtol=1e-13)
    a = KEY ** 2 * VARIANCE
    fourth = WEIGHTED_SUM_FOURTH_MOMENT.formula(a.sum(), (a ** 2).sum(), 9.0)
    c2 = p ** 2 * v
    np.testing.assert_allclose(_evaluate(fourth, p, v), WEIGHTED_SUM_FOURTH_MOMENT.formula(
        c2.sum(1), (c2 ** 2).sum(1), 9.0), rtol=1e-13)
    with pytest.raises(ValueError, match="summed"):
        expect(KEY ** 2, 4, 0, 1.0)


def test_weighted_expectations_sum_over_distinct_keys():
    """E Sum_k v_k p_k^2 and E (Sum_k v_k p_k^2)^2 against their expansion in the distinct-key table."""
    v = np.array([1.0, 4.0, 0.25, 2.0])
    m = row_moments(4, 0, 1.2, 4).table
    s2 = expect((KEY ** 2 * VARIANCE).sum(), 4, 0, 1.2, v=v)[0]
    assert s2 == pytest.approx(v.sum() * m[(2,), 0], rel=1e-13)
    square = expect((KEY ** 2 * VARIANCE).sum() ** 2, 4, 0, 1.2, v=v)[0]
    cross = v.sum() ** 2 - (v ** 2).sum()
    assert square == pytest.approx((v ** 2).sum() * m[(4,), 0] + cross * m[(2, 2), 0], rel=1e-13)


def test_its_range_edges_are_computed_and_beyond_them_refused():
    """At the score RMS limit, at a 256k-key row and a strongly negative sink the tolerance is met; past the limits, a
    NaN score RMS, or a large sink, refused."""
    for args in ((4, 0, SCORE_RMS_LIMIT, 4), (262144, 0, 3.0, 4), (4, 1, 2.0, 4, -100.0), (4, 0, 2.0, 4, SINK_LIMIT)):
        m = row_moments(*args)
        assert all(m.bound[k] <= TOLERANCE * m.table[k] for k in m.table)
    for args in ((4, 0, 1.01 * SCORE_RMS_LIMIT, 2), (4, 0, math.nan, 2), (4, 0, 1.0, 2, 1.01 * SINK_LIMIT)):
        with pytest.raises(DerivationError, match="beyond the exact quadrature"):
            row_moments(*args)


def _two_key_value(sigma: float, rho: float, backward: bool) -> float:
    """E <F(s), F(t)> for n = 2 by tensor Gauss-Hermite quadrature: p_1 = logistic(d), d = s_1 - s_2 ~ N(0, 2 sigma^2),
    F = p (forward: 2 L L' - L - L' + 1) or diag(p) - p p^T (trace of the product: 4 m m', m = p_1 p_2)."""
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
def test_correlations_match_two_key_quadrature(backward, rho):
    value = _two_key_value(1.0, rho, backward) / _two_key_value(1.0, 1.0, backward)
    assert abs(pair_correlation(2, 1.0, rho, backward) - value) < 1e-11


def test_correlated_rows_include_independent_identical_and_fixed_weights():
    n = 8
    m = member_moments(n, 1.0)
    assert pair_moments(n, 1.0, 0.0) == (1 / n, (1 - m.sum_p2) ** 2 / (n - 1))
    assert pair_moments(n, 1.0, 1.0) == (m.sum_p2, m.energy)
    assert pair_correlation(1, 1.0, 1 / 3) == pair_correlation(n, 0.0, 1 / 3) == 1
    assert abs(member_moments(n, 0.0).root - math.sqrt(1 - 1 / n)) < 1e-15


def test_sharp_rows_reach_the_gates_even_for_nearly_identical_inputs():
    # Two keys: the other key holds the entire remaining mass.
    pair = member_moments(2, 1.0)
    assert pair.root == pytest.approx(math.sqrt(2) * (1 - pair.sum_p2), rel=TOLERANCE)
    for backward in (False, True):
        assert 0 < pair_correlation(8, 2.0, 0.99, backward) < pair_correlation(8, 2.0, 1 - 1e-10, backward) < 1


@pytest.mark.parametrize("sigma", [20.0, 48.0])
@pytest.mark.parametrize("rho", [-0.75, 0.75])
def test_sharp_two_key_rows_match_direct_trapezoid(sigma, rho):
    """Integrate two independent logit differences, sd sqrt(2) sigma, rather than Gamma variables.
    Step 1/4 (strip 2, sec(1)^4, discretisation < 1e-19), tails past ten standard deviations."""
    sd = math.sqrt(2) * sigma
    grid = np.arange(-math.ceil(40 * sd), math.ceil(40 * sd) + 1) / 4
    weights = np.exp(-0.5 * (grid / sd) ** 2) / (4 * sd * math.sqrt(2 * math.pi))
    forward = backward = 0.0
    for start in range(0, len(grid), 128):
        block = slice(start, start + 128)
        p = expit(grid[block])
        q = expit(rho * grid[block, None] + math.sqrt(1 - rho ** 2) * grid)
        forward += (weights[block] * p) @ (q @ weights)
        backward += (weights[block] * p * (1 - p)) @ ((q * (1 - q)) @ weights)
    np.testing.assert_allclose(pair_overlap(2, sigma, rho), (2 * forward, 4 * backward), rtol=1e-12, atol=0)


@pytest.mark.parametrize("sigma", [2.0, 20.0])
@pytest.mark.parametrize("n", [3, 17, 4096])
def test_nearly_identical_rows_reach_the_one_row_limit(n, sigma):
    # Price: |h'| <= sigma² times the unit derivative energy, <= 2 sigma² h(1) for either map.
    rho = 1 - 1e-15
    unit = pair_moments(n, sigma, 1.0)
    np.testing.assert_allclose(pair_overlap(n, sigma, rho), unit, rtol=2 * sigma ** 2 * (1 - rho) + 1e-12, atol=0)


def test_three_key_anticorrelation_matches_direct_gauss_hermite():
    """Tensor Hermite on the two orthonormal contrasts (1,-1,0)/√2, (1,1,-2)/√6 per row;
    orders 40 and 56 agree through 15 places (long-double sums)."""
    np.testing.assert_allclose(pair_overlap(3, 0.65, -0.39687), (0.30471722724115267, 0.16777496842554797),
                               rtol=1e-13, atol=0)
    # The same two contrasts for one row's general root expansion (order 56).
    assert abs(member_moments(3, 0.65).root - 0.73907853313419221) <= 6e-12


@pytest.mark.parametrize("backward", [False, True])
def test_taylor_and_direct_enclosures_overlap(backward):
    n, sigma, rho = 8, 2.0, 1 - 1e-6
    unit = pair_moments(n, sigma, 1.0)[int(backward)]
    direct = pair_overlap(n, sigma, rho)[int(backward)] / unit
    low, high = _taylor(n, sigma, rho, backward)
    assert float(low) - 1e-12 <= direct <= float(high) + 1e-12
    assert high - low <= 1e-4 * (1 - high)


@pytest.mark.parametrize("n, sigma, rho", [(2, 0.01, 0.5), (2, 0.003, 0.0), (2, 0.1, 0.9999),
                                         (8, 20.0, 1 - 1e-8), (2, 20.0, 1 - 1e-8),
                                         (64, 48.0, 1 - 1e-8), (64, 48.0, 1 - 1e-9)])
def test_resolved_small_backward_gaps(n, sigma, rho):
    assert 0 < pair_correlation(n, sigma, rho, True) < 1


@pytest.mark.parametrize("n, sigma, rho", [(4096, 8.0, -0.9), (64, 48.0, -0.99)])
def test_tiny_anticorrelations_match_a_wider_grid(n, sigma, rho):
    wide = pair_overlap(n, sigma, rho, tail=128)
    unit = pair_moments(n, sigma, 1.0)
    for i in (0, 1):
        assert pair_correlation(n, sigma, rho, bool(i)) == pytest.approx(wide[i] / unit[i], rel=1e-10, abs=0)


def test_nearly_equal_jacobians_against_their_squared_difference():
    """Compute 1-h directly as E ||J-J'||²/(2 E ||J||²) by Gauss-Hermite. For two keys J is
    p(1-p) times a fixed matrix; the gap is ~1e-8 (a few parts in 1e8 lost subtracting h)."""
    sigma, rho = 0.1, 0.9999
    x, w = np.polynomial.hermite_e.hermegauss(40)
    w = w / w.sum()
    p = expit(math.sqrt(2) * sigma * x)
    q = expit(math.sqrt(2) * sigma * (rho * x[:, None] + math.sqrt(1 - rho ** 2) * x))
    a, b = p * (1 - p), q * (1 - q)
    gap = (w @ (a[:, None] - b) ** 2 @ w) / (2 * (w @ a ** 2))
    assert 1 - pair_correlation(2, sigma, rho, True) == pytest.approx(gap, rel=1e-7, abs=0)


@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("sigma", [0.5, 6.0])
def test_dense_correlation_panels_match_direct_quadrature(backward, sigma):
    """Two panels, one near each end of the range, without coalescing neighbouring inputs."""
    inputs = np.linspace(0.76, 0.87, 32)
    rhos = np.r_[-inputs, inputs]
    estimates = interpolated_pairs(8, sigma, rhos, backward)
    for rho in rhos:
        value, error = estimates[rho]
        direct = pair_overlap(8, sigma, rho)[int(backward)]
        assert abs(value - direct) <= error + 1e-13 * direct + 1e-15 / 8
    with mock.patch.object(feature_softmax, "correlation_midpoint", wraps=feature_softmax.correlation_midpoint) as gate:
        mapped = correlation_map(8, sigma, backward)(rhos.reshape(8, 8))
    unit, bound = feature_softmax._unit(8, sigma, backward)
    intervals = [((v - e) / (unit + bound), (v + e) / (unit - bound)) for v, e in estimates.values()]
    assert sorted(call.args[1:] for call in gate.call_args_list) == sorted(intervals)
    reference = [pair_correlation(8, sigma, r, backward) for r in rhos]
    np.testing.assert_allclose(mapped.ravel(), reference, rtol=1e-12, atol=0)


def test_small_gaps_need_no_pair_grid():
    """Taylor resolves both maps for a dense set of nearly uniform rows before any panel or direct grid."""
    from tensor_engine import softmax_moments

    rhos = np.linspace(-0.99, 0.99, 200)
    with mock.patch.object(softmax_moments, "pair_overlap", side_effect=AssertionError("unexpected quadrature")):
        mapped = [correlation_map(8, 0.00025, b)(rhos) for b in (False, True)]
    direct = np.array([pair_overlap(8, 0.00025, r) for r in rhos[::50]])
    unit = pair_moments(8, 0.00025, 1.0)
    np.testing.assert_allclose(np.array(mapped).T[::50], direct / unit, rtol=1e-12, atol=0)
