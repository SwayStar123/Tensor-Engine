"""`softmax_pairs`: the exact two-row moments of softmax rows whose logits are correlated rho entry by entry, each enclosed
by outward-rounded interval arithmetic. Exact reductions inside the enclosures (rho = 0: independent rows; rho = 1: one
row; rho = -1 over two entries: q_1 = p_2), an independent mpmath reference (direct integration over the score
differences) inside them, readings independent of what was read before, planted faults the checks fire on, and Monte
Carlo as a check only."""

import mpmath as mp
import numpy as np
import pytest

from tensor_engine import softmax_moments, softmax_pairs
from tensor_engine.errors import QuadratureRefused
from tensor_engine.primitives import feature_softmax
from tensor_engine.float_intervals import TINY, Box
from tensor_engine.softmax_moments import BUDGET, MAX_RMS, Certified, Row, moment
from tensor_engine.softmax_pairs import OVERLAP, SAME, SPREAD, pair_moment, pair_moments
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
    = E[p_1 p_2]. The general path's enclosure (b = 0: the c-integral carries both rows) meets the one row's."""
    found = pair_moment.__wrapped__(2, 0.5, rho, OVERLAP)
    assert _overlaps(found, moment(Row(2, 0, 0.5), powers))
    assert found.bound <= BUDGET * found.value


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
    for found, drawn in zip(pair_moments(4, 1.0, rho), (np.concatenate(d) for d in zip(*draws))):
        assert abs(found.value - drawn.mean()) <= bands.mean(drawn, tests=6)


def test_a_reading_beyond_its_reach_refuses():
    """Logit RMS past `MAX_RMS` (a set reach; in practice `MAX_NODES` refuses first, after minutes): refused, typed."""
    with pytest.raises(QuadratureRefused, match="beyond the quadrature's reach"):
        pair_moments(4, 2 * MAX_RMS, 0.5)
    with pytest.raises(ValueError, match="pair moment"):
        pair_moment(2, 1.0, 1.5, OVERLAP)


@pytest.mark.parametrize("half, refused", [(0.3, False), (0.6, True)])
def test_a_weight_correlation_divides_the_moments_enclosures(monkeypatch, half, refused):
    """`feature_softmax.correlation_map` divides the enclosures, then checks the quotient: two moments each within
    `BUDGET` (relative half-width ``half`` of it) give a quotient of about twice that, refused past it."""
    def moments(n, sigma, rho):
        middle = 1.0 if rho == 1 else 0.5
        found = Certified(middle * (1 - half * BUDGET), middle * (1 + half * BUDGET))
        return found, found
    monkeypatch.setattr(feature_softmax, "pair_moments", moments)
    if refused:
        with pytest.raises(QuadratureRefused):
            feature_softmax.correlation_map(4, 1.0)(0.5)
    else:
        assert abs(feature_softmax.correlation_map(4, 1.0)(0.5) - 0.5) <= BUDGET


@pytest.mark.parametrize("n, sigma, rho", [
    (2, 0.5, TINY), (2, 0.5, -TINY), (1, 0.5, TINY), (2, 0.5, 2.0 ** -1022), (2, 0.5, 1e-300),
    (2, 0.5, np.nextafter(1.0, 0.0)), (2, 0.5, np.nextafter(-1.0, 0.0)), (2, TINY, 0.5), (2, 1e300, 0.5),
    (1, 0.5, 0.5)])
def test_extreme_arguments_are_enclosed_or_refused_by_name(n, sigma, rho):
    """Subnormal, tiny and near +-1 correlations, subnormal and huge logit RMS, one entry: each moment an enclosure (lo
    <= hi, finite) or a `QuadratureRefused` naming it, never an untyped error."""
    try:
        found = pair_moments(n, sigma, rho)
    except QuadratureRefused as refused:
        assert "pair moment" in str(refused)
    else:
        assert all(np.isfinite(f.lo) and f.lo <= f.hi for f in found)


@pytest.mark.parametrize("sigma", [1e-300, 1e-30])
def test_a_vanishing_logit_rms_is_the_uniform_rows_within_their_spread(sigma):
    """Logits within a rounding unit of equal: the uniform rows' 1/n^2, enclosed by the derived spread bound
    (`flat`)."""
    found = pair_moment(8, sigma, 0.3, OVERLAP)
    assert found.lo <= 1 / 64 <= found.hi and found.bound <= BUDGET * found.value


def test_the_reduction_check_fires_on_a_coarse_c_step_with_no_strip_bound(monkeypatch):
    """Planted fault: the c-integral's step sized for a strip bound of 1, no strip error claimed (rho = -1 over two
    entries: the c-integral is all of it)."""
    clean = pair_moment.__wrapped__(2, 0.5, -1.0, OVERLAP)
    assert _overlaps(clean, moment(Row(2, 0, 0.5), (1, 1)))
    monkeypatch.setattr(softmax_pairs, "INNER", 1.0)
    monkeypatch.setattr(softmax_pairs, "_relative_strip", lambda log_ratio, d, h: log_ratio * 0.0)
    monkeypatch.setattr(softmax_pairs, "_c_rule", softmax_pairs._c_rule.__wrapped__)
    monkeypatch.setattr(softmax_pairs, "_cross", softmax_pairs._cross.__wrapped__)
    assert not _overlaps(pair_moment.__wrapped__(2, 0.5, -1.0, OVERLAP), moment(Row(2, 0, 0.5), (1, 1)))


def _forgetful():
    """Every cache emptied: a reading computed afresh."""
    for module, names in ((softmax_moments, ("_lattice",)), (softmax_pairs, ("_c_rule", "_inner_table", "_outer_table",
                                                                              "_cross", "pair_moment"))):
        for name in names:
            getattr(module, name).cache_clear()


def _history_free(read, before) -> bool:
    """Whether ``read()`` gives the same interval bit for bit fresh and after each of ``before``'s calls (ones sharing
    its tables)."""
    _forgetful()
    fresh = read()
    found = []
    for call in before:
        _forgetful()
        call()
        found.append(read())
    return all((f.lo, f.hi) == (fresh.lo, fresh.hi) for f in found)


HISTORIES = [
    (lambda: softmax_pairs.pair_moment(4, 0.3, 0.9, OVERLAP),
     (lambda: softmax_pairs.pair_moment(256, 0.3, 0.9, OVERLAP),
      lambda: softmax_pairs.pair_moment(2, 0.3, 0.9, OVERLAP),
      lambda: softmax_pairs.pair_moment(4, 0.3, -0.5, OVERLAP))),
    (lambda: softmax_moments.moment(Row(4, 0, 1.3), (2, 1)),
     (lambda: softmax_moments.moment(Row(256, 0, 1.3), (2,)), lambda: softmax_moments.moment(Row(2, 0, 1.3), (1,)))),
]


@pytest.mark.parametrize("read, before", HISTORIES)
def test_a_reading_is_a_function_of_its_arguments_alone(read, before):
    assert _history_free(read, before)


def test_the_history_check_fires_on_a_rule_kept_from_the_first_call(monkeypatch):
    """Planted fault: the c-integral's rule kept per logit RMS from the first correlation read at it (as the former
    series' order was kept from its first table): a reading then moves with its history."""
    kept, rule = {}, softmax_pairs._c_rule.__wrapped__

    def first(sigma, rho):
        return kept.setdefault(sigma, rule(sigma, rho))
    first.cache_clear = kept.clear
    monkeypatch.setattr(softmax_pairs, "_c_rule", first)
    assert not _history_free(*HISTORIES[0])


@pytest.mark.slow
@pytest.mark.parametrize("n, sigma, rho", [(4, 2.0, 0.9), (32, 0.125, 0.015625), (4, 3.0, 0.999), (8, 8.0, 0.9)])
def test_sharp_small_and_near_one_correlations_agree_with_monte_carlo(n, sigma, rho):
    """A check only, where the earlier series route refused or was slowest: a 2 * 10^6-pair Monte Carlo lies within its
    band of the readings, each within `BUDGET`."""
    draws = [_drawn(n, sigma, rho, 250_000, seed) for seed in range(8)]
    for found, drawn in zip(pair_moments(n, sigma, rho), (np.concatenate(d) for d in zip(*draws))):
        assert abs(found.value - drawn.mean()) <= bands.mean(drawn, tests=8)
