"""`softmax_moments` and `float_intervals`: exact moments of softmax rows under the score-row law, each enclosed in an
interval by outward-rounded arithmetic. Exact identities inside the enclosures, an independent mpmath reference
(direct integration over the scores, no Gamma identity) inside them, planted faults the reference check fires on, and
high-draw Monte Carlo as a check only."""

import mpmath as mp
import numpy as np
import pytest

from tensor_engine import float_intervals, softmax_moments
from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT
from tensor_engine.errors import QuadratureRefused
from tensor_engine.float_intervals import Box, log_one_minus, one_minus_exp
from tensor_engine.softmax_moments import TOLERANCE, Certified, Row, moment, power_sum
from tests import bands

P2, P4 = power_sum(2), power_sum(4)
ENERGY = SOFTMAX_BACKWARD_SECOND_MOMENT.formula


def _inside(found: Certified, value, error=0) -> bool:
    """Whether an mpmath ``value`` (its own error estimate ``error``) lies in the enclosure, widened by that error."""
    return mp.mpf(found.lo) - error <= value <= mp.mpf(found.hi) + error


def _box(found: Certified) -> Box:
    return Box(np.array(found.lo), np.array(found.hi))


GRID = np.concatenate([np.linspace(-700, 700, 301), np.linspace(-1, 1, 201), [1e-300, -1e-300, -745.5, 709.5]])


def _encloses(function, reference, points) -> bool:
    """Whether ``function`` (on boxes) encloses the 40-digit ``reference`` at every point."""
    found = function(Box.of(points))
    with mp.workdps(40):
        return all(mp.mpf(lo) <= reference(mp.mpf(x)) <= mp.mpf(hi) for x, lo, hi in zip(points, found.lo, found.hi))


ELEMENTARY = [
    (lambda b: b.exp(), mp.exp, GRID),
    (lambda b: b.log(), mp.log, np.concatenate([10.0 ** np.linspace(-300, 300, 301), np.linspace(0.5, 2, 201)])),
    (one_minus_exp, lambda x: -mp.expm1(-x), 10.0 ** np.linspace(-30, 1.5, 301)),
    (log_one_minus, lambda x: mp.log(1 - x), np.linspace(0, 1 / 16, 101)),
]


@pytest.mark.parametrize("function, reference, points", ELEMENTARY)
def test_the_elementary_functions_enclose_their_values(function, reference, points):
    assert _encloses(function, reference, points)


def test_the_exponential_enclosure_fires_on_a_truncated_series(monkeypatch):
    """Planted fault: the Taylor sum cut at t^3 / 3!, its remainder still claimed below 2^-86."""
    monkeypatch.setattr(float_intervals, "_EXP_TERMS", 3)
    assert not _encloses(lambda b: b.exp(), mp.exp, GRID)


@pytest.mark.parametrize("row", [Row(8, 0, 1.0), Row(4, 2, 1.3, 0.0), Row(8, 1, 3.0), Row(3, 0, 2.0, -1.0),
                                 Row(50_000, 0, 2.0), Row(1, 3, 0.7, 1.5)])
def test_the_weights_sum_to_one_as_a_moment_identity(row):
    """G E[q] + (C + e^sink) E[1 / Z] = 1 (every weight of the row, the sink's included) lies in the enclosure."""
    mass = Box.of(float(row.constant)) + row.sink_weight()
    total = _box(moment(row, (1,))) * float(row.gaussian) + mass * _box(moment(row, (), 1))
    assert total.lo <= 1 <= total.hi
    assert all(m.bound <= TOLERANCE * m.value for m in (moment(row, (1,)), moment(row, (), 1)))


@pytest.mark.parametrize("row", [Row(5, 0, 0.0), Row(3, 2, 0.0, 0.4), Row(0, 4, 1.0, -0.2)])
def test_fixed_weights_are_the_closed_form(row):
    """Score RMS 0 (or no Gaussian key): every weight is 1 / (G + K), so the moments and power sums are closed forms."""
    with mp.workdps(40):
        weight = 1 / (row.gaussian + row.constant + (mp.exp(mp.mpf(row.sink)) if row.sink is not None else 0))
        for powers, e in (((2,), 0), ((2, 1), 1), ((1, 1, 1), 0), ((), 3)):
            expected = weight ** (sum(powers) + e) if len(powers) <= row.gaussian else 0
            assert _inside(moment(row, powers, e), expected)
        assert _inside(P2.expect(row), (row.gaussian + row.constant) * weight ** 2)


@pytest.mark.parametrize("sigma", [0.3, 1.0, 3.0])
def test_one_key_alone_has_weight_one(sigma):
    """G = 1 without constant keys or sink: q = 1, so every power of it and every power sum is 1."""
    row = Row(1, 0, sigma)
    for k in (1, 2, 5, 8):
        assert moment(row, (k,)) == Certified(1.0, 1.0)
        assert _inside(power_sum(k).expect(row), 1) and power_sum(k).expect(row).bound <= 1e-15
    assert ENERGY.expect(row) == Certified(0.0, 0.0)


def _gaussian_mean(f) -> tuple:
    """(E f(z), mpmath's error estimate) for z standard normal, at 30 digits."""
    with mp.workdps(30):
        value, error = mp.quad(lambda z: mp.npdf(z) * f(z), [-mp.inf, -4, 0, 4, mp.inf], error=True)
    return value, error


def _one_key(sigma, mass, l, e):
    """E[q^l Z^-e] for one Gaussian key beside mass K: a 1-D integral over its score."""
    return _gaussian_mean(lambda z: mp.exp(l * sigma * z) / (mp.exp(sigma * z) + mass) ** (l + e))


def _two_keys(sigma, l1, l2):
    """E[q_1^l1 q_2^l2] for two Gaussian keys alone: a 1-D integral over their score difference (variance 2 sigma^2)."""
    def f(y):
        x = mp.exp(sigma * mp.sqrt(2) * y)
        return (1 / (1 + x)) ** l1 * (x / (1 + x)) ** l2
    return _gaussian_mean(f)


REFERENCES = [
    (Row(1, 1, 2.0), (1,), 0, lambda: _one_key(2, 1, 1, 0)),
    (Row(1, 1, 3.0), (), 4, lambda: _one_key(3, 1, 0, 4)),
    (Row(1, 0, 1.3, 0.5), (4,), 2, lambda: _one_key(mp.mpf("1.3"), mp.exp(mp.mpf("0.5")), 4, 2)),
    (Row(1, 2, 0.5, -1.0), (2,), 1, lambda: _one_key(mp.mpf("0.5"), 2 + mp.exp(-1), 2, 1)),
    (Row(2, 0, 1.0), (2,), 0, lambda: _two_keys(1, 2, 0)),
    (Row(2, 0, 3.0), (4, 4), 0, lambda: _two_keys(3, 4, 4)),
    (Row(2, 0, 0.7), (3, 1), 0, lambda: _two_keys(mp.mpf("0.7"), 3, 1)),
]


@pytest.mark.parametrize("row, powers, e, reference", REFERENCES)
def test_moments_enclose_a_direct_high_precision_integral(row, powers, e, reference):
    """A 30-digit integral over the scores directly (no Gamma identity) lies in the moment's enclosure, whose half-width is
    within `TOLERANCE`."""
    found = moment(row, powers, e)
    assert _inside(found, *reference()), found
    assert found.bound <= TOLERANCE * found.value


@pytest.mark.parametrize("sigma", [1.0, 3.0])
def test_power_sum_polynomials_enclose_the_direct_integral(sigma):
    """Two keys alone have weights q, 1 - q: the claim's row energy is 4 q^2 (1 - q)^2 and Sum_e w_e^2 = 8 q^4 (1 - q)^4,
    so `expect`'s power-sum expansion (made homogeneous, its moments collected) meets a 1-D integral."""
    squared = P4 - 4 * power_sum(5) + 4 * power_sum(6) + 2 * P2 * P4 - 4 * P2 * power_sum(5) + P2 * P2 * P4
    for poly, scale, power in ((ENERGY, 4, 2), (squared, 8, 4)):
        value, error = _two_keys(sigma, power, power)
        found = poly.expect(Row(2, 0, sigma))
        assert _inside(found, scale * value, scale * error)
        assert found.bound <= TOLERANCE * found.value


@pytest.mark.slow
def test_a_two_key_moment_with_a_constant_key_encloses_a_direct_2d_integral():
    """E[q_1^2 q_2 c] over two Gaussian keys and one constant key: a 2-D 20-digit integral over both scores."""
    sigma = mp.mpf(2)

    def f(z1, z2):
        x1, x2 = mp.exp(sigma * z1), mp.exp(sigma * z2)
        return mp.npdf(z1) * mp.npdf(z2) * x1 ** 2 * x2 / (x1 + x2 + 1) ** 4
    with mp.workdps(20):
        value, error = mp.quad(f, [-mp.inf, 0, mp.inf], [-mp.inf, 0, mp.inf], error=True)
    found = moment(Row(2, 1, 2.0), (2, 1), 1)
    assert _inside(found, value, error)
    assert found.bound <= TOLERANCE * found.value


def _drawn(row: Row, functional, rows: int, seed: int, chunk: int = 200_000) -> np.ndarray:
    """``functional`` of the weights (Gaussian keys, then constant keys; the sink's dropped) and of 1 / Z per drawn row."""
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, rows, chunk):
        s = rng.standard_normal((min(chunk, rows - start), row.gaussian)) * row.score_rms
        top = np.maximum(s.max(axis=1, keepdims=True), 0.0 if row.mass else -np.inf)
        x = np.exp(s - top)
        z = x.sum(axis=1) + row.mass * np.exp(-top[:, 0])
        weights = np.concatenate([x, np.repeat(np.exp(-top), row.constant, axis=1)], axis=1) / z[:, None]
        out.append(functional(weights, np.exp(-top[:, 0]) / z))
    return np.concatenate(out)


MONTE_CARLO = [
    (Row(8, 1, 3.0), lambda p, c: c ** 4, lambda row: moment(row, (), 4)),       # `RowLaw`'s old 24 % rare case
    (Row(8, 0, 1.0), lambda p, c: (p ** 2).sum(1), lambda row: P2.expect(row)),
    (Row(4, 2, 1.3, 0.0), lambda p, c: ENERGY(p), lambda row: ENERGY.expect(row)),
    (Row(6, 1, 2.0, -0.5), lambda p, c: P2(p) * P4(p), lambda row: (P2 * P4).expect(row)),
]


@pytest.mark.slow
@pytest.mark.parametrize("row, functional, exact", MONTE_CARLO)
def test_monte_carlo_agrees_within_its_band(row, functional, exact):
    """A check only: 2 * 10^6 drawn rows over four seeds, their pooled mean within its band of the exact value."""
    drawn = np.concatenate([_drawn(row, functional, 500_000, seed) for seed in range(4)])
    assert abs(exact(row).value - drawn.mean()) <= bands.mean(drawn, tests=len(MONTE_CARLO))


@pytest.mark.slow
@pytest.mark.parametrize("sigma", [1.0, 3.0])
def test_a_large_vocabulary_mean_square_weight_agrees_with_monte_carlo(sigma):
    """A check only: E Sum p^2 over 50 000 classes (the cross-entropy gradient's), 4000 drawn rows (2 * 10^8 logits)."""
    row = Row(50_000, 0, sigma)
    drawn = np.concatenate([_drawn(row, lambda p, c: (p ** 2).sum(1), 1000, seed, chunk=100) for seed in range(4)])
    assert abs(P2.expect(row).value - drawn.mean()) <= bands.mean(drawn, tests=2)


def test_a_reading_beyond_its_tolerance_or_reach_refuses():
    with pytest.raises(QuadratureRefused, match="exceeds"):
        Certified(1.0, 1.0 + 2e-6).checked("a moment")
    with pytest.raises(QuadratureRefused, match="reach"):
        moment(Row(4, 0, 100.0), (2,))
    with pytest.raises(ValueError, match="weights of 3 keys"):
        power_sum(2, (1.0, 2.0, 3.0)).expect(Row(2, 0, 1.0))


def _agrees(row, powers, e, reference) -> bool:
    """The reference check's verdict: the direct integral in the moment's enclosure, computed afresh (no table cached)."""
    return _inside(softmax_moments.moment.__wrapped__(row, powers, e), *reference())


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(softmax_moments, "_lattice", softmax_moments._Lattice)
    return monkeypatch


def test_the_reference_check_fires_on_a_dropped_sink_mass(fresh):
    """Planted fault: e^(-tK) without the sink's part of K. Clean, the check passes."""
    case = REFERENCES[2]
    assert _agrees(*case)
    fresh.setattr(Row, "sink_weight", lambda self: Box.of(0.0))
    assert not _agrees(*case)


def test_the_reference_check_fires_on_a_coarse_inner_step_with_no_strip_bound(fresh):
    """Planted fault: inner steps sized for a strip bound of 1, the enclosure claiming no strip error at all."""
    case = REFERENCES[5]
    assert _agrees(*case)
    fresh.setattr(softmax_moments, "INNER", 1.0)
    fresh.setattr(softmax_moments, "_relative_strip", lambda log_ratio, d, h: log_ratio * 0.0)
    assert not _agrees(*case)


def test_the_reference_check_fires_on_a_truncated_exponential_series(fresh):
    """Planted fault: `float_intervals`' Taylor sum for e^t cut at t^3 / 3!, its remainder still claimed below 2^-86."""
    case = REFERENCES[0]
    assert _agrees(*case)
    fresh.setattr(float_intervals, "_EXP_TERMS", 3)
    assert not _agrees(*case)
