"""`softmax_moments` and `float_intervals`: exact moments of softmax rows under the score-row law, each enclosed in an
interval by outward-rounded arithmetic. Exact identities inside the enclosures, an independent mpmath reference
(direct integration over the scores, no Gamma identity) inside them, planted faults the reference check fires on, and
high-draw Monte Carlo as a check only."""

import dataclasses
import operator
from fractions import Fraction

import mpmath as mp
import numpy as np
import pytest

from tensor_engine import float_intervals, softmax_moments
from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT
from tensor_engine.errors import QuadratureRefused, RoundingModeError
from tensor_engine.float_intervals import Box, log_one_minus, one_minus_exp, positive_inner, positive_sum
from tensor_engine.softmax_moments import BUDGET, Certified, Row, moment, power_sum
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
    """Planted fault: the Taylor sum cut at t^3 / 3!, its remainder still claimed below `_EXP_REMAINDER`."""
    monkeypatch.setattr(float_intervals, "_EXP_TERMS", 3)
    assert not _encloses(lambda b: b.exp(), mp.exp, GRID)


def test_the_indeterminate_end_forms_take_their_interval_values():
    """inf - inf: any real; 0 x inf: 0; inf / inf: any real of its sign; a NaN end is refused, not enclosed."""
    inf, box = np.inf, lambda lo, hi: Box(np.array(lo), np.array(hi))
    for found, lo, hi in ((box(-inf, 1.0) + box(1.0, inf), -inf, inf), (box(0.0, 1.0) * box(1.0, inf), 0.0, inf),
                          (box(-1.0, 0.0) * box(1.0, inf), -inf, 0.0), (box(1.0, inf) / box(1.0, inf), 0.0, inf),
                          (box(-inf, -1.0) / box(1.0, inf), -inf, 0.0)):
        assert found.lo <= lo and found.hi >= hi
        assert np.isfinite(found.lo) == np.isfinite(lo) and np.isfinite(found.hi) == np.isfinite(hi)
        assert all(abs(end - exact) <= 5e-324 for end, exact in ((found.lo, lo), (found.hi, hi)) if np.isfinite(exact))
    for function in (Box.exp, Box.log):
        with pytest.raises(ValueError, match="NaN"):
            function(box(0.0, np.nan))


def test_sums_whose_lower_float_sum_overflows_keep_an_enclosure():
    """`positive_sum` / `positive_inner` past the largest float: a finite lower end (the largest term, or 0) and an
    upper end of inf around the exact sum."""
    terms = [1e308, 1e308, 5e307]
    found = positive_sum(Box.of(np.array(terms)))
    assert np.isfinite(found.lo) and Fraction(float(found.lo)) <= sum(map(Fraction, terms)) and found.hi == np.inf
    inner = positive_inner(Box.of(np.array([terms])), Box.of(np.array([[2.0, 2.0, 2.0]])))
    exact = sum(Fraction(t) * 2 for t in terms)
    assert np.isfinite(inner.lo).all() and Fraction(float(inner.lo[0, 0])) <= exact and inner.hi[0, 0] == np.inf


def _series_arguments() -> dict:
    """The largest argument each series meets: the exp reduction's |r| over x = (k + 1/2) ln 2 and its float neighbours
    (the reduction's worst case) beside the claimed reach 0.35; |s| of the atanh series at the mantissa range's ends
    (outward-rounded as `_log_point` bounds it) beside its claimed 0.172; q = `LOG1P_REACH`."""
    with mp.workdps(60):
        x = np.array([float((k + h) * mp.log(2)) for k in range(-1074, 1024, 3) for h in (-0.5, 0.5)])
    x = np.concatenate([x, np.nextafter(x, np.inf), np.nextafter(x, -np.inf)])
    r = float_intervals._reduced(x[(x > -745) & (x < 709)])[1]
    m = np.array([0.7071067811865476, np.nextafter(1.4142135623730951, 0)])
    s = np.abs(np.concatenate([float_intervals.down((m - 1) / float_intervals.up(m + 1)),
                               float_intervals.up((m - 1) / float_intervals.down(m + 1))]))
    return {"exp": (float(np.max(np.abs(np.concatenate([r.lo, r.hi])))), 0.35), "atanh": (float(s.max()), 0.172),
            "log1p": (float_intervals.LOG1P_REACH, float_intervals.LOG1P_REACH)}


def _remainders_hold() -> bool:
    """Whether each series' true remainder at 60 digits, at the claimed reach (no less than every argument met), is
    within its stated bound: e^t's absolute, (e^t - 1)'s over t, atanh |s|'s over |s|, -log(1 - q)'s over q."""
    fi, reach = float_intervals, _series_arguments()
    if any(met > claimed for met, claimed in reach.values()):
        return False
    with mp.workdps(60):
        t, s, q = (mp.mpf(reach[k][1]) for k in ("exp", "atanh", "log1p"))
        exp_sum = mp.fsum(t ** j / mp.factorial(j) for j in range(fi._EXP_TERMS + 1))
        atanh_sum = mp.fsum(s ** (2 * j + 1) / (2 * j + 1) for j in range(fi._ATANH_TERMS + 1))
        log_sum = mp.fsum(q ** (j + 1) / (j + 1) for j in range(fi._LOG1P_TERMS))
        return (mp.exp(t) - exp_sum <= fi._EXP_REMAINDER and (mp.exp(t) - exp_sum) / t <= fi._EXPM1_REMAINDER
                and (mp.atanh(s) - atanh_sum) / s <= fi._ATANH_REMAINDER
                and (-mp.log(1 - q) - log_sum) / q <= fi._LOG1P_REMAINDER)


def test_the_series_remainders_bound_the_true_ones():
    assert _remainders_hold()


@pytest.mark.parametrize("name", ["_EXP_REMAINDER", "_EXPM1_REMAINDER", "_ATANH_REMAINDER", "_LOG1P_REMAINDER"])
def test_the_remainder_check_fires_on_a_remainder_four_times_too_small(monkeypatch, name):
    """Planted fault: a stated remainder a quarter of its value (the old 2^-86 for e^t, 2^-84 for e^t - 1)."""
    monkeypatch.setattr(float_intervals, name, getattr(float_intervals, name) / 4)
    assert not _remainders_hold()


def directed(name: str, wrong, toward: float):
    """numpy's ``name`` operation rounded the other way wherever ``wrong(result, exact)``: a directed rounding."""
    exactly = {"add": operator.add, "multiply": operator.mul, "divide": operator.truediv}[name]

    def rounded(x, y):
        found = getattr(np, name)(x, y)
        return np.array([np.nextafter(r, toward) if wrong(Fraction(r), exactly(Fraction(a), Fraction(b))) else r
                         for a, b, r in zip(x, y, found)])
    return rounded


DIRECTED = [(lambda r, e: r > e, -np.inf), (lambda r, e: r < e, np.inf), (lambda r, e: abs(r) > abs(e), 0.0)]


@pytest.mark.parametrize("name", ["add", "multiply", "divide"])
def test_the_rounding_check_fires_on_each_directed_rounding(name):
    """Each of +, x, / rounded down, up or toward 0 is refused; the machine's own arithmetic passes."""
    float_intervals.check_round_to_nearest()
    for wrong, toward in DIRECTED:
        with pytest.raises(RoundingModeError):
            float_intervals.check_round_to_nearest(**{name: directed(name, wrong, toward)})


@pytest.mark.parametrize("row", [Row(8, 0, 1.0), Row(4, 2, 1.3, 0.0), Row(8, 1, 3.0), Row(3, 0, 2.0, -1.0),
                                 Row(50_000, 0, 2.0), Row(1, 3, 0.7, 1.5)])
def test_the_weights_sum_to_one_as_a_moment_identity(row):
    """G E[q] + (C + e^sink) E[1 / Z] = 1 (every weight of the row, the sink's included) lies in the enclosure."""
    mass = Box.of(float(row.constant)) + row.sink_weight()
    total = _box(moment(row, (1,))) * float(row.gaussian) + mass * _box(moment(row, (), 1))
    assert total.lo <= 1 <= total.hi
    assert all(m.bound <= BUDGET * m.value for m in (moment(row, (1,)), moment(row, (), 1)))


@pytest.mark.parametrize("sink", [-800.0, -746.0, -745.0, 700.0, 800.0])
def test_a_sink_past_the_float_range_of_e_sink_is_enclosed(sink):
    """One Gaussian key and a sink whose e^sink underflows or overflows: E[q^l Z^-e] in the enclosure, against mpmath
    quadrature over the key's score (with its error estimate, of an integrand scaled by (1 + K)^m to O(1): quad's
    tolerance is absolute); E Z^-1 of a sink alone, e^-sink, past the largest float is refused, typed."""
    with mp.workdps(40):
        mass = mp.exp(mp.mpf(sink))
        for powers, e in (((1,), 0), ((2,), 0), ((1,), 1), ((), 1)):
            scale = (1 + mass) ** (sum(powers) + e)

            def f(z):
                x = mp.exp(z)
                return mp.npdf(z) * x ** sum(powers) * scale / (x + mass) ** (sum(powers) + e)
            value, error = mp.quad(f, [-mp.inf, *range(-40, 41), mp.inf], error=True)
            assert _inside(moment(Row(1, 0, 1.0, sink), powers, e), value / scale, error / scale)
    if sink < 0:
        with pytest.raises(QuadratureRefused):
            moment(Row(0, 0, 1.0, sink), (), 1)
    else:
        assert _inside(moment(Row(0, 0, 1.0, sink), (), 1), mp.exp(-mp.mpf(sink)))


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
    within `BUDGET`."""
    found = moment(row, powers, e)
    assert _inside(found, *reference()), found
    assert found.bound <= BUDGET * found.value


@pytest.mark.parametrize("sigma", [1.0, 3.0])
def test_power_sum_polynomials_enclose_the_direct_integral(sigma):
    """Two keys alone have weights q, 1 - q: the claim's row energy is 4 q^2 (1 - q)^2 and Sum_e w_e^2 = 8 q^4 (1 - q)^4,
    so `expect`'s power-sum expansion (made homogeneous, its moments collected) meets a 1-D integral."""
    squared = P4 - 4 * power_sum(5) + 4 * power_sum(6) + 2 * P2 * P4 - 4 * P2 * power_sum(5) + P2 * P2 * P4
    for poly, scale, power in ((ENERGY, 4, 2), (squared, 8, 4)):
        value, error = _two_keys(sigma, power, power)
        found = poly.expect(Row(2, 0, sigma))
        assert _inside(found, scale * value, scale * error)
        assert found.bound <= BUDGET * found.value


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
    assert found.bound <= BUDGET * found.value


def _drawn(row: Row, functional, rows: int, seed: int, chunk: int = 200_000) -> np.ndarray:
    """``functional`` of the weights (Gaussian keys, then constant keys; the sink's dropped) and of 1 / Z per drawn row."""
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, rows, chunk):
        s = rng.standard_normal((min(chunk, rows - start), row.gaussian)) * row.score_rms
        mass = row.constant + (0.0 if row.sink is None else np.exp(row.sink))
        top = np.maximum(s.max(axis=1, keepdims=True), 0.0 if mass else -np.inf)
        x = np.exp(s - top)
        z = x.sum(axis=1) + mass * np.exp(-top[:, 0])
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
    monkeypatch.setattr(softmax_moments, "_lattice", softmax_moments._lattice.__wrapped__)
    return monkeypatch


def test_the_reference_check_fires_on_a_dropped_sink_mass(fresh):
    """Planted fault: e^(-tK) without the sink's part of K. Clean, the check passes."""
    case = REFERENCES[2]
    assert _agrees(*case)
    kept = Row.log_mass
    fresh.setattr(Row, "log_mass", lambda self, keys=0: kept(dataclasses.replace(self, sink=None), keys))
    assert not _agrees(*case)


def test_the_reference_check_fires_on_a_coarse_inner_step_with_no_strip_bound(fresh):
    """Planted fault: inner steps sized for a strip bound of 1, the enclosure claiming no strip error at all."""
    case = REFERENCES[5]
    assert _agrees(*case)
    fresh.setattr(softmax_moments, "INNER", 1.0)
    fresh.setattr(softmax_moments, "_relative_strip", lambda log_ratio, d, h: log_ratio * 0.0)
    assert not _agrees(*case)


def test_the_reference_check_fires_on_a_truncated_exponential_series(fresh):
    """Planted fault: `float_intervals`' Taylor sum for e^t cut at t^3 / 3!, its remainder still claimed below 2^-84."""
    case = REFERENCES[0]
    assert _agrees(*case)
    fresh.setattr(float_intervals, "_EXP_TERMS", 3)
    assert not _agrees(*case)
