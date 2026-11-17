"""Independent references and mutants for the two former scan gaps."""
import importlib
import math
from decimal import Decimal
from fractions import Fraction

import mpmath as mp
import pytest

from tensor_engine.calculus import MemoryClass, Orthogonal, Transform, _lifted_crossings
from tensor_engine.crossover import BaseCount
from tensor_engine.exponents import Mono
from tensor_engine.formats import E4M3, E5M2, Format
from tensor_engine.intervals import I
from tensor_engine.lag_enclosure import (divide, float_bound, meeting_boxes, polynomial_lag_bounds, power,
                                         spectral_energy, square, sqrt)
from tensor_engine.linear_filter import Filter
from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS
from tensor_engine.precision.stagnation import SchedulePiece, StepLaw, _largest_ratio, schedule_tail, unchanged_fraction

stagnation_module = importlib.import_module("tensor_engine.precision.stagnation")


@pytest.mark.parametrize("value", ["0.1", "-0.1", "1e1000", "-1e1000", "1"])
def test_float_bounds_preserve_the_declared_direction(value):
    exact = Decimal(value)
    lo, hi = float_bound(exact, False), float_bound(exact, True)
    assert Decimal.from_float(lo) <= exact <= Decimal.from_float(hi)
    assert math.nextafter(lo, math.inf) > lo and math.nextafter(hi, -math.inf) < hi
    if lo != hi:
        assert not Decimal.from_float(hi) <= exact <= Decimal.from_float(lo)
    else:
        assert lo == hi == 1 and lo != 2


def _mp(value):
    f = Fraction(value)
    return mp.mpf(f.numerator) / f.denominator


def _contains(box, value):
    return mp.mpf(str(box.lo)) <= value <= mp.mpf(str(box.hi))


@pytest.mark.parametrize("operation,reference", [
    (lambda: divide(I.of(2), I.of(3)), lambda: mp.mpf(2) / 3),
    (lambda: square(I.of(Fraction(-2, 3))), lambda: mp.mpf(4) / 9),
    (lambda: sqrt(I.of(2)), lambda: mp.sqrt(2)),
    (lambda: power(I.of(2), Fraction(-1, 3)), lambda: mp.root(mp.mpf(1) / 2, 3)),
    (lambda: power(I.of(Fraction(2, 3)), Fraction(3)), lambda: mp.mpf(8) / 27),
])
def test_interval_operations_enclose_high_precision_values(operation, reference):
    with mp.workdps(100):
        result, expected = operation(), reference()
        assert _contains(result, expected)
        assert mp.mpf(str(result.hi)) - mp.mpf(str(result.lo)) < mp.mpf("1e-55")
        assert not _contains(result, expected + mp.mpf("1e-20"))


def test_interval_zero_edges_and_division_refusal():
    assert square(I(Decimal(-2), Decimal(3))) == I(Decimal(0), Decimal(9))
    assert power(I(Decimal(0), Decimal(2)), Fraction(0)) == I.of(1)
    assert power(I(Decimal(0), Decimal(2)), Fraction(1, 2)).lo == 0
    assert power(I.of(16), Fraction(1, 4)) == I.of(2)
    assert square(I(Decimal(-2), Decimal(3))) != I(Decimal(4), Decimal(9))
    with pytest.raises(ValueError, match="contains zero"):
        divide(I.of(1), I(Decimal(-1), Decimal(1)))


def _polynomial(s):
    a, b, c = map(_mp, NEWTON_SCHULZ)
    for _ in range(NEWTON_SCHULZ_STEPS):
        s = a * s + b * s ** 3 + c * s ** 5
    return s


@pytest.mark.parametrize("q", [Fraction(0), Fraction(1, 1000), Fraction(1, 4), Fraction(1)])
def test_spectral_energy_and_derivative_enclose_mpmath(q):
    with mp.workdps(100):
        value, derivative = spectral_energy(I.of(q), NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS)
        a, b, _ = map(_mp, NEWTON_SCHULZ)
        k = NEWTON_SCHULZ_STEPS
        if q == 0:
            expected = a ** (2 * k)
            slope = 2 * b * a ** (2 * k - 1) * (a ** (2 * k) - 1) / (a * a - 1)
        else:
            expected = _polynomial(mp.sqrt(_mp(q))) ** 2 / _mp(q)
            slope = mp.diff(lambda x: _polynomial(mp.sqrt(x)) ** 2 / x, _mp(q))
        for box, reference in ((value, expected), (derivative, slope)):
            assert _contains(box, reference)
            assert float(box.hi - box.lo) < 1e-46 * max(1, abs(float(reference)))
            assert not _contains(box, reference + max(1, abs(reference)) * mp.mpf("1e-20"))


def test_spectral_energy_ranges_cover_the_composed_polynomial_between_endpoints():
    interval = I(Decimal(0), Decimal(1))
    value, derivative = spectral_energy(interval, NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS)
    with mp.workdps(100):
        for q in (mp.mpf("0.001"), mp.mpf("0.19"), mp.mpf("0.73"), mp.mpf("0.999")):
            assert _contains(value, _polynomial(mp.sqrt(q)) ** 2 / q)
            assert _contains(derivative, mp.diff(lambda x: _polynomial(mp.sqrt(x)) ** 2 / x, q))
        assert not _contains(value, -1)


@pytest.mark.parametrize("coefficient", [Fraction(1), Fraction(-1, 4)])
def test_all_history_lag_extrema_match_exact_geometric_moments(coefficient):
    filt = Filter.geometric(1, 0.5, 0.5)
    q = Fraction(1, 2)

    def energy(x):
        v = I.of(1) + I.of(coefficient) * x
        return square(v), I.of(2 * coefficient) * v

    low, high = polynomial_lag_bounds(filt, energy, I.of(q), Decimal("1e-28"))
    moments = {p: 1 + Fraction(1, 2) ** (2 * p) / (1 - Fraction(1, 2) ** p) for p in (2, 4, 6)}
    exact = (1 + 2 * coefficient * q * moments[4] / moments[2] ** 2
             + coefficient ** 2 * q ** 2 * moments[6] / moments[2] ** 3) / (1 + coefficient * q) ** 2
    with mp.workdps(100):
        expected = _mp(exact)
        extreme = low if coefficient > 0 else high
        assert _contains(extreme, expected)
        assert float(extreme.hi - extreme.lo) < 1e-27
        assert (high if coefficient > 0 else low) == I.of(1)
        assert abs(expected - 1) > mp.mpf("0.01")
        assert not _contains(extreme, 1)


def test_finite_filters_and_linear_maps_have_exact_lag_identities():
    def energy(q):
        return square(I.of(1) + q), I.of(2) * (I.of(1) + q)

    q = Fraction(1, 2)
    low, high = polynomial_lag_bounds(Filter((1, 0.5)), energy, I.of(q), Decimal("1e-28"))
    exact = (Fraction(4, 5) * (1 + q * Fraction(4, 5)) ** 2
             + Fraction(1, 5) * (1 + q / 5) ** 2) / (1 + q) ** 2
    with mp.workdps(100):
        assert _contains(low, _mp(exact))
        assert float(low.hi - low.lo) < 1e-55
        assert not _contains(low, 1)
    assert high == I.of(1)
    for filt, curve in ((Filter((2,)), energy), (Filter.ema(0.5), lambda q: (I.of(7), I.of(0)))):
        assert polynomial_lag_bounds(filt, curve, I.of(q), Decimal("1e-28")) == (I.of(1), I.of(1))
        assert polynomial_lag_bounds(filt, curve, I.of(q), Decimal("1e-28")) != (I.of(2), I.of(2))
    with pytest.raises(ValueError, match="nonzero first step"):
        polynomial_lag_bounds(Filter((0, 1)), energy, I.of(q), Decimal("1e-28"))


@pytest.mark.parametrize("filt", [Filter((1, -0.75), ((0.5, 0.5), (-0.25, 0.25))), Filter((1, 1, 10))])
def test_lag_enclosures_cover_signed_tails_and_finite_interior_extrema(filt):
    def energy(q):
        return square(I.of(1) + q), I.of(2) * (I.of(1) + q)

    q = Fraction(1, 3)
    low, high = polynomial_lag_bounds(filt, energy, I.of(q), Decimal("1e-28"))
    with mp.workdps(100):
        h = [(_mp(filt.taps[k]) if k < len(filt.taps) else 0)
             + (sum(_mp(c) * _mp(r) ** k for c, r in filt.tails) if k else 0) for k in range(256)]
        values = []
        for end in range(1, 257):
            norm = mp.fsum(x * x for x in h[:end])
            values.append(mp.fsum((x / mp.sqrt(norm / _mp(q)) + (x / mp.sqrt(norm / _mp(q))) ** 3) ** 2
                                  for x in h[:end]) / (mp.sqrt(_mp(q)) + mp.sqrt(_mp(q)) ** 3) ** 2)
        assert _contains(low, min(values)) and _contains(high, max(values))
        assert float(low.hi - low.lo) < 1e-27 and float(high.hi - high.lo) < 1e-27
        assert abs(min(values) - 1) > mp.mpf("0.1")
        assert not _contains(low, 1)


def test_orthogonal_certificate_includes_the_infinite_stationary_tail():
    transform = Orthogonal(momentum=0.5)
    q = Fraction(1, 2 ** 40)
    low, high = transform.lag_enclosure(I.of(q), Decimal("1e-28"))
    with mp.workdps(100):
        h0, c, r = map(_mp, (1.5, 0.5, 0.5))
        norm = h0 ** 2 + c ** 2 * r ** 2 / (1 - r ** 2)
        numerator = mp.fsum(_polynomial(h / mp.sqrt(norm / _mp(q))) ** 2
                            for h in [h0, *(c * r ** k for k in range(1, 256))])
        expected = numerator / _polynomial(mp.sqrt(_mp(q))) ** 2
        assert low == I.of(1)
        assert _contains(high, expected)
        assert float(high.hi - high.lo) < 1e-27
        assert not _contains(high, 1)
    assert Transform().lag_enclosure is None
    assert Orthogonal(memory_class=MemoryClass.SLOW).lag_enclosure is None
    assert Orthogonal(orthogonaliser="exact_polar").lag_enclosure is None
    assert Orthogonal(momentum=0, orthogonaliser="exact_polar").lag_enclosure(I.of(q), Decimal("1e-28")) == (
        I.of(1), I.of(1))


class _DoubleCrossing(Transform):
    @property
    def lag_enclosure(self):
        def enclose(q, accuracy):
            return I.of(1), I.of(16000) - I.of(10000) * q
        return enclose

    def lag_response(self, t, uses):
        import numpy as np
        return np.array([1.0, *([math.sqrt(15999 - 10000 / uses)] if t > 1 else []), *([0.0] * max(0, t - 2))])


def test_two_lifted_crossings_inside_one_old_grid_step_are_both_retained():
    uses = BaseCount("uses", "uses", Mono.of(width=1), 1)
    fan = BaseCount("fan", "fan", Mono.of(width=2), 6399)
    result = _lifted_crossings("width", Fraction(1), (uses, fan), _DoubleCrossing(), 1)
    by_side = {crossing.holds: crossing.ratio for crossing, _ in result}
    with mp.workdps(100):
        # q(16000 - 10000q) = 6399 has exact reciprocal roots 81/100 and 79/100.
        expected = {"below": mp.mpf(100) / 81, "above": mp.mpf(100) / 79}
        assert set(by_side) == set(expected)
        for side, root in expected.items():
            assert abs(_mp(by_side[side]) / root - 1) < mp.mpf("1e-12")
        assert _mp(by_side["below"]) <= expected["below"]
        assert _mp(by_side["above"]) >= expected["above"]
        old_cell = [math.floor(8 * math.log2(float(x))) for x in expected.values()]
        assert old_cell[0] == old_cell[1]
        left, right = (2 ** (k / 8) for k in (old_cell[0], old_cell[0] + 1))
        gap = lambda ratio: 16000 * ratio - 10000 - 6399 * ratio * ratio
        assert gap(left) < 0 and gap(right) < 0 < gap(1.25)
        assert by_side != {}  # the old scan's result


def test_meeting_cover_and_a_crossing_beyond_the_old_settled_cutoff():
    boxes = meeting_boxes(lambda q, accuracy: I.of(2), Fraction(1), 1, Fraction(2), 1)
    assert any(box.lo <= Decimal("0.5") <= box.hi for box in boxes)
    assert not any(box.lo <= Decimal("0.7") <= box.hi for box in boxes)
    uses = BaseCount("uses", "uses", Mono.of(width=1), 2 ** 20)
    fan = BaseCount("fan", "fan", Mono.of(width=Fraction(5, 4)), 2 ** 12)
    ((crossing, lift),) = _lifted_crossings("width", Fraction(5, 4), (uses, fan), Orthogonal(momentum=0), 1)
    assert crossing.ratio <= 2 ** 32
    assert crossing.ratio == pytest.approx(2 ** 32, rel=1e-12)
    assert lift == 1 and crossing.ratio != 2 ** 20


def test_constant_lifts_and_shrinking_domain_edges_keep_exact_identities():
    uses = BaseCount("uses", "uses", Mono.of(width=1), 4)
    fan = BaseCount("fan", "fan", Mono.of(width=1), 16)
    assert _lifted_crossings("width", Fraction(1), (uses, fan), Orthogonal(momentum=0), 1) == ()
    fixed = BaseCount("uses", "uses", Mono(), 4)
    growing = BaseCount("fan", "fan", Mono.of(width=1), 2)
    ((crossing, factor),) = _lifted_crossings("width", Fraction(1), (fixed, growing), Orthogonal(momentum=0), 1)
    assert (crossing.holds, crossing.ratio, factor) == ("below", 2, 1)
    assert crossing.ratio != 4
    shrinking = BaseCount("uses", "uses", Mono.of(width=-1), 1)
    ((end, factor),) = _lifted_crossings("width", Fraction(-1), (shrinking, fan), Orthogonal(momentum=0), 0)
    assert (end.holds, end.ratio, factor) == ("below", 1, 1)
    assert end.ratio != 2


@pytest.mark.parametrize("cutoff", [2.0 ** -200, 2.0 ** 200, math.ulp(0.0), float.fromhex("0x1.fffffffffffffp+1023")])
def test_ratio_search_covers_every_finite_float_without_a_lower_cutoff(cutoff):
    inclusive = _largest_ratio(lambda r: float(r <= cutoff), 0.5)
    exclusive = _largest_ratio(lambda r: float(r < cutoff), 0.5)
    assert inclusive == cutoff
    assert exclusive == math.nextafter(cutoff, 0.0)
    assert inclusive != math.nextafter(cutoff, math.inf)


def test_ratio_search_certifies_the_adjacent_float_for_a_smooth_reference():
    level = 0.7
    result = _largest_ratio(lambda r: 1 / (1 + r), level)
    assert 1 / (1 + result) >= level > 1 / (1 + math.nextafter(result, math.inf))
    with mp.workdps(100):
        root = 1 / _mp(level) - 1
        assert abs(_mp(result) - root) < mp.mpf("4e-16")
        assert abs(_mp(result * 2) - root) > mp.mpf("0.1")
    for level in (0, 1, math.nan):
        with pytest.raises(ValueError, match="level"):
            _largest_ratio(lambda r: 1, level)


def test_unreachable_levels_do_not_report_an_initial_bracket_or_a_stalled_tail():
    assert _largest_ratio(lambda r: 0, 0.5) == 0
    assert _largest_ratio(lambda r: 0, 0.5) != 1e-30
    actual = schedule_tail(E4M3, 400, 1, StepLaw.GAUSSIAN, 0.99, (SchedulePiece(0, 1, 0, 0),))
    assert actual == 0 and actual != 1


def _grid_reference(fmt, rms, cdf):
    total, v = mp.mpf(0), Fraction(0)
    while v <= fmt.max:
        up = fmt.ulp(v)
        down = fmt.ulp(v - fmt.min_subnormal)
        lo = max(Fraction(0), v - down / 2)
        hi = v + up / 2
        mass = mp.erfc(_mp(lo) / (rms * mp.sqrt(2))) - mp.erfc(_mp(hi) / (rms * mp.sqrt(2)))
        total += mass * (cdf(_mp(up / 2)) + cdf(_mp(down / 2))) / 2
        v += up
    return total


@pytest.mark.parametrize("fmt,weight", [(E4M3, 400.0), (E5M2, 3.0)])
def test_gaussian_grid_sum_matches_high_precision_cells_and_truncated_top(fmt, weight):
    step = weight / 20
    actual = unchanged_fraction(fmt, weight, lambda x: math.erf(x / step / math.sqrt(2)))
    with mp.workdps(100):
        expected = _grid_reference(fmt, _mp(weight), lambda x: mp.erf(x / _mp(step) / mp.sqrt(2)))
        assert abs(_mp(actual) - expected) < mp.mpf("3e-16")
        assert abs(_mp(actual / 2) - expected) > mp.mpf("0.01")


def test_gaussian_grid_sum_preserves_tail_mass_lost_by_erf_subtraction():
    fmt = Format("tiny", 2, Fraction(6), Fraction(1), Fraction(1, 2))
    step = 0.7
    actual = unchanged_fraction(fmt, 0.4, lambda x: float(x > step))
    with mp.workdps(100):
        expected = _grid_reference(fmt, _mp(0.4), lambda x: mp.mpf(x > _mp(step)))
        assert expected > 0
        assert abs(_mp(actual) / expected - 1) < mp.mpf("3e-14")
        assert actual != 0  # subtracting two saturated erf values gives zero
    for weight in (0, -1, math.inf, math.nan):
        with pytest.raises(ValueError, match="RMS"):
            unchanged_fraction(fmt, weight, lambda x: 1)


@pytest.mark.parametrize("scale,weight", [(Fraction(2) ** 1022, 1e308), (Fraction(2) ** -1073, 2.0 ** -1070)])
def test_grid_boundaries_are_exact_outside_the_binary64_endpoint_range(scale, weight):
    fmt = Format("scaled-grid", 2, 6 * scale, scale, scale / 2)
    step = scale / 2
    actual = unchanged_fraction(fmt, weight, lambda x: math.erf(float(x / step) / math.sqrt(2)))
    with mp.workdps(100):
        expected = _grid_reference(fmt, _mp(weight), lambda x: mp.erf(x / _mp(step) / mp.sqrt(2)))
        assert abs(_mp(actual) - expected) < mp.mpf("3e-16")
        assert abs(_mp(actual / 2) - expected) > mp.mpf("0.01")


@pytest.mark.parametrize("kind", ["linear", "cosine"])
def test_schedule_inverse_matches_mpmath_at_tight_tolerance(kind):
    piece = SchedulePiece(0.25, 1, 1, 0.1, kind)
    value = 0.23
    with mp.workdps(100):
        u = (_mp(value) - _mp(piece.first)) / (_mp(piece.last) - _mp(piece.first))
        if kind == "cosine":
            u = mp.acos(1 - 2 * u) / mp.pi
        expected = (_mp(piece.end) - _mp(piece.start)) * (1 - u)
        assert abs(_mp(piece.tail(value)) - expected) < mp.mpf("3e-16")
        assert abs(_mp(piece.tail(value)) - ((_mp(piece.end) - _mp(piece.start)) - expected)) > mp.mpf("0.1")


def test_schedule_excursion_inside_one_old_cell_is_not_skipped(monkeypatch):
    monkeypatch.setattr(stagnation_module, "stall_ratio", lambda *args: 0.5)
    a, b, c = 0.999992, 0.999994, 0.999996
    shape = (SchedulePiece(0, a, 0, 0), SchedulePiece(a, b, 0, 1),
             SchedulePiece(b, c, 1, 0), SchedulePiece(c, 1, 0, 0))
    result = schedule_tail(E4M3, 1, 1, StepLaw.GAUSSIAN, 0.5, shape)
    with mp.workdps(100):
        expected = 1 - (_mp(b) + _mp(c)) / 2
        assert abs(_mp(result) - expected) < mp.mpf("2e-16")
    assert 0 < result < 1e-5
    assert all(math.floor(t * 100000) == 99999 for t in (a, b, c))
    assert result != 1  # all old scan points see the zero baseline


@pytest.mark.parametrize("decay", ["linear", "cosine"])
def test_warmup_stable_decay_tail_uses_the_final_monotone_piece(monkeypatch, decay):
    monkeypatch.setattr(stagnation_module, "stall_ratio", lambda *args: 0.25)
    shape = (SchedulePiece(0, 0.1, 0, 1), SchedulePiece(0.1, 0.9, 1, 1), SchedulePiece(0.9, 1, 1, 0, decay))
    actual = schedule_tail(E4M3, 1, 1, StepLaw.GAUSSIAN, 0.5, shape)
    with mp.workdps(100):
        expected = (1 - _mp(0.9)) * (mp.mpf(1) / 4 if decay == "linear" else mp.mpf(1) / 3)
        assert abs(_mp(actual) - expected) < mp.mpf("2e-16")
        assert abs(_mp(actual) - expected * 10) > mp.mpf("0.1")


@pytest.mark.parametrize("kind,limit,peak", [("linear", 1e-250, 1), ("cosine", 1e-200, 1e200)])
def test_analytic_tail_survives_cancellation_and_ratio_underflow(monkeypatch, kind, limit, peak):
    monkeypatch.setattr(stagnation_module, "stall_ratio", lambda *args: limit)
    actual = schedule_tail(E4M3, 1, peak, StepLaw.GAUSSIAN, 0.5, (SchedulePiece(0, 1, 1, 0, kind),))
    with mp.workdps(100):
        z = _mp(limit) / _mp(peak)
        expected = z if kind == "linear" else 2 * mp.asin(mp.sqrt(z)) / mp.pi
        assert abs(_mp(actual) / expected - 1) < mp.mpf("5e-16")
        assert actual != 0


@pytest.mark.parametrize("args", [(0, 0, 1, 0), (0, 1, -1, 0), (0, math.inf, 1, 0), (0, 1, 1, 0, "unknown")])
def test_schedule_piece_rejects_values_outside_its_declared_shapes(args):
    with pytest.raises(ValueError):
        SchedulePiece(*args)
    assert SchedulePiece(0, 1, 1, 0).tail(0.25) == 0.25
    assert SchedulePiece(0, 1, 1, 0).tail(0.25) != 0.75


@pytest.mark.parametrize("shape", [(), (SchedulePiece(0.1, 1, 1, 0),),
                                    (SchedulePiece(0, 0.4, 1, 0), SchedulePiece(0.5, 1, 0, 0)),
                                    (SchedulePiece(0, 0.5, 1, 0), SchedulePiece(0.5, 1, 1, 0))])
def test_schedule_tail_rejects_missing_or_discontinuous_pieces(shape, monkeypatch):
    with pytest.raises(ValueError, match="schedule arcs"):
        schedule_tail(E4M3, 1, 1, StepLaw.GAUSSIAN, 0.5, shape)
    monkeypatch.setattr(stagnation_module, "stall_ratio", lambda *args: 0.5)
    valid = schedule_tail(E4M3, 1, 1, StepLaw.GAUSSIAN, 0.5, (SchedulePiece(0, 1, 1, 0),))
    assert valid == 0.5 and valid != 1


@pytest.mark.parametrize("peak", [0, -1, math.inf, math.nan])
def test_schedule_tail_rejects_invalid_peak_ratios(peak, monkeypatch):
    with pytest.raises(ValueError, match="peak ratio"):
        schedule_tail(E4M3, 1, peak, StepLaw.GAUSSIAN, 0.5, (SchedulePiece(0, 1, 1, 0),))
    monkeypatch.setattr(stagnation_module, "stall_ratio", lambda *args: 0.5)
    valid = schedule_tail(E4M3, 1, 1, StepLaw.GAUSSIAN, 0.5, (SchedulePiece(0, 1, 0, 0),))
    assert valid == 1 and valid != 0
