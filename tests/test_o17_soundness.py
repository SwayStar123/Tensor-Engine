"""The two former scan gaps (todo O17(d)) against independent high-precision references: lifted rank crossings
(`calculus._lifted_crossings` over `lag_enclosure`) and the stalled tail of a schedule (`stagnation.schedule_tail`),
with the enclosed lift pieces they rest on (the schedule tail is closed form in float arithmetic)."""
import importlib
import math
import tracemalloc
from fractions import Fraction

import mpmath as mp
import numpy as np
import pytest

from tensor_engine.calculus import MemoryClass, Orthogonal, Transform, _lifted_crossings
from tensor_engine.crossover import BaseCount
from tensor_engine.exponents import Mono
from tensor_engine.formats import E4M3, E5M2, Format
from tensor_engine.intervals import I, power
from tensor_engine.lag_enclosure import Lift, LagLift, odd_polynomial_energy
from tensor_engine.linear_filter import Filter
from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, newton_schulz_energy
from tensor_engine.precision.stagnation import SchedulePiece, StepLaw, _largest_ratio, schedule_tail, unchanged_fraction

stagnation_module = importlib.import_module("tensor_engine.precision.stagnation")


def _mp(x):
    f = Fraction(x)
    return mp.mpf(f.numerator) / f.denominator


def _holds(box, value, width):
    """``box`` (float or Decimal ends) holds ``value`` and is at most ``width`` wide relative to it."""
    lo, hi = _mp(box[0]), _mp(box[1])
    return lo <= value <= hi and hi - lo <= width * abs(value)


def _quintic(s):
    a, b, c = map(_mp, NEWTON_SCHULZ)
    for _ in range(NEWTON_SCHULZ_STEPS):
        s = a * s + b * s ** 3 + c * s ** 5
    return s


@pytest.mark.parametrize("q", [Fraction(1, 10 ** 6), Fraction(1, 16), Fraction(1, 2), Fraction(1)])
def test_the_quintic_energy_and_its_slope_enclose_100_digit_values(q):
    with mp.workdps(100):
        energy = lambda u: _quintic(mp.sqrt(u)) ** 2 / u
        value, slope = newton_schulz_energy((np.array([float(q)]), np.array([float(q)])))
        assert _holds((value[0][0], value[1][0]), energy(_mp(q)), 1e-12)
        assert _holds((slope[0][0], slope[1][0]), mp.diff(energy, _mp(q)), 1e-11)


def _lifts(filt, q, square, steps=2048):
    """Partial lifts L_t (t = 1 .. steps) of p(s) = s (1 + s^2) (``square``: False) or the quintic, at 100 digits."""
    p = (lambda s: s + s ** 3) if not square else _quintic
    h = [_mp(filt.taps[k] if k < len(filt.taps) else 0) + (sum(_mp(c) * _mp(r) ** k for c, r in filt.tails) if k
                                                           else 0) for k in range(steps)]
    out, norm = [], mp.mpf(0)
    for t in range(1, steps + 1):
        norm += h[t - 1] ** 2
        out.append(mp.fsum(p(x * mp.sqrt(_mp(q) / norm)) ** 2 for x in h[:t]) / p(mp.sqrt(_mp(q))) ** 2)
    return out


@pytest.mark.parametrize("filt", [Filter((1, -0.75), ((0.5, 0.5), (-0.25, 0.25))), Filter((1, 1, 10)),
                                  Filter.geometric(1.5, 0.5, 0.5)])
def test_the_lift_ends_enclose_the_extreme_partial_lifts(filt):
    """Signed tails, a finite filter with an interior extremum and a geometric one, on p(s) = s (1 + s^2); the
    references' extrema sit at different steps and the stationary end is the limit."""
    lift = LagLift(filt, lambda u: odd_polynomial_energy((1.0, 1.0), 1, u))
    q = Fraction(1, 3)
    ends = lift.enclose(float(q), float(q))
    with mp.workdps(60):
        values = _lifts(filt, q, False, 512)
        assert _holds(ends.low, min(1, min(values)), 1e-12) and _holds(ends.high, max(values), 1e-12)
        assert _holds(ends.stationary, values[-1], 1e-12)
        assert min(values) < 1 or max(values) > values[-1]          # not only the trivial ends


@pytest.mark.parametrize("uses", [2.3, 11.0, 16.0, 2.0 ** 40])
def test_muons_lift_encloses_its_100_digit_partial_and_stationary_counts(uses):
    """Below 1 (R = 2.3, 11), above (16), and settled (2^40, through the monotone certificate)."""
    ends = Orthogonal().lag_lift.enclose(1 / uses, 1 / uses)
    with mp.workdps(60):
        values = _lifts(Orthogonal().form.filter(Orthogonal().momentum), Fraction(1 / uses), True, 600)
        assert _holds(ends.low, min(1, min(values)), 1e-11) and _holds(ends.high, max(values), 1e-11)
        assert _holds(ends.stationary, values[-1], 1e-11)


def _stationary(momentum, q, lags):
    """Muon's stationary lift sum_k p(h_k sqrt(q) / |h|)^2 / p(sqrt q)^2 at 40 digits, over ``lags`` lags (the rest
    below 10^-40), on its filter's float coefficients as the engine takes them."""
    filt = Orthogonal().form.filter(momentum)
    with mp.workdps(40):
        h = [_mp(filt.taps[k] if k < len(filt.taps) else 0)
             + (mp.fsum(_mp(c) * _mp(r) ** k for c, r in filt.tails) if k else 0) for k in range(lags)]
        norm = mp.sqrt(mp.fsum(x * x for x in h))
        return mp.fsum(_quintic(x * mp.sqrt(_mp(q)) / norm) ** 2 for x in h) / _quintic(mp.sqrt(_mp(q))) ** 2


def test_a_slowly_forgetting_filter_at_one_direction_per_lag_is_enclosed():
    """Momentum 0.995 at R = 1: the weight cap eps_t0 / W_t0 exceeds 1 (it crashed the energy table at q > 2); a lag's
    weight is at most 1. The stationary lift is the 40-digit sum, and the high end bounds it."""
    ends = Orthogonal(momentum=0.995).lag_lift.enclose(1.0, 1.0)
    value = _stationary(0.995, 1, 20000)
    assert _holds(ends.stationary, value, 1e-11) and _mp(ends.high[1]) >= value and ends.low[0] <= 1


def test_a_long_history_is_enclosed_in_bounded_memory():
    """Momentum 0.999 (about 2^15 lags): the partial-history rows stop at `_ROWS_MAX` (they were t0^2 / 2 weights,
    3 GB); every longer history is enclosed at once, still holding the 40-digit stationary lift."""
    tracemalloc.start()
    try:
        ends = Orthogonal(momentum=0.999).lag_lift.enclose(1 / 11, 1 / 11)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 512 * 2 ** 20
    value = _stationary(0.999, Fraction(1 / 11), 100000)
    assert _mp(ends.stationary[0]) <= value <= _mp(ends.stationary[1]) and _mp(ends.high[1]) >= value


def test_muons_lift_exists_only_on_fixed_memory_with_an_energy():
    assert Transform().lag_lift is None
    assert Orthogonal(memory_class=MemoryClass.SLOW).lag_lift is None
    assert Orthogonal(orthogonaliser="exact_polar").lag_lift is None      # L_t = t: no bound
    one = Orthogonal(momentum=0, orthogonaliser="exact_polar").lag_lift.enclose(0.25, 0.5)
    assert one == Lift((1.0, 1.0), (1.0, 1.0), (0.0, 0.0), (0.0, 0.0), (1.0, 1.0))


def _outward(lo: Fraction, hi: Fraction) -> tuple[float, float]:
    return math.nextafter(float(lo), -math.inf), math.nextafter(float(hi), math.inf)


class _Lift:
    """L(q) = 16000 - 10000 q, enclosed outward."""
    constant = single_direction = False

    def enclose(self, q_lo, q_hi):
        q_lo, q_hi = Fraction(q_lo), Fraction(q_hi)
        value = _outward(16000 - 10000 * q_hi, 16000 - 10000 * q_lo)
        slope = _outward(-10000 * q_hi / (16000 - 10000 * q_hi), -10000 * q_lo / (16000 - 10000 * q_lo))
        return Lift(value, value, slope, slope, value)       # d log L / d log q decreases in q

    def lipschitz(self, q):
        return _outward(0, 10000 * Fraction(q) / (16000 - 10000 * Fraction(q)))[1]

    def settled(self, q):
        return _outward(16000 - 10000 * Fraction(q), Fraction(16000))


class _Lifted(Transform):
    lag_lift = _Lift()


def _double_gap(ratio):
    """log(L R / 6399 R^2) of `_Lifted` against the fan, in sign: zero at 100 / 81 and 100 / 79."""
    return 16000 * ratio - 10000 - 6399 * ratio * ratio


def _both_meetings_enclosed(found: dict) -> bool:
    """The check: both crossings, each on its safe side of its 60-digit meeting and within 1e-12 of it."""
    with mp.workdps(60):
        below, above = mp.mpf(100) / 81, mp.mpf(100) / 79
        return set(found) == {"below", "above"} and (
            below * (1 - mp.mpf(1e-12)) <= found["below"] <= below <= above <= found["above"] <= above * (
                1 + mp.mpf(1e-12)))


def _old_grid(gap) -> dict:
    """Planted fault: master's bracketing, sign changes of the gap between ratios 2^(k/8) (k < 8 * 40)."""
    found = {}
    for k in range(8 * 40):
        a, b = 2 ** (k / 8), 2 ** ((k + 1) / 8)
        if gap(a) * gap(b) < 0:
            found["above" if gap(a) < 0 else "below"] = (a + b) / 2
    return found


def test_two_lifted_crossings_inside_one_old_grid_step_are_both_found():
    """R = n lifted by L = 16000 - 10000 / n meets 6399 n^2 where x (16000 - 10000 x) = 6399, x = 1 / n = 0.81 and
    0.79: both in one 2^(1/8) step of the old ratio grid, whose two ends see no sign change."""
    uses = BaseCount("uses", "uses", Mono.of(width=1), 1)
    fan = BaseCount("fan", "fan", Mono.of(width=2), 6399)
    found = {c.holds: c.ratio for c, _ in _lifted_crossings("width", Fraction(1), (uses, fan), _Lifted(), 1)}
    assert _both_meetings_enclosed(found)
    old = [math.floor(8 * math.log2(x)) for x in (100 / 81, 100 / 79)]
    assert old[0] == old[1] and _double_gap(2 ** (old[0] / 8)) < 0 and _double_gap(2 ** ((old[0] + 1) / 8)) < 0


def test_the_double_crossing_check_fires_on_the_old_grid_search():
    """The plant: the old 2^(1/8) bracketing finds neither meeting (master returned [] here), and the check fires."""
    assert _old_grid(_double_gap) == {} and not _both_meetings_enclosed(_old_grid(_double_gap))


def test_a_lifted_count_tied_with_a_fan_of_its_exponent_terminates():
    """R = 64 n against the fan 64 n (a tie over the whole ray: the gap is identically 0 where Muon's low end is 1) and
    a fixed 10^9: a term of R's own exponent changes no exponent, so only 10^9 is met, at 10^9 / 64 (master's answer).
    The tie was bisected without end before."""
    n = Mono.of(width=1)
    terms = (BaseCount("uses", "uses", n, 64), BaseCount("fan_in", "fan", n, 64),
             BaseCount("input_set", "inputs", Mono.of(), 10 ** 9))
    ((crossing, lift),) = _lifted_crossings.__wrapped__("width", Fraction(1), terms, Orthogonal(), 0)
    assert (crossing.holds, crossing.ratio, crossing.counts, lift) == ("below", 10 ** 9 / 64, (terms[0], terms[2]), 1.0)


def test_a_constant_lift_meets_in_closed_form_past_the_old_cutoff():
    """No momentum: L = 1, so R = 2^20 n meets 2^12 n^(5/4) at exactly n = 2^32, past the old R = 2^40 cutoff. A
    regression check only (master also closed-formed a constant lift there, off by its float exp); the plant for the
    old freeze at R = 2^40 is `test_a_lifted_meeting_beyond_the_old_cutoff_keeps_the_varying_lift` in
    tests/test_rank_reading.py, whose frozen value misses by more than 1e-9."""
    uses = BaseCount("uses", "uses", Mono.of(width=1), 2 ** 20)
    fan = BaseCount("fan", "fan", Mono.of(width=Fraction(5, 4)), 2 ** 12)
    ((crossing, lift),) = _lifted_crossings("width", Fraction(5, 4), (uses, fan), Orthogonal(momentum=0), 1)
    assert (crossing.holds, crossing.ratio, lift) == ("below", 2.0 ** 32, 1.0)


@pytest.mark.parametrize("x,e", [(2, Fraction(1, 2)), (3, Fraction(3, 4)), (Fraction(1, 3), Fraction(1, 2)),
                                 (10 ** 30 + 1, Fraction(1, 2))])
def test_a_dyadic_root_of_a_non_square_encloses_its_100_digit_value(x, e):
    """Decimal.sqrt rounds to nearest: an end is kept only where its square is the end exactly (the root of 2 came
    out above sqrt(2) when that was judged in the 28-digit default context)."""
    box = power(I.of(x), e)
    with mp.workdps(100):
        value = _mp(x) ** (mp.mpf(e.numerator) / e.denominator)
        assert _mp(box.lo) < value < _mp(box.hi) and _mp(box.hi) - _mp(box.lo) < value * mp.mpf(10) ** -55


def test_rational_powers_are_exact_on_dyadic_roots_and_enclose_others():
    assert power(I.of(16), Fraction(1, 4)) == I.of(2)
    with mp.workdps(80):
        box = power(I.of(Fraction(2, 3)), Fraction(3))
        assert _holds((box.lo, box.hi), mp.mpf(8) / 27, mp.mpf(10) ** -55)
        box = power(I.of(2), Fraction(-1, 3))
        assert _holds((box.lo, box.hi), mp.cbrt(mp.mpf(1) / 2), mp.mpf(10) ** -55)


@pytest.mark.parametrize("cutoff", [2.0 ** -200, 2.0 ** 200, math.ulp(0.0), float.fromhex("0x1.fffffffffffffp+1023")])
def test_ratio_search_finds_the_last_float_reaching_the_level(cutoff):
    """Every finite float is searched (the old search started at 1e-30), jumps included."""
    assert _largest_ratio(lambda r: float(r <= cutoff), 0.5) == cutoff
    if cutoff > math.ulp(0.0):          # below the least subnormal only zero is left: refused (next test)
        assert _largest_ratio(lambda r: float(r < cutoff), 0.5) == math.nextafter(cutoff, 0.0)


def test_an_unreachable_level_is_refused_not_read_as_a_zero_ratio():
    """No float, down to the least subnormal, reaches the level: refused (as `stall_ratio`), not a ratio of 0."""
    with pytest.raises(ValueError, match="not reached"):
        _largest_ratio(lambda r: float(r < math.ulp(0.0)), 0.5)
    with pytest.raises(ValueError, match="not reached"):
        schedule_tail(E4M3, 400, 1, StepLaw.GAUSSIAN, 0.99, (SchedulePiece(0, 1, 0, 0),))


def _grid_reference(fmt, rms, cdf):
    """sum over grid values v of P(w rounds to v) times the mean of the CDF at its two half spacings."""
    total, v = mp.mpf(0), Fraction(0)
    while v <= fmt.max:
        up, down = fmt.ulp(v), fmt.ulp(v - fmt.min_subnormal)
        lo, hi = max(Fraction(0), v - down / 2), min(v + up / 2, fmt.overflow)
        total += (mp.erfc(_mp(lo) / (rms * mp.sqrt(2))) - mp.erfc(_mp(hi) / (rms * mp.sqrt(2)))) * (
            cdf(_mp(up / 2)) + cdf(_mp(down / 2))) / 2
        v += up
    return total


@pytest.mark.parametrize("fmt,weight", [(E4M3, 400.0), (E5M2, 3.0),
                                        (Format("scaled", 2, 6 * Fraction(2) ** 1022, Fraction(2) ** 1022,
                                                Fraction(2) ** 1021), 1e308)])
def test_the_grid_sum_matches_100_digit_cells_with_its_truncated_top_binade(fmt, weight):
    step = weight / 20
    actual = unchanged_fraction(fmt, weight, lambda x: math.erf(float(x) / step / math.sqrt(2)))
    with mp.workdps(100):
        expected = _grid_reference(fmt, _mp(weight), lambda x: mp.erf(x / _mp(step) / mp.sqrt(2)))
        assert abs(_mp(actual) - expected) < mp.mpf("3e-16")


def test_the_grid_sum_keeps_tail_mass_that_erf_differences_lose():
    fmt = Format("tiny", 2, Fraction(6), Fraction(1), Fraction(1, 2))
    actual = unchanged_fraction(fmt, 0.4, lambda x: float(x > 0.7))
    with mp.workdps(100):
        expected = _grid_reference(fmt, _mp(0.4), lambda x: mp.mpf(x > _mp(0.7)))
        assert expected > 0 and abs(_mp(actual) / expected - 1) < mp.mpf("3e-14")


@pytest.mark.parametrize("kind", ["linear", "cosine"])
def test_an_arc_is_inverted_in_closed_form(kind):
    piece = SchedulePiece(0.25, 1, 1, 0.1, kind)
    with mp.workdps(100):
        u = (_mp(0.23) - 1) / (_mp(0.1) - 1)
        u = mp.acos(1 - 2 * u) / mp.pi if kind == "cosine" else u
        assert abs(_mp(piece.tail(0.23)) - _mp(0.75) * (1 - u)) < mp.mpf("3e-16")


_BUMP = (0.999992, 0.999994, 0.999996)        # a bump to 1 and back inside the old scan's last cell (1e-5 wide)


def _bump(tau: float) -> float:
    a, b, c = _BUMP
    return 0.0 if not a < tau < c else (tau - a) / (b - a) if tau <= b else (c - tau) / (c - b)


def _sees_the_bump(tail: float) -> bool:
    """The check: the stalled tail ends where the bump falls back to the limit 0.5, to 2e-16 of 100 digits."""
    with mp.workdps(100):
        return abs(_mp(tail) - (1 - (_mp(_BUMP[1]) + _mp(_BUMP[2])) / 2)) < mp.mpf("2e-16")


def _old_scan(stalls, points: int = 100_000) -> float:
    """Planted fault: master's tail, the last of ``points`` cells whose left end does not stall, then bisected."""
    k = next((k for k in range(points - 1, -1, -1) if not stalls(k / points)), None)
    if k is None:
        return 1.0
    lo, hi = k / points, (k + 1) / points
    while hi - lo > 1e-12:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if stalls(mid) else (mid, hi)
    return 1.0 - hi


def test_a_stretch_inside_one_old_scan_cell_is_not_skipped(monkeypatch):
    """A bump above the level inside the old scan's last cell (1e-5 wide) ends the stalled tail."""
    monkeypatch.setattr(stagnation_module, "stall_ratio", lambda *args: 0.5)
    a, b, c = _BUMP
    shape = (SchedulePiece(0, a, 0, 0), SchedulePiece(a, b, 0, 1), SchedulePiece(b, c, 1, 0), SchedulePiece(c, 1, 0, 0))
    assert all(math.floor(t * 100000) == 99999 for t in _BUMP)
    assert _sees_the_bump(schedule_tail(E4M3, 1, 1, StepLaw.GAUSSIAN, 0.5, shape))


def test_the_in_cell_stretch_check_fires_on_the_old_cell_scan():
    """The plant: the old scan never samples inside the bump and reads the whole run as stalled (master: 1.0)."""
    tail = _old_scan(lambda tau: _bump(tau) <= 0.5)
    assert tail == 1.0 and not _sees_the_bump(tail)


@pytest.mark.parametrize("decay", ["linear", "cosine"])
def test_warmup_stable_decay_stalls_in_its_final_arc(monkeypatch, decay):
    monkeypatch.setattr(stagnation_module, "stall_ratio", lambda *args: 0.25)
    shape = (SchedulePiece(0, 0.1, 0, 1), SchedulePiece(0.1, 0.9, 1, 1), SchedulePiece(0.9, 1, 1, 0, decay))
    with mp.workdps(100):
        expected = (1 - _mp(0.9)) * (mp.mpf(1) / 4 if decay == "linear" else mp.mpf(1) / 3)
        assert abs(_mp(schedule_tail(E4M3, 1, 1, StepLaw.GAUSSIAN, 0.5, shape)) - expected) < mp.mpf("2e-16")


@pytest.mark.parametrize("kind,limit,peak", [("linear", 1e-250, 1), ("cosine", 1e-200, 1e200)])
def test_a_tail_survives_cancellation_and_ratio_underflow(monkeypatch, kind, limit, peak):
    monkeypatch.setattr(stagnation_module, "stall_ratio", lambda *args: limit)
    actual = schedule_tail(E4M3, 1, peak, StepLaw.GAUSSIAN, 0.5, (SchedulePiece(0, 1, 1, 0, kind),))
    with mp.workdps(100):
        z = _mp(limit) / _mp(peak)
        expected = z if kind == "linear" else 2 * mp.asin(mp.sqrt(z)) / mp.pi
        assert abs(_mp(actual) / expected - 1) < mp.mpf("5e-16")


@pytest.mark.parametrize("shape", [(), (SchedulePiece(0.1, 1, 1, 0),),
                                   (SchedulePiece(0, 0.4, 1, 0), SchedulePiece(0.5, 1, 0, 0)),
                                   (SchedulePiece(0, 0.5, 1, 0), SchedulePiece(0.5, 1, 1, 0))])
def test_a_schedule_must_cover_the_run_continuously(shape):
    with pytest.raises(ValueError, match="schedule arcs"):
        schedule_tail(E4M3, 1, 1, StepLaw.GAUSSIAN, 0.5, shape)


@pytest.mark.parametrize("args", [(0, 0, 1, 0), (0, 1, -1, 0), (0, math.inf, 1, 0), (0, 1, 1, 0, "unknown")])
def test_an_arc_outside_its_declared_shapes_is_refused(args):
    with pytest.raises(ValueError):
        SchedulePiece(*args)


@pytest.mark.parametrize("peak", [0, -1, math.inf, math.nan])
def test_an_invalid_peak_ratio_is_refused(peak):
    with pytest.raises(ValueError, match="peak ratio"):
        schedule_tail(E4M3, 1, peak, StepLaw.GAUSSIAN, 0.5, (SchedulePiece(0, 1, 1, 0),))
