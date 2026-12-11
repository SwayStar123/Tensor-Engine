"""The two former scan gaps (todo O17(d)) against independent references: lifted rank crossings
(`calculus._lifted_crossings` over `lag_enclosure`) and the stalled tail of a schedule (`stagnation.schedule_tail`),
with the enclosed lift pieces they rest on (the schedule tail is closed form in float arithmetic). The checks with
planted faults (master's grid and cell scans) are in `tests/scan_gaps.py`. The float bands count roundings at the unit
roundoff U and add libm's error measured at each call's own argument against 40 digits (any platform's libm)."""
import importlib
import math
from decimal import Decimal
from fractions import Fraction
from typing import NamedTuple
from unittest import mock

import mpmath as mp
import numpy as np
import pytest

from tensor_engine import lag_enclosure
from tensor_engine.calculus import MemoryClass, Orthogonal, Transform, _lifted_crossings, _NoLagLift
from tensor_engine.crossover import BaseCount
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.formats import E4M3, E5M2, Format
from tensor_engine.lag_enclosure import Lift, LagLift, float_bound, odd_polynomial_energy
from tensor_engine.linear_filter import Filter
from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, newton_schulz_energy
from tensor_engine.precision.stagnation import SchedulePiece, StepLaw, _largest_ratio, schedule_tail, unchanged_fraction
from tests import scan_gaps

stagnation_module = importlib.import_module("tensor_engine.precision.stagnation")


def _mp(x):
    f = Fraction(x)
    return mp.mpf(f.numerator) / f.denominator


def _relative_width(box):
    return (np.asarray(box[1]) - np.asarray(box[0])) / abs(np.asarray(box[0]))


def _energy_width(lift: LagLift, u: np.ndarray) -> tuple[float, float]:
    """The largest relative width of the shipped energy A at the points ``u``, and the largest |u A' / A| there."""
    (a_lo, a_hi), (d_lo, d_hi) = lift.energy((u, u))
    return float(np.max((a_hi - a_lo) / a_lo)), float(np.max(u * np.maximum(abs(d_lo), abs(d_hi)) / a_lo))


def _width_bound(lift: LagLift, q: float) -> tuple[float, float]:
    """(relative, absolute) width an end of the lift at q may have: the ends are rows at `_pieces`' end steps t and
    the stationary row. A row's argument q lam_t w_k carries the engine's boxes of w_k and lam_t and two products, A's
    relative width there is its width at the point plus A's log slope times the argument's, and the row adds A(q)'s
    width and five outward operations (lam w, q v, v A, the correctly rounded sum, the division); the stationary row
    also carries the weight from K on over A's range below q w_K, absolutely."""
    lags = lag_enclosure._lags(lift.filt)
    count, w, bound = len(lags.w[0]), lags.w, 2.0 ** -51
    steps = {t for ta, tb, _ in lag_enclosure._pieces(lift, (q, q)) for t in (ta, tb) if t not in (1, None)}
    lams = {t: lag_enclosure._div((1.0, 1.0), lag_enclosure._sub((1.0, 1.0), (lags.eps[0][t], lags.eps[1][t])))
            for t in steps} | {count: (1.0, 1.0)}
    width, slope = _energy_width(lift, np.concatenate([q * lam[1] * w[1][:t] for t, lam in lams.items()]))
    argument = _relative_width(w).max() + max(_relative_width(lam) for lam in lams.values()) + bound
    (a_lo, _), _ = lift.energy((np.array([q]), np.array([q])))
    relative = (1 + argument) * (1 + width + slope * argument) * (1 + _energy_width(lift, np.array([q]))[0])
    tail = lag_enclosure._range(lift.energy, q * lags.eps[1][count] * (1 - lags.rho[0]))
    return relative * (1 + bound) ** 5 - 1, lags.eps[1][count] * (tail[4] - tail[3]) / a_lo[0] * (1 + bound) ** 4


def _holds(box, value, width):
    """``box`` holds ``value`` and is at most ``width`` (relative, absolute) wide."""
    lo, hi = _mp(box[0]), _mp(box[1])
    return lo <= value <= hi and hi - lo <= width[0] * abs(value) + _mp(width[1])


def _quintic(s):
    a, b, c = map(_mp, NEWTON_SCHULZ)
    for _ in range(NEWTON_SCHULZ_STEPS):
        s = a * s + b * s ** 3 + c * s ** 5
    return s


class _Run(NamedTuple):
    """A value and a bound on how far an outward-rounded interval end computing it may lie from it: each operation
    propagates its operands' bounds and adds one rounding to nearest and one ulp outward (3 U of its magnitude)."""
    v: mp.mpf
    e: mp.mpf

    def _rounded(self):
        return _Run(self.v, self.e + 3 * _mp(U) * (abs(self.v) + self.e))

    def __add__(self, other):
        return _Run(self.v + other.v, self.e + other.e)._rounded()

    def __mul__(self, other):
        return _Run(self.v * other.v, abs(self.v) * other.e + abs(other.v) * self.e + self.e * other.e)._rounded()


def _energy_runs(u: float) -> tuple[_Run, _Run]:
    """A and dA/du with their bounds, by `odd_polynomial_energy`'s natural extension at a point (its mean-value meets
    only narrow it), operation by operation; `_horner` included."""
    exact = lambda x: _Run(_mp(x), mp.mpf(0))
    z, dz, a, da = exact(u), exact(1), exact(1), exact(0)
    for _ in range(NEWTON_SCHULZ_STEPS):
        f, df = exact(NEWTON_SCHULZ[-1]), exact(0)
        for c in reversed(NEWTON_SCHULZ[:-1]):
            df, f = df * z + f, f * z + exact(c)
        f2, twice = f * f, exact(2) * (f * df)
        da, a, dz, z = da * f2 + a * twice * dz, a * f2, (f2 + z * twice) * dz, z * f2
    return a, da


@pytest.mark.parametrize("q", [Fraction(1, 10 ** 6), Fraction(1, 16), Fraction(1, 2), Fraction(1)])
def test_the_quintic_energy_and_its_slope_enclose_100_digit_values(q):
    """Each box holds the 100-digit value and is at most twice its running rounding bound wide (`_energy_runs`)."""
    with mp.workdps(100):
        energy = lambda u: _quintic(mp.sqrt(u)) ** 2 / u
        value, slope = newton_schulz_energy((np.array([float(q)]), np.array([float(q)])))
        runs = _energy_runs(float(q))
        for box, exact, run in ((value, energy(_mp(q)), runs[0]), (slope, mp.diff(energy, _mp(q)), runs[1])):
            lo, hi = _mp(box[0][0]), _mp(box[1][0])
            assert lo <= exact <= hi and hi - lo <= 2 * run.e


def _lifts(filt, q, square, steps=2048):
    """Partial lifts L_t (t = 1 .. steps) of p(s) = s (1 + s^2) (``square``: False) or the quintic, at 60 digits."""
    p = (lambda s: s + s ** 3) if not square else _quintic
    ((a,), ((c, r),)) = filt.taps, filt.tails
    h = [_mp(a)] + [_mp(c) * _mp(r) ** k for k in range(1, steps)]
    out, norm = [mp.mpf(1)], h[0] ** 2         # L_1 = 1 exactly
    for t in range(2, steps + 1):
        norm += h[t - 1] ** 2
        out.append(mp.fsum(p(x * mp.sqrt(_mp(q) / norm)) ** 2 for x in h[:t]) / p(mp.sqrt(_mp(q))) ** 2)
    return out


@pytest.mark.parametrize("filt", [Filter.geometric(1.5, 0.5, 0.5), Filter.geometric(0.2, -1.0, 0.8),
                                  Filter.geometric(1.0, 0.9, -0.9)])
def test_the_lift_ends_enclose_the_extreme_partial_lifts(filt):
    """A falling, a rising (w_0 < w_1: no structural shortcut) and a sign-alternating geometric filter, on
    p(s) = s (1 + s^2): each end within the width rounding allows of the 60-digit extreme partial lift."""
    lift = LagLift(filt, lambda u: odd_polynomial_energy((1.0, 1.0), 1, u))
    q = Fraction(1, 3)
    ends = lift.enclose(float(q), float(q))
    width = _width_bound(lift, float(q))
    with mp.workdps(60):
        values = _lifts(filt, q, False, 512)
        assert _holds(ends.low, min(1, min(values)), width) and _holds(ends.high, max(values), width)
        assert _holds(ends.stationary, values[-1], width)


@pytest.mark.parametrize("filt", [Filter((1, -0.75), ((0.5, 0.5), (-0.25, 0.25))), Filter((1, 1, 10)),
                                  Filter.geometric(0.0, 1.0, 0.5)])
def test_a_filter_other_than_a_geometric_one_is_refused(filt):
    """Two tails, a finite filter, a zero first step: no shipped momentum form (`Filter` refuses |r| >= 1)."""
    with pytest.raises(DerivationError, match="geometric"):
        LagLift(filt, newton_schulz_energy).enclose(0.25, 0.25)


@pytest.mark.parametrize("uses", [2.3, 11.0, 16.0, 2.0 ** 40])
def test_muons_lift_encloses_its_100_digit_partial_and_stationary_counts(uses):
    """Below 1 (R = 2.3, 11), above (16), and settled (2^40, through the monotone certificate)."""
    lift = Orthogonal().lag_lift
    ends = lift.enclose(1 / uses, 1 / uses)
    width = _width_bound(lift, 1 / uses)
    with mp.workdps(60):
        values = _lifts(lift.filt, Fraction(1 / uses), True, 600)
        assert _holds(ends.low, min(1, min(values)), width) and _holds(ends.high, max(values), width)
        assert _holds(ends.stationary, values[-1], width)


def _brute_lifts(filt: Filter, q: float) -> np.ndarray:
    """L_t at t = 1 .. 2048, 64 log-spaced later t and the t past which the weight left is below eps^2, summed lag
    by lag in long double (its rounding and that truncation are below the enclosures' float64 ulp)."""
    ld = np.longdouble
    (a,), ((c, r),) = filt.taps, filt.tails
    rho = ld(r) ** 2
    last = 2 + math.ceil(2 * math.log(float(np.finfo(ld).eps)) / math.log(float(rho)))
    h = ld(c) * ld(r) ** np.arange(last, dtype=ld)
    h[0] = ld(a)
    norm = np.cumsum(h * h)
    steps = sorted({*range(1, min(2048, last) + 1), *np.geomspace(min(2048, last), last, 64).astype(int).tolist()})

    def p(s):
        a3, b3, c3 = (ld(x) for x in NEWTON_SCHULZ)
        for _ in range(NEWTON_SCHULZ_STEPS):
            s = s * (a3 + s * s * (b3 + c3 * s * s))
        return s
    later = [np.sum(p(h[:t] * np.sqrt(ld(q) / norm[t - 1])) ** 2) / p(np.sqrt(ld(q))) ** 2 for t in steps[1:]]
    return np.array([1, *later])             # L_1 = 1 exactly


def _within(box, value, band):
    return box[0] - band <= value <= box[1] + band


@pytest.mark.parametrize("momentum", [0, 0.5, 0.9, 0.95, 0.99, 0.995, 0.999,
                                      *(pytest.param(m, marks=pytest.mark.slow) for m in (0.9999, 0.99999))])
def test_the_lift_ends_are_tight_at_every_momentum(momentum):
    """Muon's lift at R = 16: each end holds the brute-force extreme partial lift to its own width, and that width is
    within what rounding allows (`_width_bound`). It is closed form in the tail weight for any momentum below one."""
    lift = Orthogonal(momentum=momentum).lag_lift
    ends = lift.enclose(1 / 16, 1 / 16)
    if lift.constant:
        assert ends == Lift((1.0, 1.0), (1.0, 1.0), (0.0, 0.0), (0.0, 0.0), (1.0, 1.0))
        return
    lifts, width = _brute_lifts(lift.filt, 1 / 16), _width_bound(lift, 1 / 16)
    for box, value in ((ends.low, min(1, lifts.min())), (ends.high, lifts.max()), (ends.stationary, lifts[-1])):
        assert _within(box, value, box[1] - box[0]) and box[1] - box[0] <= width[0] * value + width[1]


def test_a_slowly_forgetting_filter_at_one_direction_per_lag_is_enclosed():
    """Momentum 0.995 at R = 1: a lag's weight is at most 1 (q v_k <= 1). Each end holds the brute-force lifts."""
    lift = Orthogonal(momentum=0.995).lag_lift
    ends, lifts, width = lift.enclose(1.0, 1.0), _brute_lifts(lift.filt, 1.0), _width_bound(lift, 1.0)
    for box, value in ((ends.low, min(1, lifts.min())), (ends.high, lifts.max()), (ends.stationary, lifts[-1])):
        assert _within(box, value, box[1] - box[0]) and box[1] - box[0] <= width[0] * value + width[1]


def _b(u):
    """B(u) = (u A)' = p(s) p'(s) / s at s = sqrt u for Muon's quintic p (A(u) = p(s)^2 / u), at the working digits."""
    a, b, c = map(_mp, NEWTON_SCHULZ)
    if u == 0:
        return a ** (2 * NEWTON_SCHULZ_STEPS)
    p, dp = mp.sqrt(u), mp.mpf(1)
    for _ in range(NEWTON_SCHULZ_STEPS):
        p, dp = a * p + b * p ** 3 + c * p ** 5, dp * (a + 3 * b * p ** 2 + 5 * c * p ** 4)
    return p * dp / mp.sqrt(u)


@pytest.mark.parametrize("momentum", [0.5, 0.9])
def test_the_slope_bound_holds_the_40_digit_derivative_at_real_lam_inside_each_range(momentum):
    """`_trend` reads the sign of `_slope`: at q = 1/16, for ranges at the start, inside, at and past K, the box (cut at
    lag 1 and at ta) holds dPhi / dlam = sum_k w_k B(q lam w_k) - Q(q (lam - 1) (1 - rho)) from exact weights at
    lam = 1 / (1 - eps) for eps at five points of [eps_(tb+1), eps_ta], the sums cut where rho^j < 10^-40."""
    lift = Orthogonal(momentum=momentum).lag_lift
    (a,), ((c, r),) = lift.filt.taps, lift.filt.tails
    rho, a2 = Fraction(r) ** 2, Fraction(a) ** 2
    e1 = Fraction(c) ** 2 * rho / (1 - rho) / (a2 + Fraction(c) ** 2 * rho / (1 - rho))
    count, cutoff, q = len(lag_enclosure._lags(lift.filt).w[0]), math.ceil(40 / -math.log10(float(rho))), 1 / 16
    with mp.workdps(40):
        w0, w1, mrho = _mp(1 - e1), _mp(e1 * (1 - rho)), _mp(rho)

        def derivative(lam):
            lags = w0 * _b(q * lam * w0) + mp.fsum(w1 * mrho ** j * _b(q * lam * w1 * mrho ** j) for j in range(cutoff))
            y = q * (lam - 1) * (1 - mrho)
            return lags - (1 - mrho) * mp.fsum(mrho ** j * _b(y * mrho ** j) for j in range(cutoff))
        for ta, tb in [(1, None), (1, 3), (2, 5), (3, 3), (count // 2, count - 1), (count, None)]:
            ends = Fraction(0) if tb is None else e1 * rho ** tb, e1 * rho ** (ta - 1)
            for cut in {1, ta}:
                box = lag_enclosure._slope(lift, (q, q), ta, tb, cut)
                for f in (0, 0.25, 0.5, 0.75, 1):
                    lam = 1 / (1 - _mp(ends[0] + (ends[1] - ends[0]) * Fraction(f)))
                    assert box[0] <= derivative(lam) <= box[1], (ta, tb, cut, f)


def test_muons_lift_exists_only_on_fixed_memory_with_an_energy():
    assert Transform().lag_lift is None
    assert Orthogonal(memory_class=MemoryClass.SLOW).lag_lift is None
    assert Orthogonal(orthogonaliser="exact_polar").lag_lift is None      # L_t = t: no bound
    one = Orthogonal(momentum=0, orthogonaliser="exact_polar").lag_lift.enclose(0.25, 0.5)
    assert one == Lift((1.0, 1.0), (1.0, 1.0), (0.0, 0.0), (0.0, 0.0), (1.0, 1.0))


def test_two_lifted_crossings_inside_one_old_grid_step_are_both_found():
    crossings = _lifted_crossings.__wrapped__("width", Fraction(1), scan_gaps.DOUBLE, scan_gaps.Lifted(), 1)
    assert scan_gaps.check_both_meetings({c.holds: c.ratio for c, _ in crossings})


def test_a_lifted_count_tied_with_a_fan_of_its_exponent_terminates():
    """R = 64 n against the fan 64 n (a tie over the whole ray: the gap is identically 0 where Muon's low end is 1) and
    a fixed 10^9: a term of R's own exponent changes no exponent, so only 10^9 is met, at 10^9 / 64 (master's answer).
    The tie was bisected without end before."""
    n = Mono.of(width=1)
    terms = (BaseCount("uses", "uses", n, 64), BaseCount("fan_in", "fan", n, 64),
             BaseCount("input_set", "inputs", Mono.of(), 10 ** 9))
    ((crossing, lift),) = _lifted_crossings.__wrapped__("width", Fraction(1), terms, Orthogonal(), 0)
    assert (crossing.holds, crossing.ratio, crossing.counts, lift) == ("below", 10 ** 9 / 64, (terms[0], terms[2]), 1.0)


def test_a_tied_terms_label_sets_the_crossings_constant():
    """R = 16 n lifted (Muon, high end) and a fan 1000 n of its exponent, against 20000: R L meets 20000 just past
    where the fan does, R L the smaller there, so the counts name R and the constant is L at the crossing, not 1."""
    n = Mono.of(width=1)
    terms = (BaseCount("uses", "uses", n, 16), BaseCount("fan_in", "fan", n, 1000),
             BaseCount("input_set", "inputs", Mono.of(), 20000))
    ((crossing, constant),) = _lifted_crossings.__wrapped__("width", Fraction(1), terms, Orthogonal(), 1)
    high = Orthogonal().lag_lift.enclose(1 / (16 * crossing.ratio), 1 / (16 * crossing.ratio)).high
    assert crossing.counts == (terms[0], terms[2]) and 16 * high[1] < 1000
    band = high[1] - high[0]
    assert _within(high, constant, band) and _within(high, 20000 / (16 * crossing.ratio), band)


def _tangent(fan):
    """`scan_gaps`' R = n lifted by L = 16000 - 10000 / n against fan n^2: they meet where x (16000 - 10000 x) = fan,
    x = 1 / n, twice below 6400, once (a double root at x = 0.8) at 6400 and never above it."""
    return BaseCount("uses", "uses", Mono.of(width=1), 1), BaseCount("fan", "fan", Mono.of(width=2), fan)


def _tangent_meetings(fan):
    return lag_enclosure.meetings(scan_gaps.Lifted.lag_lift, True, Fraction(1), Fraction(1), fan, Fraction(2), None)


@pytest.mark.parametrize("fan", [Fraction(6399), 6400 - Fraction(1, 10 ** 9)])
def test_each_lifted_meeting_is_isolated_in_its_own_box(fan):
    """Two meetings, each box isolated and holding exactly one of the exact ratios 10000 / (8000 +- sqrt(64e6 - 10^4
    fan)) at 50 digits; at 6400 - 1e-9 they are 8e-7 apart (the merged search returned seven boxes)."""
    with mp.workdps(50):
        root = mp.sqrt(64 * 10 ** 6 - 10000 * _mp(fan))
        exact = [10000 / (8000 + sign * root) for sign in (1, -1)]
        found = _tangent_meetings(fan)
        assert len(found) == 2 and all(m.isolated for m in found)
        assert all(sum(_mp(m.box.lo) <= r <= _mp(m.box.hi) for r in exact) == 1 for m in found)


@pytest.mark.parametrize("fan", [Fraction(6400), 6400 + Fraction(1, 10 ** 12)])
def test_a_double_or_unsplit_near_tangent_meeting_is_refused_as_unresolved(fan):
    """A double root (6400), and no root closer to the tangency than the enclosures split (6400 + 1e-12): each box is
    unresolved, and the crossings refuse rather than read it as a meeting."""
    found = _tangent_meetings(fan)
    assert found and not any(m.isolated for m in found)
    with pytest.raises(DerivationError, match="zero, one or several times"):
        _lifted_crossings.__wrapped__("width", Fraction(1), _tangent(fan), scan_gaps.Lifted(), 1)


def test_no_meeting_just_past_the_tangency_reads_no_crossing():
    """At 6400 + 1e-9 R L stays below the fan everywhere, so R's exponent holds on the whole ray: no crossing (the
    merged search kept a box there and read two)."""
    fan = 6400 + Fraction(1, 10 ** 9)
    assert _tangent_meetings(fan) == []
    assert _lifted_crossings.__wrapped__("width", Fraction(1), _tangent(fan), scan_gaps.Lifted(), 1) == ()


def test_a_tie_with_r_over_the_final_meeting_leaves_its_constant_undetermined():
    """`scan_gaps`' L = 16000 - 10000 / n: R = n meets the fan nextafter(8000, 0) n just below 1.25, R L meets the cap
    10000 at 1.25 and the fan meets it an ulp above. The final crossing is the fan's with the cap (constant 1), but R
    L is within the enclosures over that meeting's box, so its pair is not certified: the constant is undetermined
    (it was L = 8000, read where the stretch's middle names R)."""
    n, fan = Mono.of(width=1), Fraction(math.nextafter(8000, 0))
    terms = (BaseCount("uses", "uses", n, 1), BaseCount("fan_in", "fan", n, fan),
             BaseCount("cap", "cap", Mono.of(), 10000))
    ((crossing, constant),) = _lifted_crossings.__wrapped__("width", Fraction(0), terms, scan_gaps.Lifted(), 1)
    assert (crossing.holds, constant) == ("above", None) and Fraction(crossing.ratio) >= 10000 / fan


def test_a_certified_pair_names_its_crossings_counts_and_constant():
    """The same with the fan at 7000 n: it meets the cap at 10/7, well past R L's meetings, so the pair (fan, cap) is
    certified over its box: constant 1."""
    n = Mono.of(width=1)
    terms = (BaseCount("uses", "uses", n, 1), BaseCount("fan_in", "fan", n, 7000),
             BaseCount("cap", "cap", Mono.of(), 10000))
    ((crossing, constant),) = _lifted_crossings.__wrapped__("width", Fraction(0), terms, scan_gaps.Lifted(), 1)
    assert (crossing.holds, crossing.counts, constant) == ("above", terms[1:], 1.0)
    assert Fraction(crossing.ratio) >= Fraction(10, 7)


@pytest.mark.parametrize("transform,damped", [
    (Orthogonal(), True), (Orthogonal(momentum=0.999), True), (Orthogonal(form="heavy_ball", momentum=0.9), True),
    (Orthogonal(momentum=0), False), (Orthogonal(momentum=0, orthogonaliser="exact_polar"), False)])
def test_a_lift_through_a_damped_normalisation_states_its_eps_negligible(transform, damped):
    """R = 16 against fans 64 n: past step one R L meets them (the lift's constant reported). The lift reads Newton-
    Schulz's ||M||_F + eps undamped, which the rules leave open (eps tracks ||M||_F): stated on the reading and on each
    crossover past step one; not where L = 1 (one lag) or no eps sits in the normalisation."""
    from tensor_engine.calculus import LAG_LIFT_UNDAMPED, read_rank
    from tensor_engine.param_geometry import ParamGeometry
    n = Mono.of(width=1)
    reading = read_rank(ParamGeometry(n, n, uses=Mono.of(), base_fan_in=64, base_fan_out=64, base_uses=16), transform)
    past = [c for c in reading.crossovers_at("W") if c.regime == "past step one"]
    assert (LAG_LIFT_UNDAMPED in reading.stated) == damped and bool(past) == damped
    assert all(LAG_LIFT_UNDAMPED in c.under for c in past)


def test_a_constant_lift_meets_in_closed_form_past_the_old_cutoff():
    """No momentum: L = 1, so R = 2^20 n meets 2^12 n^(5/4) at exactly n = 2^32, past the old R = 2^40 cutoff. A
    regression check only (master also closed-formed a constant lift there, off by its float exp); the plant for the
    old freeze at R = 2^40 is `test_a_lifted_meeting_beyond_the_old_cutoff_keeps_the_varying_lift` in
    tests/test_rank_reading.py, whose frozen value misses by more than 1e-9."""
    uses = BaseCount("uses", "uses", Mono.of(width=1), 2 ** 20)
    fan = BaseCount("fan", "fan", Mono.of(width=Fraction(5, 4)), 2 ** 12)
    ((crossing, lift),) = _lifted_crossings("width", Fraction(5, 4), (uses, fan), Orthogonal(momentum=0), 1)
    assert (crossing.holds, crossing.ratio, lift) == ("below", 2.0 ** 32, 1.0)


def test_a_float_base_count_is_read_exactly():
    """R = 16.5 n (a float base) against 4 n^2 is the min from n = 16.5 / 4 on (L = 1 at momentum 0)."""
    terms = (BaseCount("uses", "uses", Mono.of(width=1), 16.5), BaseCount("fan", "fan", Mono.of(width=2), 4))
    ((crossing, lift),) = _lifted_crossings.__wrapped__("width", Fraction(1), terms, Orthogonal(momentum=0), 0)
    assert (crossing.holds, crossing.ratio, lift) == ("above", 16.5 / 4, 1.0)


@pytest.mark.parametrize("momentum", [0, 0.95])
def test_counts_past_the_float_range_meet_inside_it(momentum):
    """R = 1e155 n against n^2: R is the min from n = 1e155 L on, where n^2 is past the float range (compared through
    enclosed logs); at momentum 0 and at the low end of 0.95 (L = 1 there) exactly at 1e155."""
    terms = (BaseCount("uses", "uses", Mono.of(width=1), 1e155), BaseCount("fan", "fan", Mono.of(width=2), 1))
    ((crossing, lift),) = _lifted_crossings.__wrapped__("width", Fraction(1), terms, Orthogonal(momentum=momentum), 0)
    assert (crossing.holds, crossing.ratio, lift) == ("above", 1e155, 1.0)


def test_a_meeting_past_the_float_range_is_refused():
    """R = 1e300 n meets 1e-10 n^2 at n = 1e310: no float ratio holds it."""
    terms = (BaseCount("uses", "uses", Mono.of(width=1), 1e300), BaseCount("fan", "fan", Mono.of(width=2), 1e-10))
    with pytest.raises(DerivationError, match="past the float range"):
        _lifted_crossings.__wrapped__("width", Fraction(1), terms, Orthogonal(), 1)


@pytest.mark.parametrize("base,error", [(0.5, _NoLagLift), (math.inf, DerivationError), (math.nan, DerivationError)])
def test_a_use_count_below_one_or_not_finite_is_refused(base, error):
    """The lift's model needs R >= 1 (normalised singular values at most 1): below it the lift is not derived, which
    `RankReading.bounds` reads as unknown; a non-finite base is refused."""
    terms = (BaseCount("uses", "uses", Mono.of(width=1), base), BaseCount("fan", "fan", Mono.of(width=2), 64))
    with pytest.raises(error):
        _lifted_crossings.__wrapped__("width", Fraction(1), terms, Orthogonal(), 1)


@pytest.mark.parametrize("upper", [False, True])
def test_a_bound_past_the_largest_float_is_the_largest_float_or_infinity(upper):
    """Above it a lower bound is the largest float and an upper one inf (and the reverse below its negative)."""
    big = Decimal(2) ** 1100
    assert float_bound(big, upper) == (math.inf if upper else 1.7976931348623157e308)
    assert float_bound(-big, upper) == (-1.7976931348623157e308 if upper else -math.inf)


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


U = 2.0 ** -53


def _rounded(k: int) -> float:
    """The relative error of k roundings, (1 + U)^k - 1 <= k U / (1 - k U), rounded up."""
    return math.nextafter(float(k * Fraction(U) / (1 - k * Fraction(U))), math.inf)


def _up(x) -> float:
    return math.nextafter(float(x), math.inf)


def _libm(name: str, x: float, carried: int) -> float:
    """|f(x~) - f(x)| at most for f = erf or erfc called at the float x~, x carried through ``carried`` roundings:
    libm's error at x~, measured against 40 digits, plus |f'| |x| times the carried error (to first order)."""
    with mp.workdps(40):
        exact = (mp.erf if name == "erf" else mp.erfc)(_mp(x))
        slope = 2 / mp.sqrt(mp.pi) * mp.exp(-_mp(x) ** 2) * abs(_mp(x))
        return _up(abs(_mp(getattr(math, name)(x)) - exact) + slope * _mp(_rounded(carried)))


def _arc_band(piece: SchedulePiece, value: Fraction) -> float:
    """`SchedulePiece.tail`'s relative error at ``value``: a linear arc rounds u and the product; a cosine arc two
    Decimal roots then float (2 U each: atan2's relative error is at most its inputs' sum), atan2's own error at its
    arguments measured against 40 digits, then pi, the division and the product."""
    if piece.kind == "linear":
        return _rounded(2)
    u = (value - Fraction(piece.last)) / (Fraction(piece.first) - Fraction(piece.last))
    y, x = stagnation_module._sqrt(u), stagnation_module._sqrt(1 - u)
    with mp.workdps(40):
        exact = mp.atan2(_mp(y), _mp(x))
        own = _up(abs(_mp(math.atan2(y, x)) - exact) / exact)
    return _up((1 + _rounded(7)) * (1 + own) - 1)


def _grid_band(fmt: Format, weight: float, cdf, cdf_error) -> float:
    """|`unchanged_fraction` - exact| at most: a cell's two erf / erfc (each argument a float of the exact ratio, then
    over a rounded sqrt 2: 3 roundings) weighted by its mean CDF and that mean's error (``cdf_error`` per half spacing),
    its mass's difference, the mean's sum and the product rounded once each, and fsum's half ulp."""
    evaluations = []

    def recorded(name):
        real = getattr(math, name)

        def f(x):
            evaluations.append((name, x))
            return real(x)
        return f
    with mock.patch.object(math, "erf", recorded("erf")), mock.patch.object(math, "erfc", recorded("erfc")):
        cells = stagnation_module._cells.__wrapped__(fmt, weight)
    errors, ends = [], [_libm(name, x, 3) for name, x in evaluations]
    for (m, halves), ends in zip(cells, zip(ends[::2], ends[1::2]), strict=True):
        mean, off = (math.fsum(map(f, halves)) / len(halves) for f in (cdf, cdf_error))
        errors += [(mean + off) * (sum(ends) + math.ulp(m) / 2), m * (mean * _rounded(2) + off)]
    return math.fsum(errors) + math.ulp(unchanged_fraction(fmt, weight, cdf)) / 2


def _value_cells(fmt):
    """Per grid value v: the weights rounding to it, [lo, hi], and its two half spacings."""
    v = Fraction(0)
    while v <= fmt.max:
        up, down = fmt.ulp(v), fmt.ulp(v - fmt.min_subnormal)
        yield max(Fraction(0), v - down / 2), min(v + up / 2, fmt.overflow), up / 2, down / 2
        v += up


def _grid_reference(fmt, rms, cdf):
    """sum over grid values v of P(w rounds to v) times the mean of the CDF at its two half spacings."""
    return mp.fsum((mp.erfc(_mp(lo) / (rms * mp.sqrt(2))) - mp.erfc(_mp(hi) / (rms * mp.sqrt(2))))
                   * (cdf(_mp(above)) + cdf(_mp(below))) / 2 for lo, hi, above, below in _value_cells(fmt))


def _tail_band(fmt: Format, weight: float, cdf, actual: float) -> float:
    """|`unchanged_fraction` - exact| at most when every value an exact ``cdf`` keeps lies in the tail and its mass
    is read as an erfc difference: per kept value, erfc's error at its two ends (the test's own arguments, 3 roundings
    carried) and the difference's rounding, then fsum's half ulp. A stretch's ends are among its values' ends."""
    errors = []
    for lo, hi, above, below in _value_cells(fmt):
        if kept := (cdf(above) + cdf(below)) / 2:
            ends = [float(_mp(x) / (_mp(weight) * mp.sqrt(2))) for x in (lo, hi)]
            assert ends[0] >= 1, "a kept value outside the tail"
            errors.append(kept * (sum(_libm("erfc", x, 3) for x in ends) + _up(U * mp.erfc(_mp(ends[0])))))
    return math.fsum(errors) + math.ulp(actual) / 2


@pytest.mark.parametrize("fmt,weight", [(E4M3, 400.0), (E5M2, 3.0),
                                        (Format("scaled", 2, 6 * Fraction(2) ** 1022, Fraction(2) ** 1022,
                                                Fraction(2) ** 1021), 1e308)])
def test_the_grid_sum_matches_100_digit_cells_with_its_truncated_top_binade(fmt, weight):
    """The CDF's argument carries 4 roundings (float x, / step, sqrt 2, /)."""
    step = weight / 20
    actual = unchanged_fraction(fmt, weight, lambda x: math.erf(float(x) / step / math.sqrt(2)))
    band = _grid_band(fmt, weight, lambda x: math.erf(float(x) / step / math.sqrt(2)),
                      lambda x: _libm("erf", float(x) / step / math.sqrt(2), 4))
    with mp.workdps(100):
        expected = _grid_reference(fmt, _mp(weight), lambda x: mp.erf(x / _mp(step) / mp.sqrt(2)))
        assert abs(_mp(actual) - expected) <= _mp(band)


def test_the_grid_sum_keeps_tail_mass_that_erf_differences_lose():
    fmt = Format("tiny", 2, Fraction(6), Fraction(1), Fraction(1, 2))
    actual = unchanged_fraction(fmt, 0.4, lambda x: float(x > 0.7))       # an exact CDF
    with mp.workdps(100):
        expected = _grid_reference(fmt, _mp(0.4), lambda x: mp.mpf(x > _mp(0.7)))
        band = _tail_band(fmt, 0.4, lambda x: float(x > 0.7), actual)
        assert expected > 0 and abs(_mp(actual) - expected) <= _mp(band)


@pytest.mark.parametrize("kind", ["linear", "cosine"])
def test_an_arc_is_inverted_in_closed_form(kind):
    piece = SchedulePiece(0.25, 1, 1, 0.1, kind)
    with mp.workdps(100):
        u = (_mp(0.23) - 1) / (_mp(0.1) - 1)
        u = mp.acos(1 - 2 * u) / mp.pi if kind == "cosine" else u
        expected = _mp(0.75) * (1 - u)
        assert abs(_mp(piece.tail(0.23)) - expected) <= _mp(_arc_band(piece, Fraction(0.23))) * expected


def test_a_stretch_inside_one_old_scan_cell_is_not_skipped(monkeypatch):
    """A bump above the level inside the old scan's last cell (1e-5 wide) ends the stalled tail."""
    monkeypatch.setattr(stagnation_module, "stall_ratio", lambda *args: 0.5)
    assert all(math.floor(t * 100000) == 99999 for t in scan_gaps.BUMP)
    assert scan_gaps.check_the_bump(schedule_tail(E4M3, 1, 1, StepLaw.GAUSSIAN, 0.5, scan_gaps.BUMP_PIECES))


@pytest.mark.parametrize("decay", ["linear", "cosine"])
def test_warmup_stable_decay_stalls_in_its_final_arc(monkeypatch, decay):
    monkeypatch.setattr(stagnation_module, "stall_ratio", lambda *args: 0.25)
    shape = (SchedulePiece(0, 0.1, 0, 1), SchedulePiece(0.1, 0.9, 1, 1), SchedulePiece(0.9, 1, 1, 0, decay))
    with mp.workdps(100):
        expected = (1 - _mp(0.9)) * (mp.mpf(1) / 4 if decay == "linear" else mp.mpf(1) / 3)
        actual = _mp(schedule_tail(E4M3, 1, 1, StepLaw.GAUSSIAN, 0.5, shape))       # 1 - 0.9 is exact (Sterbenz)
        assert abs(actual - expected) <= _mp(_arc_band(shape[2], Fraction(0.25))) * expected


@pytest.mark.parametrize("kind,limit,peak", [("linear", 1e-250, 1), ("cosine", 1e-200, 1e200)])
def test_a_tail_survives_cancellation_and_ratio_underflow(monkeypatch, kind, limit, peak):
    monkeypatch.setattr(stagnation_module, "stall_ratio", lambda *args: limit)
    piece = SchedulePiece(0, 1, 1, 0, kind)
    actual = schedule_tail(E4M3, 1, peak, StepLaw.GAUSSIAN, 0.5, (piece,))
    band = _arc_band(piece, Fraction(limit) / Fraction(peak))
    with mp.workdps(100):
        z = _mp(limit) / _mp(peak)
        expected = z if kind == "linear" else 2 * mp.asin(mp.sqrt(z)) / mp.pi
        assert abs(_mp(actual) - expected) <= _mp(band) * expected


@pytest.mark.parametrize("shape", [(), (SchedulePiece(0.1, 1, 1, 0),),
                                   (SchedulePiece(0, 0.4, 1, 0), SchedulePiece(0.5, 1, 0, 0))])
def test_a_schedule_must_cover_the_run_without_gaps(shape):
    """Arcs may jump in value where they join (step decay, `test_precision_stagnation`), not leave time uncovered."""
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
