"""The two former scan gaps (todo O17(d)) as checks with planted faults (`tests/plants/scan_gaps.py`). The faults are
master's two searches before PR #561, cut to the step that missed: lifted crossings bracketed sign changes on a
2^(1/8) grid of ratios, and the schedule tail scanned 100 000 cells back from the end."""
from __future__ import annotations

import math
from fractions import Fraction

from tensor_engine.checks import Guarded, Passed, guard
from tensor_engine.crossover import BaseCount
from tensor_engine.exponents import Mono
from tensor_engine.intervals import I
from tensor_engine.lag_enclosure import Lift
from tensor_engine.precision.stagnation import SchedulePiece


def _outward(lo: Fraction, hi: Fraction) -> tuple[float, float]:
    return math.nextafter(float(lo), -math.inf), math.nextafter(float(hi), math.inf)


def _lift_at(q):
    return 16000 - 10000 * q


class _Lift:
    """L(q) = 16000 - 10000 q, enclosed outward (`lag_enclosure.LagLift`'s interface)."""
    constant = single_direction = False

    def enclose(self, q_lo, q_hi):
        q_lo, q_hi = Fraction(q_lo), Fraction(q_hi)
        value = _outward(_lift_at(q_hi), _lift_at(q_lo))
        slope = _outward(-10000 * q_hi / _lift_at(q_hi), -10000 * q_lo / _lift_at(q_lo))
        return Lift(value, value, slope, slope, value)       # d log L / d log q decreases in q

    def lipschitz(self, q):
        return _outward(0, 10000 * Fraction(q) / _lift_at(Fraction(q)))[1]

    def settled(self, q):
        return _outward(_lift_at(Fraction(q)), Fraction(16000))


class Lifted:
    """A step whose lag lift is `_Lift` (not a `Transform` subclass: importing it registers nothing)."""
    lag_lift = _Lift()


# R = n lifted by L = 16000 - 10000 / n meets 6399 n^2 where x (16000 - 10000 x) = 6399, x = 1 / n = 0.81 and 0.79:
# both in one 2^(1/8) step of master's ratio grid, whose two ends see no sign change
DOUBLE = (BaseCount("uses", "uses", Mono.of(width=1), 1), BaseCount("fan", "fan", Mono.of(width=2), 6399))
MEETINGS = Fraction(100, 81), Fraction(100, 79)


def grid_crossings() -> dict[str, float]:
    """Master's search on `DOUBLE`: log(R L) - log(6399 R^2) bracketed at R = 2^(k / 8) up to 2^40, then bisected."""
    def gap(s):
        return math.log(_lift_at(math.exp(-s))) - math.log(6399) - s
    found, grid = {}, [k * math.log(2) / 8 for k in range(321)]
    for s0, s1 in zip(grid, grid[1:]):
        g0 = gap(s0)
        if g0 * gap(s1) < 0:
            for _ in range(60):
                mid = (s0 + s1) / 2
                s0, s1 = (mid, s1) if gap(mid) * g0 > 0 else (s0, mid)
            found["below" if g0 < 0 else "above"] = math.exp((s0 + s1) / 2)
    return found


@guard(Guarded.COEFFICIENT)
def check_both_meetings(found: dict[str, float]) -> Passed:
    """Both crossings of `DOUBLE` (holds -> ratio), each on its safe side of its exact meeting and nearer it than the
    midpoint between the two meetings: the stretch between them is resolved."""
    below, above = MEETINGS
    half = (above - below) / 2
    return set(found) == {"below", "above"} and (
        0 <= below - Fraction(found["below"]) < half and 0 <= Fraction(found["above"]) - above < half)


BUMP = (0.999992, 0.999994, 0.999996)        # a bump to 1 and back inside master's last scan cell (1e-5 wide)
BUMP_PIECES = (SchedulePiece(0, BUMP[0], 0, 0), SchedulePiece(BUMP[0], BUMP[1], 0, 1),
               SchedulePiece(BUMP[1], BUMP[2], 1, 0), SchedulePiece(BUMP[2], 1, 0, 0))


def scanned_tail(limit: float, points: int = 100_000) -> float:
    """Master's scan of `BUMP_PIECES` for the last cell start above ``limit``, the cell's end bisected; 1 where every
    cell start stalls."""
    a, b, c = BUMP

    def stalls(tau):
        return (0.0 if not a < tau < c else (tau - a) / (b - a) if tau <= b else (c - tau) / (c - b)) <= limit
    k = next((k for k in range(points - 1, -1, -1) if not stalls(k / points)), None)
    if k is None:
        return 1.0
    lo, hi = k / points, (k + 1) / points
    while hi - lo > 1e-12:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if stalls(mid) else (mid, hi)
    return 1.0 - hi


@guard(Guarded.COEFFICIENT)
def check_the_bump(tail: I) -> Passed:
    """The bump falls back to 0.5 at the midpoint of its descending arc."""
    exact = 1 - (Fraction(BUMP[1]) + Fraction(BUMP[2])) / 2
    return tail.lo <= exact <= tail.hi and Fraction(tail.hi) - Fraction(tail.lo) <= math.ulp(float(exact))


@guard(Guarded.COEFFICIENT)
def check_lift_two(ends: Lift, q: Fraction, ratio: Fraction) -> Passed:
    """The exact t=2 lift for p(s) = s(1+s²), with the second tap ratio h1/h0."""
    power = ratio ** 2
    weights = (1 / (1 + power), power / (1 + power))
    two = sum(w * (1 + q * w) ** 2 for w in weights) / (1 + q) ** 2
    return ends.low[0] <= two <= ends.high[1]


@guard(Guarded.COEFFICIENT)
def check_constant_plateau(tail: I) -> Passed:
    """Only the final half lies strictly below the constant law's cutoff."""
    return tail == I.of(Fraction(1, 2))
