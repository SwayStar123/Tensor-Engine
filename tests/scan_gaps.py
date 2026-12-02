"""The two former scan gaps (todo O17(d)) as checks with planted faults (`tests/plants/scan_gaps.py`): master's lifted
crossings bracketed sign changes on a 2^(1/8) grid of ratios, and its schedule tail scanned 100 000 cells; both are
vendored verbatim below (from origin/master before PR #561, with the lag lift read through master's `lag_bounds`)."""
from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import mpmath as mp
import numpy as np

from tensor_engine.calculus import _ONE_TERM, RankCrossing, Transform, _meeting
from tensor_engine.checks import Passed
from tensor_engine.crossover import BaseCount
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.formats import Format
from tensor_engine.lag_enclosure import Lift
from tensor_engine.precision.stagnation import SchedulePiece, StepLaw, stall_ratio

_SETTLED = 2 ** 40


class _MissingLagResponse(Exception):
    """A crossover search reaches a count with no derived lag lift."""


def _outward(lo: Fraction, hi: Fraction) -> tuple[float, float]:
    return math.nextafter(float(lo), -math.inf), math.nextafter(float(hi), math.inf)


class _Lift:
    """L(q) = 16000 - 10000 q, enclosed outward (`lag_enclosure.LagLift`'s interface)."""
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


@dataclass(frozen=True)
class Lifted:
    """A step whose lag lift is `_Lift` (not a `Transform` subclass: importing it registers nothing)."""
    lag_lift = _Lift()


@dataclass(frozen=True)
class Responded:
    """The same lift through master's interface: a second lag of amplitude sqrt(L - 1)."""
    name = "planted"

    def lag_response(self, t, uses):
        lift = 16000 - 10000 / uses
        return np.array([1.0]) if t == 1 else np.array([1.0, math.sqrt(lift - 1)] + [0.0] * (t - 2))


# R = n lifted by L = 16000 - 10000 / n meets 6399 n^2 where x (16000 - 10000 x) = 6399, x = 1 / n = 0.81 and 0.79:
# both in one 2^(1/8) step of master's ratio grid, whose two ends see no sign change
DOUBLE = (BaseCount("uses", "uses", Mono.of(width=1), 1), BaseCount("fan", "fan", Mono.of(width=2), 6399))


def check_both_meetings(crossings) -> Passed:
    """Both crossings of `DOUBLE`, each on its safe side of its 60-digit meeting and within 1e-12 of it."""
    found = {c.holds: c.ratio for c, _ in crossings}
    with mp.workdps(60):
        below, above = mp.mpf(100) / 81, mp.mpf(100) / 79
        return set(found) == {"below", "above"} and (
            below * (1 - mp.mpf(1e-12)) <= found["below"] <= below <= above <= found["above"] <= above * (
                1 + mp.mpf(1e-12)))


BUMP = (0.999992, 0.999994, 0.999996)        # a bump to 1 and back inside master's last scan cell (1e-5 wide)
BUMP_PIECES = (SchedulePiece(0, BUMP[0], 0, 0), SchedulePiece(BUMP[0], BUMP[1], 0, 1),
               SchedulePiece(BUMP[1], BUMP[2], 1, 0), SchedulePiece(BUMP[2], 1, 0, 0))


def bump(tau: float) -> float:
    """`BUMP_PIECES` as master's schedule shape."""
    a, b, c = BUMP
    return 0.0 if not a < tau < c else (tau - a) / (b - a) if tau <= b else (c - tau) / (c - b)


def check_the_bump(tail: float) -> Passed:
    """At a stall limit of 0.5 the stalled tail ends where the bump falls back to it, to 2e-16 of 100 digits."""
    with mp.workdps(100):
        return abs(mp.mpf(tail) - (1 - (mp.mpf(BUMP[1]) + mp.mpf(BUMP[2])) / 2)) < mp.mpf("2e-16")


# ----- master's code, verbatim -----

def master_lifted_crossings(axis: str, derived: Fraction, terms: tuple[BaseCount, ...],
                            transform: Transform, which: int) -> tuple[tuple[RankCrossing, float], ...]:
    """The crossings along ``axis`` (ratios >= 1) bounding where ``derived`` is the exponent of the min of ``terms``,
    R (the first) lifted to L(R) R, L the ``which`` end (0 low, 1 high) of ``transform``'s `lag_bounds`; each with its
    constant (L at it where R is one of its terms, else 1). The first stretch of ``derived`` ends in a "below"
    crossing, the last starts with an "above" one. Fixed terms meet in closed form; L(R) R is not monotone, so R's
    meetings are bracketed on a 2^(1/8) grid (two within one step are missed) and bisected, up to R = `_SETTLED`, past
    which L is taken settled and the meeting is closed form; a shrinking R's stretch ends at R = 1 (`_ONE_TERM`)."""
    uses, others = terms[0], terms[1:]
    e_r = float(uses.size.get(axis))
    # L settles past R = `_SETTLED` (Muon's: 1 to 1e-4 from R = 2^28); a shrinking R's reading ends at R = 1
    end = _SETTLED if e_r > 0 else 1.0
    settled = max(0.0, (math.log(end) - math.log(uses.base)) / e_r) if e_r != 0 else math.inf

    def lift(s):            # L at the R of log ratio s (the use count's own, also where a smaller term caps it)
        bounds = lag_bounds(transform, uses.base * math.exp(e_r * min(s, settled)))
        if bounds is None:
            raise _MissingLagResponse
        return bounds[which]

    def log_value(term, s):
        own = math.log(term.base) + float(term.size.get(axis)) * s
        return own + math.log(lift(s)) if term is uses else own

    meetings = {0.0: 1.0} | ({settled: math.exp(settled)} if e_r < 0 else {})       # log ratio -> ratio
    for i, a in enumerate(others):
        for b in others[i + 1:]:
            if a.size.get(axis) != b.size.get(axis):
                ratio = _meeting(a, b, axis)
                meetings[math.log(ratio)] = ratio
    step = math.log(2) / 8
    for other in others:
        slope = e_r - float(other.size.get(axis))

        def gap(s):
            return log_value(uses, s) - log_value(other, s)
        if e_r == 0:            # L constant along the axis: one meeting in closed form, if the slopes differ
            if slope != 0:
                meetings[-gap(0.0) / slope] = math.exp(-gap(0.0) / slope)
            continue
        grid = np.append(np.arange(0.0, settled, step), settled)
        values = [gap(s) for s in grid]
        if slope != 0 and (beyond := settled - values[-1] / slope) > settled:      # L settled: one closed-form meeting
            meetings[beyond] = math.exp(beyond)
        for (s0, g0), (s1, g1) in zip(zip(grid, values), zip(grid[1:], values[1:])):
            if g0 == 0:
                meetings[float(s0)] = math.exp(s0)
            elif g0 * g1 < 0:
                for _ in range(60):
                    mid = (s0 + s1) / 2
                    s0, s1 = (mid, s1) if gap(mid) * g0 > 0 else (s0, mid)
                meetings[float((s0 + s1) / 2)] = math.exp((s0 + s1) / 2)
    points = sorted(m for m in meetings if m >= 0)
    mids = [(a + b) / 2 for a, b in zip(points, points[1:])] + [points[-1] + 1]
    mins = [_ONE_TERM if e_r < 0 and s > settled else min(terms, key=lambda term: log_value(term, s)) for s in mids]
    holds = [term is not _ONE_TERM and Fraction(term.size.get(axis)) == derived for term in mins]

    def crossing(i, side):      # at points[i], between the min terms of intervals i - 1 and i
        before, after = mins[i - 1], mins[i]
        other = Fraction((after if side == "below" else before).size.get(axis))
        c = RankCrossing(axis, side, derived, other, meetings[points[i]], (before, after))
        return c, lift(points[i]) if uses in c.counts and _ONE_TERM not in c.counts else 1.0  # boundary: float — the crossing's lift constant (R = 1: unlifted)
    if not any(holds):          # the lift moved the base's min off the derived term: it holds nowhere
        counts = tuple(dict.fromkeys((mins[0], uses)))
        return ((RankCrossing(axis, "below", derived, Fraction(mins[0].size.get(axis)), 1.0, counts), lift(0.0)),)  # boundary: float — base crossing's ratio and constant
    out = []
    first = holds.index(True)
    end = next((i for i in range(first, len(holds)) if not holds[i]), None)
    if end is not None:
        out.append(crossing(end, "below"))
    start = len(holds) - 1 - holds[::-1].index(True)
    while start > 0 and holds[start - 1]:
        start -= 1
    if start > 0:
        out.append(crossing(start, "above"))
    return tuple(out)


@functools.lru_cache(maxsize=1 << 14)       # ~50 `_lifted_crossings` grids of R (<= 321 values at e_r = 1)
def lag_bounds(transform: Transform, uses: float) -> tuple[float, float] | None:  # boundary: float — numeric lag lift
    """(min(1, inf_t L_t), sup_t L_t) of the partial lag counts L_t = sum_k a_k(t)^2 / a_0(1)^2 at ``uses`` directions
    per lag (`LAG_LIFT`), every step t until L_t is within 1e-9 of the stationary L (`lag_count`), which they include;
    None where the response is not derived."""
    stationary = lag_count(transform, uses)
    if stationary is None:
        return None
    first, low, high, t = transform.lag_response(1, uses)[0] ** 2, 1.0, stationary, 1
    while True:
        partial = float(np.sum(transform.lag_response(t, uses) ** 2) / first)
        low, high = min(low, partial), max(high, partial)
        if abs(partial - stationary) <= 1e-9 * stationary:
            return low, high
        t += 1


@functools.lru_cache(maxsize=1 << 14)       # as `lag_bounds`, which reads it at each R
def lag_count(transform: Transform, uses: float) -> float | None:  # boundary: float — numeric lag lift
    """The stationary L = sum_k a_k^2 / a_0(1)^2 (`LAG_LIFT`) of ``transform``'s `lag_response` at ``uses`` directions
    per lag (refused where it is not summable); None where the response is not derived."""
    first = transform.lag_response(1, uses)
    if first is None:
        return None

    def at(t):
        return float(np.sum(transform.lag_response(t, uses) ** 2) / first[0] ** 2)
    t, count = 64, at(64)
    while t < 1 << 20:
        t *= 2
        longer = at(t)
        if abs(longer - count) <= 1e-9 * longer:
            return longer
        count = longer
    raise DerivationError(f"transform {transform.name}: its lag response is not summable (no stationary lag count)")


def master_schedule_tail(fmt: Format, weight_rms: float, peak_ratio: float, law: StepLaw, level: float,
                         shape: Callable[[float], float], points: int = 100_000) -> float:
    """The final fraction T of the run in which at least ``level`` of the entries stall: shape(tau) * peak_ratio <=
    `stall_ratio` on all of (1 - T, 1], for a schedule shape on [0, 1] equal to 1 at peak. Scanned on ``points`` cells,
    the boundary bisected (shape continuous there); a stretch that rises back inside one cell is not seen."""
    limit = stall_ratio(fmt, weight_rms, law, level)

    def stalls(tau: float) -> bool:
        return shape(tau) * peak_ratio <= limit

    if not stalls(1.0):
        return 0.0
    k = next((k for k in range(points - 1, -1, -1) if not stalls(k / points)), None)
    if k is None:
        return 1.0
    lo, hi = k / points, (k + 1) / points
    while hi - lo > 1e-12:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if stalls(mid) else (mid, hi)
    return 1.0 - hi
