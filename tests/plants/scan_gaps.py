"""The scan gaps of `tests/scan_gaps.py`: the earlier grid search and cell scan are the faults, the current
`_lifted_crossings` and `schedule_tail` the clean cases."""
from __future__ import annotations

from fractions import Fraction
from unittest import mock

from tensor_engine import lag_enclosure
from tensor_engine.calculus import _lifted_crossings
from tensor_engine.formats import E4M3, FP16
from tensor_engine.intervals import I
from tensor_engine.lag_enclosure import LagLift, odd_polynomial_energy
from tensor_engine.linear_filter import Filter
from tensor_engine.precision import stagnation
from tests import scan_gaps
from tests.plants import Plant


def _crossings() -> dict[str, float]:
    crossings = _lifted_crossings.__wrapped__("width", Fraction(1), scan_gaps.DOUBLE, scan_gaps.Lifted(), 1)
    return {c.holds: c.ratio for c, _ in crossings}


def _tail() -> I:
    """At a stall limit of 0.5 (peak ratio 1)."""
    with mock.patch.object(stagnation, "stall_ratio", lambda *args: 0.5):
        return stagnation.schedule_tail(E4M3, 1, 1, stagnation.StepLaw.GAUSSIAN, 0.5, scan_gaps.BUMP_PIECES)


def _trend_case(invert: bool) -> bool:
    lift = LagLift(Filter.ema(0.5), lambda u: odd_polynomial_energy((1.0, 1.0), 1, u))
    trend = lag_enclosure._trend
    with mock.patch.object(lag_enclosure, "_trend", lambda *args: -trend(*args) if invert else trend(*args)):
        ends = lag_enclosure._enclose.__wrapped__(lift, 0.5, 0.5)
    return scan_gaps.check_lift_two(ends, Fraction(1, 2), Fraction(1, 2))


def _plateau(predecessor: bool) -> bool:
    law = stagnation.StepLaw.CONSTANT
    peak = 2 ** -12 * (1 + 2 ** -52)
    arcs = (stagnation.SchedulePiece(0, 0.5, 1, 1),
            stagnation.SchedulePiece(0.5, 1, 1 - 2 ** -52, 1 - 2 ** -52))

    def tail():
        return stagnation.schedule_tail(FP16, 1, peak, law, 0.5, arcs)

    if not predecessor:
        return scan_gaps.check_constant_plateau(tail())
    with mock.patch.object(stagnation, "_constant_cutoff",
                           lambda fmt, weight, level: Fraction(stagnation.stall_ratio(fmt, weight, law, level))):
        return scan_gaps.check_constant_plateau(tail())


PLANTS = {
    "tests.scan_gaps:check_lift_two": Plant(lambda: _trend_case(True), lambda: _trend_case(False)),
    "tests.scan_gaps:check_constant_plateau": Plant(lambda: _plateau(True), lambda: _plateau(False)),
    "tests.scan_gaps:check_both_meetings": Plant(lambda: scan_gaps.check_both_meetings(scan_gaps.grid_crossings()),
                                                 lambda: scan_gaps.check_both_meetings(_crossings())),
    "tests.scan_gaps:check_the_bump": Plant(lambda: scan_gaps.check_the_bump(I.of(scan_gaps.scanned_tail(0.5))),
                                            lambda: scan_gaps.check_the_bump(_tail())),
}
