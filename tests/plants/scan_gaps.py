"""The O17(d) scan gaps (`tests/scan_gaps.py`): master's grid search and cell scan are the faults, the new
`_lifted_crossings` and `schedule_tail` the clean cases."""
from __future__ import annotations

from fractions import Fraction
from unittest import mock

from tensor_engine.calculus import _lifted_crossings
from tensor_engine.formats import E4M3
from tensor_engine.precision import stagnation
from tests import scan_gaps
from tests.plants import Plant


def _crossings() -> dict[str, float]:
    crossings = _lifted_crossings.__wrapped__("width", Fraction(1), scan_gaps.DOUBLE, scan_gaps.Lifted(), 1)
    return {c.holds: c.ratio for c, _ in crossings}


def _tail() -> float:
    """At a stall limit of 0.5 (peak ratio 1)."""
    with mock.patch.object(stagnation, "stall_ratio", lambda *args: 0.5):
        return stagnation.schedule_tail(E4M3, 1, 1, stagnation.StepLaw.GAUSSIAN, 0.5, scan_gaps.BUMP_PIECES)


PLANTS = {
    "tests.scan_gaps:check_both_meetings": Plant(lambda: scan_gaps.check_both_meetings(scan_gaps.grid_crossings()),
                                                 lambda: scan_gaps.check_both_meetings(_crossings())),
    "tests.scan_gaps:check_the_bump": Plant(lambda: scan_gaps.check_the_bump(scan_gaps.scanned_tail(0.5)),
                                            lambda: scan_gaps.check_the_bump(_tail())),
}
