"""Held-out false-positive rates on the confirmation window, and under- and over-statements planted there."""
import dataclasses
import math

import numpy as np
import pytest

from experiments.fuzz import gate, understate
from experiments.fuzz.understate import CONFIRMATION
from tensor_engine import validate

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({"test_held_out_false_positive_rates_are_below_the_ceiling_and_planted_mis_statements_fire"})

pytestmark = pytest.mark.usefixtures("one_thread")


def raised(s: gate.SlopeStat, by: float) -> gate.SlopeStat:
    """``s`` with its slope raised by ``by`` (lowered if negative): a mis-statement of ``by`` planted in it."""
    power = validate._POWER.get(s.quantity, 1)
    return dataclasses.replace(s, values=tuple(tuple(v * math.exp(power * by * x) for v, x in zip(seed, s.x))
                                               for seed in s.values))


def planted(stats, i, by):
    """The run's verdict on its quantity ``i`` once ``by`` is planted in it."""
    return CONFIRMATION.judge([raised(s, by) if j == i else s for j, s in enumerate(stats)])[i].verdict


def test_held_out_false_positive_rates_are_below_the_ceiling_and_planted_mis_statements_fire():
    """The held-out null runs at fresh seeds (`gate.HELD_OUT`) fire each side at most `gate.admitted` times (a pass at
    that rate, not a calibration claim). In each run the most precise point prediction that did not fire under, raised
    by twice the band, fires under; on a quantity crossovers lower (`SlopeStat.shift`), moved twice the band past either
    end of their range at every look, it fires over and under, so the derived range keeps both sides tested."""
    rates = understate.held_out_rates(CONFIRMATION, understate.CONFIRM_SPAN)
    fired = {n: [str(v) for v in CONFIRMATION.judge(s) if v.verdict in ("under", "over")]
             for n, s in rates["stats"].items()}
    for side in ("under", "over"):
        assert rates[side]["runs"][0] <= gate.admitted(rates[side]["runs"][1]), (side, rates[side], fired)
    assert not rates["left_out"], rates["left_out"]
    lowered = 0
    for name, stats in rates["stats"].items():
        verdicts = CONFIRMATION.judge(stats)
        points = [i for i, (s, v) in enumerate(zip(stats, verdicts))
                  if s.reason is None and s.side is None and s.shift == (0.0, 0.0) and v.verdict != "under"]
        i = min(points, key=lambda i: verdicts[i].half_width)
        assert planted(stats, i, 2 * CONFIRMATION.tolerance) == "under", (name, stats[i].key, verdicts[i])
        shifted = [i for i, (s, v) in enumerate(zip(stats, verdicts)) if s.reason is None and s.side is None
                   and -math.inf < s.shift[0] < 0 == s.shift[1] and v.verdict == "agree"]
        if not shifted:
            continue
        lowered += 1
        i = min(shifted, key=lambda i: verdicts[i].half_width)
        means = [float(np.mean(x)) for _, x, _ in gate._looks(stats[i], CONFIRMATION.looks)]
        low, high = stats[i].shift
        assert planted(stats, i, low - 2 * CONFIRMATION.over_tolerance - max(means)) == "over", (name, stats[i].key)
        assert planted(stats, i, high + 2 * CONFIRMATION.tolerance - min(means)) == "under", (name, stats[i].key)
    assert lowered, "no held-out run has an agreeing quantity its crossovers lower"
