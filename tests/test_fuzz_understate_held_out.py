"""Held-out false-positive rates on the confirmation window, and a planted under-statement there."""
import dataclasses
import math

import pytest

from experiments.fuzz import gate, understate
from experiments.fuzz.understate import CONFIRMATION
from tensor_engine import validate

pytestmark = pytest.mark.usefixtures("one_thread")


def raised(s: gate.SlopeStat, by: float) -> gate.SlopeStat:
    """``s`` with its slope raised by ``by``: an under-statement of ``by`` planted in its measurement."""
    power = validate._POWER.get(s.quantity, 1)
    return dataclasses.replace(s, values=tuple(tuple(v * math.exp(power * by * x) for v, x in zip(seed, s.x))
                                               for seed in s.values))


def test_held_out_false_positive_rates_are_below_the_ceiling_and_a_planted_under_statement_fires():
    """The held-out null runs at fresh seeds fire each side at most `gate.admitted` times; raising the slope of each
    run's most precise point prediction by twice the band fires it ``under`` in every run."""
    rates = understate.held_out_rates(CONFIRMATION, understate.CONFIRM_SPAN)
    fired = {n: [str(v) for v in CONFIRMATION.judge(s) if v.verdict in ("under", "over")]
             for n, s in rates["stats"].items()}
    for side in ("under", "over"):
        assert rates[side]["runs"][0] <= gate.admitted(rates[side]["runs"][1]), (side, rates[side], fired)
    assert not rates["left_out"], rates["left_out"]
    for name, stats in rates["stats"].items():
        verdicts = CONFIRMATION.judge(stats)
        points = [i for i, s in enumerate(stats) if s.reason is None and s.side is None]
        assert points, name
        i = min(points, key=lambda i: verdicts[i].half_width)
        planted = [raised(s, 2 * CONFIRMATION.tolerance) if j == i else s for j, s in enumerate(stats)]
        assert CONFIRMATION.judge(planted)[i].verdict == "under", (name, stats[i].key, verdicts[i])
