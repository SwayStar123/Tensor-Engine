"""Held-out false-positive rates on the confirmation window."""
import pytest

from experiments.fuzz import gate, understate
from experiments.fuzz.understate import CONFIRMATION

pytestmark = pytest.mark.usefixtures("one_thread")


def test_held_out_false_positive_rates_are_below_the_ceiling_at_fresh_seeds():
    rates = understate.held_out_rates(CONFIRMATION, understate.CONFIRM_SPAN)
    for side in ("under", "over"):
        assert rates[side]["runs"][0] <= gate.admitted(rates[side]["runs"][1]), (side, rates[side])
    assert not rates["left_out"], rates["left_out"]
