"""Held-out false-positive rate through the hunt pipeline."""
import pytest

from experiments.fuzz import gate, understate

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_the_hunt_pipeline_has_a_false_positive_rate_below_the_ceiling_on_held_out_conformance_runs",
})

pytestmark = pytest.mark.usefixtures("one_thread")


def test_the_hunt_pipeline_has_a_false_positive_rate_below_the_ceiling_on_held_out_conformance_runs():
    """Screen, candidates, wide re-measurement and `judge_entry` at the candidate count the held-out runs produce
    (`understate.pipeline_rates`): at most `gate.admitted` runs have a confirmed candidate (each a false positive)."""
    rates = understate.pipeline_rates()
    assert rates["runs"][0] <= gate.admitted(rates["runs"][1]), rates
