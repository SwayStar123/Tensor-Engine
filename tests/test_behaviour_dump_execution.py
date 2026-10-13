"""Execution behaviour dump, kept separate so loadfile distribution can run it concurrently."""
from tests.test_behaviour_dump import assert_behaviour_matches_golden


def test_execution_behaviour_matches_golden():
    assert_behaviour_matches_golden("execution")
