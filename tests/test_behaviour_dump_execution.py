"""Execution behaviour dump, kept separate so loadfile distribution can run it concurrently."""
from tests.test_behaviour_dump import assert_matches_golden
from tools import behaviour_dump



def test_execution_behaviour_matches_golden():
    [(path, dump)] = behaviour_dump.golden_files("execution").items()
    assert_matches_golden(path, dump)
