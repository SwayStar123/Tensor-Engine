"""`TE_REQUIRE_LEAN=1` turns a missing `lake` into an aborted run; the summary always counts the Lean skips."""
import pytest

pytest_plugins = ["pytester"]

CASES = """
import pytest
from tests.lean_runner import LEAN_SKIP_REASON

@pytest.mark.skipif(True, reason=LEAN_SKIP_REASON)
def test_needs_lean():
    pass

def test_does_not():
    pass
"""


@pytest.fixture
def no_lake(pytester):
    pytester.makeconftest("""
import pytest
import tests.conftest as suite

suite.LAKE = None


def pytest_collection_modifyitems(items):
    for item in items:
        if any(m.kwargs.get("reason") == suite.LEAN_SKIP_REASON for m in item.iter_markers("skipif")):
            item.add_marker(pytest.mark.lean)

pytest_collection_finish = suite.pytest_collection_finish
pytest_terminal_summary = suite.pytest_terminal_summary

def pytest_configure(config):
    config.addinivalue_line("markers", "lean: runs lake")
""")
    pytester.makepyfile(CASES)
    return pytester


def test_a_missing_lake_aborts_the_run_when_lean_is_required(no_lake, monkeypatch):
    monkeypatch.setenv("TE_REQUIRE_LEAN", "1")
    result = no_lake.runpytest()
    assert "TE_REQUIRE_LEAN=1 but `lake` is not on PATH" in result.stderr.str()
    assert result.ret == pytest.ExitCode.USAGE_ERROR


def test_deselecting_the_lean_tests_runs_the_rest_when_lean_is_required(no_lake, monkeypatch):
    monkeypatch.setenv("TE_REQUIRE_LEAN", "1")
    result = no_lake.runpytest("-m", "not lean")
    result.assert_outcomes(passed=1, deselected=1)
    result.stdout.fnmatch_lines(["lean skips: 0"])


@pytest.mark.parametrize("value", [None, "0"])
def test_a_missing_lake_skips_and_the_summary_counts_the_skips(no_lake, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("TE_REQUIRE_LEAN", raising=False)
    else:
        monkeypatch.setenv("TE_REQUIRE_LEAN", value)
    result = no_lake.runpytest()
    result.assert_outcomes(passed=1, skipped=1)
    result.stdout.fnmatch_lines(["lean skips: 1"])


@pytest.mark.parametrize("value", ["", "true", "2"])
def test_any_other_value_is_an_error(no_lake, monkeypatch, value):
    monkeypatch.setenv("TE_REQUIRE_LEAN", value)
    result = no_lake.runpytest()
    assert f"TE_REQUIRE_LEAN must be unset, 0 or 1, not {value!r}" in result.stderr.str()
    assert result.ret == pytest.ExitCode.USAGE_ERROR
