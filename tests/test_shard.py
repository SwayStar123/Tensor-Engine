"""`--shard I/N` splits the real suite into disjoint, complete shards of whole files."""
import json
from itertools import chain
from types import SimpleNamespace

import pytest
from xdist.remote import Producer
from xdist.scheduler import LoadFileScheduling

import tests.conftest
from tests.conftest import (HEAVY, HEAVY_SCOPE, assign_shards, file_weights, merged_times,
                            pytest_xdist_make_scheduler, scope_of)


class Collector:
    def __init__(self):
        self.nodeids = []

    def pytest_collection_finish(self, session):
        self.nodeids = [item.nodeid for item in session.items]


@pytest.fixture
def collect(monkeypatch):
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)     # a user's addopts must not start a nested xdist run

    def run(*args):
        collector = Collector()
        assert pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "-p", "no:xdist", *args],
                           plugins=[collector]) == 0
        return collector.nodeids
    return run


def files_of(nodeids):
    return {nodeid.split("::", 1)[0] for nodeid in nodeids}


@pytest.mark.parametrize("count, selection", [(1, []), (3, []), (3, ["-m", "not slow"]), (3, ["-k", "limit"])])
def test_shards_partition_the_collection_into_whole_files(collect, count, selection):
    full = collect(*selection)
    shards = [collect(*selection, "--shard", f"{index}/{count}") for index in range(1, count + 1)]
    assert sorted(chain.from_iterable(shards)) == sorted(full)
    shard_files = [files_of(shard) for shard in shards]
    assert sum(map(len, shard_files)) == len(files_of(full))
    assert all(shard_files)


def test_balancing_is_longest_processing_time_with_path_tie_break():
    weights = {"a": 5, "b": 4, "c": 3, "d": 3, "e": 1}
    assert assign_shards(weights, 2) == {"a": 0, "b": 1, "c": 1, "d": 0, "e": 1}
    assert assign_shards({"x": 2, "y": 2, "z": 2}, 2) == {"x": 0, "y": 1, "z": 0}


def test_a_missing_file_weighs_the_median_and_a_stale_entry_is_ignored():
    assert file_weights({"a": 10, "b": 2, "gone": 1000}, ["a", "b", "c"]) == {"a": 10, "b": 2, "c": 6}
    assert file_weights({}, ["a", "b"]) == {"a": 1.0, "b": 1.0}


def test_a_file_missing_from_the_table_is_still_assigned_a_shard_at_the_median_weight():
    weights = file_weights({"a": 10, "b": 2}, ["a", "b", "c"])
    assert weights["c"] == 6
    assert assign_shards(weights, 2) == {"a": 0, "c": 1, "b": 1}


def test_the_file_times_table_keeps_the_files_that_did_not_run():
    table = {"tests/test_a.py": 10.0, "tests/test_b.py": 2.0}
    assert merged_times(table, {"tests/test_c.py": 3.04, "tests/test_a.py": 1.26}) == {
        "tests/test_a.py": 1.3, "tests/test_b.py": 2.0, "tests/test_c.py": 3.0}
    assert list(merged_times(table, {"tests/test_0.py": 1.0})) == [
        "tests/test_0.py", "tests/test_a.py", "tests/test_b.py"]


def test_heavy_files_share_one_scope_and_every_other_file_keeps_its_own():
    config = SimpleNamespace(getvalue={"dist": "loadfile", "tx": ["popen"]}.get)
    scheduler = pytest_xdist_make_scheduler(config, Producer("test"))
    assert isinstance(scheduler, LoadFileScheduling)
    heavy = sorted(HEAVY)
    assert {scheduler._split_scope(f"{file}::test_a") for file in heavy} == {HEAVY_SCOPE}
    assert scheduler._split_scope(f"{heavy[0]}::TestA::test_b[x]") == HEAVY_SCOPE
    assert scheduler._split_scope("tests/test_shard.py::test_a") == "tests/test_shard.py"
    assert scope_of("tests/test_shard.py::test_a") == "tests/test_shard.py"


def test_the_default_scheduler_is_kept_for_the_other_distribution_modes():
    for dist in ("load", "loadscope", "each"):
        assert pytest_xdist_make_scheduler(SimpleNamespace(getvalue={"dist": dist}.get), None) is None


def test_the_heavy_scope_is_collected_first(collect):
    nodeids = collect()
    heavy = [nodeid.split("::", 1)[0] in HEAVY for nodeid in nodeids]
    assert any(heavy) and heavy == sorted(heavy, reverse=True)
    assert files_of(nodeid for nodeid, is_heavy in zip(nodeids, heavy) if is_heavy) == HEAVY


FIXTURE_TESTS = "def test_ok():\n    pass\n\ndef test_bad():\n    assert False\n\ndef test_worse():\n    assert False\n"


@pytest.fixture
def times_run(tmp_path, monkeypatch, capsys):
    """Runs a three-test file (one pass, two failures) with the table in `tmp_path`; (exit code, table, output)."""
    table = tmp_path / "file_times.json"
    table.write_text(json.dumps({"tests/other.py": 7.0}))
    monkeypatch.setattr(tests.conftest, "FILE_TIMES", table)
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    (tmp_path / "test_fixture.py").write_text(FIXTURE_TESTS)

    def run(*args):
        code = pytest.main([str(tmp_path / "test_fixture.py"), "--rootdir", str(tmp_path), "-p", "tests.conftest",
                            "-p", "no:cacheprovider", "-p", "no:xdist", "--import-mode=importlib", *args])
        captured = capsys.readouterr()
        return code, json.loads(table.read_text()), captured.out + captured.err
    return run


def test_the_table_is_written_when_the_failures_are_exactly_the_expected_ones(times_run):
    code, table, out = times_run("--write-file-times", "--expect-failure", "test_fixture.py::test_bad",
                                 "--expect-failure", "test_fixture.py::test_worse")
    assert code == pytest.ExitCode.TESTS_FAILED
    assert set(table) == {"tests/other.py", "test_fixture.py"}
    assert "expected failures: ['test_fixture.py::test_bad', 'test_fixture.py::test_worse']" in out


def test_an_unexpected_failure_refuses_the_write(times_run):
    _, table, out = times_run("--write-file-times", "--expect-failure", "test_fixture.py::test_bad")
    assert table == {"tests/other.py": 7.0}
    assert "unexpected failures ['test_fixture.py::test_worse']" in out


def test_an_expected_failure_that_passed_refuses_the_write(times_run):
    _, table, out = times_run("--write-file-times", "--expect-failure", "test_fixture.py::test_bad",
                              "--expect-failure", "test_fixture.py::test_worse", "--expect-failure",
                              "test_fixture.py::test_ok")
    assert table == {"tests/other.py": 7.0}
    assert "expected failures that did not fail ['test_fixture.py::test_ok']" in out


def test_a_failure_refuses_the_write_without_expectations(times_run):
    _, table, out = times_run("--write-file-times")
    assert table == {"tests/other.py": 7.0}
    assert "unexpected failures" in out


def test_expect_failure_without_write_file_times_is_a_usage_error(times_run):
    code, table, out = times_run("--expect-failure", "test_fixture.py::test_bad")
    assert code == pytest.ExitCode.USAGE_ERROR
    assert "--expect-failure needs --write-file-times" in out
    assert table == {"tests/other.py": 7.0}
