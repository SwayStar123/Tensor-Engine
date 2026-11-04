"""`--shard I/N` splits the real suite into disjoint, complete shards of whole files."""
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from itertools import chain
from types import SimpleNamespace

import pytest
from xdist.remote import Producer
from xdist.scheduler import LoadFileScheduling

import tests.conftest
from tests.conftest import (HEAVY, HEAVY_SCOPE, ROOT, SHARED_BUILD, SHARED_BUILD_UNIT, FileTimes, assign_shards,
                            file_weights, merged_times, pytest_xdist_make_scheduler, scope_of, select_shard, shard_units,
                            suite_files)


class Collector:
    def pytest_collection_finish(self, session):
        self.config = session.config
        self.items = list(session.items)


@pytest.fixture(scope="module")
def collect():
    """`collect(*args, shard=(index, count))`: the node ids of a real collection. A selection is collected once; its
    shards apply the conftest's `select_shard` to the collected items under the shard option, as the collection hook
    does. `test_the_shard_option_collects_what_select_shard_selects` runs the real `--shard` command line."""
    collected = {}
    patch = pytest.MonkeyPatch()
    patch.delenv("PYTEST_ADDOPTS", raising=False)     # a user's addopts must not start a nested xdist run

    def run(*args, shard=None):
        if args not in collected:
            collector = Collector()
            assert pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "-p", "no:xdist", *args],
                               plugins=[collector]) == 0
            collected[args] = collector
        collector = collected[args]
        if shard is None:
            return [item.nodeid for item in collector.items]
        items = list(collector.items)
        collector.config.option.shard = "{}/{}".format(*shard)
        select_shard(collector.config, items)
        return [item.nodeid for item in items]
    yield run
    patch.undo()


def sharded_collection(*args, shard):
    """The nodeids of a collection by the real command line, one process."""
    collector = Collector()
    assert pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "-p", "no:xdist", *args, "--shard",
                        "{}/{}".format(*shard)], plugins=[collector]) == 0
    return [item.nodeid for item in collector.items]


def files_of(nodeids):
    return {nodeid.split("::", 1)[0] for nodeid in nodeids}


def test_the_shard_option_collects_what_select_shard_selects(collect):
    assert sharded_collection("-m", "not slow", shard=(2, 3)) == collect("-m", "not slow", shard=(2, 3))


@pytest.mark.parametrize("count, selection", [(1, []), (3, []), (3, ["-m", "not slow"]), (3, ["-k", "limit"])])
def test_shards_partition_the_collection_into_whole_files(collect, count, selection):
    full = collect(*selection)
    shards = [collect(*selection, shard=(index, count)) for index in range(1, count + 1)]
    assert sorted(chain.from_iterable(shards)) == sorted(full)
    shard_files = [files_of(shard) for shard in shards]
    assert sum(map(len, shard_files)) == len(files_of(full))
    assert all(shard_files)


def test_the_shared_build_files_exist_and_are_one_unit_with_their_total_weight():
    assert SHARED_BUILD
    assert SHARED_BUILD <= set(suite_files())
    weights = {"a": 5.0, **{file: 2.0 for file in SHARED_BUILD}}
    assert shard_units(weights) == {"a": 5.0, SHARED_BUILD_UNIT: 2.0 * len(SHARED_BUILD)}


@pytest.mark.parametrize("count", [2, 3, 4, 7])
def test_the_shared_build_files_share_one_shard(collect, count):
    where = {}
    for index in range(1, count + 1):
        for file in files_of(collect(shard=(index, count))) & SHARED_BUILD:
            where[file] = index
    assert set(where) == SHARED_BUILD
    assert len(set(where.values())) == 1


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


class FakeNode:
    def __init__(self):
        self.sent = []
        self.shutting_down = False
        self.gateway = SimpleNamespace(id="gw0")

    def send_runtest_some(self, indices):
        self.sent.append(list(indices))

    def shutdown(self):
        self.shutting_down = True


@pytest.mark.parametrize("reorder", [True, False])
def test_scopes_go_out_longest_first_whatever_the_collection_order_or_test_counts(tmp_path, monkeypatch, reorder):
    table = tmp_path / "file_times.json"
    table.write_text(json.dumps({"tests/x.py": 60.0, "tests/y.py": 10.0, "tests/h1.py": 30.0, "tests/h2.py": 40.0}))
    monkeypatch.setattr(tests.conftest, "FILE_TIMES", table)
    monkeypatch.setattr(tests.conftest, "HEAVY", frozenset({"tests/h1.py", "tests/h2.py"}))
    # the heavy scope (70 s) has the fewest tests and is collected last; z.py is missing from the table (median, 35 s)
    counts = (("x", 5), ("z", 4), ("y", 3), ("h1", 1), ("h2", 1))
    collection = [f"tests/{file}.py::test_{index}" for file, count in counts for index in range(count)]
    config = SimpleNamespace(getvalue={"dist": "loadfile", "tx": ["popen"]}.get,
                             option=SimpleNamespace(loadscopereorder=reorder))
    scheduler = pytest_xdist_make_scheduler(config, Producer("test"))
    node = FakeNode()
    scheduler.add_node(node)
    scheduler.add_node_collection(node, collection)
    scheduler.schedule()
    done = 0
    while done < len(node.sent):        # one node: finishing a unit asks for the next one in order
        for index in node.sent[done]:
            scheduler.mark_test_complete(node, index)
        done += 1
    assert [sorted({scope_of(collection[index]) for index in indices}) for indices in node.sent] == [
        [HEAVY_SCOPE], ["tests/x.py"], ["tests/z.py"], ["tests/y.py"]]
    assert sorted(len(indices) for indices in node.sent) == [2, 3, 4, 5]


CRASHING_SUITE = {
    "test_h1.py": "import os\n\ndef test_first():\n    pass\n\ndef test_crash():\n    os._exit(1)\n\n"
                  "def test_after_in_same_file():\n    pass\n",
    "test_h2.py": "def test_in_other_heavy_file():\n    pass\n",
    "test_l.py": "def test_light():\n    pass\n",
}
XDIST_DRIVER = """
import os, sys
from pathlib import Path
import pytest
import tests.conftest as conftest
conftest.HEAVY = frozenset({"t/test_h1.py", "t/test_h2.py"})
conftest.FILE_TIMES = Path(os.environ["FILE_TIMES"])
sys.exit(pytest.main(sys.argv[1:]))
"""


@pytest.fixture
def xdist_run(tmp_path):
    """Runs a suite of `files` (name -> source) under `-n 2 --dist loadfile` with two heavy files; (exit code, junit
    outcomes by test name, file_times table, output)."""
    table = tmp_path / "file_times.json"
    table.write_text(json.dumps({"tests/other.py": 7.0}))

    def run(files, *args):
        suite = tmp_path / "t"
        suite.mkdir(exist_ok=True)
        for name, source in files.items():
            (suite / name).write_text(source)
        junit = tmp_path / "junit.xml"
        env = {**os.environ, "FILE_TIMES": str(table), "PYTHONPATH": str(ROOT), "PYTEST_ADDOPTS": ""}
        done = subprocess.run([sys.executable, "-c", XDIST_DRIVER, str(suite), "--rootdir", str(tmp_path), "-p",
                               "tests.conftest", "-p", "no:cacheprovider", "--import-mode=importlib", "-n", "2",
                               "--dist", "loadfile", f"--junitxml={junit}", *args],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
        assert junit.exists(), done.stdout + done.stderr
        outcomes = {}
        for case in ET.parse(junit).getroot().iter("testcase"):
            bad = case.find("failure") is not None or case.find("error") is not None
            outcomes.setdefault(case.get("name"), []).append("failed" if bad else "passed")
        return done.returncode, outcomes, json.loads(table.read_text()), done.stdout + done.stderr
    return run


def test_a_crashed_test_fails_once_and_the_rest_of_its_scope_still_runs(xdist_run):
    code, outcomes, _, out = xdist_run(CRASHING_SUITE)
    assert code == pytest.ExitCode.TESTS_FAILED, out
    assert outcomes == {"test_first": ["passed"], "test_crash": ["failed"], "test_after_in_same_file": ["passed"],
                        "test_in_other_heavy_file": ["passed"], "test_light": ["passed"]}


def test_the_table_is_written_from_an_xdist_run_when_every_collected_test_reported(xdist_run):
    passing = {name: source for name, source in CRASHING_SUITE.items() if name != "test_h1.py"}
    code, _, table, out = xdist_run(passing, "--write-file-times")
    assert code == pytest.ExitCode.OK, out
    assert set(table) == {"tests/other.py", "t/test_h2.py", "t/test_l.py"}


DROPS_A_TEST = (
    "def pytest_runtest_protocol(item, nextitem):\n"
    "    if item.name == 'test_dropped':     # finishes without a report, as a scheduler losing a queued test would\n"
    "        item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)\n"
    "        item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)\n"
    "        return True\n")


def test_a_crashed_worker_and_a_lost_test_both_refuse_the_write(xdist_run):
    suite = {**CRASHING_SUITE, "conftest.py": DROPS_A_TEST,
             "test_l.py": CRASHING_SUITE["test_l.py"] + "\ndef test_dropped():\n    pass\n"}
    code, _, table, out = xdist_run(suite, "--write-file-times")
    assert code == pytest.ExitCode.TESTS_FAILED, out
    assert table == {"tests/other.py": 7.0}
    assert "unexpected failures ['t/test_h1.py::test_crash (???)']" in out
    assert "no report for collected tests ['t/test_l.py::test_dropped']" in out


def test_no_report_for_a_collected_test_refuses_the_write():
    plugin = FileTimes([])
    plugin.pytest_xdist_node_collection_finished(None, ["a.py::test_1", "a.py::test_2"])
    plugin.pytest_runtest_logreport(SimpleNamespace(nodeid="a.py::test_1", duration=1.0, failed=False, when="call"))
    assert plugin.refusal(pytest.ExitCode.OK) == "no report for collected tests ['a.py::test_2']"
    plugin.pytest_runtest_logreport(SimpleNamespace(nodeid="a.py::test_2", duration=1.0, failed=False, when="call"))
    plugin.pytest_runtest_logreport(SimpleNamespace(nodeid="b.py::test_3", duration=1.0, failed=False, when="call"))
    assert plugin.refusal(pytest.ExitCode.OK) == "reports for tests that were not collected ['b.py::test_3']"


FIXTURE_TESTS = "def test_ok():\n    pass\n\ndef test_bad():\n    assert False\n\ndef test_worse():\n    assert False\n"


@pytest.fixture
def times_run(tmp_path, monkeypatch, capsys):
    """Runs a file (by default one pass, two failures) with the table in `tmp_path`; (exit code, table, output)."""
    table = tmp_path / "file_times.json"
    table.write_text(json.dumps({"tests/other.py": 7.0}))
    monkeypatch.setattr(tests.conftest, "FILE_TIMES", table)
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)

    def run(*args, source=FIXTURE_TESTS, plugins=()):
        (tmp_path / "test_fixture.py").write_text(source)
        sys.modules.pop("test_fixture", None)       # an earlier run's module of the same name
        code = pytest.main([str(tmp_path / "test_fixture.py"), "--rootdir", str(tmp_path), "-p", "tests.conftest",
                            "-p", "no:cacheprovider", "-p", "no:xdist", "--import-mode=importlib", *args],
                           plugins=plugins)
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


def test_write_file_times_refuses_reduced_replicas(times_run):
    code, table, out = times_run("--write-file-times", "--replicas", "reduced")
    assert code == pytest.ExitCode.USAGE_ERROR
    assert "--write-file-times needs a complete run, not --replicas reduced" in out
    assert table == {"tests/other.py": 7.0}


def test_expect_failure_without_write_file_times_is_a_usage_error(times_run):
    code, table, out = times_run("--expect-failure", "test_fixture.py::test_bad")
    assert code == pytest.ExitCode.USAGE_ERROR
    assert "--expect-failure needs --write-file-times" in out
    assert table == {"tests/other.py": 7.0}


class DropsTestWorse:
    """Skips a test without any report, as a scheduler that loses queued tests would."""

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_protocol(self, item):
        return item.name == "test_worse" or None


def test_a_test_that_never_reported_refuses_the_write(times_run):
    _, table, out = times_run("--write-file-times", "--expect-failure", "test_fixture.py::test_bad",
                              plugins=[DropsTestWorse()])
    assert table == {"tests/other.py": 7.0}
    assert "no report for collected tests ['test_fixture.py::test_worse']" in out


FAILS_OUTSIDE_THE_CALL = {
    "setup": "import pytest\n\n@pytest.fixture\ndef boom():\n    raise RuntimeError\n\n"
             "def test_bad(boom):\n    pass\n",
    "teardown": "import pytest\n\n@pytest.fixture\ndef boom():\n    yield\n    raise RuntimeError\n\n"
                "def test_bad(boom):\n    assert False\n",
}


@pytest.mark.parametrize("phase", sorted(FAILS_OUTSIDE_THE_CALL))
def test_an_error_outside_the_call_of_the_expected_test_refuses_the_write(times_run, phase):
    _, table, out = times_run("--write-file-times", "--expect-failure", "test_fixture.py::test_bad",
                              source=FAILS_OUTSIDE_THE_CALL[phase])
    assert table == {"tests/other.py": 7.0}
    assert f"unexpected failures ['test_fixture.py::test_bad ({phase})']" in out


def test_the_shared_build_files_go_out_after_every_other_scope_longest_first_among_them(tmp_path, monkeypatch):
    """The background build (`tests.prebuild`) overlaps the other scopes: the files that read it start last."""
    table = tmp_path / "file_times.json"
    table.write_text(json.dumps({"tests/a.py": 10.0, "tests/s1.py": 90.0, "tests/s2.py": 50.0, "tests/b.py": 20.0}))
    monkeypatch.setattr(tests.conftest, "FILE_TIMES", table)
    monkeypatch.setattr(tests.conftest, "SHARED_BUILD", frozenset({"tests/s1.py", "tests/s2.py"}))
    collection = [f"tests/{file}.py::test_{index}" for file in ("s2", "a", "s1", "b") for index in range(2)]
    config = SimpleNamespace(getvalue={"dist": "loadfile", "tx": ["popen"]}.get,
                             option=SimpleNamespace(loadscopereorder=True))
    scheduler = pytest_xdist_make_scheduler(config, Producer("test"))
    node = FakeNode()
    scheduler.add_node(node)
    scheduler.add_node_collection(node, collection)
    scheduler.schedule()
    done = 0
    while done < len(node.sent):
        for index in node.sent[done]:
            scheduler.mark_test_complete(node, index)
        done += 1
    assert [sorted({scope_of(collection[index]) for index in indices}) for indices in node.sent] == [
        ["tests/b.py"], ["tests/a.py"], ["tests/s1.py"], ["tests/s2.py"]]
