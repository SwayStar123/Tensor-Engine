"""Sharding by file or split unit, measurement tables and xdist scheduling."""
import json
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

import pytest
from xdist.remote import Producer
from xdist.scheduler import LoadFileScheduling

import tests.conftest
from tests.conftest import (CLASSES, FILE_TIMES, HEAVY_SCOPE, PEAK_RSS, ROOT, SHARD_PLAN, SHARES, SPLIT_SECONDS,
                            TIME_CLASS, TIME_CLASSES, FileTimes, assign_shards, class_seconds, file_weights,
                            merged_shards, merged_times, pytest_xdist_make_scheduler, reader_units, run_classes,
                            seconds_per_test, select_shard, shard_units, shard_weights, split_units, suite_files,
                            time_class)
from tests.prebuild import READERS, file_of, readers
from tests.test_prebuild import DECLARES


class Collector:
    def pytest_collection_finish(self, session):
        self.config, self.items = session.config, list(session.items)


@pytest.fixture(autouse=True, scope="module")
def no_addopts():
    """A user's PYTEST_ADDOPTS (xdist, say) must not reach the nested pytest runs of this module."""
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("PYTEST_ADDOPTS", raising=False)
        yield


def real_collection(*args):
    collector = Collector()
    assert pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "-p", "no:xdist", *args],
                       plugins=[collector]) == 0
    return collector


@pytest.fixture(scope="module")
def collect(no_addopts):
    """`collect(*args, shard=(index, count))`: a real collection's node ids (`collect.items(*args)`: its items), each
    selection collected once; a shard keeps those `select_shard` keeps of the whole collection's tests of the run's
    classes (`run_classes`; the hook runs before `-m` or `-k` deselect).
    `test_the_shard_option_collects_what_select_shard_selects` runs the real `--shard`."""
    collected = {}

    def collector(args):
        if args not in collected:
            collected[args] = real_collection(*args)
        return collected[args]

    def run(*args, shard=None):
        selected = [item.nodeid for item in collector(args).items]
        if shard is None:
            return selected
        config = collector(args).config
        classes = run_classes(config)
        items = [item for item in collector(()).items if time_class(item) in classes]
        config.option.shard = "{}/{}".format(*shard)
        select_shard(config, items)
        kept = {item.nodeid for item in items}
        return [nodeid for nodeid in selected if nodeid in kept]
    run.items = lambda *args: list(collector(args).items)
    yield run
    collected.clear()


def files_of(nodeids):
    return {nodeid.split("::", 1)[0] for nodeid in nodeids}


SELECTIONS = [[], ["-m", "not slow"], ["-m", "not slow and not lean"], ["-k", "limit"]]


@pytest.mark.parametrize("selection", SELECTIONS[:3])
def test_the_shard_option_collects_what_select_shard_selects(collect, selection):
    """The same tests; the order differs where a split file's slow tests are in another shard (slow files go first)."""
    real = real_collection(*selection, "--shard", "2/3")
    assert sorted(item.nodeid for item in real.items) == sorted(collect(*selection, shard=(2, 3)))


@pytest.mark.parametrize("count, selection", [(1, SELECTIONS[0]), *((3, selection) for selection in SELECTIONS)])
def test_shards_partition_the_collection_and_split_only_long_files(collect, count, selection):
    full = collect(*selection)
    shards = [collect(*selection, shard=(index, count)) for index in range(1, count + 1)]
    assert sorted(chain.from_iterable(shards)) == sorted(full)
    weights = file_weights(json.loads(FILE_TIMES.read_text()), suite_files())
    spread = {file for file in files_of(full) if sum(file in files_of(shard) for shard in shards) > 1}
    assert all(weights[file] > SPLIT_SECONDS for file in spread), spread
    if count == 3 and not selection:
        assert spread, "no long file was spread over the shards"


def test_the_readers_of_builds_read_together_are_one_unit_with_their_total_weight():
    unit_of = reader_units({"b1": ["t/a.py::x", "t/b.py::y"], "b3": ["t/b.py::z", "t/c.py::w"], "b2": ["t/d.py::v"]},
                           {})
    assert unit_of == {"t/a.py": "shared build b3", "t/b.py": "shared build b3", "t/c.py": "shared build b3",
                       "t/d.py": "shared build b2"}
    weights = {"t/a.py": 1.0, "t/b.py": 2.0, "t/c.py": 3.0, "t/d.py": 4.0, "t/e.py": 5.0}
    assert shard_units(weights, unit_of) == {"shared build b3": 6.0, "shared build b2": 4.0, "t/e.py": 5.0}


def test_the_readers_in_a_split_file_join_only_their_own_units():
    """The units holding readers join the build; the file's other units stay free."""
    split = {"t/a.py::r1": "t/a.py::r1", "t/a.py::r2": "t/a.py", "t/a.py::x": "t/a.py::x"}
    assert reader_units({"b": ["t/a.py::r1", "t/a.py::r2", "t/c.py::w"]}, split) == {
        "t/a.py::r1": "shared build b", "t/a.py": "shared build b", "t/c.py": "shared build b"}


@pytest.mark.parametrize("count", [2, 3, 4, 7])
def test_the_real_readers_share_one_shard(collect, count):
    """The real suite's readers, found by their declaration (`rulecheck_corpus`)."""
    found = files_of(readers(collect.items())["rulecheck_corpus"])
    assert len(found) > 1 and found <= set(suite_files())
    where = {}
    for index in range(1, count + 1):
        for file in files_of(collect(shard=(index, count))) & found:
            where[file] = index
    assert set(where) == found
    assert len(set(where.values())) == 1


def test_a_test_weighs_its_row_else_what_the_file_leaves_else_the_median_row():
    times = {"f.py": {"fast": {"a": 6.0, "b": 2.0, "c": 1.0}, "slow": 40.0}}
    assert seconds_per_test(times, "f.py", ["f.py::a", "f.py::s1", "f.py::s2"], 50.0) == {
        "f.py::a": 6.0, "f.py::s1": 22.0, "f.py::s2": 22.0}     # the slow class's number, shared
    assert seconds_per_test(times, "f.py", ["f.py::a", "f.py::b", "f.py::c", "f.py::new"], 9.0)["f.py::new"] == 2.0
    assert seconds_per_test({}, "g.py", ["g.py::x", "g.py::y"], 8.0) == {"g.py::x": 4.0, "g.py::y": 4.0}


def test_a_long_file_peels_its_heaviest_pieces_until_the_rest_is_short():
    """Pieces: a ``shares`` group, a function with its parametrisations, a function above the threshold per test."""
    rows = {"heavy": 400.0, "group_a": 120.0, "group_b": 100.0, "f[1]": 90.0, "f[2]": 80.0, "g[1]": 200.0,
            "g[2]": 150.0, "light": 5.0}
    times = {"x.py": {"fast": rows}, "short.py": {"fast": 300.0}}
    nodeids = [f"{file}::{name}" for file in ("x.py", "short.py") for name in rows]
    shares = {"x.py::group_a": "('k',)", "x.py::group_b": "('k',)"}
    unit_of, seconds = split_units(times, file_weights(times, ["x.py", "short.py"]), nodeids, shares)
    assert unit_of == {"x.py::heavy": "x.py::heavy", "x.py::group_a": "x.py shares ('k',)",
                       "x.py::group_b": "x.py shares ('k',)", "x.py::g[1]": "x.py::g[1]",
                       "x.py::f[1]": "x.py::f", "x.py::f[2]": "x.py::f", "x.py::g[2]": "x.py", "x.py::light": "x.py"}
    assert seconds == {"x.py::heavy": 400.0, "x.py shares ('k',)": 220.0, "x.py::g[1]": 200.0, "x.py::f": 170.0,
                       "x.py": 155.0}
    assert split_units(times, {"x.py": 1145.0}, ["x.py::heavy"], {}) == ({"x.py::heavy": "x.py"}, {"x.py": 400.0})


def test_balancing_is_longest_processing_time_with_path_tie_break():
    weights = {"a": 5, "b": 4, "c": 3, "d": 3, "e": 1}
    assert assign_shards(weights, 2) == {"a": 0, "b": 1, "c": 1, "d": 0, "e": 1}
    assert assign_shards({"x": 2, "y": 2, "z": 2}, 2) == {"x": 0, "y": 1, "z": 0}


def test_unit_weights_and_shards_do_not_depend_on_the_order_of_the_files():
    """Each process (machine, xdist worker) orders the suite's file set by its own hash seed."""
    weights = {"r1": 0.1, "r2": 0.2, "r3": 0.3, "a": 0.6, "b": 0.6}
    unit_of = dict.fromkeys(("r1", "r2", "r3"), "shared build x")
    orders = [shard_units(dict(order), unit_of) for order in (weights.items(), reversed(weights.items()))]
    assert orders[0] == orders[1] == {"shared build x": 0.6, "a": 0.6, "b": 0.6}
    assert assign_shards(orders[0], 2) == assign_shards(orders[1], 2)
    # a file's classes are summed exactly too (`sum` rounds differently before and after Python 3.12)
    assert file_weights({"z": {"fast": .1, "slow": .2, "lean": .3}}, ["z"]) == {"z": 0.6}


def test_every_test_file_has_a_positive_recorded_weight():
    """Else `--shard` and `--dist loadfile` balance it at a guess: record its times (`--write-file-times`)."""
    times = json.loads(FILE_TIMES.read_text())
    unweighed = sorted(file for file in suite_files()
                       if not math.fsum(map(class_seconds, times.get(file, {}).values())) > 0)
    assert unweighed == [], f"no recorded weight: {unweighed}"


@pytest.mark.parametrize("markexpr, release, weights", [
    ("", False, {"only": 0.0, "mixed": 4.0, "plain": 2.0, "unrowed": 7.0}),
    ("", True, {"only": 900.0, "mixed": 904.0, "plain": 2.0, "unrowed": 7.0}),
    ("not slow and not lean", False, {"only": 0.0, "mixed": 0.0, "plain": 2.0, "unrowed": 2.0}),
    ("not slow", False, {"only": 0.0, "mixed": 4.0, "plain": 2.0, "unrowed": 7.0}),     # not a class selection
], ids=["train", "release", "fast-tier", "other-marker"])
def test_a_shard_weighs_the_classes_its_run_executes(markexpr, release, weights):
    """A file with no collected test of the run's classes weighs 0, a mixed one the classes its run executes, and one
    whose collected fast tests have no rows of them (``unrowed``: only a slow row) the unknown file's median."""
    config = SimpleNamespace(option=SimpleNamespace(markexpr=markexpr), getoption={"release": release}.__getitem__)
    times = {"only": {"release": 900.0}, "mixed": {"slow": 4.0, "release": 900.0}, "plain": {"fast": 2.0},
             "unrowed": {"slow": 7.0}}
    classes = run_classes(config)
    collected = {file for file, row in times.items() if set(row) & classes} | {"unrowed"}
    assert shard_weights(times, list(times), classes, collected) == weights


def test_a_missing_file_weighs_the_median_and_a_stale_entry_is_ignored():
    times = {"a": {"fast": 10}, "b": {"fast": 2}, "gone": {"fast": 1000}}
    assert file_weights(times, ["a", "b", "c"]) == {"a": 10, "b": 2, "c": 6}
    assert file_weights({}, ["a", "b"]) == {"a": 1.0, "b": 1.0}


def test_a_file_missing_from_the_table_is_still_assigned_a_shard_at_the_median_weight():
    weights = file_weights({"a": {"fast": 10}, "b": {"fast": 2}}, ["a", "b", "c"])
    assert weights["c"] == 6
    assert assign_shards(weights, 2) == {"a": 0, "c": 1, "b": 1}


def test_a_file_weighs_the_classes_its_selection_collects_and_all_of_them_without_a_selection():
    times = {"a": {"fast": 2, "slow": 40}, "b": {"fast": 5}, "c": {"slow": 9}, "d": {"fast": 8, "lean": 30}}
    classes = {"a": ["fast"], "b": ["fast"], "c": ["fast"], "d": ["fast", "slow"]}
    assert file_weights(times, list(times), classes) == {"a": 2, "b": 5, "c": 5, "d": 8}
    assert file_weights(times, list(times)) == {"a": 42, "b": 5, "c": 9, "d": 38}


def test_the_file_times_table_keeps_the_files_and_classes_that_did_not_run():
    table = {"tests/test_a.py": {"fast": 10.0, "slow": 50.0}, "tests/test_b.py": {"fast": 2.0}}
    seconds = {"tests/test_c.py": {"fast": {"t": 3.04}},
               "tests/test_a.py": {"fast": {"t": 1.0, "u": 0.26}, "slow": {"s": 0.0}, "lean": {"l": 0.0}}}
    ran = {"tests/test_c.py::t", "tests/test_a.py::t"}
    assert merged_times(table, seconds, ran) == {
        "tests/test_a.py": {"fast": 1.3, "slow": 50.0}, "tests/test_b.py": {"fast": 2.0},
        "tests/test_c.py": {"fast": 3.0}}
    assert merged_times({}, {"tests/test_d.py": {"fast": {"t": 0.04}}}, {"tests/test_d.py::t"}) == {
        "tests/test_d.py": {"fast": 0.1}}     # a class that ran never weighs 0
    dropped = {"tests/test_a.py": {"fast": {"t": 1.0}, "slow": {"s": 0.0}}}     # no lean class now; slow all skipped
    assert merged_times(table | {"tests/test_a.py": {"fast": 10.0, "slow": 50.0, "lean": 7.0}}, dropped,
                        {"tests/test_a.py::t"}) == {"tests/test_a.py": {"fast": 1.0, "slow": 50.0},
                                                    "tests/test_b.py": {"fast": 2.0}}
    assert list(merged_times(table, {"tests/test_0.py": {"fast": {"t": 1.0}}}, {"tests/test_0.py::t"})) == [
        "tests/test_0.py", "tests/test_a.py", "tests/test_b.py"]


def test_a_long_file_is_recorded_per_test_and_a_split_one_keeps_the_other_machines_rows():
    long = {"fast": {"t[1]": 200.04, "t[2]": 150.0, "skipped": 0.0, "new": 0.01}}
    ran = {"x.py::t[1]", "x.py::t[2]", "x.py::new"}
    table = {"x.py": {"fast": {"t[1]": 9.0, "skipped": 4.0, "gone": 7.0}, "lean": 30.0}}
    # a complete run: a skipped test keeps its row, a test or class no longer collected loses its entry; a short file
    # is recorded per class
    assert merged_times(table, {"x.py": long}, ran) == {
        "x.py": {"fast": {"new": 0.1, "skipped": 4.0, "t[1]": 200.0, "t[2]": 150.0}}}
    assert merged_times(table, {"x.py": {"fast": {"t[1]": 2.0}}}, {"x.py::t[1]"}) == {"x.py": {"fast": 2.0}}
    # a shard that ran one test of a split file: the other machines' tests and classes keep their rows and numbers,
    # and a row of a test the whole collection no longer has goes
    split = {"x.py": ["t[1]", "t[2]", "skipped"]}
    assert merged_times(table, {"x.py": {"fast": {"t[1]": 2.0}}}, {"x.py::t[1]"}, split) == {
        "x.py": {"fast": {"skipped": 4.0, "t[1]": 2.0}, "lean": 30.0}}
    # a class whose tests all left the collection goes with its rows, so its seconds stop weighing the file
    stale = {"x.py": {**table["x.py"], "slow": {"gone_too": 50.0}}}
    assert merged_times(stale, {"x.py": {"fast": {"t[1]": 2.0}}}, {"x.py::t[1]"}, split) == {
        "x.py": {"fast": {"skipped": 4.0, "t[1]": 2.0}, "lean": 30.0}}


def test_a_complete_run_records_every_class_of_a_long_file_per_test():
    seconds = {"x.py": {"fast": {"f": 100.0}, "slow": {"s": 250.0}, "lean": {"l[1]": 30.0, "l[2]": 0.04}}}
    ran = {"x.py::f", "x.py::s", "x.py::l[1]", "x.py::l[2]"}
    assert merged_times({"x.py": {"fast": 90.0, "slow": 240.0, "lean": 25.0}}, seconds, ran) == {
        "x.py": {"fast": {"f": 100.0}, "lean": {"l[1]": 30.0, "l[2]": 0.1}, "slow": {"s": 250.0}}}


def test_a_class_selected_run_rebuilds_its_classes_and_keeps_the_others_toward_the_per_test_split():
    table = {"x.py": {"fast": 90.0, "slow": 240.0, "lean": {"l": 25.0}}}
    seconds = {"x.py": {"fast": {"f": 100.0}}}
    assert merged_times(table, seconds, {"x.py::f"}, selected=frozenset({"fast"})) == {
        "x.py": {"fast": {"f": 100.0}, "lean": {"l": 25.0}, "slow": 240.0}}     # 365 s with the kept classes
    assert merged_times(table, seconds, {"x.py::f"}) == {"x.py": {"fast": 100.0}}   # a complete run: the rest left
    release = {"x.py": {"fast": 1.0, "release": 9.0}}       # a train's run keeps the release tier's rows
    assert merged_times(release, {"x.py": {"fast": {"f": 2.0}}}, {"x.py::f"}, selected=TIME_CLASSES - {"release"}) == {
        "x.py": {"fast": 2.0, "release": 9.0}}
    assert merged_times({"y.py": {"fast": 9.0, "slow": 10.0}}, {"y.py": {"fast": {"f": 4.0}}}, {"y.py::f"},
                        selected=frozenset({"fast"})) == {"y.py": {"fast": 4.0, "slow": 10.0}}


def test_the_machines_rows_merge_by_file_and_a_split_files_by_test_with_the_largest_peak(monkeypatch):
    monkeypatch.setattr(tests.conftest, "suite_files", lambda: ["s.py", "u.py"])
    times = {"s.py": {"fast": {"a": 1.0, "b": 1.0, "c": 1.0}, "lean": 9.0}, "u.py": {"fast": 5.0}}
    one = ({"s.py": {"fast": {"a": 2.0, "b": 1.0, "c": 1.0}, "lean": 9.0}, "u.py": {"fast": 4.0}},
           {"s.py": 3.0, "u.py": 1.0}, ["s.py::a", "u.py::t"])
    two = ({"s.py": {"fast": {"a": 1.0, "b": 3.0}, "lean": {"l": 8.0}}}, {"s.py": 2.0}, ["s.py::b", "s.py::l"])
    merged = merged_shards(times, {"s.py": 2.5, "u.py": 2.0}, [one, two])
    assert merged == ({"s.py": {"fast": {"a": 2.0, "b": 3.0, "c": 1.0}, "lean": {"l": 8.0}}, "u.py": {"fast": 4.0}},
                      {"s.py": 3.0, "u.py": 1.0})
    deleted = ({"gone.py": {"fast": 1.0}}, {"gone.py": 1.0}, ["gone.py::t"])
    assert merged_shards(times, {}, [deleted]) == (times, {})     # rows of a file no longer in the suite go
    # lean above: machine one ran no lean test and kept the old number, machine two's rows supersede it


def test_a_shard_without_its_plan_refuses_to_write_the_tables(tmp_path, monkeypatch, capsys):
    times = tmp_path / "file_times.json"
    times.write_text("{}")
    monkeypatch.setattr(tests.conftest, "FILE_TIMES", times)
    plugin = FileTimes([], sharded=True)
    lines = []
    config = SimpleNamespace(get_terminal_writer=lambda: SimpleNamespace(line=lambda text, **_: lines.append(text)),
                             stash={})
    plugin.pytest_sessionfinish(SimpleNamespace(config=config), pytest.ExitCode.OK)
    assert lines == ["--write-file-times: this --shard run has no shard plan (`select_shard` did not run), timing and "
                     "memory tables not written"]
    assert times.read_text() == "{}"


def report(nodeid, kind="fast", outcome="passed", when="call", duration=1.0):
    return SimpleNamespace(nodeid=nodeid, duration=duration, failed=False, when=when, outcome=outcome,
                           user_properties=[(TIME_CLASS, kind)])


def reports(nodeid, kind="fast", skipped=False):
    """A test's reports as pytest sends them: setup, call, teardown; a skipped one's setup is skipped, it has no call
    and its teardown passes."""
    if skipped:
        return [report(nodeid, kind, "skipped", "setup", 0.0), report(nodeid, kind, when="teardown", duration=0.0)]
    return [report(nodeid, kind, when="setup", duration=0.0), report(nodeid, kind),
            report(nodeid, kind, when="teardown", duration=0.0)]


def test_a_class_runs_only_through_a_call_that_ran_an_xfail_included():
    plugin = FileTimes([])
    skipped_in_call = [report("a.py::test_1", "slow", when="setup", duration=0.0),
                       report("a.py::test_1", "slow", "skipped"), report("a.py::test_1", "slow", when="teardown")]
    xfailed = [report("a.py::test_2", when="setup", duration=0.0),
               SimpleNamespace(**vars(report("a.py::test_2", outcome="skipped", duration=5.0)), wasxfail="known"),
               report("a.py::test_2", when="teardown", duration=0.0)]
    for rep in (*skipped_in_call, *xfailed):
        plugin.pytest_runtest_logreport(rep)
    table = {"a.py": {"slow": 40.0, "fast": 9.0}}
    assert merged_times(table, plugin.seconds, plugin.ran) == {"a.py": {"fast": 5.0, "slow": 40.0}}


def test_the_writer_records_a_file_per_class_and_keeps_a_class_whose_tests_all_skipped():
    plugin = FileTimes([])
    for rep in (*reports("a.py::test_1"), *reports("a.py::test_2", "slow"),
                *reports("a.py::test_3", "lean", skipped=True)):
        plugin.pytest_runtest_logreport(rep)
    table = {"a.py": {"lean": 30.0, "fast": 9.0}}
    assert merged_times(table, plugin.seconds, plugin.ran) == {"a.py": {"fast": 1.0, "lean": 30.0, "slow": 1.0}}


def test_the_memory_writer_keeps_all_skipped_files_and_prunes_deleted_files(tmp_path, monkeypatch):
    memory = tmp_path / "file_memory.json"
    memory.write_text(json.dumps({"tests/test_skipped.py": 8.0, "tests/test_deleted.py": 7.0}))
    times = tmp_path / "file_times.json"
    times.write_text("{}")
    monkeypatch.setattr(tests.conftest, "FILE_TIMES", times)
    monkeypatch.setattr(tests.conftest, "FILE_MEMORY", memory)
    monkeypatch.setattr(tests.conftest, "suite_files", lambda: ["tests/test_skipped.py", "tests/test_ran.py"])
    plugin = FileTimes([])
    skipped, ran = "tests/test_skipped.py::test_lean", "tests/test_ran.py::test_fast"
    plugin.pytest_xdist_node_collection_finished(None, [skipped, ran])
    for nodeid, peak in ((skipped, 0.3), (ran, 4.24)):
        file_reports = reports(nodeid, skipped=nodeid == skipped)
        file_reports[-1].user_properties.append((PEAK_RSS, peak))
        for rep in file_reports:
            plugin.pytest_runtest_logreport(rep)
    session = SimpleNamespace(config=SimpleNamespace(get_terminal_writer=lambda: SimpleNamespace(line=lambda *args, **kwargs: None)))
    assert plugin.refusal(pytest.ExitCode.OK) == ""
    plugin.pytest_sessionfinish(session, pytest.ExitCode.OK)
    assert json.loads(memory.read_text()) == {"tests/test_skipped.py": 8.0, "tests/test_ran.py": 4.2}


def test_a_shard_never_lowers_the_peak_of_a_file_split_across_machines(tmp_path, monkeypatch):
    memory, times = tmp_path / "file_memory.json", tmp_path / "file_times.json"
    memory.write_text(json.dumps({"tests/test_split.py": 5.0, "tests/test_whole.py": 5.0}))
    times.write_text("{}")
    monkeypatch.setattr(tests.conftest, "FILE_TIMES", times)
    monkeypatch.setattr(tests.conftest, "FILE_MEMORY", memory)
    monkeypatch.setattr(tests.conftest, "suite_files", lambda: ["tests/test_split.py", "tests/test_whole.py"])
    plugin = FileTimes([], sharded=True)
    ids = ["tests/test_split.py::test_a", "tests/test_whole.py::test_a"]
    plugin.pytest_xdist_node_collection_finished(None, ids)
    for nodeid in ids:
        file_reports = reports(nodeid)
        file_reports[-1].user_properties.append((PEAK_RSS, 1.0))
        for rep in file_reports:
            plugin.pytest_runtest_logreport(rep)
    stash = {SHARD_PLAN: {"split": {"tests/test_split.py": ["test_a", "test_b"]}}}
    plugin.pytest_sessionfinish(SimpleNamespace(config=SimpleNamespace(get_terminal_writer=lambda: SimpleNamespace(line=lambda *args, **kwargs: None), stash=stash)),
                                pytest.ExitCode.OK)
    assert json.loads(memory.read_text()) == {"tests/test_split.py": 5.0, "tests/test_whole.py": 1.0}


def scheduler_for(stash, workers=1, budget=100, reorder=True):
    config = SimpleNamespace(getvalue={"dist": "loadfile", "tx": ["popen"] * workers, "memory_budget": budget}.get,
                             option=SimpleNamespace(loadscopereorder=reorder), stash={SHARES: {}, **stash})
    return pytest_xdist_make_scheduler(config, Producer("test"))


@pytest.fixture
def memory_table(tmp_path, monkeypatch):
    path = tmp_path / "file_memory.json"
    monkeypatch.setattr(tests.conftest, "FILE_MEMORY", path)

    def write(peaks):
        path.write_text(json.dumps({f"tests/{name}.py": peak for name, peak in peaks.items()}))
    return write


def test_heavy_files_share_one_scope_and_every_other_file_keeps_its_own(memory_table):
    memory_table({"h1": 8.0, "h2": 4.0, "threshold": 3.0, "small": 2.0})
    scheduler = scheduler_for({}, workers=3, budget=9)
    assert isinstance(scheduler, LoadFileScheduling)
    assert scheduler._split_scope("tests/h1.py::test_a") == HEAVY_SCOPE
    assert scheduler._split_scope("tests/h2.py::TestA::test_b[x]") == HEAVY_SCOPE
    for name in ("threshold", "small", "unmeasured"):
        assert scheduler._split_scope(f"tests/{name}.py::test_a") == f"tests/{name}.py"
    assert scheduler_for({}, workers=3, budget=24)._split_scope("tests/h1.py::test_a") == "tests/h1.py"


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
def test_heavy_goes_out_first_then_light_scopes_go_out_longest_first(tmp_path, monkeypatch, memory_table, reorder):
    table = tmp_path / "file_times.json"
    table.write_text(json.dumps({f"tests/{file}.py": {"fast": seconds}
                                 for file, seconds in {"x": 60.0, "y": 10.0, "h1": 15.0, "h2": 20.0}.items()}))
    monkeypatch.setattr(tests.conftest, "FILE_TIMES", table)
    memory_table({"h1": 5.0, "h2": 6.0})
    # The heavy scope is shorter than x and collected last; z.py gets the median of 17.5 s.
    counts = (("y", 5), ("z", 4), ("x", 3), ("h1", 1), ("h2", 1))
    collection = [f"tests/{file}.py::test_{index}" for file, count in counts for index in range(count)]
    scheduler = scheduler_for({READERS: {"build": ["tests/h1.py::test_0"]},
                               CLASSES: {f"tests/{file}.py": ["fast"] for file, _ in counts}}, budget=4, reorder=reorder)
    node = FakeNode()
    scheduler.add_node(node)
    scheduler.add_node_collection(node, collection)
    scheduler.schedule()
    done = 0
    while done < len(node.sent):        # one node: finishing a unit asks for the next one in order
        for index in node.sent[done]:
            scheduler.mark_test_complete(node, index)
        done += 1
    assert node.sent == [[12, 13], list(range(9, 12)), list(range(5, 9)), list(range(5))]


def test_waiting_workers_start_as_heavy_files_finish(memory_table):
    memory_table({"large": 13.0, "medium": 8.0})
    files = ["large"] * 2 + ["medium"] * 3 + [f"light{i}" for i in range(7)]
    collection = [f"tests/{name}.py::test_{i}" for i, name in enumerate(files)]
    scheduler = scheduler_for({READERS: {}, CLASSES: {f"tests/{name}.py": ["fast"] for name in files}},
                              workers=3, budget=12)
    heavy, first, second = FakeNode(), FakeNode(), FakeNode()
    for node in (heavy, first, second):
        scheduler.add_node(node)
        scheduler.add_node_collection(node, collection)
    scheduler.schedule()
    assert (heavy.sent, first.sent, second.sent) == ([[0, 1, 2, 3, 4]], [], [])
    scheduler.mark_test_complete(heavy, 0)
    assert first.sent == second.sent == []
    scheduler.mark_test_complete(heavy, 1)
    assert first.sent == [[5], [6]] and second.sent == []
    for index in (2, 3):
        scheduler.mark_test_complete(heavy, index)
    assert second.sent == []
    scheduler.mark_test_complete(heavy, 4)
    assert heavy.sent == [[0, 1, 2, 3, 4], [7], [8], [9]]
    assert second.sent == [[10], [11]]


def test_the_last_live_worker_waits_for_a_heavy_scope_that_does_not_fit_yet(memory_table):
    """Only the heavy scope is left, too large beside a light worker: a worker down to its last light test shuts down,
    but the last live one waits (shut down too, no worker would be left for the heavy scope and xdist stops with no
    active workers) and takes the heavy scope once the other's last test is done."""
    memory_table({"h": 9.0})
    files = ["h", "a", "a", "b", "b"]
    collection = [f"tests/{name}.py::test_{index}" for index, name in enumerate(files)]
    scheduler = scheduler_for({READERS: {}, CLASSES: {f"tests/{name}.py": ["fast"] for name in files}},
                              workers=2, budget=12)     # a light share of 6: 9 + 6 > 12
    first, second = FakeNode(), FakeNode()
    for node in (first, second):
        scheduler.add_node(node)
        scheduler.add_node_collection(node, collection)
    scheduler.collection = collection
    scheduler.assigned_work[first]["tests/a.py"] = dict.fromkeys(collection[1:3], False)
    scheduler.assigned_work[second]["tests/b.py"] = dict.fromkeys(collection[3:5], False)
    scheduler.workqueue[HEAVY_SCOPE] = {collection[0]: False}
    scheduler.mark_test_complete(first, 1)
    assert first.shutting_down
    scheduler.mark_test_complete(second, 3)
    assert not second.shutting_down and second.sent == []
    scheduler.mark_test_complete(first, 2)
    assert second.sent == [[0]]


@pytest.mark.parametrize("peak", [8.0, 9.0], ids=["fits", "waits"])
def test_a_crashed_heavy_scope_is_reassigned_only_when_it_fits(memory_table, peak):
    memory_table({"h": peak})
    files = ["h", "h", "first", "second", "second", "second", "next"]
    collection = [f"tests/{name}.py::test_{index}" for index, name in enumerate(files)]
    scheduler = scheduler_for({READERS: {}, CLASSES: {f"tests/{name}.py": ["fast"] for name in files}},
                              workers=3, budget=12)
    crashed, first, second = FakeNode(), FakeNode(), FakeNode()
    for node in (crashed, first, second):
        scheduler.add_node(node)
        scheduler.add_node_collection(node, collection)
    scheduler.collection = collection
    # Seed a crash with two busy light workers to exercise both sides of the reassignment limit.
    scheduler.assigned_work[crashed][HEAVY_SCOPE] = dict.fromkeys(collection[:2], False)
    scheduler.assigned_work[first]["tests/first.py"] = {collection[2]: False}
    scheduler.assigned_work[second]["tests/second.py"] = dict.fromkeys(collection[3:6], False)
    scheduler.workqueue["tests/next.py"] = {collection[6]: False}

    assert scheduler.remove_node(crashed) == collection[0]
    assert second.sent == []
    if peak == 8.0:
        assert first.sent == [[1]]
    else:
        assert first.sent == [[6]]
        scheduler.mark_test_complete(first, 2)
        assert first.shutting_down and first.sent == [[6]]
        scheduler.mark_test_complete(first, 6)
        scheduler.mark_test_complete(second, 3)
        assert second.sent == [[1]]


def test_a_crashed_workers_finished_scopes_are_not_handed_out_again(tmp_path, monkeypatch):
    """xdist re-queues every unit of a crashed worker: a finished one would go out as an empty send, which leaves the
    worker that gets it waiting forever. Only the rest of the crashed scope goes back, and every send holds tests."""
    times = {f"tests/{file}.py": {"fast": seconds} for file, seconds in {"a": 40.0, "b": 30.0, "c": 20.0,
                                                                        "d": 10.0}.items()}
    table = tmp_path / "file_times.json"
    table.write_text(json.dumps(times))
    monkeypatch.setattr(tests.conftest, "FILE_TIMES", table)
    collection = [f"{file}::test_{index}" for file in times for index in range(3)]
    scheduler = scheduler_for({READERS: {}, CLASSES: {file: ["fast"] for file in times}}, workers=2)
    crashing, idle = FakeNode(), FakeNode()
    for node in (crashing, idle):
        scheduler.add_node(node)
        scheduler.add_node_collection(node, collection)
    scheduler.schedule()
    for index in crashing.sent[0]:      # a.py done; finishing it handed out c.py, which then crashes
        scheduler.mark_test_complete(crashing, index)
    assert [[collection[index] for index in indices] for indices in crashing.sent] == [
        [f"tests/a.py::test_{index}" for index in range(3)], [f"tests/c.py::test_{index}" for index in range(3)]]
    assert scheduler.remove_node(crashing) == "tests/c.py::test_0"
    done = 0
    while done < len(idle.sent):
        for index in idle.sent[done]:
            scheduler.mark_test_complete(idle, index)
        done += 1
    assert all(idle.sent), idle.sent
    assert sorted(collection[index] for indices in idle.sent for index in indices) == sorted(
        [f"tests/{file}.py::test_{index}" for file in "bd" for index in range(3)] + ["tests/c.py::test_1",
                                                                                    "tests/c.py::test_2"])


CRASHING_SUITE = {
    "test_h1.py": "import os\n\ndef test_first():\n    pass\n\ndef test_crash():\n    os._exit(1)\n\n"
                  "def test_after_in_same_file():\n    pass\n",
    "test_h2.py": "def test_in_other_heavy_file():\n    pass\n",
    "test_l.py": "def test_light():\n    pass\n",
}
CRASHING_PEAKS = {"t/test_h1.py": 13.0, "t/test_h2.py": 8.0}
OLD_PEAKS = {"tests/test_shard.py": 7.0}
TABLE_DRIVER = """
import os, sys
from pathlib import Path
import pytest
import tests.conftest as conftest
conftest.FILE_TIMES = Path(os.environ["FILE_TIMES"])
conftest.FILE_MEMORY = conftest.FILE_TIMES.with_name("file_memory.json")
"""
XDIST_DRIVER = TABLE_DRIVER + """
suite_files = conftest.suite_files
conftest.suite_files = lambda: suite_files() + [file.as_posix() for file in Path("t").glob("test_*.py")]
sys.exit(pytest.main(sys.argv[1:]))
"""


@pytest.fixture
def xdist_run(tmp_path):
    """Run synthetic files with temporary tables and return the exit code, JUnit outcomes, times and output."""
    table = tmp_path / "file_times.json"

    def run(files, *args, times=None, memory=None):
        table.write_text(json.dumps(times or {"tests/other.py": {"fast": 7.0}}))
        table.with_name("file_memory.json").write_text(json.dumps(OLD_PEAKS if memory is None else memory))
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
    code, outcomes, _, out = xdist_run(CRASHING_SUITE, "--memory-budget", "12", memory=CRASHING_PEAKS)
    assert code == pytest.ExitCode.TESTS_FAILED, out
    assert outcomes == {"test_first": ["passed"], "test_crash": ["failed"], "test_after_in_same_file": ["passed"],
                        "test_in_other_heavy_file": ["passed"], "test_light": ["passed"]}


def test_heavy_files_run_largest_first_and_complete_runs_write_file_times(xdist_run):
    passing = {"test_h2.py": "from pathlib import Path\n\ndef test_second():\n    assert Path('first').exists()\n",
               "test_l.py": CRASHING_SUITE["test_l.py"] + "\ndef test_also_light():\n    pass\n",
               "test_measured_light.py": "def test_measured_light():\n    pass\n",
               "test_z.py": "from pathlib import Path\n\ndef test_first():\n    Path('first').touch()\n"}
    memory = {**OLD_PEAKS, "t/test_h2.py": 8.0, "t/test_measured_light.py": 1.0, "t/test_z.py": 13.0}
    code, _, table, out = xdist_run(passing, "--write-file-times", "--memory-budget", "12", memory=memory)
    assert code == pytest.ExitCode.OK, out
    assert set(table) == {"tests/other.py", *(f"t/{name}" for name in passing)}
    summary = [line for line in out.splitlines() if line.startswith("--memory-budget:")]
    assert summary == ["--memory-budget: collected files without a recorded peak (counted light) = 1"]


@pytest.mark.skipif(not Path("/proc/self/clear_refs").exists(), reason="/proc/self/clear_refs is missing")
@pytest.mark.parametrize("workers", ["0", "2"], ids=["serial", "xdist"])
def test_peaks_are_measured_per_file_and_keep_unmeasured_entries(xdist_run, tmp_path, workers):
    files = {"test_a_allocates.py": """
import mmap

def test_allocates():
    size = 300 * 2**20
    with mmap.mmap(-1, size) as buffer:
        for offset in range(0, size, mmap.PAGESIZE):
            buffer[offset] = 1

def test_after_allocating():
    pass
""", "test_b_small.py": "def test_small():\n    pass\n"}
    large, small = (f"t/{name}" for name in files)
    memory = {**OLD_PEAKS, large: 0.1, small: 7.0}
    code, _, _, out = xdist_run(files, "-n", workers, "--write-file-times", "--memory-budget", "100", memory=memory)
    assert code == pytest.ExitCode.OK, out
    peaks = json.loads((tmp_path / "file_memory.json").read_text())
    assert list(peaks) == sorted(memory)
    assert {file: peaks[file] for file in OLD_PEAKS} == OLD_PEAKS
    assert round(peaks[large] - peaks[small], 1) >= 0.2
    assert 0 < peaks[small] < memory[small]
    assert all(peak == round(peak, 1) for peak in peaks.values())


TIMED_TEST = """
import os
from pathlib import Path
from time import monotonic, monotonic_ns, sleep

def test_interval():
    name = Path(__file__).stem
    start = monotonic_ns()
    partner = "test_l*.events" if name == "test_h" else "test_h.events"
    with Path(f"{name}.events").open("x") as stream:
        deadline = monotonic() + float(os.environ["ADMISSION_WAIT"])
        while not any(Path(".").glob(partner)) and monotonic() < deadline:
            sleep(0.01)
        print(start, monotonic_ns(), file=stream)
"""


@pytest.mark.parametrize("peak, fits", [(9.0, False), (8.0, True)], ids=["waits", "overlaps"])
def test_light_workers_overlap_the_heavy_file_only_when_the_budget_allows(xdist_run, tmp_path, monkeypatch, peak, fits):
    monkeypatch.setenv("ADMISSION_WAIT", "5" if fits else "0.5")
    names = ("test_h", "test_l1", "test_l2")
    files = {f"{name}.py": TIMED_TEST for name in names}
    code, _, _, out = xdist_run(files, "-n", "3", "--memory-budget", "12", memory={"t/test_h.py": peak})
    assert code == pytest.ExitCode.OK, out
    events = {path.stem: tuple(map(int, path.read_text().split())) for path in tmp_path.glob("*.events")}
    assert set(events) == set(names)
    heavy_start, heavy_end = events["test_h"]
    assert heavy_start < heavy_end
    overlapping = set()
    for name in names[1:]:
        start, end = events[name]
        assert start < end
        if max(start, heavy_start) < min(end, heavy_end):
            overlapping.add(name)
        else:
            assert heavy_end <= start
    assert overlapping == ({"test_l1"} if fits else set())


DROPS_A_TEST = (
    "def pytest_runtest_protocol(item, nextitem):\n"
    "    if item.name == 'test_dropped':     # finishes without a report, as a scheduler losing a queued test would\n"
    "        item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)\n"
    "        item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)\n"
    "        return True\n")


def test_a_crashed_workers_file_and_a_lost_tests_file_keep_their_old_rows(xdist_run, tmp_path):
    suite = {**CRASHING_SUITE, "conftest.py": DROPS_A_TEST,
             "test_l.py": CRASHING_SUITE["test_l.py"] + "\ndef test_dropped():\n    pass\n"}
    old = {"tests/other.py": {"fast": 7.0}, "t/test_h1.py": {"fast": 99.0}, "t/test_l.py": {"fast": 98.0}}
    code, _, table, out = xdist_run(suite, "--write-file-times", "--memory-budget", "12", times=old,
                                    memory=CRASHING_PEAKS)
    assert code == pytest.ExitCode.TESTS_FAILED, out
    assert table.keys() == {*old, "t/test_h2.py"} and {file: table[file] for file in old} == old
    assert json.loads((tmp_path / "file_memory.json").read_text())["t/test_h1.py"] == CRASHING_PEAKS["t/test_h1.py"]
    assert "kept the old rows of ['t/test_h1.py', 't/test_l.py']" in out


MIXED_CLASSES = {"test_mix.py": "import pytest\n\ndef test_fast():\n    pass\n\n@pytest.mark.slow\n"
                                "def test_slow():\n    pass\n",
                 "test_fast.py": "def test_fast():\n    pass\n"}


def test_a_class_selected_run_measures_its_classes_and_keeps_the_others(xdist_run, tmp_path):
    old = {"tests/other.py": {"fast": 7.0}, "t/test_mix.py": {"fast": 50.0, "slow": 40.0},
           "t/test_fast.py": {"fast": 50.0}}
    peaks = {"t/test_mix.py": 50.0, "t/test_fast.py": 50.0}
    code, outcomes, table, out = xdist_run(MIXED_CLASSES, "--write-file-times", "-m", "not slow and not lean",
                                           "--memory-budget", "12", times=old, memory=peaks)
    assert code == pytest.ExitCode.OK, out
    assert outcomes == {"test_fast": ["passed", "passed"]}
    assert table["t/test_mix.py"]["slow"] == 40.0 and table["t/test_mix.py"]["fast"] < 50.0
    assert table["t/test_fast.py"]["fast"] < 50.0 and table["tests/other.py"] == old["tests/other.py"]
    memory = json.loads((tmp_path / "file_memory.json").read_text())
    assert memory["t/test_mix.py"] == 50.0      # measured without its slow tests: never lowered
    if sys.platform == "linux":     # RSS reset available: a file measured in all its classes takes its new peak
        assert memory["t/test_fast.py"] < 50.0


MARKER_IDS = {"test_ids.py": "import pytest\n\n@pytest.mark.parametrize('kind', ['release', 'slow', 'lean'])\n"
                             "def test_named(kind):\n    pass\n\n@pytest.mark.slow\ndef test_marked():\n    pass\n"}


@pytest.mark.parametrize("selection", [[], ["-m", "not slow and not lean"]], ids=["train", "fast-tier"])
def test_a_parametrize_id_named_like_a_class_neither_deselects_nor_classes_its_test(xdist_run, selection):
    """Pytest adds ids to `keywords`; the class is read off the markers, at collection and in the timing reports."""
    code, outcomes, table, out = xdist_run(MARKER_IDS, "--write-file-times", "--memory-budget", "12", *selection)
    assert code == pytest.ExitCode.OK, out
    assert outcomes == {**{f"test_named[{kind}]": ["passed"] for kind in ("release", "slow", "lean")},
                        **({} if selection else {"test_marked": ["passed"]})}
    assert sorted(table["t/test_ids.py"]) == (["fast"] if selection else ["fast", "slow"])


def crash_report(nodeid):
    """xdist's synthetic report for a test whose worker crashed (`DSession.handle_crashitem`)."""
    return pytest.TestReport(nodeid=nodeid, location=(file_of(nodeid), None, file_of(nodeid)), keywords={},
                             outcome="failed", longrepr=f"worker 'gw0' crashed while running {nodeid!r}", when="???")


def test_xdist_s_crash_report_has_no_class_and_leaves_its_file_unsettled():
    """It is no call failure, so the crashed expected test also did not fail as expected."""
    plugin = FileTimes([("a.py::test_1", "")])
    plugin.pytest_xdist_node_collection_finished(None, ["a.py::test_1"])
    plugin.pytest_runtest_logreport(crash_report("a.py::test_1"))
    assert plugin.seconds == {} and plugin.unsettled() == {"a.py"}
    assert plugin.refusal(pytest.ExitCode.TESTS_FAILED) == "expected failures that did not fail ['a.py::test_1']"


@pytest.mark.parametrize("outcome", ["failed", "passed"])
def test_any_other_report_without_its_class_is_an_error(outcome):
    """An expected call failure without its class must not pass for xdist's crash report."""
    plugin = FileTimes([("a.py::test_1", "")])
    bare = SimpleNamespace(**{**vars(report("a.py::test_1", outcome=outcome)), "failed": outcome == "failed",
                              "user_properties": []})
    with pytest.raises(AssertionError, match="a report without its time_class"):
        plugin.pytest_runtest_logreport(bare)


def test_a_lost_test_marks_its_file_unsettled_without_refusing():
    plugin = FileTimes([])
    plugin.pytest_xdist_node_collection_finished(None, ["a.py::test_1", "a.py::test_2", "c.py::test_4"])
    plugin.pytest_runtest_logreport(report("a.py::test_1"))
    plugin.pytest_runtest_logreport(report("c.py::test_4"))
    assert plugin.refusal(pytest.ExitCode.OK) == ""
    assert plugin.unsettled() == {"a.py"}
    plugin.pytest_runtest_logreport(report("a.py::test_2"))
    plugin.pytest_runtest_logreport(report("b.py::test_3"))
    assert plugin.refusal(pytest.ExitCode.OK) == "reports for tests that were not collected ['b.py::test_3']"


@pytest.mark.parametrize("sharded, expected, refused", [
    (True, "tests/test_markers.py::test_x", False),     # another shard's file: that machine's expected failure
    (False, "tests/test_markers.py::test_x", True),
    (True, "tests/no_such_file.py::test_x", True),
    (True, "tests/test_shard.py::test_missing", True),     # this shard's file: it must fail here
], ids=["other-shard", "unsharded", "not-a-suite-file", "own-file"])
def test_a_shard_skips_the_expected_failures_of_the_other_shards_files(sharded, expected, refused):
    plugin = FileTimes([(expected, "")], sharded)
    plugin.pytest_xdist_node_collection_finished(None, ["tests/test_shard.py::test_1"])
    plugin.pytest_runtest_logreport(report("tests/test_shard.py::test_1"))
    assert plugin.refusal(pytest.ExitCode.OK) == (f"expected failures that did not fail ['{expected}']" if refused
                                                  else "")


def test_a_split_files_other_tests_are_expected_failures_of_the_machine_that_collected_them():
    split = {"tests/test_shard.py": ["test_1", "test_other"]}
    plugin = FileTimes([("tests/test_shard.py::test_other", ""), ("tests/test_shard.py::test_gone", "")], True)
    plugin.pytest_xdist_node_collection_finished(None, ["tests/test_shard.py::test_1"])
    plugin.pytest_runtest_logreport(report("tests/test_shard.py::test_1"))
    assert plugin.refusal(pytest.ExitCode.OK, split) == (
        "expected failures that did not fail ['tests/test_shard.py::test_gone']")


FIXTURE_TESTS = "def test_ok():\n    pass\n\ndef test_bad():\n    assert False\n\ndef test_worse():\n    assert False\n"


@pytest.fixture
def times_run(tmp_path, monkeypatch, capsys):
    """Return the exit code, times and output of an in-process run with RSS reset unavailable."""
    table = tmp_path / "file_times.json"
    table.write_text(json.dumps({"tests/other.py": {"fast": 7.0}}))
    monkeypatch.setattr(tests.conftest, "FILE_TIMES", table)
    memory = table.with_name("file_memory.json")
    memory.write_text(json.dumps(OLD_PEAKS))
    monkeypatch.setattr(tests.conftest, "FILE_MEMORY", memory)
    monkeypatch.setattr(tests.conftest, "CLEAR_REFS", tmp_path / "missing" / "clear_refs")
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)

    def run(*args, source=FIXTURE_TESTS, plugins=()):
        (tmp_path / "test_fixture.py").write_text(source)
        sys.modules.pop("test_fixture", None)       # an earlier run's module of the same name
        code = pytest.main([str(tmp_path / "test_fixture.py"), "--rootdir", str(tmp_path), "-p", "tests.conftest",
                            "-p", "no:cacheprovider", "-p", "no:xdist", "--import-mode=importlib", *args],
                           plugins=plugins)
        captured = capsys.readouterr()
        assert json.loads(memory.read_text()) == OLD_PEAKS
        return code, json.loads(table.read_text()), captured.out + captured.err
    return run


def test_the_table_is_written_when_the_failures_are_exactly_the_expected_ones(times_run):
    code, table, out = times_run("--write-file-times", "--expect-failure", "test_fixture.py::test_bad", "assert False",
                                 "--expect-failure", "test_fixture.py::test_worse", "assert False")
    assert code == pytest.ExitCode.TESTS_FAILED
    assert set(table) == {"tests/other.py", "test_fixture.py"}
    assert "expected failures: ['test_fixture.py::test_bad', 'test_fixture.py::test_worse']" in out
    warnings = [line for line in out.splitlines() if line.startswith("WARNING: --write-file-times")]
    if sys.platform == "linux":
        assert warnings == [f"WARNING: --write-file-times could not write {tests.conftest.CLEAR_REFS} "
                            "(no peaks recorded for affected files)"]
    else:
        assert warnings == []


def test_an_unexpected_failure_keeps_its_files_old_rows(times_run):
    _, table, out = times_run("--write-file-times", "--expect-failure", "test_fixture.py::test_bad", "assert False")
    assert table == {"tests/other.py": {"fast": 7.0}}
    assert "kept the old rows of ['test_fixture.py']" in out


def test_an_expected_test_failing_with_another_message_keeps_its_files_old_rows(times_run):
    """The known mismatch is the expected failure (`tools/shard_run.py` `excused`); any other failure there is not."""
    _, table, out = times_run("--write-file-times", "--expect-failure", "test_fixture.py::test_bad",
                              "Failed: execution.txt dump differs", "--expect-failure", "test_fixture.py::test_worse",
                              "assert False")
    assert table == {"tests/other.py": {"fast": 7.0}}
    assert "kept the old rows of ['test_fixture.py']" in out


def test_an_expected_failure_that_passed_refuses_the_write(times_run):
    _, table, out = times_run("--write-file-times", "--expect-failure", "test_fixture.py::test_bad", "assert False",
                              "--expect-failure", "test_fixture.py::test_worse", "assert False", "--expect-failure",
                              "test_fixture.py::test_ok", "")
    assert table == {"tests/other.py": {"fast": 7.0}}
    assert "expected failures that did not fail ['test_fixture.py::test_ok']" in out


def test_a_failure_without_expectations_keeps_its_files_old_rows(times_run):
    _, table, out = times_run("--write-file-times")
    assert table == {"tests/other.py": {"fast": 7.0}}
    assert "kept the old rows of ['test_fixture.py']" in out


@pytest.mark.parametrize("write", [[], ["--write-file-times"]], ids=["run", "write"])
def test_a_class_selection_with_release_is_a_usage_error(times_run, write):
    """`run_classes` would deselect the release tier that ``--release`` asks for."""
    code, table, out = times_run(*write, "-m", "not slow and not lean", "--release")
    assert code == pytest.ExitCode.USAGE_ERROR
    assert "-m 'not slow and not lean' selects its classes, not --release's" in out
    assert table == {"tests/other.py": {"fast": 7.0}}


def test_a_test_collected_twice_refuses_the_write(times_run, tmp_path):
    """Its reports would add up to twice its time."""
    _, table, out = times_run("--write-file-times", "--keep-duplicates", str(tmp_path / "test_fixture.py"),
                              source="def test_ok():\n    pass\n")
    assert table == {"tests/other.py": {"fast": 7.0}}
    assert "tests collected more than once ['test_fixture.py::test_ok']" in out


def test_write_file_times_refuses_reduced_replicas(times_run):
    code, table, out = times_run("--write-file-times", "--replicas", "reduced")
    assert code == pytest.ExitCode.USAGE_ERROR
    assert "--write-file-times needs a complete run, not --replicas reduced" in out
    assert table == {"tests/other.py": {"fast": 7.0}}


def test_expect_failure_without_write_file_times_is_a_usage_error(times_run):
    code, table, out = times_run("--expect-failure", "test_fixture.py::test_bad", "assert False")
    assert code == pytest.ExitCode.USAGE_ERROR
    assert "--expect-failure needs --write-file-times" in out
    assert table == {"tests/other.py": {"fast": 7.0}}


class DropsTestWorse:
    """Skips a test without any report, as a scheduler that loses queued tests would."""

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_protocol(self, item):
        return item.name == "test_worse" or None


def test_a_test_that_never_reported_keeps_its_files_old_rows(times_run):
    _, table, out = times_run("--write-file-times", "--expect-failure", "test_fixture.py::test_bad", "assert False",
                              plugins=[DropsTestWorse()])
    assert table == {"tests/other.py": {"fast": 7.0}}
    assert "kept the old rows of ['test_fixture.py']" in out


FAILS_OUTSIDE_THE_CALL = {
    "setup": "import pytest\n\n@pytest.fixture\ndef boom():\n    raise RuntimeError\n\n"
             "def test_bad(boom):\n    pass\n",
    "teardown": "import pytest\n\n@pytest.fixture\ndef boom():\n    yield\n    raise RuntimeError\n\n"
                "def test_bad(boom):\n    assert False\n",
}


@pytest.mark.parametrize("phase, verdict", [
    ("setup", "expected failures that did not fail ['test_fixture.py::test_bad'], timing and memory tables not "
              "written"),
    ("teardown", "kept the old rows of ['test_fixture.py']"),     # its call failed as expected, its teardown too
])
def test_an_error_outside_the_call_of_the_expected_test_never_records_its_file(times_run, phase, verdict):
    _, table, out = times_run("--write-file-times", "--expect-failure", "test_fixture.py::test_bad", "assert False",
                              source=FAILS_OUTSIDE_THE_CALL[phase])
    assert table == {"tests/other.py": {"fast": 7.0}}
    assert verdict in out


def scopes_in_order(tmp_path, monkeypatch, times, classes, build=()):
    """The scopes of one `LongestScopeFirst` worker, as handed out, for a collection of two tests per file of
    ``times`` (file -> class -> s) whose classes are ``classes``; the tests of ``build`` read a shared build."""
    table = tmp_path / "file_times.json"
    table.write_text(json.dumps(times))
    monkeypatch.setattr(tests.conftest, "FILE_TIMES", table)
    collection = [f"{file}::test_{index}" for file in times for index in range(2)]
    scheduler = scheduler_for({READERS: {"build": list(build)}, CLASSES: classes})
    node = FakeNode()
    scheduler.add_node(node)
    scheduler.add_node_collection(node, collection)
    scheduler.schedule()
    done = 0
    while done < len(node.sent):
        for index in node.sent[done]:
            scheduler.mark_test_complete(node, index)
        done += 1
    return [sorted({scheduler._split_scope(collection[index]) for index in indices}) for indices in node.sent]


def test_the_reader_files_go_out_after_every_other_scope_longest_first_among_them(tmp_path, monkeypatch):
    """The background build (`tests.prebuild`) overlaps the other scopes: the files that read it start last."""
    times = {f"tests/{file}.py": {"fast": seconds} for file, seconds in {"s2": 50.0, "a": 10.0, "s1": 90.0,
                                                                        "b": 20.0}.items()}
    classes = {file: ["fast"] for file in times}
    assert scopes_in_order(tmp_path, monkeypatch, times, classes, ["tests/s1.py::test_1", "tests/s2.py::test_0"]) == [
        ["tests/b.py"], ["tests/a.py"], ["tests/s1.py"], ["tests/s2.py"]]


def test_a_scope_weighs_the_classes_of_the_collected_tests_of_its_files(tmp_path, monkeypatch):
    times = {"tests/mostly_slow.py": {"fast": 10.0, "slow": 100.0}, "tests/mostly_fast.py": {"fast": 50.0}}
    fast_tier = {"tests/mostly_slow.py": ["fast"], "tests/mostly_fast.py": ["fast"]}
    complete = {**fast_tier, "tests/mostly_slow.py": ["fast", "slow"]}
    assert scopes_in_order(tmp_path, monkeypatch, times, fast_tier) == [["tests/mostly_fast.py"],
                                                                      ["tests/mostly_slow.py"]]
    assert scopes_in_order(tmp_path, monkeypatch, times, complete) == [["tests/mostly_slow.py"],
                                                                     ["tests/mostly_fast.py"]]


ORDERED = "import os\n\ndef test_a({}):\n    open(os.environ['ORDER'], 'a').write(__name__.rsplit('.', 1)[-1] + ' ')\n"


RECORDS_ITS_WORKER = """import os
from pathlib import Path


def record(name):
    Path(name + ".worker").write_text(os.environ["PYTEST_XDIST_WORKER"])


def test_a():
    record("test_a")


def test_b():
    record("test_b")


def test_c():
    record("test_c")
"""


def test_a_long_files_units_go_to_several_workers(xdist_run, tmp_path):
    times = {"t/test_long.py": {"fast": {"test_a": 400.0, "test_b": 400.0, "test_c": 1.0}}}
    code, outcomes, _, out = xdist_run({"test_long.py": RECORDS_ITS_WORKER}, "--memory-budget", "12", times=times)
    assert code == pytest.ExitCode.OK, out
    assert outcomes == dict.fromkeys(("test_a", "test_b", "test_c"), ["passed"])     # each ran exactly once
    workers = {name: (tmp_path / f"{name}.worker").read_text() for name in outcomes}
    assert workers["test_a"] != workers["test_b"]


def test_a_reader_in_any_file_goes_out_last_under_xdist(xdist_run, tmp_path, monkeypatch):
    """Background readers go last, including indirect readers. On-demand readers follow duration order."""
    order = tmp_path / "order"
    monkeypatch.setenv("ORDER", str(order))
    declarations = DECLARES + """
@shared_build("os:getpid", ("on_demand_probe",), on_demand=True)
def on_demand_probe():
    pass
"""
    files = {"conftest.py": declarations, "test_reader.py": ORDERED.format("probe_entry"),
             "test_on_demand.py": ORDERED.format("on_demand_probe"),
             "test_helped.py": ORDERED.format("helper"), "test_long.py": ORDERED.format("tmp_path"),
             "test_short.py": ORDERED.format("")}
    times = {f"t/test_{name}.py": {"fast": seconds}
             for name, seconds in {"reader": 90.0, "helped": 50.0, "on_demand": 40.0,
                                   "long": 30.0, "short": 10.0}.items()}
    code, _, _, out = xdist_run(files, "-n", "1", "--memory-budget", "12", times=times)
    assert code == pytest.ExitCode.OK, out
    assert order.read_text().split() == ["test_on_demand", "test_long", "test_short", "test_reader", "test_helped"]


SHARD_DRIVER = TABLE_DRIVER + """
import json
conftest.suite_files = lambda: list(json.loads(conftest.FILE_TIMES.read_text()))
sys.exit(pytest.main(sys.argv[1:]))
"""


def shard_run(tmp_path, files, index, *args):
    """`--shard index/2` of the suite ``files`` (name -> (seconds or test -> seconds, source)) with ``args`` (default
    `--collect-only`); (exit code, output)."""
    suite = tmp_path / "t"
    suite.mkdir(exist_ok=True)
    for name, (_, source) in {"conftest.py": (0, DECLARES), **files}.items():
        (suite / name).write_text(source)
    table = tmp_path / "file_times.json"
    table.write_text(json.dumps({f"t/{name}": {"fast": seconds} for name, (seconds, _) in files.items()}))
    table.with_name("file_memory.json").write_text("{}")
    env = {**os.environ, "FILE_TIMES": str(table), "PYTHONPATH": str(ROOT), "PYTEST_ADDOPTS": ""}
    done = subprocess.run([sys.executable, "-c", SHARD_DRIVER, str(suite), "--rootdir", str(tmp_path), "-p",
                           "tests.conftest", "-p", "no:cacheprovider", "-p", "no:xdist", "--import-mode=importlib",
                           *(args or ("--collect-only",)), "-q", "--shard", f"{index}/2"],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    return done.returncode, done.stdout + done.stderr


PLAIN = "def test_a():\n    pass\n"


@pytest.mark.parametrize("selection", [SELECTIONS[1], SELECTIONS[3]])
def test_the_shard_option_assigns_readers_before_deselection(tmp_path, selection):
    """Removing a reader before sharding would put the 75-second file on shard 1 instead of shard 2 (a selection of
    whole classes removes the others' tests first: they never run, so never read)."""
    slow_reader = "import pytest\n\n@pytest.mark.slow\ndef test_read(probe_entry):\n    pass\n"
    fast_reader = "def test_limit(helper):\n    pass\n"
    non_reader = "import pytest\n\ndef test_limit():\n    pass\n\n@pytest.mark.slow\ndef test_other():\n    pass\n"
    files = {"test_r1.py": (50.0, slow_reader), "test_r2.py": (50.0, fast_reader),
             "test_n.py": (75.0, non_reader)}
    code, out = shard_run(tmp_path, files, 2, "--collect-only", *selection)
    assert code == pytest.ExitCode.OK, out
    assert [line for line in out.splitlines() if line.startswith("t/")] == ["t/test_n.py::test_limit"]


def test_the_readers_in_any_files_share_the_shard_their_unit_lands_in(tmp_path):
    """Two equally long readers would go to different shards on their own; a non-reader goes by its weight."""
    files = {"test_r1.py": (50.0, "def test_a(probe_entry):\n    pass\n"),
             "test_r2.py": (50.0, "def test_a(helper):\n    pass\n"), "test_n.py": (45.0, PLAIN),
             "test_m.py": (40.0, PLAIN)}
    assert assign_shards({name: seconds for name, (seconds, _) in files.items()}, 2) == {
        "test_r1.py": 0, "test_r2.py": 1, "test_n.py": 0, "test_m.py": 1}
    shards = []
    for index in (1, 2):
        code, out = shard_run(tmp_path, files, index)
        assert code == 0, out
        shards.append({line.split("::", 1)[0] for line in out.splitlines() if "::" in line})
    assert shards == [{"t/test_r1.py", "t/test_r2.py"}, {"t/test_n.py", "t/test_m.py"}]


SPLIT_FILE = """import pytest


def test_a():
    pass


def test_b():
    pass


@pytest.mark.shares("k")
def test_s1():
    pass


@pytest.mark.shares("k")
def test_s2():
    pass


def test_r1(probe_entry):
    pass


def test_r2(helper):
    pass


def test_c():
    pass
"""


def test_a_long_files_tests_spread_over_the_shards_keeping_shares_groups_and_readers_together(tmp_path):
    """Weights at which each of the two constraints changes the assignment (without it, its pair would split)."""
    rows = {"test_a": 500.0, "test_b": 500.0, "test_s1": 150.0, "test_s2": 100.0, "test_r1": 250.0, "test_r2": 100.0,
            "test_c": 1.0}
    files = {"test_long.py": (rows, SPLIT_FILE), "test_short.py": (10.0, PLAIN + "\n\ndef test_b():\n    pass\n")}
    shards = []
    for index in (1, 2):
        code, out = shard_run(tmp_path, files, index)
        assert code == pytest.ExitCode.OK, out
        shards.append({line for line in out.splitlines() if line.startswith("t/")})
    assert not shards[0] & shards[1]
    assert shards[0] | shards[1] == {f"t/test_long.py::{name}" for name in rows} | {"t/test_short.py::test_a",
                                                                                    "t/test_short.py::test_b"}
    shard_of = {nodeid.split("::", 1)[1]: index for index, shard in enumerate(shards) for nodeid in shard
                if nodeid.startswith("t/test_long.py")}
    assert shard_of["test_a"] != shard_of["test_b"]
    assert shard_of["test_s1"] == shard_of["test_s2"] and shard_of["test_r1"] == shard_of["test_r2"]
    assert len({index for index, shard in enumerate(shards) for nodeid in shard if "test_short" in nodeid}) == 1


def test_a_shard_writes_the_times_of_its_own_files_and_keeps_the_others(tmp_path):
    """A shard runs whole files, so it measures every class of each: the machines' tables merge file by file."""
    files = {"test_a.py": (50.0, PLAIN), "test_b.py": (40.0, PLAIN)}
    code, out = shard_run(tmp_path, files, 1, "--write-file-times")
    assert code == 0, out
    table = json.loads((tmp_path / "file_times.json").read_text())
    assert table["t/test_b.py"] == {"fast": 40.0} and table["t/test_a.py"]["fast"] < 50.0


def test_a_file_whose_collection_was_skipped_or_failed_refuses_to_shard(tmp_path):
    """Its readers are unknown here, so another machine could assign the files differently."""
    files = {"test_r1.py": (50.0, PLAIN), "test_broken.py": (10.0, "raise ImportError\n"),
             "test_skipped.py": (10.0, "import pytest\n\npytest.skip('no', allow_module_level=True)\n")}
    code, out = shard_run(tmp_path, files, 1)
    assert code == pytest.ExitCode.USAGE_ERROR, out
    assert "--shard: the collection of ['t/test_broken.py', 't/test_skipped.py'] was skipped or failed" in out
