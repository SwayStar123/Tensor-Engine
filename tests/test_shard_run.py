"""`tools/shard_run.py`: partition and failure bookkeeping over a local store, JUnit parsing with a real pytest run."""
import json
import os
import subprocess
import sys
from datetime import datetime

import pytest

import tests.conftest
from tools import shard_run
from tools.shard_run import DirStore, classify, normalise, partition_problems, result_key

SUITE = {"tests/test_a.py": "import pytest\n\n"
                      "def test_ok():\n    pass\n\n"
                      "@pytest.mark.parametrize('x', [1, 2])\ndef test_param(x):\n    assert x == 1, f'bad {x} at 0x7f3a'\n\n"
                      "class TestC:\n    def test_m(self):\n        raise ValueError('boom')\n\n"
                      "@pytest.mark.parametrize('x', ['a/b', 'x::y', 'é'])\ndef test_odd(x):\n    assert x != 'x::y'\n"}
A, B, C, D = (f"tests/test_a.py::{name}" for name in ("test_ok", "test_param[2]", "TestC::test_m", "test_gone"))
ALL = ["tests/test_a.py::test_ok", "tests/test_a.py::test_param[1]", B, C, "tests/test_a.py::test_odd[a/b]",
       "tests/test_a.py::test_odd[x::y]", "tests/test_a.py::test_odd[\\xe9]"]


@pytest.fixture(autouse=True)
def no_addopts(monkeypatch):
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)


def head():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=shard_run.ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def fake_result(sha, index, count, collected, failures=(), tier="fast", ran=None, exit_code=None):
    return {"sha": sha, "tier": tier, "index": index, "count": count, "collected": collected, "elapsed": 10.0 * index,
            "ran": collected if ran is None else ran, "root": "/co", "basetemp": "/bt", "junit_problem": None,
            "summary": f"{len(failures)} failed in {index}.00s", "lean_skips": "lean skips: 0",
            "exit_code": int(bool(failures)) if exit_code is None else exit_code,
            "failures": [{"id": nodeid, "message": message} for nodeid, message in failures],
            "file_times": {}, "file_memory": {}}


def store_results(store, sha, count, results, tier="fast"):
    for result in results:
        store.put(result_key(sha, tier, result["index"], count), json.dumps(result).encode())


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    for name, source in SUITE.items():
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(source)
    (root / "pytest.ini").write_text("[pytest]\n")     # the project, not an enclosing checkout, is the rootdir
    (root / "test_outside.py").write_text("def test_outside():\n    pass\n")
    return root


def test_partition_check_catches_a_missing_a_duplicated_and_an_extra_id():
    expected = ["t.py::a", "t.py::b", "t.py::c"]
    assert partition_problems({1: ["t.py::a"], 2: ["t.py::b", "t.py::c"]}, expected) == []
    assert partition_problems({1: ["t.py::a"], 2: ["t.py::b"]}, expected) == ["in no shard: t.py::c"]
    assert partition_problems({1: ["t.py::a", "t.py::b"], 2: ["t.py::b", "t.py::c"]}, expected) == [
        "listed 2 times (shards 1, 2): t.py::b"]
    assert partition_problems({1: ["t.py::a", "t.py::a"], 2: ["t.py::b", "t.py::c"]}, expected) == [
        "listed 2 times (shards 1, 1): t.py::a"]
    assert partition_problems({1: ["t.py::a", "t.py::z"], 2: ["t.py::b", "t.py::c"]}, expected) == [
        "not collected at this sha: t.py::z"]


def test_messages_normalise_object_addresses_the_basetemp_and_the_checkout_root_only():
    rules = ("/tmp/shard-1/base", "/srv/vm/Tensor-Engine")
    first = "<Foo object at 0x7f3a1c> in /tmp/shard-1/base/test_x0/out.json and /srv/vm/Tensor-Engine/tests/t.py"
    second = "<Foo object at 0x55aa> in /var/other/base/test_x0/out.json and /work/tree/tests/t.py"
    assert normalise(first, *rules) == "<Foo object at 0x?> in <tmp>/test_x0/out.json and <root>/tests/t.py"
    assert normalise(second, "/var/other/base", "/work/tree") == normalise(first, *rules)
    assert normalise("mask 0xdeadbeef", *rules) == "mask 0xdeadbeef"
    assert normalise("/tmp/pytest-of-root/x", *rules) == "/tmp/pytest-of-root/x"
    assert normalise("err 1.0000001", *rules) != normalise("err 1.0000002", *rules)


def test_failures_are_classified_against_the_base():
    base_failures = {"t::same": "boom", "t::differs": "other"}
    base_ids = {"t::same", "t::differs", "t::passes"}
    verdict = lambda nodeid: classify(nodeid, "boom", base_failures, base_ids)
    assert [verdict(nodeid) for nodeid in ("t::same", "t::differs", "t::passes", "t::new")] == [
        "same on base", "differs on base", "passes on base", "base not run"]


def collect_args(tmp_path, sha, shards, *extra):
    return ["collect", "--sha", sha, "--tier", "fast", "--shards", str(shards), "--store", str(tmp_path / "store"),
            *extra]


def test_collect_reports_a_missing_shard_failures_and_their_base_classes(tmp_path, monkeypatch, capsys):
    sha, store = head(), DirStore(tmp_path / "store")
    ids = ["t.py::a", "t.py::b", "t.py::c"]
    store_results(store, sha, 3, [fake_result(sha, 1, 3, ids[:1], [("t.py::a", "boom")]),
                                  fake_result(sha, 2, 3, ids[1:2], [("t.py::b", "x")])])
    store_results(store, "basesha", 1, [fake_result("basesha", 1, 1, ids, [("t.py::a", "boom")])])
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ids)
    code = shard_run.main(collect_args(tmp_path, sha, 3, "--base", "basesha"))
    out = capsys.readouterr().out
    assert code == 1
    assert "MISSING shards: 3/3" in out
    assert "shard 2/3: 1 failed in 2.00s | 20s" in out
    assert "train wall time (max elapsed): 20s; summed: 30s" in out
    assert "FAILED t.py::a [same on base]" in out
    assert "FAILED t.py::b [passes on base]" in out


def test_collect_with_every_shard_checks_the_partition_against_the_collection(tmp_path, monkeypatch, capsys):
    sha, store = head(), DirStore(tmp_path / "store")
    store_results(store, sha, 2, [fake_result(sha, 1, 2, ["t.py::a"]), fake_result(sha, 2, 2, ["t.py::b"])])
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ["t.py::a", "t.py::b"])
    assert shard_run.main(collect_args(tmp_path, sha, 2)) == 0
    assert "partition: ok" in capsys.readouterr().out
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ["t.py::a", "t.py::b", "t.py::c"])
    assert shard_run.main(collect_args(tmp_path, sha, 2)) == 1
    assert "in no shard: t.py::c" in capsys.readouterr().out


def test_collect_fails_a_shard_that_did_not_run_everything_or_exited_unexplained(tmp_path, monkeypatch, capsys):
    sha, store = head(), DirStore(tmp_path / "store")
    store_results(store, sha, 3, [fake_result(sha, 1, 3, ["t.py::a", "t.py::b"], ran=["t.py::a"]),
                                  fake_result(sha, 2, 3, ["t.py::c"], exit_code=2),
                                  fake_result(sha, 3, 3, ["t.py::d"])])
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ["t.py::a", "t.py::b", "t.py::c", "t.py::d"])
    assert shard_run.main(collect_args(tmp_path, sha, 3)) == 1
    out = capsys.readouterr().out
    assert "INCOMPLETE: 1 collected ids did not run (first: t.py::b)" in out
    assert "INCOMPLETE: exit code 2 is neither 0 nor 1" in out
    assert out.count("INCOMPLETE") == 2


def test_the_full_tiers_expected_golden_failure_is_explained_and_not_reported(tmp_path, monkeypatch, capsys):
    sha, store = head(), DirStore(tmp_path / "store")
    store_results(store, sha, 1, [fake_result(sha, 1, 1, [shard_run.EXPECTED], [(shard_run.EXPECTED, "golden")],
                                              tier="full")], tier="full")
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: [shard_run.EXPECTED])
    assert shard_run.main(["collect", "--sha", sha, "--tier", "full", "--shards", "1", "--store",
                           str(tmp_path / "store")]) == 0
    out = capsys.readouterr().out
    assert "failures: 0" in out and "excluded from failures and base comparison: expected execution-golden failure" in out


def test_the_environment_prepends_the_checkout_to_an_existing_pythonpath(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", "/elsewhere")
    assert shard_run.environment("fast", tmp_path)["PYTHONPATH"] == f"{tmp_path}{os.pathsep}/elsewhere"
    monkeypatch.delenv("PYTHONPATH")
    assert shard_run.environment("fast", tmp_path)["PYTHONPATH"] == str(tmp_path)


def test_an_incomplete_base_is_refused_never_classified(tmp_path, monkeypatch, capsys):
    sha, store = head(), DirStore(tmp_path / "store")
    ids = ["t.py::a", "t.py::b"]
    store_results(store, sha, 1, [fake_result(sha, 1, 1, ids, [("t.py::a", "boom")])])
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ids)
    store_results(store, "halfbase", 2, [fake_result("halfbase", 1, 2, ids[:1])])
    with pytest.raises(SystemExit, match="incomplete or mixed"):
        shard_run.main(collect_args(tmp_path, sha, 1, "--base", "halfbase"))
    store_results(store, "skippedbase", 1, [fake_result("skippedbase", 1, 1, ids, ran=ids[:1])])
    with pytest.raises(SystemExit, match="1 collected ids did not run"):
        shard_run.main(collect_args(tmp_path, sha, 1, "--base", "skippedbase"))
    with pytest.raises(SystemExit, match="no base results for emptybase"):
        shard_run.main(collect_args(tmp_path, sha, 1, "--base", "emptybase"))


def test_collect_refuses_a_checkout_at_another_sha(tmp_path):
    with pytest.raises(SystemExit, match="must be at deadbeef"):
        shard_run.main(["collect", "--sha", "deadbeef", "--tier", "fast", "--shards", "1", "--store", str(tmp_path)])


def test_prompts_name_the_sha_the_shard_and_the_tier_setup(capsys):
    assert shard_run.main(["prompts", "--shards", "3", "--tier", "full", "--ref", "train", "--sha", "abc123"]) == 0
    prompts = capsys.readouterr().out.split("\n\n")
    assert len(prompts) == 3
    for index, prompt in enumerate(prompts, 1):
        assert f"git fetch origin train && git checkout --detach abc123 && sh tools/bootstrap.sh --lean." in prompt
        assert f"setsid nohup python tools/shard_run.py run {index}/3 --tier full > /tmp/shard_run.log 2>&1 " \
               "< /dev/null &" in prompt
        assert "until [ -f /tmp/shard_run.done ]" in prompt
        assert "never regenerate tests/golden/execution.txt" in prompt
    shard_run.main(["prompts", "--shards", "1", "--tier", "fast", "--ref", "train", "--sha", "abc123"])
    assert "sh tools/bootstrap.sh." in capsys.readouterr().out


@pytest.mark.parametrize("tier", ["fast", "full"])
def test_each_tiers_argv_is_accepted_by_the_repos_conftest(tmp_path, tier):
    argv = [*shard_run.run_argv(tier, "1/1", 2, tmp_path), "--collect-only", "-q", "tests/test_shard_run.py"]
    done = subprocess.run(argv, cwd=shard_run.ROOT, env=shard_run.environment(tier), capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (shard_run.FAST[1] in argv) == (tier == "fast") and ("--write-file-times" in argv) == (tier == "full")


def test_the_conftest_refuses_the_table_options_with_a_marker_expression(tmp_path):
    argv = [*shard_run.run_argv("full", "1/1", 2, tmp_path), *shard_run.FAST, "--collect-only", "-q",
            "tests/test_shard_run.py"]
    done = subprocess.run(argv, cwd=shard_run.ROOT, env=shard_run.environment("full"), capture_output=True, text=True)
    assert done.returncode == pytest.ExitCode.USAGE_ERROR
    assert "needs a complete run" in done.stderr


def test_collected_ids_keep_the_test_node_ids_only(project):
    ids = shard_run.collected_ids("fast", cwd=project)
    assert sorted(ids) == sorted(ALL)
    assert not any("outside" in nodeid for nodeid in ids)


def test_junit_parse_maps_ids_failures_and_messages_for_special_characters(project, tmp_path):
    failures, ran = shard_run.pytest_run("fast", ALL, project, tmp_path)
    assert ran == set(ALL)
    assert failures == {B: "AssertionError: bad 2 at 0x?\nassert 2 == 1", C: "ValueError: boom",
                        "tests/test_a.py::test_odd[x::y]": "AssertionError: assert 'x::y' != 'x::y'"}
    assert shard_run.parse_junit(tmp_path / "junit.xml", ALL)[1] == set(ALL)


def test_a_junit_testcase_of_no_collected_id_raises(project, tmp_path):
    shard_run.pytest_run("fast", ALL, project, tmp_path)
    with pytest.raises(ValueError, match="none of the collected ids"):
        shard_run.parse_junit(tmp_path / "junit.xml", ALL[:2])


def test_rerun_classifies_what_a_base_run_does_with_each_failed_id(project, tmp_path):
    ids = [A, B, C, D]
    stored = {A: "was failing", B: "AssertionError: bad 2 at 0x?\nassert 2 == 1", C: "ValueError: other", D: "x"}
    again, ran = shard_run.pytest_run("fast", ids[:3], project, tmp_path)
    assert [classify(nodeid, stored[nodeid], again, ran) for nodeid in ids] == [
        "passes on base", "same on base", "differs on base", "base not run"]


@pytest.mark.parametrize("count, parallel", [(8, False), (9, True)])
def test_many_failed_ids_rerun_on_all_cores_by_file(project, tmp_path, monkeypatch, count, parallel):
    argvs = []
    monkeypatch.setattr(shard_run, "stream", lambda argv, env, cwd: argvs.append(argv) or (0, ""))
    monkeypatch.setattr(shard_run, "parse_junit", lambda *args, **kwargs: ({}, set()))
    shard_run.pytest_run("fast", [f"tests/t.py::t{number}" for number in range(count)], project, tmp_path)
    assert ("--dist" in argvs[0] and argvs[0][argvs[0].index("--dist") + 1] == "loadfile") == parallel
    assert ("-n" in argvs[0]) == parallel


def test_a_rerun_lists_the_flaky_ids_and_fails_only_when_one_fails_again(tmp_path, monkeypatch, capsys):
    sha, store = head(), DirStore(tmp_path / "store")
    store_results(store, sha, 1, [fake_result(sha, 1, 1, [A, B], [(A, "x"), (B, "y")])])
    args = ["rerun", "--sha", sha, "--tier", "fast", "--shards", "1", "--store", str(tmp_path / "store")]
    monkeypatch.setattr(shard_run, "pytest_run", lambda tier, ids, cwd, tmp: ({}, {A, B}))
    assert shard_run.main(args) == 0
    out = capsys.readouterr().out
    assert f"passed on rerun (flaky in the shard): {A}" in out and f"FLAKY in the shard (passed on rerun):\n  {A}\n  {B}" in out
    monkeypatch.setattr(shard_run, "pytest_run", lambda tier, ids, cwd, tmp: ({B: "y"}, {A, B}))
    assert shard_run.main(args) == 1
    assert f"failed again: {B}" in capsys.readouterr().out


def test_failed_ids_of_a_function_that_reruns_whole_are_dropped_from_the_targets(project, tmp_path, monkeypatch):
    argvs = []
    monkeypatch.setattr(shard_run, "stream", lambda argv, env, cwd: argvs.append(argv) or (0, ""))
    monkeypatch.setattr(shard_run, "parse_junit", lambda *args, **kwargs: ({}, set()))
    ids = ["tests/test_a.py::test_odd[x::y]", "tests/test_a.py::test_odd[a/b]", A]
    shard_run.pytest_run("fast", ids, project, tmp_path)
    assert [arg for arg in argvs[0] if arg.startswith("tests/")] == ["tests/test_a.py::test_odd", A]


def test_rerun_at_a_base_fetches_it_and_runs_only_the_ids_it_has(tmp_path, monkeypatch, capsys):
    sha, store, calls = head(), DirStore(tmp_path / "store"), []
    store_results(store, sha, 1, [fake_result(sha, 1, 1, [A, B, C, D], [(A, "x"), (B, "boom"), (D, "gone")])])

    def fake_git(*args, cwd=None):
        calls.append(args)
        if args[:2] == ("worktree", "add"):
            os.mkdir(args[3])
        return sha if args[0] == "rev-parse" else ""
    monkeypatch.setattr(shard_run, "git", fake_git)
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier, cwd: [A, B, C])
    monkeypatch.setattr(shard_run, "pytest_run", lambda tier, ids, cwd, tmp: calls.append(ids) or ({B: "boom"}, {A, B}))
    code = shard_run.main(["rerun", "--sha", sha, "--tier", "fast", "--shards", "1", "--store", str(tmp_path / "store"),
                           "--at", "origin/master"])
    assert code == 1
    assert ("fetch", "origin", "master") in calls and [A, B] in calls
    assert any(call[:2] == ("worktree", "add") and call[-1] == "FETCH_HEAD" for call in calls)
    assert capsys.readouterr().out.split("=== RERUN REPORT ===\n")[1].split("\n")[:3] == [
        f"passes on base: {A}", f"same on base: {B}", f"base not run: {D}"]


def test_a_full_tier_rerun_at_a_base_builds_lean_there_first(tmp_path, monkeypatch):
    sha, store, calls = head(), DirStore(tmp_path / "store"), []
    store_results(store, sha, 1, [fake_result(sha, 1, 1, [A], [(A, "x")], tier="full")], tier="full")
    monkeypatch.setattr(shard_run, "git", lambda *args, cwd=None: os.mkdir(args[3]) if args[:2] == ("worktree", "add")
                        else sha if args[0] == "rev-parse" else "")
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier, cwd: [A])
    monkeypatch.setattr(shard_run.subprocess, "run", lambda argv, cwd: calls.append((argv[1:], cwd.name)) or
                        subprocess.CompletedProcess(argv, 0))
    monkeypatch.setattr(shard_run, "pytest_run", lambda tier, ids, cwd, tmp: calls.append("pytest") or ({}, {A}))
    shard_run.main(["rerun", "--sha", sha, "--tier", "full", "--shards", "1", "--store", str(tmp_path / "store"),
                    "--at", "origin/master"])
    assert calls == [(["tools/lean_cache.py", "build"], "worktree"), "pytest"]


def test_the_result_holds_the_run_the_tables_the_machine_and_the_raw_lines(project, tmp_path, monkeypatch):
    shard_run.pytest_run("fast", ALL, project, tmp_path)
    monkeypatch.setattr(shard_run, "table_rows", lambda written: {"file_times": {"f": {"fast": 1.0}}, "file_memory": {"f": 2.0},
                                                           "tables_written": True})
    stamp = datetime.fromisoformat
    output = "noise\n=== 1 failed, 1 passed in 0.12s ===\nlean skips: 3\n"
    result = shard_run.build_result("sha", "fast", "2/5", ["pytest"], stamp("2026-01-01T00:00:00+00:00"),
                                    stamp("2026-01-01T00:01:30+00:00"), 1, output, ALL, tmp_path / "junit.xml",
                                    tmp_path / "base")
    assert {key: result[key] for key in ("sha", "tier", "index", "count", "elapsed", "exit_code", "summary",
                                         "lean_skips", "collected", "ran", "file_times", "file_memory",
                                         "junit_problem", "basetemp")} == {
        "sha": "sha", "tier": "fast", "index": 2, "count": 5, "elapsed": 90.0, "exit_code": 1,
        "summary": "1 failed, 1 passed in 0.12s", "lean_skips": "lean skips: 3", "collected": ALL,
        "ran": sorted(ALL), "file_times": {"f": {"fast": 1.0}}, "file_memory": {"f": 2.0}, "junit_problem": None,
        "basetemp": str(tmp_path / "base")}
    assert {failure["id"] for failure in result["failures"]} == {B, C, "tests/test_a.py::test_odd[x::y]"}
    assert result["nproc"] >= 1 and result["mem_total_kb"] > 0


def test_a_run_without_usable_junit_still_yields_a_failing_result_with_the_output_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(shard_run, "table_rows", lambda written: {"file_times": {}, "file_memory": {}, "tables_written": False})
    stamp = datetime.fromisoformat("2026-01-01T00:00:00+00:00")
    missing = shard_run.build_result("s", "fast", "1/2", [], stamp, stamp, 0, "x" * 5000 + "USAGE ERROR", ALL,
                                     tmp_path / "none.xml", tmp_path)
    assert missing["exit_code"] == 1 and missing["junit_problem"] == "no junit.xml"
    assert missing["output_tail"].endswith("USAGE ERROR") and missing["failures"] == [] and missing["ran"] == []
    (tmp_path / "foreign.xml").write_text('<testsuite><testcase classname="" name="tests.test_x"/></testsuite>')
    foreign = shard_run.build_result("s", "fast", "1/2", [], stamp, stamp, 2, "out", ALL, tmp_path / "foreign.xml",
                                     tmp_path)
    assert foreign["exit_code"] == 2 and "none of the collected ids" in foreign["junit_problem"]


def patch_run(monkeypatch, tmp_path, code, output):
    real_git = shard_run.git
    monkeypatch.setattr(shard_run, "git", lambda *args, **kwargs: "" if args[0] == "status" else real_git(*args, **kwargs))
    monkeypatch.setattr(shard_run, "MARKER", tmp_path / "done")
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier, shard: ALL)
    monkeypatch.setattr(shard_run, "stream", lambda argv, env: (code, output))
    monkeypatch.setattr(shard_run, "table_rows", lambda written: {"file_times": {}, "file_memory": {}, "tables_written": False})
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(shard_run.tempfile, "mkdtemp", lambda prefix: str(tmp_path / "tmp"))


def test_run_uploads_a_failing_result_when_pytest_leaves_no_junit(tmp_path, monkeypatch, capsys):
    patch_run(monkeypatch, tmp_path, 4, "ERROR: usage")
    assert not shard_run.MARKER.exists()
    assert shard_run.main(["run", "1/2", "--tier", "fast", "--store", str(tmp_path / "store")]) == 4
    key = shard_run.result_key(head(), "fast", 1, 2)
    uploaded = json.loads(DirStore(tmp_path / "store").get(key))
    assert uploaded["exit_code"] == 4 and "ERROR: usage" in uploaded["output_tail"] and uploaded["ran"] == []
    assert "JUNIT PROBLEM: no junit.xml" in capsys.readouterr().out
    assert shard_run.MARKER.read_text() == "4"


def test_run_refuses_a_dirty_checkout_before_running(tmp_path, monkeypatch, capsys):
    patch_run(monkeypatch, tmp_path, 0, "")
    monkeypatch.setattr(shard_run, "git", lambda *args, **kwargs: " M tests/conftest.py" if args[0] == "status" else "")
    monkeypatch.setattr(shard_run, "stream", lambda argv, env: pytest.fail("ran in a dirty checkout"))
    assert shard_run.main(["run", "1/2", "--tier", "fast", "--store", str(tmp_path / "store")]) == 1
    assert "not clean" in capsys.readouterr().out
    assert shard_run.MARKER.read_text() == "1"


def test_run_fails_when_the_upload_does(tmp_path, monkeypatch):
    patch_run(monkeypatch, tmp_path, 0, "")

    class Broken:
        def put(self, key, data):
            raise OSError("bucket down")
    monkeypatch.setattr(shard_run, "open_store", lambda directory: Broken())
    with pytest.raises(OSError, match="bucket down"):
        shard_run.main(["run", "1/2", "--tier", "fast"])
    assert shard_run.MARKER.read_text() == "1"


def test_run_writes_a_zero_marker_after_a_successful_run(tmp_path, monkeypatch):
    patch_run(monkeypatch, tmp_path, 0, "=== 1 passed in 0.1s ===")
    monkeypatch.setattr(shard_run, "build_result", lambda *args: {
        **fake_result("s", 1, 2, ALL), "failures": [], "junit_problem": None, "output_tail": "", "tables_written": False,
        "ran": ALL})
    assert shard_run.main(["run", "1/2", "--tier", "fast", "--store", str(tmp_path / "store")]) == 0
    assert shard_run.MARKER.read_text() == "0"


def test_an_exit_code_beyond_1_is_incomplete_even_when_only_the_expected_failure_is_listed(tmp_path, monkeypatch, capsys):
    sha, store = head(), DirStore(tmp_path / "store")
    golden = fake_result(sha, 1, 1, [shard_run.EXPECTED], [(shard_run.EXPECTED, "golden")], tier="full", exit_code=2)
    assert "exit code 2 is neither 0 nor 1" in shard_run.incomplete(golden)[0]
    golden["exit_code"] = 1
    assert shard_run.incomplete(golden) == []
    golden["exit_code"], golden["failures"] = 1, []
    assert "exit code 1 with no failure listed" in shard_run.incomplete(golden)[0]
    golden.update(exit_code=3, failures=[{"id": shard_run.EXPECTED, "message": "golden"}])
    store_results(store, "basesha", 1, [golden], tier="full")
    with pytest.raises(SystemExit, match="base basesha is incomplete"):
        shard_run.load_base(store, "basesha", "full")
    store_results(store, sha, 1, [golden], tier="full")
    args = ["rerun", "--sha", sha, "--tier", "full", "--shards", "1", "--store", str(tmp_path / "store")]
    with pytest.raises(SystemExit, match="incomplete shards"):
        shard_run.main(args)


def test_write_times_refuses_an_unfinished_shard_or_unexpected_failures(tmp_path, monkeypatch, capsys):
    sha, store = head(), DirStore(tmp_path / "store")
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ["t.py::a"])
    monkeypatch.setattr(shard_run, "merge_tables", lambda results: pytest.fail("merged"))
    result = fake_result(sha, 1, 1, ["t.py::a"], ran=[])
    result["tables_written"] = True
    store_results(store, sha, 1, [result])
    assert shard_run.main(collect_args(tmp_path, sha, 1, "--write-times")) == 1
    assert "refused: shards 1/1 are incomplete" in capsys.readouterr().out
    result.update(ran=["t.py::a"], failures=[{"id": "t.py::a", "message": "x"}], exit_code=1)
    store_results(store, sha, 1, [result])
    assert shard_run.main(collect_args(tmp_path, sha, 1, "--write-times")) == 1
    assert "refused: 1 unexpected failures" in capsys.readouterr().out


def test_write_times_refuses_an_incomplete_or_unclean_run_or_a_shard_without_tables(tmp_path, monkeypatch, capsys):
    sha, store = head(), DirStore(tmp_path / "store")
    one, two = fake_result(sha, 1, 2, ["t.py::a"]), fake_result(sha, 2, 2, ["t.py::b"])
    one["tables_written"], two["tables_written"] = True, False
    store_results(store, sha, 2, [one, two])
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ["t.py::a", "t.py::b"])
    monkeypatch.setattr(shard_run, "merge_tables", lambda results: pytest.fail("merged"))
    assert shard_run.main(collect_args(tmp_path, sha, 2, "--write-times")) == 1
    assert "--write-times refused: shards 2/2 wrote no tables" in capsys.readouterr().out
    two["tables_written"] = True
    store_results(store, sha, 2, [two])
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ["t.py::a", "t.py::b", "t.py::c"])
    assert shard_run.main(collect_args(tmp_path, sha, 2, "--write-times")) == 1
    assert "refused: the partition has problems" in capsys.readouterr().out
    assert shard_run.main(collect_args(tmp_path, sha, 3, "--write-times")) == 1
    assert "refused: shards 1/3, 2/3, 3/3 are missing" in capsys.readouterr().out


def test_changed_rows_keep_new_and_changed_rows_only():
    assert shard_run.changed_rows({"a": {"fast": 1.0}, "b": 2.0}, {"a": {"fast": 1.0}, "b": 3.0, "c": 4.0}) == {
        "b": 3.0, "c": 4.0}


def test_table_rows_report_the_changed_rows_then_restore_the_tables(tmp_path, monkeypatch):
    (tmp_path / "tests").mkdir()
    for table in shard_run.TABLES:
        (tmp_path / table).write_text('{"tests/test_a.py": 1.0}')
    for command in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", *command], cwd=tmp_path, check=True)
    monkeypatch.setattr(shard_run, "ROOT", tmp_path)
    assert shard_run.table_rows(False) == {"file_times": {}, "file_memory": {}, "tables_written": False}
    (tmp_path / shard_run.TABLES[0]).write_text('{"tests/test_a.py": 2.0, "tests/test_b.py": 3.0}')
    assert shard_run.table_rows(True) == {"file_times": {"tests/test_a.py": 2.0, "tests/test_b.py": 3.0},
                                          "file_memory": {}, "tables_written": True}
    assert (tmp_path / shard_run.TABLES[0]).read_text() == '{"tests/test_a.py": 1.0}'


def test_write_times_merges_the_shards_rows_into_the_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(tests.conftest, "suite_files", lambda: ["tests/test_a.py", "tests/test_b.py"])
    (tmp_path / "tests").mkdir()
    for name in ("test_a.py", "test_b.py"):
        (tmp_path / "tests" / name).write_text("")
    (tmp_path / "tests/file_times.json").write_text(json.dumps({"tests/test_a.py": {"fast": 1.0}}))
    (tmp_path / "tests/file_memory.json").write_text(json.dumps({"tests/test_a.py": 1.0}))
    monkeypatch.setattr(shard_run, "ROOT", tmp_path)
    one, two = fake_result("s", 1, 2, []), fake_result("s", 2, 2, [])
    one.update(file_times={"tests/test_a.py": {"fast": 2.0}}, file_memory={"tests/test_a.py": 1.5})
    two.update(file_times={"tests/test_b.py": {"fast": 3.0}, "tests/gone.py": {"fast": 1.0}},
               file_memory={"tests/test_b.py": 0.5})
    shard_run.merge_tables([one, two])
    assert json.loads((tmp_path / "tests/file_times.json").read_text()) == {"tests/test_a.py": {"fast": 2.0},
                                                                            "tests/test_b.py": {"fast": 3.0}}
    assert json.loads((tmp_path / "tests/file_memory.json").read_text()) == {"tests/test_a.py": 1.5,
                                                                             "tests/test_b.py": 0.5}


def test_write_times_merges_a_split_files_rows_by_the_machine_that_collected_each_test(tmp_path, monkeypatch):
    monkeypatch.setattr(tests.conftest, "suite_files", lambda: ["tests/test_s.py"])
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_s.py").write_text("")
    (tmp_path / "tests/file_times.json").write_text(json.dumps({"tests/test_s.py": {"fast": {"a": 1.0, "b": 1.0}}}))
    (tmp_path / "tests/file_memory.json").write_text(json.dumps({"tests/test_s.py": 4.0}))
    monkeypatch.setattr(shard_run, "ROOT", tmp_path)
    one = fake_result("s", 1, 2, ["tests/test_s.py::a"])
    two = fake_result("s", 2, 2, ["tests/test_s.py::b"])
    one.update(file_times={"tests/test_s.py": {"fast": {"a": 2.0, "b": 1.0}}}, file_memory={"tests/test_s.py": 4.5})
    two.update(file_times={"tests/test_s.py": {"fast": {"a": 1.0, "b": 3.0}}}, file_memory={"tests/test_s.py": 6.0})
    shard_run.merge_tables([one, two])
    assert json.loads((tmp_path / "tests/file_times.json").read_text()) == {
        "tests/test_s.py": {"fast": {"a": 2.0, "b": 3.0}}}
    assert json.loads((tmp_path / "tests/file_memory.json").read_text()) == {"tests/test_s.py": 6.0}
