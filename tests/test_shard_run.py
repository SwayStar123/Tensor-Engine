"""`tools/shard_run.py`: partition and failure bookkeeping over a local store, JUnit parsing with a real pytest run."""
import json
import subprocess

import pytest

from tools import shard_run
from tools.shard_run import DirStore, classify, normalise, partition_problems, result_key

SUITE = {"test_a.py": "import pytest\n\n"
                      "def test_ok():\n    pass\n\n"
                      "@pytest.mark.parametrize('x', [1, 2])\ndef test_param(x):\n    assert x == 1, f'bad {x} at 0x7f3a'\n\n"
                      "class TestC:\n    def test_m(self):\n        raise ValueError('boom')\n"}


@pytest.fixture(autouse=True)
def no_addopts(monkeypatch):
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)


def head():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=shard_run.ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def fake_result(sha, index, count, collected, failures=(), tier="fast"):
    return {"sha": sha, "tier": tier, "index": index, "count": count, "collected": collected, "elapsed": 10.0 * index,
            "summary": f"{len(failures)} failed in {index}.00s", "lean_skips": "lean skips: 0", "exit_code": 0,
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
        (root / name).write_text(source)
    return root


def test_partition_check_catches_a_missing_a_duplicated_and_an_extra_id():
    expected = ["t.py::a", "t.py::b", "t.py::c"]
    assert partition_problems({1: ["t.py::a"], 2: ["t.py::b", "t.py::c"]}, expected) == []
    assert partition_problems({1: ["t.py::a"], 2: ["t.py::b"]}, expected) == ["in no shard: t.py::c"]
    assert partition_problems({1: ["t.py::a", "t.py::b"], 2: ["t.py::b", "t.py::c"]}, expected) == [
        "in shards 1 and 2: t.py::b"]
    assert partition_problems({1: ["t.py::a", "t.py::z"], 2: ["t.py::b", "t.py::c"]}, expected) == [
        "not collected at this sha: t.py::z"]


def test_messages_normalise_addresses_and_tmp_paths_but_not_floats():
    first = "<Foo object at 0x7f3a1c> failed in /tmp/pytest-of-root/pytest-3/test_x0/out.json"
    second = "<Foo object at 0x55aa> failed in /tmp/pytest-of-user/pytest-9/test_x4/out.json"
    assert normalise(first) == normalise(second) == "<Foo object at 0x?> failed in <tmp>"
    assert normalise("err 1.0000001") != normalise("err 1.0000002")


def test_failures_are_classified_against_the_base():
    base_failures = {"t::same": "boom 0x1", "t::differs": "other"}
    base_ids = {"t::same", "t::differs", "t::passes"}
    verdict = lambda nodeid: classify(nodeid, "boom 0x2", base_failures, base_ids)
    assert [verdict(nodeid) for nodeid in ("t::same", "t::differs", "t::passes", "t::new")] == [
        "same on base", "differs on base", "passes on base", "base not run"]


def test_collect_reports_a_missing_shard_failures_and_their_base_classes(tmp_path, monkeypatch, capsys):
    sha, store = head(), DirStore(tmp_path / "store")
    ids = ["t.py::a", "t.py::b", "t.py::c"]
    store_results(store, sha, 3, [fake_result(sha, 1, 3, ids[:1], [("t.py::a", "boom 0x1")]),
                                  fake_result(sha, 2, 3, ids[1:2], [("t.py::b", "x")])])
    store_results(store, "basesha", 1, [fake_result("basesha", 1, 1, ids, [("t.py::a", "boom 0x9")])])
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ids)
    code = shard_run.main(["collect", "--sha", sha, "--tier", "fast", "--shards", "3", "--store", str(tmp_path / "store"),
                           "--base", "basesha"])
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
    args = ["collect", "--sha", sha, "--tier", "fast", "--shards", "2", "--store", str(tmp_path / "store")]
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ["t.py::a", "t.py::b"])
    assert shard_run.main(args) == 0
    assert "partition: ok" in capsys.readouterr().out
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ["t.py::a", "t.py::b", "t.py::c"])
    assert shard_run.main(args) == 1
    assert "in no shard: t.py::c" in capsys.readouterr().out


def test_collect_refuses_a_checkout_at_another_sha(tmp_path):
    with pytest.raises(SystemExit, match="must be at deadbeef"):
        shard_run.main(["collect", "--sha", "deadbeef", "--tier", "fast", "--shards", "1", "--store", str(tmp_path)])


def test_prompts_name_the_sha_the_shard_and_the_tier_setup(capsys):
    assert shard_run.main(["prompts", "--shards", "3", "--tier", "full", "--ref", "train", "--sha", "abc123"]) == 0
    prompts = capsys.readouterr().out.split("\n\n")
    assert len(prompts) == 3
    for index, prompt in enumerate(prompts, 1):
        assert f"git fetch origin train && git checkout --detach abc123 && sh tools/bootstrap.sh --lean && " \
               f"python tools/shard_run.py run {index}/3 --tier full" in prompt
        assert "never regenerate tests/golden/execution.txt" in prompt
    shard_run.main(["prompts", "--shards", "1", "--tier", "fast", "--ref", "train", "--sha", "abc123"])
    assert "sh tools/bootstrap.sh &&" in capsys.readouterr().out


def test_junit_parse_maps_ids_failures_messages_and_durations(project, tmp_path):
    ids = ["test_a.py::test_ok", "test_a.py::test_param[1]", "test_a.py::test_param[2]", "test_a.py::TestC::test_m"]
    failures, ran = shard_run.pytest_run("fast", ids, project, tmp_path)
    assert set(ran) == set(ids)
    assert failures == {"test_a.py::test_param[2]": "AssertionError: bad 2 at 0x7f3a\nassert 2 == 1",
                        "test_a.py::TestC::test_m": "ValueError: boom"}
    _, durations, _ = shard_run.parse_junit(tmp_path / "junit.xml", ids)
    assert set(durations) == set(ids)


def test_rerun_classifies_what_a_base_run_does_with_each_failed_id(project, tmp_path):
    ids = ["test_a.py::test_ok", "test_a.py::test_param[2]", "test_a.py::TestC::test_m", "test_a.py::test_gone"]
    stored = {"test_a.py::test_ok": "was failing", "test_a.py::test_param[2]": "AssertionError: bad 2 at 0x1\nassert 2 == 1",
              "test_a.py::TestC::test_m": "ValueError: other", "test_a.py::test_gone": "x"}
    again, ran = shard_run.pytest_run("fast", ids[:3], project, tmp_path)
    assert [classify(nodeid, stored[nodeid], again, ran) for nodeid in ids] == [
        "passes on base", "same on base", "differs on base", "base not run"]


def test_changed_rows_keep_new_and_changed_rows_only():
    assert shard_run.changed_rows({"a": {"fast": 1.0}, "b": 2.0}, {"a": {"fast": 1.0}, "b": 3.0, "c": 4.0}) == {
        "b": 3.0, "c": 4.0}


def test_the_result_holds_the_run_the_tables_the_machine_and_the_raw_lines(project, tmp_path, monkeypatch):
    ids = ["test_a.py::test_ok", "test_a.py::test_param[2]"]
    shard_run.pytest_run("fast", ids, project, tmp_path)
    monkeypatch.setattr(shard_run, "table_rows", lambda: {"file_times": {"f": {"fast": 1.0}}, "file_memory": {"f": 2.0}})
    stamp = shard_run.datetime.fromisoformat
    output = "noise\n=== 1 failed, 1 passed in 0.12s ===\nlean skips: 3\n"
    result = shard_run.build_result("sha", "fast", "2/5", ["pytest"], stamp("2026-01-01T00:00:00+00:00"),
                                    stamp("2026-01-01T00:01:30+00:00"), 1, output, ids, tmp_path / "junit.xml")
    assert {key: result[key] for key in ("sha", "tier", "index", "count", "elapsed", "exit_code", "summary",
                                         "lean_skips", "collected", "file_times", "file_memory")} == {
        "sha": "sha", "tier": "fast", "index": 2, "count": 5, "elapsed": 90.0, "exit_code": 1,
        "summary": "1 failed, 1 passed in 0.12s", "lean_skips": "lean skips: 3", "collected": ids,
        "file_times": {"f": {"fast": 1.0}}, "file_memory": {"f": 2.0}}
    assert [failure["id"] for failure in result["failures"]] == ["test_a.py::test_param[2]"]
    assert set(result["durations"]) == set(ids)
    assert result["nproc"] >= 1 and result["mem_total_kb"] > 0
