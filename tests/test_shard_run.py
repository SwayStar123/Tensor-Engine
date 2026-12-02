"""`tools/shard_run.py`: partition and failure bookkeeping over a local store, JUnit parsing with a real pytest run."""
import inspect
import json
import os
import subprocess
import sys
from datetime import datetime

import pytest

import tests.conftest
from tools import shard_run
from tools.shard_run import DirStore, classify, normalise, outcomes, partition_problems, result_key

SUITE = {"tests/test_a.py": "import pytest\n\n"
                      "def test_ok():\n    pass\n\n"
                      "@pytest.mark.parametrize('x', [1, 2])\ndef test_param(x):\n    assert x == 1, f'bad {x} at 0x7f3a'\n\n"
                      "class TestC:\n    def test_m(self):\n        raise ValueError('boom')\n\n"
                      "@pytest.mark.parametrize('x', ['a/b', 'x::y', 'é'])\ndef test_odd(x):\n    assert x != 'x::y'\n"}
PHASES = ("import pytest\n\n"
          "@pytest.fixture\ndef broken():\n    raise RuntimeError('no setup')\n\n"
          "@pytest.fixture\ndef bad_teardown():\n    yield\n    raise OSError('no teardown')\n\n"
          "def test_setup(broken):\n    pass\n\n"
          "def test_both(bad_teardown):\n    assert 0\n\n"
          "@pytest.mark.skipif(True, reason='never')\ndef test_skipped():\n    pass\n\n"
          "@pytest.mark.xfail(strict=True)\ndef test_xfailed():\n    assert 0\n\n"
          "def test_golden():\n    pytest.fail('execution.txt dump differs from its golden (3 lines)')\n\n"
          "@pytest.mark.xfail(run=False)\ndef test_notrun():\n    pass\n")
A, B, C, D = (f"tests/test_a.py::{name}" for name in ("test_ok", "test_param[2]", "TestC::test_m", "test_gone"))
ALL = ["tests/test_a.py::test_ok", "tests/test_a.py::test_param[1]", B, C, "tests/test_a.py::test_odd[a/b]",
       "tests/test_a.py::test_odd[x::y]", "tests/test_a.py::test_odd[\\xe9]"]
PHASE_IDS = [f"tests/test_b.py::test_{name}" for name in ("setup", "both", "skipped", "xfailed", "golden", "notrun")]
INV = "inv1"


@pytest.fixture(autouse=True)
def no_inherited_options(monkeypatch):
    for name in shard_run.INHERITED:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def full_record(tmp_path, monkeypatch):
    """A full-tier run recorded at HEAD, so a fast-tier `--write-times` may write (`full_tier_refusal`)."""
    monkeypatch.setattr(shard_run, "FULL_RECORD", tmp_path / "full_tier.json")
    shard_run.FULL_RECORD.write_text(json.dumps({"sha": head(), "invocation": "f", "failures": {}}))
    return shard_run.FULL_RECORD


@pytest.fixture
def skips(tmp_path, monkeypatch):
    """An empty tests/expected_skips.txt; a test appends the ids it approves."""
    monkeypatch.setattr(shard_run, "EXPECTED_SKIPS", tmp_path / "expected_skips.txt")
    shard_run.EXPECTED_SKIPS.write_text("# approved\n")
    return shard_run.EXPECTED_SKIPS


def head():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=shard_run.ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def failure(nodeid, message, crash="t.py:1: AssertionError", phase="call"):
    return {"id": nodeid, "outcome": "failed", "called": phase != "setup", "phase": phase, "message": message,
            "crash": crash}


def fake_result(sha, index, count, collected, failures=(), tier="fast", ran=None, exit_code=None, invocation=INV,
                skipped=(), repeated=(), uncalled=()):
    """``failures``: (id, message) pairs or `failure` dicts."""
    failures = [case if isinstance(case, dict) else failure(*case) for case in failures]
    return {"sha": sha, "tier": tier, "invocation": invocation, "index": index, "count": count, "collected": collected,
            "elapsed": 10.0 * index, "ran": collected if ran is None else ran, "root": "/co", "basetemp": "/bt",
            "junit_problem": None, "summary": f"{len(failures)} failed in {index}.00s", "lean_skips": "lean skips: 0",
            "exit_code": int(bool(failures)) if exit_code is None else exit_code, "failures": failures,
            "skipped": list(skipped), "repeated": list(repeated), "uncalled": list(uncalled),
            "file_times": {}, "file_memory": {}}


def store_results(store, sha, count, results, tier="fast", invocation=INV):
    for result in results:
        store.put(result_key(sha, tier, invocation, result["index"], count), json.dumps(result).encode())


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    for name, source in SUITE.items():
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(source)
    (root / "pytest.ini").write_text("[pytest]\n")     # the project, not an enclosing checkout, is the rootdir
    (root / "conftest.py").write_text(f"import pytest\nCALLED = {tests.conftest.CALLED!r}\n\n\n"
                                      + inspect.getsource(tests.conftest.pytest_pyfunc_call))    # the shipped hook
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


def test_messages_keep_bare_hex_values_operands_and_paths_that_only_share_a_prefix():
    rules = ("/tmp/shard-1/base", "/srv/vm/Tensor-Engine")
    assert normalise("wrong data at 0x1234", *rules) != normalise("wrong data at 0x5678", *rules)
    assert normalise("assert 0.31 < 0.3 at 0x10", *rules) == "assert 0.31 < 0.3 at 0x10"
    for path in ("/tmp/shard-1/base2/x", "/srv/vm/Tensor-Engine.old/t.py", "/tmp/shard-1/base-x"):
        assert normalise(path, *rules) == path
    workers = [f"/tmp/shard-1/base/popen-gw{index}/test_x0/f" for index in (0, 3)]
    assert {normalise(path, *rules) for path in workers} == {"<tmp>/<worker>/test_x0/f"}
    assert normalise("/tmp/shard-1/base/popen-gw3x/f", *rules) == "<tmp>/popen-gw3x/f"
    for log in ("popen-gw2.log", "popen-gw7.log"):     # a worker log, not a worker directory
        assert normalise(f"/tmp/shard-1/base/{log}", *rules) == f"<tmp>/{log}"
    assert normalise("/tmp/shard-1/base/popen-gw2.", *rules) == "<tmp>/<worker>."
    assert normalise("<status at 0x1>", *rules) != normalise("<status at 0x2>", *rules)
    assert normalise("<function f at 0x1>", *rules) == "<function f at 0x1>"
    assert normalise("/mnt/tmp/shard-1/base/f", *rules) == "/mnt/tmp/shard-1/base/f"
    assert normalise("no '/tmp/shard-1/base'; not in /srv/vm/Tensor-Engine.", *rules) == "no '<tmp>'; not in <root>."
    assert normalise("/co/base/x and /co/x", "/co/base", "/co") == "<tmp>/x and <root>/x"    # basetemp in the root


def failures_of(*cases):
    return shard_run.failure_map([fake_result("s", 1, 1, [], cases)])


def test_failures_are_classified_against_the_base_by_phase_exception_location_and_normalised_message():
    here = failures_of(failure("t::same", "<A object at 0x7f> boom", "t.py:3: ValueError"),
                       failure("t::message", "boom 1", "t.py:3: ValueError"),
                       failure("t::type", "boom", "t.py:3: KeyError"), failure("t::line", "boom", "t.py:4: ValueError"),
                       failure("t::phase", "boom", "t.py:3: ValueError", "setup"),
                       failure("t::bare", "boom", None), ("t::passes", "x"), ("t::new", "x"))
    base = failures_of(failure("t::same", "<A object at 0x55> boom", "t.py:3: ValueError"),
                       failure("t::message", "boom 2", "t.py:3: ValueError"),
                       *(failure(nodeid, "boom", "t.py:3: ValueError") for nodeid in
                         ("t::type", "t::line", "t::phase", "t::bare")))
    base_ids = {"t::same", "t::message", "t::type", "t::line", "t::phase", "t::bare", "t::passes"}
    assert {nodeid: classify(nodeid, cases, base, base_ids) for nodeid, cases in here.items()} == {
        "t::same": "same on base", "t::message": "differs on base", "t::type": "differs on base",
        "t::line": "same on base", "t::phase": "differs on base", "t::bare": "unidentified (no crash line)",
        "t::passes": "passes on base", "t::new": "base not run"}


def test_a_moved_line_is_the_same_failure_and_a_lost_worker_on_both_sides_is_its_own_class():
    """Line numbers are normalised in the crash line and the message (an edit above a failing assert moves it); a
    worker crash on both sides is `crash on base too`, outside bar (a); a crash on one side only is not."""
    lost = 'failed on setup with "worker \'gw{}\' crashed while running \'t::{}\'"'
    here = failures_of(failure("t::moved", "assert at t.py:238", "t.py:238: AssertionError"),
                       failure("t::other", "assert 1", "u.py:9: AssertionError"),
                       failure("t::crash", lost.format(1, "crash"), None, "setup"),
                       failure("t::once", lost.format(2, "once"), None, "setup"))
    base = failures_of(failure("t::moved", "assert at t.py:230", "t.py:230: AssertionError"),
                       failure("t::other", "assert 1", "t.py:9: AssertionError"),
                       failure("t::crash", lost.format(3, "crash"), None, "setup"),
                       failure("t::once", "boom", "t.py:3: ValueError"))
    ids = set(here)
    assert {nodeid: classify(nodeid, cases, base, ids) for nodeid, cases in here.items()} == {
        "t::moved": "same on base", "t::other": "differs on base", "t::crash": "crash on base too",
        "t::once": "unidentified (no crash line)"}
    assert "crash on base too" not in shard_run.BAR_A
    assert normalise("x.py:12 at 1.5:3", "/b", "/r") == "x.py:<line> at 1.5:3"


def collect_args(tmp_path, sha, shards, *extra, invocation=INV, ref="cl-train-v1"):
    return ["collect", "--sha", sha, "--ref", ref, "--tier", "fast", "--shards", str(shards), "--store",
            str(tmp_path / "store"), "--invocation", invocation, *extra]


def test_collect_reports_a_missing_shard_failures_and_their_base_classes(tmp_path, monkeypatch, capsys, skips):
    sha, store = head(), DirStore(tmp_path / "store")
    ids = ["t.py::a", "t.py::b", "t.py::c"]
    store_results(store, sha, 3, [fake_result(sha, 1, 3, ids[:1], [("t.py::a", "boom")]),
                                  fake_result(sha, 2, 3, ids[1:2], [("t.py::b", "x")])])
    store_results(store, "basesha", 1, [fake_result("basesha", 1, 1, ids, [("t.py::a", "boom")], invocation="b1")],
                  invocation="b1")
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ids)
    code = shard_run.main(collect_args(tmp_path, sha, 3, "--base", "basesha", "b1"))
    out = capsys.readouterr().out
    assert code == 1
    assert "MISSING shards: 3/3" in out
    assert "shard 2/3: 1 failed in 2.00s | 20s" in out
    assert "train wall time (max elapsed): 20s; summed: 30s" in out
    assert "FAILED t.py::a [same on base] (call)" in out
    assert "FAILED t.py::b [passes on base] (call)" in out


def test_collect_reads_only_its_invocation(tmp_path, monkeypatch, capsys, skips):
    sha, store = head(), DirStore(tmp_path / "store")
    store_results(store, sha, 1, [fake_result(sha, 1, 1, ["t.py::a"], invocation="old")], invocation="old")
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ["t.py::a"])
    assert shard_run.main(collect_args(tmp_path, sha, 1, invocation="new")) == 1
    assert "MISSING shards: 1/1" in capsys.readouterr().out
    store_results(store, sha, 1, [fake_result(sha, 1, 1, ["t.py::a"], invocation="old")], invocation="new")
    with pytest.raises(SystemExit, match="names another run"):
        shard_run.main(collect_args(tmp_path, sha, 1, invocation="new"))
    assert shard_run.main(collect_args(tmp_path, sha, 1, invocation="old")) == 0


def test_collect_with_every_shard_checks_the_partition_against_the_collection(tmp_path, monkeypatch, capsys, skips):
    sha, store = head(), DirStore(tmp_path / "store")
    store_results(store, sha, 2, [fake_result(sha, 1, 2, ["t.py::a"]), fake_result(sha, 2, 2, ["t.py::b"])])
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ["t.py::a", "t.py::b"])
    assert shard_run.main(collect_args(tmp_path, sha, 2)) == 0
    assert "partition: ok" in capsys.readouterr().out
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ["t.py::a", "t.py::b", "t.py::c"])
    assert shard_run.main(collect_args(tmp_path, sha, 2)) == 1
    assert "in no shard: t.py::c" in capsys.readouterr().out


def test_collect_fails_a_shard_that_did_not_run_everything_or_exited_unexplained(tmp_path, monkeypatch, capsys, skips):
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


def test_a_skip_is_incomplete_unless_baselined_and_a_repeated_or_uncalled_id_always(tmp_path, monkeypatch, capsys,
                                                                                    skips):
    sha, store = head(), DirStore(tmp_path / "store")
    ids = ["t.py::a", "t.py::b"]
    store_results(store, sha, 1, [fake_result(sha, 1, 1, ids, skipped=["t.py::a"])])
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ids)
    assert shard_run.main(collect_args(tmp_path, sha, 1)) == 1
    assert "INCOMPLETE: 1 skips are not in expected_skips.txt (first: t.py::a)" in capsys.readouterr().out
    skips.write_text("# approved\nt.py::a  # platform\n")
    assert shard_run.main(collect_args(tmp_path, sha, 1)) == 0
    store_results(store, sha, 1, [fake_result(sha, 1, 1, ids, repeated=["t.py::b"])])
    assert shard_run.main(collect_args(tmp_path, sha, 1)) == 1
    assert "INCOMPLETE: 1 ids have more than one outcome (first: t.py::b)" in capsys.readouterr().out
    skips.write_text("# approved\nt.py::b\n")     # an approved skip does not excuse an uncalled id
    store_results(store, sha, 1, [fake_result(sha, 1, 1, ids, uncalled=["t.py::b"])])
    assert shard_run.main(collect_args(tmp_path, sha, 1)) == 1
    assert "INCOMPLETE: 1 ids never ran their test function (first: t.py::b)" in capsys.readouterr().out


def test_the_committed_skip_baseline_lists_ids_only():
    assert shard_run.expected_skips() and all("::" in nodeid and " " not in nodeid for nodeid in shard_run.expected_skips())


def full_collect(tmp_path, sha, cases):
    store = DirStore(tmp_path / "store")
    store_results(store, sha, 1, [fake_result(sha, 1, 1, [shard_run.EXPECTED], cases, tier="full")], tier="full")
    return shard_run.main(["collect", "--sha", sha, "--ref", "cl-train-v1", "--tier", "full", "--shards", "1",
                           "--store", str(tmp_path / "store"), "--invocation", INV])


def test_the_execution_golden_is_excused_only_for_its_call_phase_golden_mismatch(tmp_path, monkeypatch, capsys, skips):
    sha, golden = head(), shard_run.EXPECTED
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: [golden])
    mismatch = f"{shard_run.GOLDEN_MISMATCH} (3 lines); regenerate"
    assert full_collect(tmp_path, sha, [failure(golden, mismatch, "tests/test_behaviour_dump.py:28: Failed")]) == 0
    out = capsys.readouterr().out
    assert "failures: 0" in out and f"excused: {golden} failing in its call" in out
    for case in (failure(golden, f'failed on setup with "{mismatch}"', "x.py:1: Failed", "setup"),
                 failure(golden, "ImportError: no module", "x.py:1: ImportError"),
                 failure(golden, "AssertionError: execution.txt dump records a failure", "x.py:1: AssertionError")):
        assert full_collect(tmp_path, sha, [case]) == 1
        assert f"FAILED {golden} ({case['phase']})" in capsys.readouterr().out
    assert full_collect(tmp_path, sha, [failure(golden, mismatch), failure(golden, "teardown", phase="teardown")]) == 1
    assert f"FAILED {golden} (teardown)" in capsys.readouterr().out


def test_the_environment_prepends_the_checkout_to_an_existing_pythonpath(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", "/elsewhere")
    assert shard_run.environment("fast", tmp_path)["PYTHONPATH"] == f"{tmp_path}{os.pathsep}/elsewhere"
    monkeypatch.delenv("PYTHONPATH")
    assert shard_run.environment("fast", tmp_path)["PYTHONPATH"] == str(tmp_path)


def test_an_incomplete_base_is_refused_never_classified(tmp_path, monkeypatch, capsys, skips):
    sha, store = head(), DirStore(tmp_path / "store")
    ids = ["t.py::a", "t.py::b"]
    store_results(store, sha, 1, [fake_result(sha, 1, 1, ids, [("t.py::a", "boom")])])
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ids)
    store_results(store, "halfbase", 2, [fake_result("halfbase", 1, 2, ids[:1])])
    with pytest.raises(SystemExit, match="incomplete or mixed"):
        shard_run.main(collect_args(tmp_path, sha, 1, "--base", "halfbase", INV))
    store_results(store, "skippedbase", 1, [fake_result("skippedbase", 1, 1, ids, ran=ids[:1])])
    with pytest.raises(SystemExit, match="1 collected ids did not run"):
        shard_run.main(collect_args(tmp_path, sha, 1, "--base", "skippedbase", INV))
    with pytest.raises(SystemExit, match="no base results for emptybase"):
        shard_run.main(collect_args(tmp_path, sha, 1, "--base", "emptybase", INV))
    store_results(store, "otherbase", 1, [fake_result("otherbase", 1, 1, ids)], invocation="other")
    with pytest.raises(SystemExit, match="no base results for otherbase"):
        shard_run.main(collect_args(tmp_path, sha, 1, "--base", "otherbase", INV))


def test_collect_refuses_a_checkout_at_another_sha(tmp_path):
    with pytest.raises(SystemExit, match="must be at deadbeef"):
        shard_run.main(["collect", "--sha", "deadbeef", "--ref", "cl-train-v1", "--tier", "fast", "--shards", "1",
                        "--store", str(tmp_path), "--invocation", INV])


def test_prompts_mint_an_invocation_and_name_it_the_sha_the_shard_and_the_tier_setup(capsys):
    assert shard_run.main(["prompts", "--shards", "3", "--tier", "full", "--ref", "train", "--sha", "abc123"]) == 0
    header, *prompts = capsys.readouterr().out.split("\n\n")
    invocation = header.removeprefix("invocation: ")
    assert len(prompts) == 3 and len(invocation) == 32
    for index, prompt in enumerate(prompts, 1):
        assert f"git fetch origin train && git checkout --detach abc123 && sh tools/bootstrap.sh --lean." in prompt
        assert f"setsid nohup python tools/shard_run.py run {index}/3 --tier full --invocation {invocation} > " \
               "/tmp/shard_run.log 2>&1 < /dev/null &" in prompt
        assert "until [ -f /tmp/shard_run.done ]" in prompt
        assert "never regenerate tests/golden/execution.txt" in prompt
    shard_run.main(["prompts", "--shards", "1", "--tier", "fast", "--ref", "train", "--sha", head()])
    out = capsys.readouterr().out
    assert "sh tools/bootstrap.sh." in out and invocation not in out


def test_fast_train_prompts_are_refused_before_any_vm_without_a_recent_passing_full_run(capsys, full_record):
    def prompts(tier, ref):
        return shard_run.main(["prompts", "--shards", "1", "--tier", tier, "--ref", ref, "--sha", head()])
    full_record.write_text(json.dumps({"sha": head(), "invocation": "f", "failures": {"t.py::b": "passes on base"}}))
    with pytest.raises(SystemExit, match="refused before any VM: the full-tier run .* has 1 failures neither"):
        prompts("fast", "cl-train-v1")
    full_record.unlink()
    with pytest.raises(SystemExit, match="no full-tier run is recorded"):
        prompts("fast", "cl-train-v1")
    assert prompts("full", "cl-train-v1") == 0
    assert "invocation: " in capsys.readouterr().out
    assert prompts("fast", "cl-task") == 0                    # a task PR's fast tier: the note, then its prompts
    out, err = capsys.readouterr()
    assert "invocation: " in out and err == "full tier: no full-tier run is recorded: run the full tier\n"


@pytest.mark.parametrize("tier", ["fast", "full"])
def test_each_tiers_argv_is_accepted_by_the_repos_conftest_with_the_documented_four_workers(tmp_path, tier):
    argv = [*shard_run.run_argv(tier, "1/1", tmp_path), "--collect-only", "-q", "tests/test_shard_run.py"]
    done = subprocess.run(argv, cwd=shard_run.ROOT, env=shard_run.environment(tier), capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (shard_run.FAST[1] in argv) == (tier == "fast") and "--write-file-times" in argv
    assert shard_run.FAST[1] in tests.conftest.CLASS_SELECTIONS      # measured and weighed by whole classes
    assert argv[argv.index("-n") + 1] == "4"


@pytest.mark.parametrize("expression", ["slow", "not slow", "not lean"])
def test_the_conftest_refuses_the_table_options_with_a_marker_expression_other_than_whole_classes(tmp_path, expression):
    argv = [*shard_run.run_argv("full", "1/1", tmp_path), "-m", expression, "--collect-only", "-q",
            "tests/test_shard_run.py"]
    done = subprocess.run(argv, cwd=shard_run.ROOT, env=shard_run.environment("full"), capture_output=True, text=True)
    assert done.returncode == pytest.ExitCode.USAGE_ERROR
    assert "needs a complete run, not -m" in done.stderr


def test_collected_ids_keep_the_test_node_ids_only(project):
    ids = shard_run.collected_ids("fast", cwd=project)
    assert sorted(ids) == sorted(ALL)
    assert not any("outside" in nodeid for nodeid in ids)


def test_the_inventory_collects_without_the_ini_addopts(project):
    (project / "pytest.ini").write_text("[pytest]\naddopts = -k test_ok\n")
    assert sorted(shard_run.collected_ids("fast", cwd=project)) == sorted(ALL)


@pytest.mark.parametrize("name", shard_run.INHERITED)
def test_an_inherited_pytest_option_is_refused_by_the_inventory_and_the_shard_run(project, tmp_path, monkeypatch, name,
                                                                                  four_cores):
    monkeypatch.setenv(name, "--ignore=tests/test_a.py")
    with pytest.raises(SystemExit, match=f"refusing to run: {name}"):
        shard_run.collected_ids("fast", cwd=project)
    patch_run(monkeypatch, tmp_path, 0, "")
    with pytest.raises(SystemExit, match=f"refusing to run: {name}"):
        shard_run.main(run_args(tmp_path))
    assert shard_run.MARKER.read_text() == "1"


def test_the_repos_conftest_marks_a_called_test_in_junit(tmp_path):
    argv = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", f"--junitxml={tmp_path / 'j.xml'}",
            "tests/test_shard_run.py::test_changed_rows_keep_new_and_changed_rows_only"]
    subprocess.run(argv, cwd=shard_run.ROOT, env=shard_run.environment("fast"), capture_output=True, check=True)
    nodeid = "tests/test_shard_run.py::test_changed_rows_keep_new_and_changed_rows_only"
    assert shard_run.parse_junit(tmp_path / "j.xml", [nodeid]) == {nodeid: [{"outcome": "passed", "called": True}]}


def test_junit_parse_maps_ids_failures_and_crash_lines_for_special_characters(project, tmp_path):
    code, records = shard_run.pytest_run("fast", ["tests/test_a.py"], ALL, project, tmp_path)
    assert code == 1 and set(records) == set(ALL)
    failures = {case["id"]: (case["phase"], case["message"], case["crash"]) for case in outcomes(records)[0]}
    assert failures == {B: ("call", "AssertionError: bad 2 at 0x7f3a\nassert 2 == 1", "tests/test_a.py:8: AssertionError"),
                        C: ("call", "ValueError: boom", "tests/test_a.py:12: ValueError"),
                        "tests/test_a.py::test_odd[x::y]": ("call", "AssertionError: assert 'x::y' != 'x::y'",
                                                            "tests/test_a.py:16: AssertionError")}


def test_junit_outcomes_are_phase_aware(project, tmp_path):
    (project / "tests/test_b.py").write_text(PHASES)
    code, records = shard_run.pytest_run("fast", ["tests/test_b.py"], PHASE_IDS, project, tmp_path)
    setup, both, skipped, xfailed, golden, notrun = PHASE_IDS
    failures, skipped_ids, repeated, uncalled = outcomes(records)
    assert code == 1 and set(records) == set(PHASE_IDS) and skipped_ids == [skipped] and repeated == []
    assert uncalled == [notrun]
    assert [(case["outcome"], case["called"]) for case in records[notrun]] == [("xfailed", False)]
    assert [(case["id"], case["phase"], case["crash"]) for case in failures] == [
        (setup, "setup", "tests/test_b.py:5: RuntimeError"), (both, "call", "tests/test_b.py:16: AssertionError"),
        (both, "teardown", "tests/test_b.py:10: OSError"), (golden, "call", "tests/test_b.py:27: Failed")]
    assert records[xfailed] == [{"outcome": "xfailed", "called": True, "message": ""}]
    assert shard_run.excused({"tier": "full"}, {**failures[-1], "id": shard_run.EXPECTED})
    assert not shard_run.excused({"tier": "full"}, {**failures[0], "id": shard_run.EXPECTED})


def test_a_duplicated_junit_testcase_is_repeated(tmp_path):
    (tmp_path / "j.xml").write_text('<testsuite><testcase classname="tests.test_a" name="test_ok"/>'
                                    '<testcase classname="tests.test_a" name="test_ok"/></testsuite>')
    records = shard_run.parse_junit(tmp_path / "j.xml", [A])
    assert outcomes(records) == ([], [], [A], [])


def test_a_junit_testcase_of_no_collected_id_raises(project, tmp_path):
    shard_run.pytest_run("fast", ["tests/test_a.py"], ALL, project, tmp_path)
    with pytest.raises(ValueError, match="none of the collected ids"):
        shard_run.parse_junit(tmp_path / "junit.xml", ALL[:2])


@pytest.mark.parametrize("count, parallel", [(8, False), (9, True)])
def test_many_affected_ids_rerun_on_four_workers_by_file(project, tmp_path, monkeypatch, count, parallel):
    argvs = []
    monkeypatch.setattr(shard_run, "stream", lambda argv, env, cwd: argvs.append(argv) or (tmp_path / "junit.xml").touch()
                        or (0, ""))
    monkeypatch.setattr(shard_run, "parse_junit", lambda *args: {})
    monkeypatch.setattr(shard_run.os, "cpu_count", lambda: 4)
    shard_run.pytest_run("fast", ["tests/t.py"], [f"tests/t.py::t{number}" for number in range(count)], project, tmp_path)
    assert ("--dist" in argvs[0] and argvs[0][argvs[0].index("--dist") + 1] == "loadfile") == parallel
    assert (argvs[0][argvs[0].index("-n") + 1] == "4") if parallel else "-n" not in argvs[0]


def test_fewer_than_four_cores_are_refused_never_run_on_fewer_workers(project, tmp_path, monkeypatch):
    monkeypatch.setattr(shard_run.os, "cpu_count", lambda: 3)
    monkeypatch.setattr(shard_run, "stream", lambda *args: pytest.fail("ran"))
    with pytest.raises(SystemExit, match="3 cores, the documented run is `-n 4`"):
        shard_run.pytest_run("fast", ["tests/t.py"], [f"tests/t.py::t{number}" for number in range(9)], project, tmp_path)
    patch_run(monkeypatch, tmp_path, 0, "")
    with pytest.raises(SystemExit, match="3 cores"):
        shard_run.main(["run", "1/2", "--tier", "fast", "--invocation", INV, "--store", str(tmp_path / "store")])
    assert shard_run.MARKER.read_text() == "1"


def rerun_args(tmp_path, sha, *extra, tier="fast"):
    return ["rerun", "--sha", sha, "--tier", tier, "--shards", "1", "--store", str(tmp_path / "store"),
            "--invocation", INV, *extra]


def fake_rerun(monkeypatch, records, code, calls=None):
    """`rerun` with a collection of A, B, C and a file elsewhere, and a pytest run returning ``records``."""
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier, cwd: [A, B, C, "tests/test_z.py::test_z"])
    monkeypatch.setattr(shard_run, "pytest_run", lambda tier, files, ids, cwd, tmp: (calls is not None and calls.append(
        (files, ids))) or (code, records))


PASSED = [{"outcome": "passed", "called": True}]
SKIPPED = [{"outcome": "skipped", "called": False, "message": "later"}]
NOTRUN = [{"outcome": "xfailed", "called": False, "message": "[NOTRUN] "}]


def test_a_rerun_runs_the_failed_ids_files_lists_the_flaky_ids_and_keeps_pytests_exit_code(tmp_path, monkeypatch,
                                                                                          capsys, skips):
    sha, store, calls = head(), DirStore(tmp_path / "store"), []
    store_results(store, sha, 1, [fake_result(sha, 1, 1, [A, B], [(A, "x"), (B, "y")])])
    fake_rerun(monkeypatch, {A: PASSED, B: PASSED, C: PASSED}, 0, calls)
    assert shard_run.main(rerun_args(tmp_path, sha)) == 0
    out = capsys.readouterr().out
    assert calls == [(["tests/test_a.py"], [A, B, C])]
    assert f"passed on rerun (flaky in the shard): {A}" in out and f"passed: {C}" in out
    assert f"FLAKY in the shard (passed on rerun):\n  {A}\n  {B}" in out
    fake_rerun(monkeypatch, {A: PASSED, B: [failure(B, "y")], C: PASSED}, 1)
    assert shard_run.main(rerun_args(tmp_path, sha)) == 1
    assert f"failed again: {B}" in capsys.readouterr().out
    fake_rerun(monkeypatch, {A: PASSED, B: PASSED, C: [failure(C, "z")]}, 1)
    assert shard_run.main(rerun_args(tmp_path, sha)) == 1
    assert f"failed: {C}" in capsys.readouterr().out
    fake_rerun(monkeypatch, {A: PASSED}, 2)
    assert shard_run.main(rerun_args(tmp_path, sha)) == 2
    out = capsys.readouterr().out
    assert "pytest exit code: 2" in out and f"not run: {B}" in out


def test_an_id_whose_worker_is_lost_again_reruns_alone_and_only_a_crash_does(tmp_path, monkeypatch, capsys, skips):
    """A worker lost in the shard and again in the batched rerun is the run's memory, not the test's: the id reruns in a
    process of its own, whose real pass counts; an id that fails its own assertion again is not rerun alone."""
    sha, store, calls = head(), DirStore(tmp_path / "store"), []
    lost = 'failed on setup with "worker \'gw0\' crashed while running \'{}\'"'
    store_results(store, sha, 1, [fake_result(sha, 1, 1, [A, B], [failure(A, lost.format(A), None, "setup"),
                                                                  (B, "y")])])
    batched = {A: [failure(A, lost.format(A), None, "setup")], B: [failure(B, "y")], C: PASSED}
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier, cwd: [A, B, C])
    monkeypatch.setattr(shard_run, "pytest_run", lambda tier, files, ids, cwd, tmp, lost_ok=False: calls.append(
        (files, lost_ok)) or ((1, batched) if len(calls) == 1 else (0, {A: PASSED})))
    assert shard_run.main(rerun_args(tmp_path, sha)) == 1
    out = capsys.readouterr().out
    assert calls == [(["tests/test_a.py"], False), ([A], True)]
    assert f"passed on rerun alone (flaky in the shard): {A}" in out and f"failed again: {B}" in out
    batched[B] = PASSED
    calls.clear()
    assert shard_run.main(rerun_args(tmp_path, sha)) == 0
    calls.clear()
    for alone in (batched, {}):         # fails alone too, or is killed alone (no junit): its verdict stands
        calls.clear()
        monkeypatch.setattr(shard_run, "pytest_run", lambda tier, files, ids, cwd, tmp, lost_ok=False, alone=alone: (
            calls.append(files) or ((1, batched) if len(calls) == 1 else (-9 if alone == {} else 1, alone))))
        assert shard_run.main(rerun_args(tmp_path, sha)) == 1
        assert f"failed again: {A}" in capsys.readouterr().out


def test_two_lost_workers_each_rerun_alone_in_a_directory_of_their_own(tmp_path, monkeypatch, capsys, skips):
    """Each id rerun alone gets its own temporary directory, whatever the earlier ones' verdicts (the first killed)."""
    sha, store, dirs = head(), DirStore(tmp_path / "store"), []
    lost = 'failed on setup with "worker \'gw0\' crashed while running \'{}\'"'
    store_results(store, sha, 1, [fake_result(sha, 1, 1, [A, B], [failure(n, lost.format(n), None, "setup")
                                                                  for n in (A, B)])])
    batched = {n: [failure(n, lost.format(n), None, "setup")] for n in (A, B)} | {C: PASSED}
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier, cwd: [A, B, C])
    monkeypatch.setattr(shard_run, "pytest_run", lambda tier, files, ids, cwd, tmp, lost_ok=False: dirs.append(tmp) or (
        (1, batched) if len(dirs) == 1 else (-9, {}) if files == [A] else (0, {B: PASSED})))
    assert shard_run.main(rerun_args(tmp_path, sha)) == 1
    out = capsys.readouterr().out
    assert len(set(dirs)) == 3 and all(d.is_dir() for d in dirs[1:])
    assert f"failed again: {A}" in out and f"passed on rerun alone (flaky in the shard): {B}" in out


def test_a_failed_id_needs_a_real_pass_on_rerun_not_an_xfail(tmp_path, monkeypatch, capsys, skips):
    sha, store = head(), DirStore(tmp_path / "store")
    store_results(store, sha, 1, [fake_result(sha, 1, 1, [A, B], [(A, "x")])])
    xfailed = [{"outcome": "xfailed", "called": True, "message": ""}]
    fake_rerun(monkeypatch, {A: xfailed, B: xfailed, C: PASSED}, 0)
    assert shard_run.main(rerun_args(tmp_path, sha)) == 1
    out = capsys.readouterr().out
    assert f"xfailed on rerun: {A}" in out and f"xfailed: {B}" in out and "FLAKY" not in out
    fake_rerun(monkeypatch, {A: PASSED, B: xfailed, C: PASSED}, 0)
    assert shard_run.main(rerun_args(tmp_path, sha)) == 0


def test_a_skipped_rerun_target_is_not_passed(tmp_path, monkeypatch, capsys, skips):
    sha, store = head(), DirStore(tmp_path / "store")
    store_results(store, sha, 1, [fake_result(sha, 1, 1, [A, B], [(A, "x")])])
    skips.write_text(f"{A}\n{C}\n")
    fake_rerun(monkeypatch, {A: SKIPPED, B: PASSED, C: SKIPPED}, 0)
    assert shard_run.main(rerun_args(tmp_path, sha)) == 1
    out = capsys.readouterr().out
    assert f"skipped: {A}" in out and f"skipped (expected): {C}" in out and "FLAKY" not in out
    fake_rerun(monkeypatch, {A: PASSED, B: SKIPPED, C: SKIPPED}, 0)
    assert shard_run.main(rerun_args(tmp_path, sha)) == 1
    assert f"skipped: {B}" in capsys.readouterr().out
    fake_rerun(monkeypatch, {A: PASSED, B: PASSED + PASSED, C: SKIPPED}, 0)
    assert shard_run.main(rerun_args(tmp_path, sha)) == 1
    assert f"ran 2 times: {B}" in capsys.readouterr().out
    fake_rerun(monkeypatch, {A: NOTRUN, B: PASSED, C: PASSED}, 0)
    assert shard_run.main(rerun_args(tmp_path, sha)) == 1
    assert f"test function not called: {A}" in capsys.readouterr().out


def test_a_rerun_needs_every_failed_id_even_one_no_longer_collected(tmp_path, monkeypatch, capsys, skips):
    sha, store, calls = head(), DirStore(tmp_path / "store"), []
    store_results(store, sha, 1, [fake_result(sha, 1, 1, [A, D], [(A, "x"), (D, "y")])])
    fake_rerun(monkeypatch, {A: PASSED, B: PASSED, C: PASSED}, 0, calls)
    assert shard_run.main(rerun_args(tmp_path, sha)) == 1
    assert calls == [(["tests/test_a.py"], [A, D, B, C])]
    assert f"not run: {D}" in capsys.readouterr().out
    gone = "tests/test_gone.py::test_x"
    store_results(store, sha, 1, [fake_result(sha, 1, 1, [gone], [(gone, "y")])])
    calls.clear()
    assert shard_run.main(rerun_args(tmp_path, sha)) == 1
    assert calls == [] and f"not run: {gone}" in capsys.readouterr().out


def fake_worktree_git(sha, calls):
    def fake_git(*args, cwd=None):
        calls.append(args)
        if args[:2] == ("worktree", "add"):
            os.mkdir(args[3])
        return sha if args[0] == "rev-parse" else ""
    return fake_git


def test_rerun_at_a_base_fetches_it_and_matches_failure_identity(tmp_path, monkeypatch, capsys, skips):
    sha, store, calls = head(), DirStore(tmp_path / "store"), []
    store_results(store, sha, 1, [fake_result(sha, 1, 1, [A, B, C, D], [
        (A, "x"), failure(B, "boom", "tests/test_a.py:8: AssertionError"),
        failure(C, "ValueError: boom", "tests/test_a.py:12: ValueError"), (D, "gone")])])
    monkeypatch.setattr(shard_run, "git", fake_worktree_git(sha, calls))
    fake_rerun(monkeypatch, {A: PASSED, B: [failure(B, "boom", "tests/test_a.py:8: AssertionError")],
                             C: [failure(C, "ValueError: boom", "tests/test_a.py:12: KeyError")]}, 1, calls)
    assert shard_run.main(rerun_args(tmp_path, sha, "--at", "origin/master")) == 1
    assert ("fetch", "origin", "master") in calls and (["tests/test_a.py"], [A, B, C]) in calls
    assert any(call[:2] == ("worktree", "add") and call[-1] == "FETCH_HEAD" for call in calls)
    assert capsys.readouterr().out.split("=== RERUN REPORT ===\n")[1].split("\n")[:5] == [
        "pytest exit code: 1", f"passes on base: {A}", f"same on base: {B}", f"differs on base: {C}", f"base not run: {D}"]


def test_a_full_tier_rerun_at_a_base_builds_lean_there_first(tmp_path, monkeypatch, skips):
    sha, store, calls = head(), DirStore(tmp_path / "store"), []
    store_results(store, sha, 1, [fake_result(sha, 1, 1, [A], [(A, "x")], tier="full")], tier="full")
    monkeypatch.setattr(shard_run, "git", fake_worktree_git(sha, []))
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier, cwd: [A])
    monkeypatch.setattr(shard_run.subprocess, "run", lambda argv, cwd: calls.append((argv[1:], cwd.name)) or
                        subprocess.CompletedProcess(argv, 0))
    monkeypatch.setattr(shard_run, "pytest_run", lambda *args: calls.append("pytest") or (0, {A: PASSED}))
    shard_run.main(rerun_args(tmp_path, sha, "--at", "origin/master", tier="full"))
    assert calls == [(["tools/lean_cache.py", "build"], "worktree"), "pytest"]


def test_the_result_holds_the_run_the_tables_the_machine_and_the_raw_lines(project, tmp_path, monkeypatch):
    shard_run.pytest_run("fast", ["tests/test_a.py"], ALL, project, tmp_path)
    monkeypatch.setattr(shard_run, "table_rows", lambda written: {"file_times": {"f": {"fast": 1.0}}, "file_memory": {"f": 2.0},
                                                           "tables_written": True})
    stamp = datetime.fromisoformat
    output = "noise\n=== 1 failed, 1 passed in 0.12s ===\nlean skips: 3\n"
    result = shard_run.build_result("sha", "fast", INV, "2/5", ["pytest"], stamp("2026-01-01T00:00:00+00:00"),
                                    stamp("2026-01-01T00:01:30+00:00"), 1, output, ALL, tmp_path / "junit.xml",
                                    tmp_path / "base")
    assert {key: result[key] for key in ("sha", "tier", "invocation", "index", "count", "elapsed", "exit_code",
                                         "summary", "lean_skips", "collected", "ran", "skipped", "repeated",
                                         "uncalled", "file_times", "file_memory", "junit_problem", "basetemp")} == {
        "sha": "sha", "tier": "fast", "invocation": INV, "index": 2, "count": 5, "elapsed": 90.0, "exit_code": 1,
        "summary": "1 failed, 1 passed in 0.12s", "lean_skips": "lean skips: 3", "collected": ALL,
        "ran": sorted(ALL), "skipped": [], "repeated": [], "uncalled": [], "file_times": {"f": {"fast": 1.0}},
        "file_memory": {"f": 2.0},
        "junit_problem": None, "basetemp": str(tmp_path / "base")}
    assert {failure["id"] for failure in result["failures"]} == {B, C, "tests/test_a.py::test_odd[x::y]"}
    assert result["nproc"] >= 1 and result["mem_total_kb"] > 0


def test_a_run_without_usable_junit_still_yields_a_failing_result_with_the_output_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(shard_run, "table_rows", lambda written: {"file_times": {}, "file_memory": {}, "tables_written": False})
    stamp = datetime.fromisoformat("2026-01-01T00:00:00+00:00")
    missing = shard_run.build_result("s", "fast", INV, "1/2", [], stamp, stamp, 0, "x" * 5000 + "USAGE ERROR", ALL,
                                     tmp_path / "none.xml", tmp_path)
    assert missing["exit_code"] == 1 and missing["junit_problem"] == "no junit.xml"
    assert missing["output_tail"].endswith("USAGE ERROR") and missing["failures"] == [] and missing["ran"] == []
    (tmp_path / "foreign.xml").write_text('<testsuite><testcase classname="" name="tests.test_x"/></testsuite>')
    foreign = shard_run.build_result("s", "fast", INV, "1/2", [], stamp, stamp, 2, "out", ALL, tmp_path / "foreign.xml",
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


def run_args(tmp_path):
    return ["run", "1/2", "--tier", "fast", "--invocation", INV, "--store", str(tmp_path / "store")]


@pytest.fixture
def four_cores(monkeypatch):
    monkeypatch.setattr(shard_run.os, "cpu_count", lambda: 4)


def test_run_uploads_a_failing_result_under_its_invocation_when_pytest_leaves_no_junit(tmp_path, monkeypatch, capsys,
                                                                                       four_cores):
    patch_run(monkeypatch, tmp_path, 4, "ERROR: usage")
    assert not shard_run.MARKER.exists()
    assert shard_run.main(run_args(tmp_path)) == 4
    key = shard_run.result_key(head(), "fast", INV, 1, 2)
    assert key.endswith(f"/fast/{INV}/1-of-2.json")
    uploaded = json.loads(DirStore(tmp_path / "store").get(key))
    assert uploaded["exit_code"] == 4 and "ERROR: usage" in uploaded["output_tail"] and uploaded["ran"] == []
    assert uploaded["invocation"] == INV
    assert "JUNIT PROBLEM: no junit.xml" in capsys.readouterr().out
    assert shard_run.MARKER.read_text() == "4"


def test_run_refuses_a_dirty_checkout_before_running(tmp_path, monkeypatch, capsys, four_cores):
    patch_run(monkeypatch, tmp_path, 0, "")
    monkeypatch.setattr(shard_run, "git", lambda *args, **kwargs: " M tests/conftest.py" if args[0] == "status" else "")
    monkeypatch.setattr(shard_run, "stream", lambda argv, env: pytest.fail("ran in a dirty checkout"))
    assert shard_run.main(run_args(tmp_path)) == 1
    assert "not clean" in capsys.readouterr().out
    assert shard_run.MARKER.read_text() == "1"


def test_run_fails_when_the_upload_does(tmp_path, monkeypatch, four_cores):
    patch_run(monkeypatch, tmp_path, 0, "")

    class Broken:
        def put(self, key, data):
            raise OSError("bucket down")
    monkeypatch.setattr(shard_run, "open_store", lambda directory: Broken())
    with pytest.raises(OSError, match="bucket down"):
        shard_run.main(["run", "1/2", "--tier", "fast", "--invocation", INV])
    assert shard_run.MARKER.read_text() == "1"


def test_run_writes_a_zero_marker_after_a_successful_run(tmp_path, monkeypatch, four_cores):
    patch_run(monkeypatch, tmp_path, 0, "=== 1 passed in 0.1s ===")
    monkeypatch.setattr(shard_run, "build_result", lambda *args: {
        **fake_result("s", 1, 2, ALL), "junit_problem": None, "output_tail": "", "tables_written": False})
    assert shard_run.main(run_args(tmp_path)) == 0
    assert shard_run.MARKER.read_text() == "0"


def test_an_exit_code_beyond_1_is_incomplete_even_when_only_the_expected_failure_is_listed(tmp_path, monkeypatch, capsys,
                                                                                           skips):
    sha, store = head(), DirStore(tmp_path / "store")
    expected = failure(shard_run.EXPECTED, shard_run.GOLDEN_MISMATCH, "x.py:1: Failed")
    golden = fake_result(sha, 1, 1, [shard_run.EXPECTED], [expected], tier="full", exit_code=2)
    assert "exit code 2 is neither 0 nor 1" in shard_run.incomplete(golden)[0]
    golden["exit_code"] = 1
    assert shard_run.incomplete(golden) == []
    golden["exit_code"], golden["failures"] = 1, []
    assert "exit code 1 with no failure listed" in shard_run.incomplete(golden)[0]
    golden.update(exit_code=3, failures=[expected])
    store_results(store, "basesha", 1, [{**golden, "sha": "basesha"}], tier="full")
    with pytest.raises(SystemExit, match="base basesha is incomplete"):
        shard_run.load_base(store, "basesha", INV, "full")
    store_results(store, sha, 1, [golden], tier="full")
    with pytest.raises(SystemExit, match="incomplete shards"):
        shard_run.main(rerun_args(tmp_path, sha, tier="full"))


def test_write_times_refuses_an_unfinished_shard_and_keeps_a_failed_files_rows_on_every_shard(tmp_path, monkeypatch,
                                                                                               capsys, skips):
    """``t.py`` is split over the shards: shard 1 fails in it, so shard 2's rows of it are dropped too, while ``u.py``
    takes shard 2's rows."""
    sha, store = head(), DirStore(tmp_path / "store")
    tables = (tmp_path / "file_times.json", tmp_path / "file_memory.json")
    old = {"t.py": {"fast": {"a": 1.0, "b": 1.0}}, "u.py": {"fast": 1.0}}
    tables[0].write_text(json.dumps(old))
    tables[1].write_text(json.dumps({"t.py": 1.0, "u.py": 1.0}))
    monkeypatch.setattr(shard_run, "TABLES", tables)
    monkeypatch.setattr(tests.conftest, "suite_files", lambda: ["t.py", "u.py"])
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ["t.py::a", "t.py::b", "u.py::c"])
    one, two = fake_result(sha, 1, 2, ["t.py::a"], ran=[]), fake_result(sha, 2, 2, ["t.py::b", "u.py::c"])
    two.update(file_times={"t.py": {"fast": {"a": 1.0, "b": 9.0}}, "u.py": {"fast": 5.0}},
               file_memory={"t.py": 9.0, "u.py": 2.0})
    one["tables_written"] = two["tables_written"] = True
    store_results(store, sha, 2, [one, two])
    assert shard_run.main(collect_args(tmp_path, sha, 2, "--write-times")) == 1
    assert "refused: shards 1/2 are incomplete" in capsys.readouterr().out
    assert json.loads(tables[0].read_text()) == old
    one.update(ran=["t.py::a"], failures=[failure("t.py::a", "x")], exit_code=1)
    store_results(store, sha, 2, [one, two])
    assert shard_run.main(collect_args(tmp_path, sha, 2, "--write-times")) == 1     # the failure still fails the run
    assert "refused" not in capsys.readouterr().out
    assert json.loads(tables[0].read_text()) == {"t.py": {"fast": {"a": 1.0, "b": 1.0}}, "u.py": {"fast": 5.0}}
    assert json.loads(tables[1].read_text()) == {"t.py": 1.0, "u.py": 2.0}


@pytest.mark.parametrize("message, kept", [(shard_run.GOLDEN_MISMATCH, False), ("AssertionError: other", True)],
                         ids=["excused", "other-failure"])
def test_the_golden_failing_otherwise_than_excused_keeps_its_files_rows(tmp_path, monkeypatch, message, kept):
    golden = shard_run.EXPECTED.split("::", 1)[0]
    monkeypatch.setattr(tests.conftest, "suite_files", lambda: [golden])
    tables = (tmp_path / "file_times.json", tmp_path / "file_memory.json")
    tables[0].write_text(json.dumps({golden: {"slow": 1.0}}))
    tables[1].write_text(json.dumps({golden: 1.0}))
    monkeypatch.setattr(shard_run, "TABLES", tables)
    result = fake_result("s", 1, 1, [shard_run.EXPECTED], [failure(shard_run.EXPECTED, message)], tier="full")
    result.update(file_times={golden: {"slow": 3.0}}, file_memory={golden: 2.0})
    shard_run.merge_tables([result])
    assert json.loads(tables[0].read_text()) == {golden: {"slow": 1.0 if kept else 3.0}}
    assert json.loads(tables[1].read_text()) == {golden: 1.0 if kept else 2.0}


def test_write_times_refuses_an_incomplete_run_or_a_shard_without_tables(tmp_path, monkeypatch, capsys, skips):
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


def test_a_fast_write_times_needs_a_recent_full_tier_run(tmp_path, monkeypatch, capsys, skips, full_record):
    sha, store = head(), DirStore(tmp_path / "store")
    one = fake_result(sha, 1, 1, ["t.py::a"])
    one["tables_written"] = True
    store_results(store, sha, 1, [one])
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ["t.py::a"])
    merged = []
    monkeypatch.setattr(shard_run, "merge_tables", merged.append)
    parent = subprocess.run(["git", "rev-parse", "HEAD~1"], cwd=shard_run.ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    full_record.write_text(json.dumps({"sha": parent, "invocation": "f", "failures": {}}))
    monkeypatch.setattr(shard_run, "FULL_EVERY", 0)
    assert shard_run.main(collect_args(tmp_path, sha, 1, "--write-times")) == 1
    assert f"refused: the last full-tier run {parent} is 1 first-parent commits back" in capsys.readouterr().out
    monkeypatch.setattr(shard_run, "FULL_EVERY", 1)
    assert shard_run.main(collect_args(tmp_path, sha, 1, "--write-times")) == 0
    assert len(merged) == 1
    full_record.write_text(json.dumps({"sha": parent, "invocation": "f", "failures": {"t.py::b": "unclassified"}}))
    assert shard_run.main(collect_args(tmp_path, sha, 1, "--write-times")) == 1
    assert f"refused: the full-tier run {parent} has 1 failures neither" in capsys.readouterr().out
    full_record.write_text(json.dumps({"sha": "0" * 40, "invocation": "f", "failures": {}}))
    assert shard_run.main(collect_args(tmp_path, sha, 1, "--write-times")) == 1
    assert "git cannot compare the recorded full-tier run" in capsys.readouterr().out
    full_record.unlink()
    assert shard_run.main(collect_args(tmp_path, sha, 1, "--write-times")) == 1
    assert "refused: no full-tier run is recorded" in capsys.readouterr().out
    assert len(merged) == 1


def test_a_stale_full_tier_fails_a_fast_train_collect_and_any_fast_write_times_but_only_notes_other_refs(
        tmp_path, monkeypatch, capsys, skips, full_record):
    sha, store = head(), DirStore(tmp_path / "store")
    one = fake_result(sha, 1, 1, ["t.py::a"])
    one["tables_written"] = True
    store_results(store, sha, 1, [one])
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ["t.py::a"])
    merged = []
    monkeypatch.setattr(shard_run, "merge_tables", merged.append)
    assert shard_run.main(collect_args(tmp_path, sha, 1)) == 0
    assert "full tier:" not in capsys.readouterr().out
    full_record.unlink()
    assert shard_run.main(collect_args(tmp_path, sha, 1)) == 1                     # a train, without --write-times
    assert "full tier: no full-tier run is recorded" in capsys.readouterr().out
    assert shard_run.main(collect_args(tmp_path, sha, 1, ref="cl-task")) == 0      # another ref: the note only
    assert "full tier: no full-tier run is recorded" in capsys.readouterr().out
    assert shard_run.main(collect_args(tmp_path, sha, 1, "--write-times", ref="cl-task")) == 1
    assert "--write-times refused: no full-tier run is recorded" in capsys.readouterr().out
    assert merged == []


def test_a_full_write_times_records_its_run_and_failures_without_a_prior_record(tmp_path, monkeypatch, capsys, skips,
                                                                                full_record):
    sha, store = head(), DirStore(tmp_path / "store")
    one = fake_result(sha, 1, 1, ["t.py::a", "t.py::b"], [("t.py::b", "boom")], tier="full")
    one["tables_written"] = True
    store_results(store, sha, 1, [one], tier="full")
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier: ["t.py::a", "t.py::b"])
    monkeypatch.setattr(shard_run, "merge_tables", lambda results: None)
    full_record.unlink()
    assert shard_run.main(["collect", "--sha", sha, "--ref", "cl-train-v1", "--tier", "full", "--shards", "1",
                           "--store", str(tmp_path / "store"), "--invocation", INV, "--write-times"]) == 1  # it failed
    assert json.loads(full_record.read_text()) == {"sha": sha, "invocation": INV,
                                                   "failures": {"t.py::b": "unclassified"}}


def test_a_full_record_passes_when_every_failure_is_same_on_base_or_passed_on_rerun_and_refuses_a_new_one(full_record):
    record = {"sha": head(), "invocation": "f", "failures": {A: "same on base", B: "passed on rerun"}}
    full_record.write_text(json.dumps(record))
    assert shard_run.full_tier_refusal(head()) == ""
    for new in ("passes on base", "differs on base", "base not run", "unclassified"):
        full_record.write_text(json.dumps({**record, "failures": {**record["failures"], C: new}}))
        assert f"1 failures neither same on base nor passed on rerun (first: {C}: {new})" in \
            shard_run.full_tier_refusal(head())


def test_a_full_collect_records_its_base_classes_and_a_rerun_upgrades_them_without_downgrading(
        tmp_path, monkeypatch, skips, full_record):
    sha, store = head(), DirStore(tmp_path / "store")
    one = fake_result(sha, 1, 1, [A, B, C], [failure(A, "boom", "tests/test_a.py:8: AssertionError"), (B, "y"),
                                             (C, "z")], tier="full")
    one["tables_written"] = True
    store_results(store, sha, 1, [one], tier="full")
    base = fake_result("base", 1, 1, [A, B, C], [failure(A, "boom", "tests/test_a.py:8: AssertionError")], tier="full",
                       invocation="b")
    store_results(store, "base", 1, [base], tier="full", invocation="b")
    monkeypatch.setattr(shard_run, "collected_ids", lambda tier, **kw: [A, B, C])
    monkeypatch.setattr(shard_run, "merge_tables", lambda results: None)
    assert shard_run.main(["collect", "--sha", sha, "--ref", "cl-train-v1", "--tier", "full", "--shards", "1",
                           "--store", str(tmp_path / "store"), "--invocation", INV, "--base", "base", "b",
                           "--write-times"]) == 1
    assert json.loads(full_record.read_text())["failures"] == {A: "same on base", B: "passes on base",
                                                               C: "passes on base"}
    fake_rerun(monkeypatch, {A: [failure(A, "boom", "tests/test_a.py:8: AssertionError")], B: PASSED,
                             C: [failure(C, "z")]}, 1)
    shard_run.main(rerun_args(tmp_path, sha, tier="full"))
    assert json.loads(full_record.read_text())["failures"] == {A: "same on base", B: "passed on rerun",
                                                               C: "passes on base"}
    assert "1 failures neither" in shard_run.full_tier_refusal(sha)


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
