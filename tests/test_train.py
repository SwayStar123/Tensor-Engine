"""tools/train.py on a toy repository: it lands one squash commit per branch and its own commit of generated files and
tables after one checkpointed run, skips (each against its clean case) an unreviewed or conflicting branch, one stale
alone on master, one failing alone on master (rerun node by node, with its unit where that matters), one ending the
shortest failing prefix and one breaking a check regen has no mark for; master's failures are excepted, twice-failed
ones per master sha; it re-squashes onto a moved master, and refuses a blame run that does not finish, generated files
regen cannot fix (before the full run), tables failing their readers, a stale base, a conflict with a moved master and
a tree mismatch; a killed run resumes without rerunning finished units; the post-merge run maps only once master is
`REFRESH` commits past its newest map, else gives the tables. `tools/verdict.py` posts a review only on the
branch's current head and carries it over merges of master and passed heads. GitHub's commit statuses are a fake `gh` over a
JSON file."""
import gzip
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests import child_process, schedule

ROOT = Path(__file__).resolve().parent.parent
# the real runner, plugin and the modules they import; the toy's build and regen are stubs
COPIED = ["tools/train.py", "tools/verdict.py", "tools/premerge.py", "tests/verdicts.py", "tests/schedule.py",
          "tests/child_process.py", "tests/lean_runner.py", "tests/read_stamp.py", "tests/map_mode.py",
          "tests/disk_cache.py", "tests/derive_cache.py", "tests/cached.py", "tests/suite_budget.py",
          "tensor_engine/core_sources.py"]
# the real conftest's verdicts wiring: options, configure, deselection
CONFTEST = """
import pytest

from tests import schedule, verdicts


def pytest_runtest_protocol(item, nextitem):
    # the memory the real conftest samples; a "nopeak" test has no peak reading, so its unit no memory row
    sizes = [schedule.START_GIB, schedule.END_GIB] + ([] if "nopeak" in item.nodeid else [schedule.PEAK_GIB])
    item.user_properties += [(name, 0.0) for name in sizes]


def pytest_addoption(parser):
    verdicts.addoption(parser)
    parser.addoption("--memory-budget", type=float)     # the real conftest's, which the runner splits


def pytest_configure(config):
    verdicts.configure(config)
    config.addinivalue_line("markers", "generated(name): a currency check")


def pytest_collection_modifyitems(config, items):
    verdicts.deselect(config, items)
"""
# writes gen.txt: the number of other top-level .txt files, so two branches each adding one agree alone and are stale
# together
REGEN = """import pathlib, sys
if "--outputs" in sys.argv:
    print("gen.txt")
else:
    names = [path for path in pathlib.Path(".").glob("*.txt") if path.name != "gen.txt"]
    pathlib.Path("gen.txt").write_text(f"{len(names)}\\n")
"""
GEN_CHECK = """import pathlib

import pytest


@pytest.mark.generated("gen")
def test_gen_is_current():
    names = [path for path in pathlib.Path(".").glob("*.txt") if path.name != "gen.txt"]
    assert pathlib.Path("gen.txt").read_text() == f"{len(names)}\\n"
"""
# the same count, a check no generator's mark names (as the derivation golden's): regen never rewrites what it checks
GOLDEN = GEN_CHECK.replace('@pytest.mark.generated("gen")\n', "").replace("test_gen_is_current", "test_golden")
# fails when both x.txt and y.txt are there: a fault no branch alone reproduces
PAIR = """import pathlib


def test_pair():
    assert not (pathlib.Path("x.txt").exists() and pathlib.Path("y.txt").exists())
"""
# test_b fails after test_a in its file's order only
ORDER = """state = []


def test_a():
    state.append(1)


def test_b():
    assert not state
"""
# reads the times table (`FILE_TIMES`): a measured wall above LIMIT fails
TABLES = """import json, pathlib


def test_wall():
    wall = json.loads(pathlib.Path("tests/file_times.json").read_text())["wall"]
    assert wall is None or wall < LIMIT
"""
PASSING = "def test_fake():\n    assert True\n"
FAILING = "def test_fake():\n    assert False\n"
FLAKY = """import os, pathlib


def test_flaky():
    marker = pathlib.Path(os.environ["TRAIN_HOME"]) / "flaky"
    seen = marker.exists()
    marker.write_text("")
    assert seen
"""
# notes each run of each test; the first run of test_kill kills the pytest controller (a box stopping), and the first
# run of test_zcrash after it kills its worker (an OOM kill in the resumed run)
NOTED = """import os, pathlib, signal


def test_{name}():
    home = pathlib.Path(os.environ["TRAIN_HOME"])
    with open(home / "runs.log", "a") as log:
        log.write("{name}\\n")
    if "{name}" == "kill" and not (home / "killed").exists():
        (home / "killed").write_text("")
        os.kill(os.getppid(), signal.SIGKILL)
        os._exit(1)
    if "{name}" == "zcrash" and (home / "killed").exists() and not (home / "crashed").exists():
        (home / "crashed").write_text("")
        os._exit(1)
"""
# under map mode only, its first run crashes its worker (records lost: `tests.map_mode`)
CRASH = """import os, pathlib


def test_crash():
    marker = pathlib.Path(os.environ["TRAIN_HOME"]) / "crashed"
    if "TE_COVERAGE_MAP" in os.environ and not marker.exists():
        marker.write_text("")
        os._exit(1)
"""
# notes its run; with KILLING, its first run kills the train runner (its session's parent) and the session
KILLER = """import os, pathlib, signal


def test_killer():
    home = pathlib.Path(os.environ["TRAIN_HOME"])
    with open(home / "runs.log", "a") as log:
        log.write("killer\\n")
    if KILLING and not (home / "killed").exists():
        (home / "killed").write_text("")
        session = os.getppid()
        runner = int(pathlib.Path(f"/proc/{session}/stat").read_text().rsplit(")", 1)[1].split()[1])
        os.kill(runner, signal.SIGKILL)
        os.kill(session, signal.SIGKILL)
        os._exit(1)
"""
# a unit of three tests noting their tree, workers and span; the last two fail when x.txt is there, the last one a
# Lean test (`lean_runner.requires_lean`'s mark). Beside the train, the plain ones wait for all three trees to be in.
BIG = """import os, pathlib, time

import pytest

from tests.lean_runner import LEAN_SKIP_REASON

LOG = pathlib.Path(os.environ["TRAIN_HOME"]) / "runs.log"


def note(name, edge):
    with open(LOG, "a") as log:
        log.write(f"{name}:{pathlib.Path.cwd().name}:{os.environ['PYTEST_XDIST_WORKER_COUNT']}:{edge}\\n")


def test_passing():
    note("passing", "in")


def test_plain():
    note("plain", "in")
    deadline = time.monotonic() + 30
    beside = {"b0", "b1", "master"}
    while pathlib.Path.cwd().name in beside and time.monotonic() < deadline:
        if beside <= {line.split(":")[1] for line in LOG.read_text().split() if line.startswith("plain:")}:
            break
        time.sleep(0.05)
    note("plain", "out")
    assert not pathlib.Path("x.txt").exists()


@pytest.mark.skipif(False, reason=LEAN_SKIP_REASON)
def test_lean():
    note("lean", "in")
    time.sleep(0.5)
    note("lean", "out")
    assert not pathlib.Path("x.txt").exists()
"""
# test_b passes after test_a only, and fails after it when x.txt is there
NEEDS = """import pathlib

state = []


def test_a():
    state.append(1)


def test_b():
    assert state and not pathlib.Path("x.txt").exists()
"""
# fails to collect when x.txt is there, once verifying (preflight collects every file too)
IMPORT = """import os, pathlib

verifying = (pathlib.Path(os.environ["TRAIN_HOME"]) / "1/logs/verify-1.log").exists()
assert not (verifying and pathlib.Path("x.txt").exists())


def test_fake():
    pass


def test_red():
    assert False
"""
# fails once, while verifying
SHAKY = """import os, pathlib


def test_shaky():
    home = pathlib.Path(os.environ["TRAIN_HOME"])
    if (home / "1/logs/verify-1.log").exists() and not (home / "shaken").exists():
        (home / "shaken").write_text("")
        assert False
"""
# a data-driven file of the suite's per-case units (`schedule.BY_FIRST_PARAMETER`): a case per file under cases/
CASES = """import pathlib

import pytest


@pytest.mark.parametrize("case", sorted(path.name for path in pathlib.Path("cases").iterdir()))
def test_case(case):
    if case == "skip":
        pytest.skip()
"""
# the suite's rows test on the times table (`FILE_TIMES`), a unit per file, per-case units as the table has them
ROWS = """from pathlib import Path

from tests.schedule import FILE_TIMES, read, row_mismatches


def test_rows():
    units = {path.as_posix() for path in Path("tests").glob("test_*.py") if "cases" not in path.name}
    units |= {unit for unit in read(FILE_TIMES)["seconds"] if "::" in unit}
    assert row_mismatches(units, FILE_TIMES, "seconds") == ([], [])
"""
SKIPPED = "import pytest\n\n\ndef test_fake():\n    pytest.skip()\n"
HEADER = "# known reds\n"
# `gh api` for commit statuses: GET repos/R/commits/SHA/status, POST repos/R/statuses/SHA -f state= -f context=
GH = """#!/usr/bin/env python3
import json, os, pathlib, sys
store = pathlib.Path(os.environ["TRAIN_HOME"]) / "statuses.json"
known = json.loads(store.read_text()) if store.exists() else {}
path = sys.argv[2]
sha = path.split("/")[-2] if path.endswith("/status") else path.split("/")[-1]
if "-f" in sys.argv:
    fields = dict(arg.split("=", 1) for arg in sys.argv[3:] if arg != "-f")
    known.setdefault(sha, {})[fields["context"]] = fields["state"]
    store.write_text(json.dumps(known))
else:
    print(json.dumps({"statuses": [{"context": c, "state": s} for c, s in known.get(sha, {}).items()]}))
"""


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, text=True, capture_output=True).stdout.strip()


def commit(repo, files, message="work\n\nCo-Authored-By: Someone <s@x>"):
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)


@pytest.fixture
def toy(tmp_path):
    bare, clone, home = tmp_path / "origin.git", tmp_path / "clone", tmp_path / "home"
    git(tmp_path, "init", "-q", "--bare", "-b", "master", str(bare))
    git(tmp_path, "clone", "-q", str(bare), str(clone))
    for key, value in (("user.name", "t"), ("user.email", "t@t")):
        git(clone, "config", key, value)
    files = {name: (ROOT / name).read_text() for name in COPIED}
    files |= {"tools/build_core.py": "", "tools/regen.py": REGEN, ".gitignore": "__pycache__/\n",
              "tests/__init__.py": "", "tests/conftest.py": CONFTEST, "tests/test_fake.py": PASSING,
              "tests/test_core.py": PASSING,      # (`premerge.ALWAYS`)
              "tests/file_times.json": json.dumps({"seconds": {}, "wall": None}),
              "tests/file_memory.json": json.dumps({"fresh": 0.5, "units": {}}),
              "tests/suite_budget.json": json.dumps({"worker_seconds": 1e6, "wall": 1e6, "noise": {
                  "unit": 0.1, "total": 0.01, "runs": 1000, "units": 1, "tree": "t", "workers": 1, "cores": 1}}),
              "tests/known_reds.txt": HEADER, "shared.txt": "base\n", "gen.txt": "1\n"}
    commit(clone, files, "init")
    git(clone, "push", "-q", "origin", "HEAD:master")
    home.mkdir()
    (home / "bin").mkdir()
    (home / "bin/gh").write_text(GH)
    (home / "bin/gh").chmod(0o755)
    return bare, clone, home


def branch(clone, name, files, review="success"):
    git(clone, "checkout", "-q", "-b", name, "master")
    commit(clone, files)
    git(clone, "push", "-q", "origin", name)
    if review:
        assert post(clone, name, review).returncode == 0
    git(clone, "checkout", "-q", "master")


def post(clone, name, state, sha=None, context="te/review"):
    home = clone.parent / "home"
    return train(home, clone / "tools/verdict.py", "post", sha or git(clone, "rev-parse", name), state, "--task", "t1",
                 "--branch", name, "--context", context)


def on_master(clone, files):
    """Another landing: a commit pushed to master."""
    git(clone, "checkout", "-q", "master")
    git(clone, "pull", "-q", "origin", "master")
    commit(clone, files, "other")
    git(clone, "push", "-q", "origin", "HEAD:master")


def train(home, script, *args):
    env = {**os.environ, "TRAIN_HOME": str(home), "TE_GITHUB_REPO": "toy/repo",
           "PATH": os.pathsep.join([str(home / "bin"), os.environ["PATH"]])}
    env.pop("PYTHONPATH", None)
    return subprocess.run([sys.executable, str(script), *args], cwd=script.parent.parent, env=env, text=True,
                          capture_output=True, timeout=600)


def start(clone, home, *args, n=1, workers=1):
    """A train up to its landing (the post-merge run only where asked: ``--until postmerge``)."""
    until = [] if "--until" in args else ["--until", "land"]
    return train(home, clone / "tools/train.py", "start", str(n), *args, *until, "--workers", str(workers),
                 "--foreground")


def resume(home, *args):
    return train(home, home / "1/runner/tools/train.py", "run", "1", *args, *([] if args else ["--until", "land"]))


def log(bare):
    return git(bare, "log", "--format=%s", "master").splitlines()


def report(home, n=1):
    return (home / f"{n}/report.txt").read_text()


def runs(home):
    return (home / "runs.log").read_text().split() if (home / "runs.log").exists() else []


def test_a_green_train_lands_each_branch_and_the_runners_commit(toy):
    bare, clone, home = toy
    on_master(clone, {"tests/test_gen.py": GEN_CHECK})
    branch(clone, "one", {"a.txt": "a", "gen.txt": "2\n"})
    branch(clone, "two", {"b.txt": "b", "gen.txt": "2\n"})
    done = start(clone, home, "one", "two", "--until", "postmerge")
    assert done.returncode == 0, done.stdout + done.stderr
    assert log(bare) == ["Train 1: generated files and the run's tables", "work", "work", "other", "init"]
    assert git(bare, "show", "master:gen.txt") == "3"
    runner = set(git(bare, "diff", "--name-only", "master~1", "master").split())
    assert "gen.txt" in runner and runner <= {"gen.txt", "tests/file_memory.json", "tests/file_times.json"}
    assert not (home / "1/env").exists()
    assert "Co-Authored-By: Someone" in git(bare, "log", "-1", "--format=%B", "master~1")
    line = report(home)
    assert "landed one=" in line and " two=" in line and " runner=" in line and "wall " in line
    assert "post-merge green (mapped)" in line


def test_the_post_merge_run_maps_only_once_master_is_refresh_commits_past_its_newest_map(toy):
    """No map: train 1's post-merge maps (no tables: map mode's times are not the suite's); its worker crashing there,
    the units it ran have no record and stay always selected. Train 2 lands one commit short of `REFRESH` past that
    map (its branch alone: a run changing no table lands the built commit): its post-merge
    is a normal run, whose tables ratchet the budget down."""
    bare, clone, home = toy
    on_master(clone, {"tests/test_a.py": PASSING, "tests/test_crash.py": CRASH})
    branch(clone, "one", {"a.txt": "a"})
    assert start(clone, home, "one", "--until", "postmerge").returncode == 0
    mapped = git(bare, "rev-parse", "master")
    data = json.loads(gzip.decompress((home / "maps" / f"{mapped}.json.gz").read_bytes()))
    assert (home / "crashed").exists() and not (home / "tables" / mapped).exists()
    assert {"tests/test_a.py", "tests/test_crash.py"} <= set(data["unmapped"])      # ran on the crashed worker
    suite = {f"tests/{name}.py" for name in ("test_a", "test_core", "test_crash", "test_fake")}
    assert set(data["units"]) | set(data["unmapped"]) == suite and data["units"]
    for k in range(runner_module().premerge.REFRESH - 2):        # train 2 lands its branch alone (its run changes no table)
        on_master(clone, {f"d{k}.txt": "d"})
    branch(clone, "two", {"b.txt": "b"})
    done = start(clone, home, "two", "--until", "postmerge", n=2)
    assert done.returncode == 0, done.stdout + done.stderr
    final = git(bare, "rev-parse", "master")
    assert int(git(bare, "rev-list", "--count", "--first-parent", f"{mapped}..{final}")) == runner_module().premerge.REFRESH - 1
    assert "post-merge green (tables)" in report(home, 2) and not (home / "maps" / f"{final}.json.gz").exists()
    ratcheted = json.loads((home / "tables" / final / "suite_budget.json").read_text())
    assert ratcheted["worker_seconds"] < 1e6 and ratcheted["wall"] < 1e6      # the post-merge run's, lowered


@pytest.mark.parametrize("fault", [False, True])
def test_a_conflicting_branch_is_skipped_and_the_rest_land(toy, fault):
    bare, clone, home = toy
    branch(clone, "clash", {"shared.txt": "feature\n"})
    branch(clone, "good", {"a.txt": "a"})
    if fault:
        on_master(clone, {"shared.txt": "master\n"})
    done = start(clone, home, "clash", "good")
    assert done.returncode == 0, done.stdout + done.stderr
    assert git(bare, "show", "master:shared.txt") == ("master" if fault else "feature")
    assert ("skipped clash (conflict in: shared.txt)" in report(home)) == fault


@pytest.mark.parametrize("fault", [False, True])
def test_a_branch_adding_test_cost_or_raising_the_budget_is_dropped_with_its_number(toy, fault):
    """Slowing master's test from 1.5 s to 2.5 s costs 1 worker-s against a band of
    3.1 x 10% x sqrt(2.5^2 + 1.5^2) = 0.9 s, and the dropped branch's timing moves no row; speeding it up to 0.2 s
    beside a new 1 s test costs -0.3 s and moves its row."""
    bare, clone, home = toy
    slow = "import time\n\n\ndef test_slow():\n    time.sleep({})\n"
    on_master(clone, {"tests/file_times.json": json.dumps({"seconds": {"tests/test_slow.py": [1.5, 1]}, "wall": None}),
                      "tests/test_slow.py": slow.format(1.5)})
    added = {"tests/test_new.py": "import time\n\n\ndef test_new():\n    time.sleep(1)\n"}
    branch(clone, "costly", {"tests/test_slow.py": slow.format(2.5)} if fault else
           {**added, "tests/test_slow.py": slow.format(0.2)})
    budget = json.loads((clone / "tests/suite_budget.json").read_text())
    budget["noise"]["unit"] = 0.2 if fault else 0.05         # a wider band is the owner's call; a narrower one lands
    branch(clone, "light", {"a.txt": "a", "tests/suite_budget.json": json.dumps(budget)})
    branch(clone, "plain", {"b.txt": "b"})
    done = start(clone, home, "costly", "light", "plain")
    assert done.returncode == 0, done.stdout + done.stderr
    line = report(home)
    assert ("skipped costly (adds 1." in line) == fault
    cost = float(re.search(r"cost costly ([-+][\d.]+) worker-s", line).group(1))
    assert ("landed costly=" not in line and cost > 0.9) if fault else ("costly=" in line and cost < 0)
    rows = json.loads(git(bare, "show", "master:tests/file_times.json"))["seconds"]
    assert rows["tests/test_slow.py"][0] < (2.2 if fault else 1.0)     # moved by landing branches' timings only
    assert ("skipped light (raises tests/suite_budget.json: noise unit 0.1 -> 0.2)" in line) == fault
    assert ("light=" in line) != fault and "plain=" in line
    assert "cost plain not timed: no test units on the branch (delta <= 0)" in line


@pytest.mark.parametrize("fault", [False, True])
def test_a_branch_failing_alone_on_master_is_dropped_and_the_next_round_runs_the_whole_suite(toy, fault):
    """Reruns take the failing nodes alone: test_b of the order file passes so, and reruns with its unit, so it is not
    flaky; test_needs' test_b fails alone everywhere, so master's failing alone excuses nothing; a collection error is
    its file's node, and a known red of that file on master excuses nothing; the passing test of test_big reruns only
    in b0, which fails others of its unit. Master reruns alone on the 3 workers, then b0 and b1 beside each other on
    3 // 2 each; their plain tests overlap, their Lean ones never do.
    Both branches add a unit, which has no row until the land writes it: the rows test fails only the one leaving a row
    of no unit. With no failure to drop a branch for, the one adding units the land can write no row for is dropped: a
    skipped one, one failing once, one without a peak reading, and a new case of an unchanged test file."""
    bare, clone, home = toy
    units = [f"tests/test_{name}.py" for name in ("big", "core", "fake", "import", "needs", "rows")]
    rows = {unit: [0.1, 1] for unit in [*units, "tests/test_conformance_cases.py::[run]"]}
    on_master(clone, {"tests/test_big.py": BIG, "tests/test_import.py": IMPORT, "tests/test_needs.py": NEEDS,
                      "tests/test_conformance_cases.py": CASES, "cases/run": "",
                      "tests/test_rows.py": ROWS, "tests/file_times.json": json.dumps({"seconds": rows, "wall": None}),
                      "tests/known_reds.txt": HEADER + "tests/test_import.py::test_red\n"})
    order = ORDER if fault else ORDER.replace("assert not state", "pass")
    stale = json.dumps({"seconds": rows | {"tests/test_gone.py": [0.1, 1]}, "wall": None})
    branch(clone, "red", {"tests/test_order.py": order,
                          **({"x.txt": "x", "tests/file_times.json": stale} if fault else {})})
    branch(clone, "good", {"tests/test_other.py": NOTED.replace("{name}", "other")})
    idle = [] if fault else ["idle"]
    for name in idle:
        branch(clone, name, {"tests/test_idle.py": SKIPPED, "tests/test_shaky.py": SHAKY,
                             "tests/test_nopeak.py": PASSING, "cases/skip": ""})
    done = start(clone, home, "red", "good", *idle, workers=3)
    assert done.returncode == 0, done.stdout + done.stderr
    assert log(bare)[1:] == ["work"] * (1 if fault else 2) + ["other", "init"]
    assert ("skipped red (fails alone on master: tests/test_big.py::test_lean, tests/test_big.py::test_plain, "
            "tests/test_import.py, tests/test_needs.py::test_b, tests/test_order.py::test_b, "
            "tests/test_rows.py::test_rows (see" in report(home)) == fault
    assert "2 rounds" in report(home)
    assert ("skipped idle (adds units the land can write no row for (failed, not run, Lean skipped or no peak "
            "reading): tests/test_conformance_cases.py::[skip], tests/test_idle.py, tests/test_nopeak.py, "
            "tests/test_shaky.py)" in report(home)) != fault
    assert runs(home).count("other") == 3       # the cost run, then each verify round
    if not fault:
        return
    lines = [line.split(":") for line in runs(home) if ":" in line]
    beside = {"b0", "b1"}
    assert {(name, tree) for name, tree, _, _ in lines} == \
        {("passing", "tree"), ("passing", "b0")} | \
        {(name, tree) for name in ("plain", "lean") for tree in {"tree", "master"} | beside}
    assert {(tree, workers) for _, tree, workers, _ in lines} == \
        {("tree", "3"), ("master", "3")} | {(tree, "1") for tree in beside}

    def at_once(test):
        running = [0]
        for name, tree, _, edge in lines:
            if name == test and tree in beside:
                running.append(running[-1] + (1 if edge == "in" else -1))
        return max(running)

    assert at_once("lean") == 1 < at_once("plain")


def test_a_blame_run_that_does_not_finish_refuses_the_train_instead_of_dropping_a_branch(toy):
    """The red test kills its session when it runs alone on master (under ~/train/N/trees), as an OOM kill would."""
    bare, clone, home = toy
    red = FAILING.replace("    assert False", "    import os, signal\n    if '/trees/' in os.getcwd():\n"
                                               "        os.kill(os.getppid(), signal.SIGKILL)\n    assert False")
    branch(clone, "red", {"tests/test_red.py": red})
    branch(clone, "good", {"a.txt": "a"})
    done = start(clone, home, "red", "good")
    assert done.returncode == 2, done.stdout + done.stderr
    assert "refused: b0 did not finish" in report(home)
    assert "work" not in log(bare)


def test_a_train_with_every_branch_red_is_refused_and_nothing_lands(toy):
    bare, clone, home = toy
    branch(clone, "red", {"tests/test_red.py": FAILING})
    done = start(clone, home, "red")
    assert done.returncode == 2, done.stdout + done.stderr
    assert log(bare) == ["init"]
    assert "refused: every branch dropped; skipped red (fails alone on master" in report(home)


@pytest.mark.parametrize("fault", [False, True])
def test_a_fault_no_branch_reproduces_alone_drops_the_branch_ending_the_shortest_failing_prefix(toy, fault):
    bare, clone, home = toy
    on_master(clone, {"tests/test_pair.py": PAIR})
    for name, added in (("one", "x.txt"), ("two", "y.txt" if fault else "w.txt"), ("three", "z.txt")):
        branch(clone, name, {added: name})
    done = start(clone, home, "one", "two", "three")
    assert done.returncode == 0, done.stdout + done.stderr
    assert ("skipped two (first fails tests/test_pair.py::test_pair in the train up to it" in report(home)) == fault
    landed = set(git(bare, "ls-tree", "--name-only", "master").split())
    assert {"x.txt", "y.txt", "w.txt", "z.txt"} & landed == {"x.txt", "z.txt", *(() if fault else ("w.txt",))}


@pytest.mark.parametrize("fault", [False, True])
def test_a_branch_stale_alone_on_master_is_skipped_and_a_combination_regenerated(toy, fault):
    """Two branches each adding a .txt file and its generated count agree alone; together the count is stale, which
    regen fixes. One leaving the count stale is skipped before any full run."""
    bare, clone, home = toy
    on_master(clone, {"tests/test_gen.py": GEN_CHECK})
    branch(clone, "stale", {"a.txt": "a", "gen.txt": "1\n" if fault else "2\n"})
    branch(clone, "good", {"b.txt": "b", "gen.txt": "2\n"})
    done = start(clone, home, "stale", "good")
    assert done.returncode == 0, done.stdout + done.stderr
    assert ("skipped stale (stale generated files alone on master: tests/test_gen.py::test_gen_is_current" in
            report(home)) == fault
    assert git(bare, "show", "master:gen.txt") == ("2" if fault else "3")
    assert "2 rounds" not in report(home)


@pytest.mark.parametrize("fault", [False, True])
def test_a_branch_breaking_a_check_no_generator_marks_is_dropped_not_regenerated(toy, fault):
    """regen would make the count current; the unmarked check (a golden) stays failing and blames the branch."""
    bare, clone, home = toy
    on_master(clone, {"tests/test_golden.py": GOLDEN})
    branch(clone, "golden", {"a.txt": "a", **({} if fault else {"gen.txt": "2\n"})})
    done = start(clone, home, "golden")
    assert done.returncode == (2 if fault else 0), done.stdout + done.stderr
    assert ("skipped golden (fails alone on master: tests/test_golden.py::test_golden" in report(home)) == fault
    assert git(bare, "show", "master:gen.txt") == ("1" if fault else "2")


@pytest.mark.parametrize("fault", [False, True])
def test_generated_files_regen_leaves_stale_refuse_the_train_before_the_full_run(toy, fault):
    bare, clone, home = toy
    on_master(clone, {"tests/test_gen.py": GEN_CHECK})
    broken = REGEN.replace("len(names)", "len(names) + 1") if fault else REGEN
    branch(clone, "regen", {"tools/regen.py": broken, "a.txt": "a", "gen.txt": "2\n"})
    branch(clone, "good", {"b.txt": "b", "gen.txt": "2\n"})      # together stale: regen runs
    done = start(clone, home, "regen", "good")
    assert done.returncode == (2 if fault else 0), done.stdout + done.stderr
    assert ("refused: generated files stale after regen: tests/test_gen.py::test_gen_is_current" in report(home)) \
        == fault
    assert (home / "1/logs/verify-1.log").exists() != fault


@pytest.mark.parametrize("fault", [False, True])
def test_a_failure_of_masters_is_excepted_and_one_failing_twice_there_joins_its_baseline(toy, fault):
    """Train 1 sees the failure on master too (excepted, reported); failing again there (``fault``; else it passes on
    master's second run) it joins the sha's baseline, so train 2 on that sha excepts it without rerunning it."""
    bare, clone, home = toy
    earlier = "    runs = (home / 'runs.log').read_text().split() if (home / 'runs.log').exists() else []\n"
    broken = NOTED.replace("{name}", "broken").replace("    with open", earlier + "    with open") + \
        ("\n    assert False\n" if fault else "\n    assert runs.count('broken') == 4\n")
    on_master(clone, {"tests/test_broken.py": broken})
    branch(clone, "one", {"a.txt": "a"})
    assert start(clone, home, "one", "--until", "verify").returncode == 0
    first = runs(home).count("broken")      # full run, train, master alone and in unit, master again (b0 never: master explains it)
    baseline = home / "baselines" / f"{git(bare, 'rev-parse', 'master')}.json"
    assert json.loads(baseline.read_text()) == ["tests/test_broken.py::test_broken"] if fault else not baseline.exists()
    branch(clone, "two", {"b.txt": "b"})
    assert start(clone, home, "two", n=2).returncode == 0
    assert (first, runs(home).count("broken") - first) == (5, 1 if fault else 5)
    assert "fails on master too, not listed: tests/test_broken.py::test_broken" in report(home, 2)


def test_listed_reds_are_excepted_passing_ones_cleared_and_a_flaky_failure_reported(toy):
    bare, clone, home = toy
    listed = "tests/test_listed.py::test_fake\ntests/test_fake.py::test_fake\ntests/test_skipped.py::test_fake\n"
    on_master(clone, {"tests/test_listed.py": FAILING, "tests/test_skipped.py": SKIPPED,
                      "tests/known_reds.txt": HEADER + listed, "tests/test_flaky.py": FLAKY})
    branch(clone, "flaky", {"a.txt": "a"})      # (no test files: the cost phase runs none of them)
    done = start(clone, home, "flaky")
    assert done.returncode == 0, done.stdout + done.stderr
    assert git(bare, "show", "master:tests/known_reds.txt") == \
        HEADER + "tests/test_listed.py::test_fake\ntests/test_skipped.py::test_fake"
    line = report(home)
    assert "cleared 1 known reds" in line
    assert f"flaky tests/test_flaky.py::test_flaky ({home / '1/logs/verify-1.log'}, {home / '1/logs/blame-1-train.log'})" \
        in line


def test_a_master_moved_before_verification_is_a_stale_base(toy):
    bare, clone, home = toy
    branch(clone, "one", {"a.txt": "a"})
    assert start(clone, home, "one", "--until", "build").returncode == 0
    on_master(clone, {"z.txt": "z"})
    done = resume(home)
    assert done.returncode == 2, done.stdout + done.stderr
    assert "refused: stale base: origin/master is" in report(home)
    assert log(bare) == ["other", "init"]


@pytest.mark.parametrize("moved", [None, "apart", "conflict"])
def test_a_master_moved_during_verification_is_followed_unless_it_conflicts(toy, moved):
    bare, clone, home = toy
    branch(clone, "one", {"a.txt": "a"})
    assert start(clone, home, "one", "--until", "verify").returncode == 0
    if moved:
        on_master(clone, {"z.txt" if moved == "apart" else "a.txt": "z"})
    done = resume(home)
    assert done.returncode == (2 if moved == "conflict" else 0), done.stdout + done.stderr
    assert ("refused: moved master: one conflicts" in report(home)) == (moved == "conflict")
    assert ("work" in log(bare)) != (moved == "conflict")
    assert (log(bare)[-2:] == ["other", "init"]) == bool(moved)


@pytest.mark.parametrize("kill", [False, True])
def test_a_runner_killed_while_rerunning_a_re_squashed_train_reruns_it_before_landing(toy, kill):
    """Master and the branch both add c.txt, so the re-squash reruns the test files they touched."""
    bare, clone, home = toy
    branch(clone, "one", {"a.txt": "a", "c.txt": "same"})
    assert start(clone, home, "one", "--until", "verify").returncode == 0
    on_master(clone, {"c.txt": "same", "tests/test_killer.py": KILLER.replace("KILLING", str(kill))})
    done = resume(home)
    if kill:
        assert done.returncode != 0 and "work" not in log(bare), done.stdout + done.stderr
        done = resume(home)
    assert done.returncode == 0, done.stdout + done.stderr
    assert runs(home).count("killer") == (2 if kill else 1)
    assert log(bare)[-3:] == ["work", "other", "init"]


def test_tables_failing_a_test_that_reads_them_refuse_the_landing(toy):
    """This box is the toy's reference box, so the run's tables carry its measured wall, which the reader fails (and
    master, with no wall, does not: not one of its failures). (Clean: the failing-alone test lands.)"""
    bare, clone, home = toy
    schedule = (ROOT / "tests/schedule.py").read_text().replace(
        "REFERENCE_CORES = 16", f"REFERENCE_CORES = {child_process.cores()}")
    on_master(clone, {"tests/schedule.py": schedule.replace("WORKERS = 14 ", "WORKERS = 1 "),
                      "tests/test_tables.py": "# FILE_TIMES\n" + TABLES.replace("LIMIT", "0")})
    branch(clone, "one", {"a.txt": "a"})
    done = start(clone, home, "one")
    assert done.returncode == 2, done.stdout + done.stderr
    assert "refused: the run's tables fail tests/test_tables.py::test_wall" in report(home)
    assert "work" not in log(bare)


@pytest.mark.parametrize("fault", [False, True])
def test_a_train_tree_changed_after_verification_is_refused(toy, fault):
    bare, clone, home = toy
    branch(clone, "one", {"a.txt": "a"})
    assert start(clone, home, "one", "--until", "verify").returncode == 0
    if fault:
        commit(home / "1/tree", {"tests/test_fake.py": FAILING}, "unverified")
    done = resume(home)
    assert done.returncode == (2 if fault else 0), done.stdout + done.stderr
    assert ("refused: tree mismatch" in report(home)) == fault
    assert ("work" in log(bare)) != fault


@pytest.mark.parametrize("review", ["failure", None])     # (success: every other landing)
def test_a_branch_lands_only_with_a_review_success_at_its_head(toy, review):
    bare, clone, home = toy
    branch(clone, "one", {"a.txt": "a"}, review=review)
    branch(clone, "two", {"b.txt": "b"})
    done = start(clone, home, "one", "two")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "a.txt" not in git(bare, "ls-tree", "--name-only", "master").split()
    assert "skipped one (no te/review success at" in report(home)


@pytest.mark.parametrize("statement", [False, True])
def test_a_branch_changing_proofs_also_needs_the_statement_review(toy, statement):
    bare, clone, home = toy
    branch(clone, "proof", {"formal/TensorEngine/Proofs/P.lean": "theorem p : True := trivial\n"})
    if statement:
        assert post(clone, "proof", "success", context="te/statement-review").returncode == 0
    done = start(clone, home, "proof")
    assert done.returncode == (0 if statement else 2), done.stdout + done.stderr
    assert ("skipped proof (no te/statement-review success at" in report(home)) != statement


@pytest.mark.parametrize("then", ["conflicted master", "reviewed branch", "stacked", "fix",
                                  "fix under merge", "unreviewed branch", "only master"])
def test_a_review_carries_over_merges_only(toy, monkeypatch, then):
    """Over a reviewed head, a merge of master (conflict resolved by hand) or of a reviewed branch keeps the verdict;
    an ordinary commit or a merge of an unreviewed branch does not, nor does a merge with no parent outside master."""
    _, clone, home = toy
    branch(clone, "one", {"shared.txt": "one"})
    branch(clone, "two", {"b.txt": "b"}, review="success" if then == "reviewed branch" else None)
    on_master(clone, {"shared.txt": "master"})
    git(clone, "checkout", "-q", "one")
    if then == "conflicted master":
        assert subprocess.run(["git", "merge", "-q", "master"], cwd=clone, capture_output=True).returncode == 1
        commit(clone, {"shared.txt": "resolved"})
    elif then == "stacked":
        git(clone, "merge", "-q", "--no-edit", "-X", "ours", "master")
        on_master(clone, {"z.txt": "z"})
        git(clone, "checkout", "-q", "one")
        git(clone, "merge", "-q", "--no-edit", "master")
    elif then in ("fix", "fix under merge"):
        commit(clone, {"a.txt": "after the review"})
        if then == "fix under merge":
            git(clone, "merge", "-q", "--no-edit", "-X", "ours", "master")
    elif then == "only master":
        git(clone, "checkout", "-q", "--detach", "master~1")
        git(clone, "merge", "-q", "--no-ff", "--no-edit", "master")
    else:
        git(clone, "merge", "-q", "--no-edit", "two")
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import verdict
    monkeypatch.setenv("TRAIN_HOME", str(home))
    monkeypatch.setenv("TE_GITHUB_REPO", "toy/repo")
    monkeypatch.setenv("PATH", str(home / "bin"), prepend=os.pathsep)
    carried = then in ("conflicted master", "reviewed branch", "stacked")
    assert verdict.missing(clone, "master", git(clone, "rev-parse", "HEAD")) == ([] if carried else ["te/review"])


@pytest.mark.parametrize("moved", [False, True])
def test_a_verdict_is_posted_only_on_the_branchs_current_head(toy, moved):
    bare, clone, home = toy
    branch(clone, "one", {"a.txt": "a"}, review=None)
    reviewed = git(clone, "rev-parse", "one")
    if moved:
        git(clone, "checkout", "-q", "one")
        commit(clone, {"a.txt": "after the review"})
        git(clone, "push", "-q", "origin", "one")
    done = post(clone, "one", "success", sha=reviewed)
    assert done.returncode == (1 if moved else 0), done.stdout + done.stderr
    statuses = home / "statuses.json"
    assert (statuses.exists() and reviewed in json.loads(statuses.read_text())) != moved


def test_a_killed_run_resumes_without_rerunning_finished_units(toy):
    """The resumed run reruns only the killed unit and the units after it; a worker crashing there is replaced (it
    collects as the others: the finished units read once) and its test, passing on the rerun, is flaky."""
    bare, clone, home = toy
    names = ("a", "kill", "z", "zcrash")
    on_master(clone, {f"tests/test_{name}.py": NOTED.replace("{name}", name) for name in names})
    branch(clone, "one", {"a.txt": "a"})        # (no test files: the cost phase runs none of them)
    done = start(clone, home, "one")
    assert done.returncode == 0, done.stdout + done.stderr
    runs = (home / "runs.log").read_text().split()
    assert (runs.count("a"), runs.count("kill"), runs.count("z")) == (1, 2, 1)
    assert json.loads((home / "1/state.json").read_text())["segments"] == 2
    assert "flaky tests/test_zcrash.py::test_zcrash" in report(home)


@pytest.mark.parametrize("fault", [False, True])
def test_a_run_leaving_test_files_uncollected_is_refused(toy, fault):
    bare, clone, home = toy
    ignored = CONFTEST + ('\ncollect_ignore_glob = ["test_*"]\n' if fault else "")
    branch(clone, "hide", {"tests/conftest.py": ignored, "tests/test_red.py": FAILING if fault else PASSING})
    done = start(clone, home, "hide")
    assert done.returncode == (2 if fault else 0), done.stdout + done.stderr
    assert ("refused: the run left test files uncollected" in report(home)) == fault


def test_only_masters_copy_of_the_runner_runs_a_train(toy):
    bare, clone, home = toy
    branch(clone, "one", {"a.txt": "a"})
    assert start(clone, home, "one", "--until", "build").returncode == 0
    state = (home / "1/state.json").read_text()
    done = train(home, clone / "tools/train.py", "run", "1")
    assert done.returncode == 2 and "run master's copy" in done.stdout
    assert (home / "1/state.json").read_text() == state


def runner_module():
    sys.path.insert(0, str(ROOT / "tools"))      # its `import premerge, verdict`
    try:
        spec = importlib.util.spec_from_file_location("train", ROOT / "tools/train.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "tools"))
    return module


def test_workers_share_cores_across_the_box_or_their_own_session(monkeypatch):
    """The train's box-wide count takes precedence over xdist's session count."""
    monkeypatch.setattr(child_process, "cores", lambda: 16)
    monkeypatch.setenv("TE_BOX_WORKERS", "8")
    monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", "3")
    assert child_process.share() == 2
    monkeypatch.delenv("TE_BOX_WORKERS")
    assert child_process.share() == 5
    monkeypatch.delenv("PYTEST_XDIST_WORKER_COUNT")
    assert child_process.share() == 16


def test_cost_cohorts_share_only_live_mirrors_and_size_by_heaviest_side():
    """Only timed sides count toward the share; the new file weighs the median file (2 s)."""
    plan = runner_module().plan
    a, big, solo, new = (f"tests/test_{name}.py" for name in ("a", "big", "solo", "new"))
    rows = {a: [0.2, 1], solo: [4.0, 1], **{f"{big}::test_{k}": [0.2, 1] for k in range(10)}}
    shared = {"b0": ([big], [big]), "b1": ([big], [big])}
    sides = {**shared, "add": ([a, new], []), "delete": ([], [solo]), "edit": ([solo], [solo])}
    # 16.2 s / 18 slots: the 2 s side needs three workers, the single-unit side only one.
    assert plan(sides, rows, 18) == [(1, {"edit": [solo]}, [solo]), (3, {"add": [a, new]}, []),
                                    (3, {"b0": [big], "b1": [big]}, [big])]
    assert plan(shared, rows, 2) == [(1, {"b0": [big]}, [big]), (1, {"b1": [big]}, [big])]
    # 2 s / (8 s / 12) is exactly three, below both caps.
    equal = {"b0": shared["b0"], "extra": ([new], [new])}
    assert plan(equal, rows, 12) == [(3, {"b0": [big]}, [big]), (3, {"extra": [new]}, [new])]


@pytest.fixture
def cost_train(tmp_path, monkeypatch):
    runner = runner_module()
    monkeypatch.setattr(runner, "HOME", tmp_path)
    monkeypatch.setattr(runner, "TABLES_HOME", tmp_path / "tables")
    (tmp_path / "1/logs").mkdir(parents=True)
    state = {"repo": ".", "workers": 8, "base": "base", "train": [["a", "1"], ["b", "2"]]}
    (tmp_path / "1/state.json").write_text(json.dumps(state))
    return runner, runner.Train(1)


def test_trees_with_the_same_core_inputs_build_once(cost_train, tmp_path):
    """A changed core source, package file or builder forces its own build; a failed one is not reused."""
    runner, train = cost_train
    changes = {"same": None, "again": None, "source": "formal/TensorEngine/Core/Api.lean",
               "package": "formal/core/lakefile.lean", "builder": "tools/build_core.py"}
    trees = {}
    for tag, changed in changes.items():
        tree = trees[tag] = tmp_path / tag
        files = {path: (ROOT / path).read_text() for path in runner.CORE_BUILDER}
        files |= {"formal/lean-toolchain": "lean", "formal/TensorEngine/Core/shim.c": "shim",
                  "formal/TensorEngine/Core/Api.lean": "import TensorEngine.Core.Ops\n",
                  "formal/TensorEngine/Core/Ops.lean": "ops", "formal/core/lakefile.toml": "package"}
        if changed:
            files[changed] = files.get(changed, "") + "-- changed\n"
        for path, text in files.items():
            (tree / path).parent.mkdir(parents=True, exist_ok=True)
            (tree / path).write_text(text)
    built, broken = [], set()

    def build(tree, script, *, log):
        built.append(tree.name)
        if tree.name in broken:
            return subprocess.CompletedProcess(script, 1)
        (tree / runner.CORE_OUT).mkdir(parents=True, exist_ok=True)
        (tree / runner.CORE_OUT / "lib").write_text(tree.name)
        return subprocess.CompletedProcess(script, 0)

    train.python = build
    train.cores(trees)
    assert sorted(built) == ["builder", "package", "same", "source"]
    assert {tag: (tree / runner.CORE_OUT / "lib").read_text() for tag, tree in trees.items()} == \
        {tag: "same" if tag == "again" else tag for tag in trees}
    (trees["again"] / "formal/TensorEngine/Core/Ops.lean").write_text("moved")     # an import of the entry module
    broken.add("again")
    for _ in range(2):      # a failed build stores nothing
        with pytest.raises(runner.Refused):
            train.core(trees["again"], "rebuild")
    assert built[-2:] == ["again", "again"]


def test_cost_backfills_only_whole_cohorts(cost_train, monkeypatch, tmp_path):
    """Two free slots take a small pair, never half of a waiting four-slot pair; live sessions never exceed the
    workers or the memory budget, and each has its share of the cores as threads."""
    runner, train = cost_train
    train.budget = lambda: 16
    starts, sessions = {}, []
    finishes = {"a": 2, "ma": 3, "mc": 2}
    clock = 0

    def tick(seconds):
        nonlocal clock
        clock += 1

    def launch(tree, args, log, env):
        label = log.stem.removeprefix("probe-")
        workers, width = train.state["workers"], int(args[1])
        assert env["TE_BOX_WORKERS"] == str(workers)
        assert {env[name] for name in runner.THREADS} == {str(max(1, 16 // workers))}
        Path(env["DISK_CACHE_ROOT"]).mkdir(parents=True)  # fails on a warm or shared cache
        end = clock + finishes.get(label, 1)
        sessions.append((width, float(args[2].removeprefix("--memory-budget=")), end))
        live = [session for session in sessions if session[2] > clock]
        assert sum(w for w, _, _ in live) <= workers and sum(memory for _, memory, _ in live) <= 16.01
        starts[label] = (clock, width)
        return SimpleNamespace(poll=lambda: 0 if clock >= end else None)

    def run(cohorts, labels=None):
        nonlocal clock
        clock = 0
        starts.clear()
        sessions.clear()
        shutil.rmtree(tmp_path / "1/cache", ignore_errors=True)
        runs = {label: (train.tree, None) for label in labels or [x for _, group in cohorts for x in group]}
        train.parallel(runs, "probe", cohorts, private_cache=True)

    train.pytest = launch
    monkeypatch.setattr(runner, "time", SimpleNamespace(sleep=tick))
    monkeypatch.setattr(runner.child_process, "cores", lambda: 16)
    run([(3, ["a", "ma"]), (2, ["b", "mb"]), (1, ["c", "mc"])])
    assert starts == {"a": (0, 3), "ma": (0, 3), "c": (0, 1), "mc": (0, 1), "b": (2, 2), "mb": (2, 2)}

    train.state["workers"], finishes = 4, {}      # ten runs on four workers queue, one each
    run(None, [f"t{k}" for k in range(10)])
    assert starts == {f"t{k}": (k // 4, 1) for k in range(10)}

    train.state["workers"] = 1      # a pair wider than the box runs one session at a time
    run([(1, ["a", "ma"]), (1, ["b"])])
    assert starts == {"a": (0, 1), "ma": (1, 1), "b": (2, 1)}


def test_land_adjusts_only_survivors_against_their_own_mirror(cost_train):
    """A dropped first consumer leaves its mirror for surviving branches in that cohort only."""
    _, train = cost_train
    train.state["train"].append(["c", "3"])
    a, b, c = ["va", ["test_a.py"]], ["vb", ["test_b.py"]], ["vc", ["test_a.py"]]
    groups = [["m1", {"b": b}], ["m0", {"drop": ["vd", ["test_a.py"]], "a": a, "c": c}], ["-", {"gone": b}]]
    (train.logs / "cost-files.json").write_text(json.dumps(groups))
    calls = []

    def record(tree, *args, log):
        if args[1] == "tests.suite_budget":
            _, _, command, files, master = args
            calls.append((command, json.loads(Path(files).read_text()), master))
        return subprocess.CompletedProcess(args, 0)

    train.python = record
    train.write_tables()
    assert calls == [("adjust", {"a": a, "c": c}, "m0"), ("adjust", {"b": b}, "m1")]


def test_rows_are_excused_only_until_the_land_writes_the_tables(cost_train, monkeypatch, tmp_path):
    """Only a train yet to write its tables (no baseline, not once land committed them) sets `schedule.ROWS_BASE`, and
    under it a row the base's table has is still missed."""
    _, train = cost_train
    for state, base in (({}, "base"), ({"final": "x"}, None), ({"baseline": True}, None)):
        train.state = {"base": "base", **state}
        assert train.env(tmp_path).get(schedule.ROWS_BASE) == base
    table = tmp_path / "file_times.json"
    table.write_text(json.dumps({"seconds": {"a": [0.1, 1], "b": [0.1, 1]}}))
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base")
    table.write_text(json.dumps({"seconds": {"b": [0.1, 1]}}))
    monkeypatch.setattr(schedule, "ROOT", tmp_path)
    monkeypatch.setenv(schedule.ROWS_BASE, "HEAD")
    assert schedule.row_mismatches({"a", "b", "new"}, table, "seconds") == (["a"], [])


def test_a_new_unit_no_branch_collects_alone_drops_the_branch_ending_the_shortest_prefix_collecting_it(
        cost_train, monkeypatch, tmp_path):
    runner, train = cost_train
    branches = ["a", "b", "c"]
    train.state.update(baseline=False, segments=1, train=[[name, name] for name in branches],
                       alone={name: [str(tmp_path / name), name] for name in branches})
    for tree in [*branches, "master", "prefix"]:
        (tmp_path / tree / "tests").mkdir(parents=True)
        (tmp_path / tree / "tests/test_x.py").touch()
    train.trees = tmp_path
    composed = []
    train.compose = lambda tree, prefix: composed.append(prefix)
    train.assemble = lambda tree, tag: False
    train.master_tree = lambda: tmp_path / "master"
    monkeypatch.setattr(runner, "git", lambda *args: json.dumps({"seconds": {}, "units": {}}))

    def collect(tree, *args):       # the unit needs both "a" and "b"
        found = tree.name == "prefix" and {"a", "b"} <= set(composed[-1])
        return subprocess.CompletedProcess(args, 0, "tests/test_x.py::test_x\n" if found else "", "")

    train.python = collect
    drop = train.unrowed({"unsettled": ["tests/test_x.py"], "unmeasured": ["tests/test_x.py"]})
    assert {name: reason.split(": ")[1] for name, reason in drop.items()} == {"b": "tests/test_x.py"}


def test_a_branch_changing_a_shared_helper_is_not_timed_and_one_changing_test_files_is(cost_train, monkeypatch,
                                                                                      tmp_path):
    """A table (`known_reds.txt`) is not a helper; an untimed branch raising the budget is still dropped."""
    runner, train = cost_train
    changed = {"h": "M\ttests/conftest.py\nA\ttests/test_a.py\nM\ttests/suite_budget.json", "t": "A\ttests/test_a.py\nM\ttests/known_reds.txt"}
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_a.py").touch()
    train.state["alone"] = {branch: [str(tmp_path), branch] for branch in changed}
    train.state["train"] = [["h", "1"], ["t", "2"]]
    monkeypatch.setattr(runner, "git", lambda cwd, *args: changed[args[-1]])
    train.unmoved = train.as_built = lambda *args: None
    train.budget_raised = lambda tree: ["wall 1 -> 2"]
    train.rebuild = lambda round_: None
    timed = []
    train.time_costs = lambda changed_tests, trees, branch_side: timed.append(branch_side)
    train.cost()
    assert timed == [{"t": ["tests/test_a.py"]}]
    assert train.state["costs"] == {"h": "not timed (shared helper: judged post-merge)"}
    assert train.state["dropping"] == {"h": "raises tests/suite_budget.json: wall 1 -> 2"}


def test_blame_reruns_master_first_and_each_wave_only_what_no_earlier_one_reproduced(cost_train, tmp_path):
    _, train = cost_train
    branches = ["a", "b", "c", "d", "e"]
    train.state.update(workers=2, baseline=False, train=[[name, name] for name in branches],
                       alone={name: [str(tmp_path / name), name] for name in branches})
    broken = {"master": {"t::m"}, "a": {"t::x"}, "c": {"t::y"}, "e": {"t::x"}}
    reruns = []

    def parallel(runs, tag):
        if not tag.endswith("-unit"):
            reruns.append({label: nodes for label, (_, nodes) in runs.items()})
        fails = {label: set(nodes) if label == "train" else broken.get(label, set()) & set(nodes)
                 for label, (_, nodes) in runs.items()}
        return {label: {"failed": sorted(fails[label]), "passed": sorted(set(nodes) - fails[label])}
                for label, (_, nodes) in runs.items()}

    train.parallel = parallel
    train.master_tree = lambda: tmp_path / "master"
    train.excepted = set
    train.on_master = lambda *args: None
    nodes = ["t::m", "t::x", "t::y"]
    judged = train.judge({"units": {}}, nodes)
    assert reruns == [{"train": nodes}, {"master": nodes}, {"a": nodes[1:], "b": nodes[1:]},
                      {"c": nodes[2:], "d": nodes[2:]}]      # "e" is never rerun: nothing is left
    assert {name: reason.split(" (")[0] for name, reason in judged["drop"].items()} == \
        {"a": "fails alone on master: t::x", "c": "fails alone on master: t::y"}


def test_the_unit_restarts_a_crashed_runner_and_keeps_it_past_an_oom_kill(tmp_path):
    runner = tmp_path / "runner"
    text = runner_module().unit_text(3, sys.executable, runner, tmp_path / "env", user=False)
    assert f"ExecStart={sys.executable} {runner / 'tools/train.py'} run 3" in text.splitlines()
    for line in ("OOMPolicy=continue", "Restart=on-failure", "SuccessExitStatus=2", "WantedBy=multi-user.target"):
        assert line in text.splitlines()
