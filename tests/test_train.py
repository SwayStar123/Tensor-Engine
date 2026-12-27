"""tools/train.py on a toy repository: it lands one squash commit per branch and its own commit of generated files and
tables after one checkpointed run, skips (each against its clean case) an unreviewed or conflicting branch, one stale
alone on master, one failing alone on master and one ending the shortest failing prefix, rerunning after a drop only
the units that failed or read a changed file; a check of master's runs once per master sha; it refuses a blame run that
does not finish, generated files regen cannot fix (before the full run), a stale base, a moved master and a tree
mismatch; a killed run resumes without rerunning finished units. `tools/verdict.py` posts a review only on the
branch's current head and carries it over a clean master merge alone. GitHub's commit statuses are a fake `gh` over a
JSON file."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# the real runner, plugin and the modules they import; the toy's build and regen are stubs
COPIED = ["tools/train.py", "tools/verdict.py", "tests/verdicts.py", "tests/schedule.py", "tests/child_process.py",
          "tests/lean_runner.py", "tests/read_stamp.py"]
# the real conftest's verdicts wiring: options, configure, deselection and a unit's reads
CONFTEST = """
import pytest

from tests import verdicts
from tests.schedule import unit_of


def pytest_addoption(parser):
    verdicts.addoption(parser)
    parser.addoption("--memory-budget", type=float)     # the real conftest's, which the runner splits


def pytest_configure(config):
    verdicts.configure(config)
    config.addinivalue_line("markers", "generated(name): a currency check")


def pytest_collection_modifyitems(config, items):
    verdicts.deselect(config, items)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    watch = item.config.stash.get(verdicts.WATCH, None)
    if watch is not None and getattr(item.config, "unit", None) != unit_of(item.nodeid):
        item.config.unit = unit_of(item.nodeid)
        watch.begin()
    return (yield)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    try:
        return (yield)
    finally:
        watch = item.config.stash.get(verdicts.WATCH, None)
        if watch is not None and (nextitem is None or unit_of(nextitem.nodeid) != unit_of(item.nodeid)):
            item.user_properties.append((verdicts.READS, watch.end()))
"""
# writes gen.txt: the number of other top-level .txt files, so two branches each adding one agree alone and are stale
# together
REGEN = """import pathlib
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
# fails when both x.txt and y.txt are there: a fault no branch alone reproduces
PAIR = """import pathlib


def test_pair():
    assert not (pathlib.Path("x.txt").exists() and pathlib.Path("y.txt").exists())
"""
HELPER = "def value():\n    return 1\n"
NOTE = """import os, pathlib


def note(name):
    with open(pathlib.Path(os.environ["TRAIN_HOME"]) / "runs.log", "a") as log:
        log.write(name + "\\n")
"""
# reads helper.py when it runs (after test_other on the one worker: test_other read nothing it cached), noting each run
READER = """from tests.noted import note


def test_reader():
    import helper
    note("reader")
    assert helper.value()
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
              "tests/file_times.json": json.dumps({"seconds": {}, "wall": None}),
              "tests/file_memory.json": json.dumps({"fresh": 0.5, "units": {}}),
              "tests/file_reads.json": json.dumps({"files": [], "units": {}}),
              "tests/known_reds.txt": HEADER, "shared.txt": "base\n", "gen.txt": "1\n",
              "tests/noted.py": NOTE, "helper.py": HELPER}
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


def start(clone, home, *args, n=1):
    return train(home, clone / "tools/train.py", "start", str(n), *args, "--workers", "1", "--foreground")


def resume(home, *args):
    return train(home, home / "1/runner/tools/train.py", "run", "1", *args)


def log(bare):
    return git(bare, "log", "--format=%s", "master").splitlines()


def report(home, n=1):
    return (home / f"{n}/report.txt").read_text()


def runs(home):
    return (home / "runs.log").read_text().split() if (home / "runs.log").exists() else []


def test_a_green_train_lands_each_branch_and_the_runners_commit(toy):
    bare, clone, home = toy
    branch(clone, "one", {"a.txt": "a"})
    branch(clone, "two", {"b.txt": "b"})
    done = start(clone, home, "one", "two")
    assert done.returncode == 0, done.stdout + done.stderr
    assert log(bare) == ["Train 1: generated files and the run's tables", "work", "work", "init"]
    assert git(bare, "show", "master:gen.txt") == "3"
    runner = set(git(bare, "diff", "--name-only", "master~1", "master").split())
    assert "gen.txt" in runner and runner <= {"gen.txt", "tests/file_memory.json", "tests/file_reads.json"}
    assert "Co-Authored-By: Someone" in git(bare, "log", "-1", "--format=%B", "master~1")
    line = report(home)
    assert "landed one=" in line and " two=" in line and " runner=" in line and "wall " in line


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
def test_a_branch_failing_alone_on_master_is_dropped_and_only_the_units_it_touched_rerun(toy, fault):
    """The red branch also changes helper.py: after its drop the reader of helper.py reruns, the other unit does not."""
    bare, clone, home = toy
    branch(clone, "red", {"tests/test_red.py": FAILING if fault else PASSING, "helper.py": "def value():\n    return 2\n"})
    branch(clone, "good", {"tests/test_reader.py": READER, "tests/test_other.py": NOTED.replace("{name}", "other")})
    done = start(clone, home, "red", "good")
    assert done.returncode == 0, done.stdout + done.stderr
    assert log(bare)[1:] == ["work"] * (1 if fault else 2) + ["init"]
    assert ("skipped red (fails alone on master: tests/test_red.py::test_fake" in report(home)) == fault
    assert ("2 rounds" in report(home)) == fault
    assert (runs(home).count("reader"), runs(home).count("other")) == ((2 if fault else 1), 1)


@pytest.mark.parametrize("fault", [False, True])
def test_a_blame_run_that_does_not_finish_refuses_the_train_instead_of_dropping_a_branch(toy, fault):
    """The red test kills its session when it runs alone on master (under ~/train/N/trees), as an OOM kill would."""
    bare, clone, home = toy
    red = FAILING.replace("    assert False", "    import os, signal\n    if '/trees/' in os.getcwd():\n"
                                               "        os.kill(os.getppid(), signal.SIGKILL)\n    assert False")
    branch(clone, "red", {"tests/test_red.py": red if fault else FAILING})
    branch(clone, "good", {"a.txt": "a"})
    done = start(clone, home, "red", "good")
    assert done.returncode == (2 if fault else 0), done.stdout + done.stderr
    assert ("refused: b0 did not finish" in report(home)) == fault
    assert log(bare).count("work") == (0 if fault else 1)


@pytest.mark.parametrize("fault", [False, True])
def test_a_train_with_every_branch_red_is_refused_and_nothing_lands(toy, fault):
    bare, clone, home = toy
    branch(clone, "red", {"tests/test_red.py": FAILING if fault else PASSING})
    done = start(clone, home, "red")
    assert done.returncode == (2 if fault else 0), done.stdout + done.stderr
    assert (log(bare) == ["init"]) == fault
    assert ("refused: every branch dropped; skipped red (fails alone on master" in report(home)) == fault


@pytest.mark.parametrize("fault", [False, True])
def test_a_fault_no_branch_reproduces_alone_drops_the_branch_ending_the_shortest_failing_prefix(toy, fault):
    bare, clone, home = toy
    on_master(clone, {"tests/test_pair.py": PAIR})
    for name, added in (("one", "x.txt"), ("two", "y.txt" if fault else "w.txt"), ("three", "z.txt")):
        branch(clone, name, {added: name})
    done = start(clone, home, "one", "two", "three")
    assert done.returncode == 0, done.stdout + done.stderr
    assert ("skipped two (first fails tests/test_pair.py::test_pair in the train up to it" in report(home)) == fault
    assert git(bare, "show", "master:gen.txt") == ("3" if fault else "4")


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
def test_generated_files_regen_leaves_stale_refuse_the_train_before_the_full_run(toy, fault):
    bare, clone, home = toy
    on_master(clone, {"tests/test_gen.py": GEN_CHECK})
    broken = REGEN.replace("len(names)", "len(names) + 1") if fault else REGEN
    branch(clone, "regen", {"tools/regen.py": broken, "a.txt": "a", "gen.txt": "2\n"})
    done = start(clone, home, "regen")
    assert done.returncode == (2 if fault else 0), done.stdout + done.stderr
    assert ("refused: generated files stale after regen: tests/test_gen.py::test_gen_is_current" in report(home)) \
        == fault
    assert (home / "1/logs/verify-1.log").exists() != fault


def test_a_failure_of_masters_runs_on_master_once_per_master_sha(toy):
    """Train 1 finds the unlisted failure on master too (it lands, reported) and records the landed sha's baseline;
    train 2 on that sha excepts it from the baseline without rerunning it."""
    bare, clone, home = toy
    on_master(clone, {"tests/test_broken.py": NOTED.replace("{name}", "broken") + "\n    assert False\n"})
    branch(clone, "one", {"a.txt": "a"})
    assert start(clone, home, "one").returncode == 0
    first = runs(home).count("broken")      # the full run, the rerun on the train, alone and on master
    branch(clone, "two", {"b.txt": "b"})
    assert start(clone, home, "two", n=2).returncode == 0
    assert (first, runs(home).count("broken")) == (4, 5)
    for n in (1, 2):
        assert "fails on master too, not listed: tests/test_broken.py::test_broken" in report(home, n)
    assert log(bare).count("work") == 2


def test_listed_reds_are_excepted_passing_ones_cleared_and_a_flaky_failure_reported(toy):
    bare, clone, home = toy
    listed = "tests/test_listed.py::test_fake\ntests/test_fake.py::test_fake\ntests/test_skipped.py::test_fake\n"
    on_master(clone, {"tests/test_listed.py": FAILING, "tests/test_skipped.py": SKIPPED,
                      "tests/known_reds.txt": HEADER + listed})
    branch(clone, "flaky", {"tests/test_flaky.py": FLAKY})
    done = start(clone, home, "flaky")
    assert done.returncode == 0, done.stdout + done.stderr
    assert git(bare, "show", "master:tests/known_reds.txt") == \
        HEADER + "tests/test_listed.py::test_fake\ntests/test_skipped.py::test_fake"
    line = report(home)
    assert "cleared 1 known reds" in line
    assert f"flaky tests/test_flaky.py::test_flaky ({home / '1/logs/verify-1.log'}, {home / '1/logs/blame-1-train.log'})" \
        in line


@pytest.mark.parametrize("fault", [False, True])
def test_a_master_moved_before_verification_is_a_stale_base(toy, fault):
    bare, clone, home = toy
    branch(clone, "one", {"a.txt": "a"})
    assert start(clone, home, "one", "--until", "build").returncode == 0
    if fault:
        on_master(clone, {"z.txt": "z"})
    done = resume(home)
    assert done.returncode == (2 if fault else 0), done.stdout + done.stderr
    assert ("refused: stale base: origin/master is" in report(home)) == fault
    assert log(bare)[-1:] == ["init"] and ("work" in log(bare)) != fault


@pytest.mark.parametrize("fault", [False, True])
def test_a_master_moved_during_verification_is_refused_at_land(toy, fault):
    bare, clone, home = toy
    branch(clone, "one", {"a.txt": "a"})
    assert start(clone, home, "one", "--until", "verify").returncode == 0
    if fault:
        on_master(clone, {"z.txt": "z"})
    done = resume(home)
    assert done.returncode == (2 if fault else 0), done.stdout + done.stderr
    assert ("refused: moved master: origin/master is" in report(home)) == fault
    assert ("work" in log(bare)) != fault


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


@pytest.mark.parametrize("review", ["success", "failure", None])
def test_a_branch_lands_only_with_a_review_success_at_its_head(toy, review):
    bare, clone, home = toy
    branch(clone, "one", {"a.txt": "a"}, review=review)
    branch(clone, "two", {"b.txt": "b"})
    done = start(clone, home, "one", "two")
    assert done.returncode == 0, done.stdout + done.stderr
    assert git(bare, "show", "master:gen.txt") == ("3" if review == "success" else "2")
    assert ("skipped one (no te/review success at" in report(home)) == (review != "success")


@pytest.mark.parametrize("statement", [False, True])
def test_a_branch_changing_proofs_also_needs_the_statement_review(toy, statement):
    bare, clone, home = toy
    branch(clone, "proof", {"formal/TensorEngine/Proofs/P.lean": "theorem p : True := trivial\n"})
    if statement:
        assert post(clone, "proof", "success", context="te/statement-review").returncode == 0
    done = start(clone, home, "proof")
    assert done.returncode == (0 if statement else 2), done.stdout + done.stderr
    assert ("skipped proof (no te/statement-review success at" in report(home)) != statement


@pytest.mark.parametrize("evil", [False, True])
def test_a_review_carries_over_a_clean_master_merge_only(toy, evil):
    """A merge of master into a reviewed head keeps its verdict when its tree is merge-tree's; one that also edits a
    file (an evil merge) does not."""
    bare, clone, home = toy
    branch(clone, "one", {"a.txt": "a"})
    on_master(clone, {"z.txt": "z"})
    git(clone, "checkout", "-q", "one")
    git(clone, "merge", "-q", "--no-edit", "master")
    if evil:
        (clone / "a.txt").write_text("unreviewed")
        git(clone, "commit", "-q", "-a", "--amend", "--no-edit")
    git(clone, "push", "-q", "origin", "one")
    git(clone, "checkout", "-q", "master")
    done = start(clone, home, "one")
    assert done.returncode == (2 if evil else 0), done.stdout + done.stderr
    assert ("skipped one (no te/review success at" in report(home)) == evil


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
    branch(clone, "one", {f"tests/test_{name}.py": NOTED.replace("{name}", name) for name in names})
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


def test_the_unit_restarts_a_crashed_runner_and_keeps_it_past_an_oom_kill(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))      # its `import verdict`
    spec = importlib.util.spec_from_file_location("train", ROOT / "tools/train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runner = tmp_path / "runner"
    text = module.unit_text(3, sys.executable, runner, tmp_path / "env", user=False)
    assert f"ExecStart={sys.executable} {runner / 'tools/train.py'} run 3" in text.splitlines()
    for line in ("OOMPolicy=continue", "Restart=on-failure", "SuccessExitStatus=2", "WantedBy=multi-user.target"):
        assert line in text.splitlines()
