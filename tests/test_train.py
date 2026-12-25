"""tools/train.py on a toy repository: it lands one squash commit per branch and its own commit of generated files and
tables after one checkpointed run, and refuses (each against its clean case) a conflicting branch, a red train, a stale
base, a moved master and a tree mismatch; a killed run resumes without rerunning finished units."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# the real runner, plugin and the modules they import; the toy's build and regen are stubs
COPIED = ["tools/train.py", "tests/verdicts.py", "tests/schedule.py", "tests/child_process.py", "tests/lean_runner.py",
          "tests/read_stamp.py"]
CONFTEST = """
from tests import verdicts


def pytest_addoption(parser):
    verdicts.addoption(parser)


def pytest_configure(config):
    verdicts.configure(config)


def pytest_collection_modifyitems(config, items):
    verdicts.deselect_finished(config, items)
"""
# writes gen.txt: the top-level .txt files, so a branch adding one changes it
REGEN = """import pathlib
names = sorted(path.name for path in pathlib.Path(".").glob("*.txt") if path.name != "gen.txt")
pathlib.Path("gen.txt").write_text("\\n".join(names) + "\\n")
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
# notes each run of each test; the first run of test_kill kills the pytest controller (a box stopping)
NOTED = """import os, pathlib, signal


def test_{name}():
    home = pathlib.Path(os.environ["TRAIN_HOME"])
    with open(home / "runs.log", "a") as log:
        log.write("{name}\\n")
    if "{name}" == "kill" and not (home / "killed").exists():
        (home / "killed").write_text("")
        os.kill(os.getppid(), signal.SIGKILL)
        os._exit(1)
"""
HEADER = "# known reds\n"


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
              "tests/known_reds.txt": HEADER, "shared.txt": "base\n", "gen.txt": "shared.txt\n"}
    commit(clone, files, "init")
    git(clone, "push", "-q", "origin", "HEAD:master")
    home.mkdir()
    return bare, clone, home


def branch(clone, name, files):
    git(clone, "checkout", "-q", "-b", name, "master")
    commit(clone, files)
    git(clone, "push", "-q", "origin", name)
    git(clone, "checkout", "-q", "master")


def on_master(clone, files):
    """Another landing: a commit pushed to master."""
    git(clone, "checkout", "-q", "master")
    git(clone, "pull", "-q", "origin", "master")
    commit(clone, files, "other")
    git(clone, "push", "-q", "origin", "HEAD:master")


def train(home, script, *args):
    env = {**os.environ, "TRAIN_HOME": str(home)}
    env.pop("PYTHONPATH", None)
    return subprocess.run([sys.executable, str(script), *args], cwd=script.parent.parent, env=env, text=True,
                          capture_output=True, timeout=600)


def start(clone, home, *args):
    return train(home, clone / "tools/train.py", "start", "1", *args, "--workers", "1", "--foreground")


def resume(home, *args):
    return train(home, home / "1/runner/tools/train.py", "run", "1", *args)


def log(bare):
    return git(bare, "log", "--format=%s", "master").splitlines()


def report(home):
    return (home / "1/report.txt").read_text()


def test_a_green_train_lands_each_branch_and_the_runners_commit(toy):
    bare, clone, home = toy
    branch(clone, "one", {"a.txt": "a"})
    branch(clone, "two", {"b.txt": "b"})
    done = start(clone, home, "one", "two")
    assert done.returncode == 0, done.stdout + done.stderr
    assert log(bare) == ["Train 1: generated files and the run's tables", "work", "work", "init"]
    assert git(bare, "show", "master:gen.txt").split() == ["a.txt", "b.txt", "shared.txt"]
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
def test_a_red_train_is_refused_and_nothing_lands(toy, fault):
    bare, clone, home = toy
    branch(clone, "red", {"tests/test_red.py": FAILING if fault else PASSING})
    done = start(clone, home, "red")
    assert done.returncode == (2 if fault else 0), done.stdout + done.stderr
    assert (log(bare) == ["init"]) == fault
    assert ("refused: red: tests/test_red.py::test_fake" in report(home)) == fault


def test_listed_reds_are_excepted_passing_ones_cleared_and_a_flaky_failure_reported(toy):
    bare, clone, home = toy
    listed = "tests/test_listed.py::test_fake\ntests/test_fake.py::test_fake\n"
    on_master(clone, {"tests/test_listed.py": FAILING, "tests/known_reds.txt": HEADER + listed})
    branch(clone, "flaky", {"tests/test_flaky.py": FLAKY})
    done = start(clone, home, "flaky")
    assert done.returncode == 0, done.stdout + done.stderr
    assert git(bare, "show", "master:tests/known_reds.txt") == HEADER + "tests/test_listed.py::test_fake"
    line = report(home)
    assert "cleared 1 known reds" in line
    assert f"flaky tests/test_flaky.py::test_flaky ({home / '1/logs/verify-1.log'}, {home / '1/logs/rerun.log'})" \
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


def test_a_killed_run_resumes_without_rerunning_finished_units(toy):
    bare, clone, home = toy
    branch(clone, "one", {f"tests/test_{name}.py": NOTED.replace("{name}", name) for name in ("a", "kill", "z")})
    done = start(clone, home, "one")
    assert done.returncode == 0, done.stdout + done.stderr
    runs = (home / "runs.log").read_text().split()
    assert sorted(runs) == ["a", "kill", "kill", "z"]
    assert json.loads((home / "1/state.json").read_text())["segments"] == 2


def test_only_masters_copy_of_the_runner_runs_a_train(toy):
    bare, clone, home = toy
    branch(clone, "one", {"a.txt": "a"})
    assert start(clone, home, "one", "--until", "build").returncode == 0
    state = (home / "1/state.json").read_text()
    done = train(home, clone / "tools/train.py", "run", "1")
    assert done.returncode == 2 and "run master's copy" in done.stdout
    assert (home / "1/state.json").read_text() == state


def test_the_unit_restarts_a_crashed_runner_and_keeps_it_past_an_oom_kill(tmp_path):
    spec = importlib.util.spec_from_file_location("train", ROOT / "tools/train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runner = tmp_path / "runner"
    text = module.unit_text(3, sys.executable, runner, tmp_path / "env", user=False)
    assert f"ExecStart={sys.executable} {runner / 'tools/train.py'} run 3" in text.splitlines()
    for line in ("OOMPolicy=continue", "Restart=on-failure", "SuccessExitStatus=2", "WantedBy=multi-user.target"):
        assert line in text.splitlines()
