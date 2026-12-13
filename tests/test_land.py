"""tools/land.py lands a branch only on green tests and only while master has not moved."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

LAND = Path(__file__).resolve().parent.parent / "tools" / "land.py"
AFFECTED = """\
import os, pathlib, subprocess, sys
mover, marker = os.environ.get("LAND_MOVER"), pathlib.Path(os.environ["LAND_MARKER"])
with open(os.environ["LAND_BASES"], "a") as bases:
    bases.write(sys.argv[1] + "\\n")
if pathlib.Path("empty").exists():
    sys.exit(0)
if mover and not marker.exists():  # the first run lets another lead land a commit while the tests run
    marker.write_text("")
    for cmd in (["commit", "--allow-empty", "-m", "other lead"], ["push", "origin", "HEAD:master"]):
        subprocess.run(["git", *cmd], cwd=mover, check=True, capture_output=True)
print("tests/test_fake.py")
"""
PASSING = "def test_fake():\n    assert True\n"
FAILING = "def test_fake():\n    assert False\n"


def git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True,
                          text=True, capture_output=True).stdout.strip()


def write(repo, files):
    for name, text in files.items():
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "work\n\nCo-Authored-By: Someone <s@x>", "--allow-empty")


@pytest.fixture
def project(tmp_path):
    bare = tmp_path / "origin.git"
    git(tmp_path, "init", "--bare", "-b", "master", str(bare))
    clone = tmp_path / "caller"
    git(tmp_path, "clone", str(bare), str(clone))
    write(clone, {"tools/build_core.py": "", "tools/affected.py": AFFECTED, "tests/test_fake.py": PASSING,
                  "shared.txt": "base\n"})
    git(clone, "push", "origin", "HEAD:master")
    return bare, clone


def land(clone, tmp_path, *extra, mover=None):
    env = {**os.environ, "LAND_MARKER": str(tmp_path / "marker"), "LAND_BASES": str(tmp_path / "bases")}
    if mover:
        env["LAND_MOVER"] = str(mover)
    return subprocess.run([sys.executable, str(LAND), "feature", "--workers", "1", *extra], cwd=clone, env=env,
                          text=True, capture_output=True)


def branch(clone, files):
    git(clone, "checkout", "-b", "feature")
    write(clone, files)
    git(clone, "push", "origin", "feature")


def master_log(bare):
    return git(bare, "log", "--format=%s", "master").splitlines()


def test_green_lands_one_squash_commit(project, tmp_path):
    bare, clone = project
    branch(clone, {"a.txt": "a"})
    write(clone, {"b.txt": "b"})
    git(clone, "push", "origin", "feature")
    done = land(clone, tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert len(master_log(bare)) == 2
    assert git(bare, "diff", "--name-only", "master~1", "master").split() == ["a.txt", "b.txt"]
    assert "Co-Authored-By: Someone" in git(bare, "log", "-1", "--format=%B", "master")


def test_red_pushes_nothing(project, tmp_path):
    bare, clone = project
    before = git(bare, "rev-parse", "master")
    branch(clone, {"tests/test_fake.py": FAILING})
    done = land(clone, tmp_path)
    assert done.returncode != 0
    assert "1 failed" in done.stdout
    assert git(bare, "rev-parse", "master") == before


def test_master_moving_before_the_push_retries_on_the_new_master(project, tmp_path):
    bare, clone = project
    branch(clone, {"a.txt": "a"})
    other = tmp_path / "other"
    git(tmp_path, "clone", str(bare), str(other))
    done = land(clone, tmp_path, mover=other)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "retrying" in done.stdout
    assert master_log(bare)[1] == "other lead"
    assert len(master_log(bare)) == 3
    assert git(bare, "show", "master:a.txt") == "a"
    bases = (tmp_path / "bases").read_text().split()
    assert bases == [git(bare, "rev-parse", "master~2"), git(bare, "rev-parse", "master~1")]


def test_conflict_exits_non_zero_and_touches_nothing(project, tmp_path):
    bare, clone = project
    branch(clone, {"shared.txt": "feature\n"})
    git(clone, "checkout", "master")
    write(clone, {"shared.txt": "master\n"})
    git(clone, "push", "origin", "HEAD:master")
    remote_before = git(bare, "for-each-ref")
    head_before = git(clone, "rev-parse", "HEAD")
    done = land(clone, tmp_path)
    assert done.returncode != 0
    assert "shared.txt" in done.stdout
    assert git(bare, "for-each-ref") == remote_before
    assert git(clone, "rev-parse", "HEAD") == head_before
    assert git(clone, "status", "--porcelain") == ""
    assert git(clone, "worktree", "list").count("\n") == 0


def test_dry_run_pushes_nothing_on_green(project, tmp_path):
    bare, clone = project
    before = git(bare, "rev-parse", "master")
    branch(clone, {"a.txt": "a"})
    done = land(clone, tmp_path, "--dry-run")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "1 passed" in done.stdout
    assert git(bare, "rev-parse", "master") == before


def test_empty_selection_is_an_error_not_the_whole_suite(project, tmp_path):
    bare, clone = project
    before = git(bare, "rev-parse", "master")
    branch(clone, {"empty": ""})
    done = land(clone, tmp_path)
    assert done.returncode != 0
    assert "selected nothing" in done.stderr
    assert git(bare, "rev-parse", "master") == before


def test_retries_must_be_positive(project, tmp_path):
    _, clone = project
    done = land(clone, tmp_path, "--retries", "0")
    assert done.returncode != 0
    assert "at least 1" in done.stderr
