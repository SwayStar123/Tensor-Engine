"""tools/land.py lands a train after one full run, blames only a reproduced failure, pushes only if master holds."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

LAND = Path(__file__).resolve().parent.parent / "tools" / "land.py"
# a test that lets another lead land a commit while the first run is in progress
MOVER = """\
import os, pathlib, subprocess


def test_mover():
    mover, marker = os.environ.get("LAND_MOVER"), pathlib.Path(os.environ["LAND_MARKER"])
    if mover and not marker.exists():
        marker.write_text("")
        for cmd in (["commit", "--allow-empty", "-m", "other lead"], ["push", "origin", "HEAD:master"]):
            subprocess.run(["git", *cmd], cwd=mover, check=True, capture_output=True)
"""
FLAKY = """\
import os, pathlib


def test_flaky():
    marker = pathlib.Path(os.environ["LAND_MARKER"] + ".flaky")
    seen = marker.exists()
    marker.write_text("")
    assert seen
"""
COMBINED = """\
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_together():
    assert not (ROOT / "a.txt").exists() or not (ROOT / "b.txt").exists()
"""
EXIT_ONE = "def pytest_sessionfinish(session):\n    session.exitstatus = 1\n"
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
    write(clone, {"tools/build_core.py": "", "tests/test_fake.py": PASSING, "tests/test_mover.py": MOVER,
                  "shared.txt": "base\n"})
    git(clone, "push", "origin", "HEAD:master")
    return bare, clone


def land(clone, tmp_path, *args, mover=None):
    env = {**os.environ, "LAND_MARKER": str(tmp_path / "marker")}
    if mover:
        env["LAND_MOVER"] = str(mover)
    return subprocess.run([sys.executable, str(LAND), *args, "--workers", "1"], cwd=clone, env=env, text=True,
                          capture_output=True)


def branch(clone, name, files):
    git(clone, "checkout", "-q", "-b", name, "master")
    write(clone, files)
    git(clone, "push", "origin", name)


def master_log(bare):
    return git(bare, "log", "--format=%s", "master").splitlines()


def test_green_train_lands_one_squash_commit_per_branch_in_order(project, tmp_path):
    bare, clone = project
    branch(clone, "one", {"a.txt": "a"})
    write(clone, {"a2.txt": "a2"})
    git(clone, "push", "origin", "one")
    branch(clone, "two", {"b.txt": "b"})
    done = land(clone, tmp_path, "one", "two")
    assert done.returncode == 0, done.stdout + done.stderr
    assert master_log(bare) == ["work", "one", "work"]
    assert git(bare, "diff", "--name-only", "master~2", "master~1").split() == ["a.txt", "a2.txt"]
    assert git(bare, "diff", "--name-only", "master~1", "master").split() == ["b.txt"]
    tip = git(bare, "log", "-1", "--format=%B", "master")
    assert "Co-Authored-By: Someone" in tip and "- work" not in tip


def test_a_conflicting_branch_is_rejected_and_the_rest_land(project, tmp_path):
    bare, clone = project
    branch(clone, "clash", {"shared.txt": "feature\n"})
    branch(clone, "good", {"a.txt": "a"})
    git(clone, "checkout", "-q", "master")
    write(clone, {"shared.txt": "master\n"})
    git(clone, "push", "origin", "HEAD:master")
    done = land(clone, tmp_path, "clash", "good")
    assert done.returncode != 0
    assert "not landed: clash: conflict with" in done.stdout and "shared.txt" in done.stdout
    assert master_log(bare) == ["work", "work", "work"]
    assert git(bare, "show", "master:shared.txt") == "master"
    assert git(clone, "worktree", "list").count("\n") == 0


def test_a_red_branch_is_scanned_dropped_and_the_pushed_tree_is_the_rerun_that_passed(project, tmp_path):
    bare, clone = project
    branch(clone, "first", {"a.txt": "a"})
    branch(clone, "red", {"tests/test_red.py": FAILING})
    branch(clone, "last", {"b.txt": "b"})
    done = land(clone, tmp_path, "first", "red", "last")
    assert done.returncode != 0
    assert "not landed: red: red; failing here and not on master: tests/test_red.py::test_fake" in done.stdout
    assert "scan: the fault on the first 1 squash(es), up to first" in done.stdout
    assert "scan: the fault on the first 2 squash(es), up to red" in done.stdout
    assert "first fails on the first 2 squash(es); log " in done.stdout and "a1-r1-prefix2.log" in done.stdout
    assert master_log(bare) == ["work", "work", "work"]
    assert git(bare, "diff", "--name-only", "master~2", "master").split() == ["a.txt", "b.txt"]
    assert git(bare, "ls-tree", "--name-only", "master", "tests/").split() == ["tests/test_fake.py",
                                                                              "tests/test_mover.py"]
    green = [line for line in done.stdout.splitlines() if "full run green on" in line]
    assert len(green) == 1 and green[0].split()[-1] == git(bare, "rev-parse", "master")[:10]


def test_a_node_failing_on_master_does_not_block_and_its_result_is_reused(project, tmp_path):
    bare, clone = project
    write(clone, {"tests/test_fake.py": FAILING})
    git(clone, "push", "origin", "HEAD:master")
    branch(clone, "feature", {"a.txt": "a"})
    first = land(clone, tmp_path, "feature", "--dry-run")
    assert first.returncode == 0, first.stdout + first.stderr
    assert "excepted (fails on master" in first.stdout and "tests/test_fake.py::test_fake" in first.stdout
    again = land(clone, tmp_path, "feature", "--dry-run")
    assert again.returncode == 0 and "result for these files is cached" in again.stdout, again.stdout + again.stderr
    done = land(clone, tmp_path, "feature")
    assert done.returncode == 0, done.stdout + done.stderr
    assert git(bare, "show", "master:a.txt") == "a"
    assert git(clone, "worktree", "list").count("\n") == 0


def test_a_failure_master_does_not_share_blocks_beside_excepted_ones(project, tmp_path):
    bare, clone = project
    write(clone, {"tests/test_fake.py": FAILING})
    git(clone, "push", "origin", "HEAD:master")
    before = git(bare, "rev-parse", "master")
    branch(clone, "feature", {"tests/test_fake.py": FAILING + "\n\ndef test_new():\n    assert False\n"})
    done = land(clone, tmp_path, "feature")
    assert done.returncode != 0
    assert "not on master: tests/test_fake.py::test_new" in done.stdout
    assert "excepted (fails on master" in done.stdout
    assert git(bare, "rev-parse", "master") == before


def test_a_branch_whose_run_crashes_is_found_on_the_prefixes_and_dropped(project, tmp_path):
    bare, clone = project
    crashes = "".join(f"def test_crash{n}():\n    import os\n    os._exit(1)\n\n" for n in range(6))
    branch(clone, "first", {"a.txt": "a"})
    branch(clone, "crash", {"tests/test_crash.py": crashes})
    branch(clone, "last", {"b.txt": "b"})
    done = land(clone, tmp_path, "first", "crash", "last")
    assert done.returncode != 0
    assert "not landed: crash: run did not finish" in done.stdout and "a1-r1-prefix2.log" in done.stdout
    assert git(bare, "diff", "--name-only", "master~2", "master").split() == ["a.txt", "b.txt"]


def test_a_run_exiting_1_without_a_failed_node_is_not_green(project, tmp_path):
    bare, clone = project
    before = git(bare, "rev-parse", "master")
    branch(clone, "feature", {"tests/conftest.py": EXIT_ONE})
    done = land(clone, tmp_path, "feature")
    assert done.returncode != 0
    assert "not landed: feature: run did not finish (exit 1 without a failed node)" in done.stdout
    assert git(bare, "rev-parse", "master") == before


def test_a_branch_that_breaks_the_core_build_is_found_on_the_prefixes_and_dropped(project, tmp_path):
    bare, clone = project
    branch(clone, "first", {"a.txt": "a"})
    branch(clone, "broken", {"tools/build_core.py": "raise SystemExit(1)\n"})
    branch(clone, "last", {"b.txt": "b"})
    done = land(clone, tmp_path, "first", "broken", "last")
    assert done.returncode != 0
    assert "not landed: broken: core build failed on the combined tree" in done.stdout
    assert "first fails on the first 2 squash(es)" in done.stdout
    assert git(bare, "diff", "--name-only", "master~2", "master").split() == ["a.txt", "b.txt"]


def test_several_red_branches_are_each_dropped_in_one_run(project, tmp_path):
    bare, clone = project
    branch(clone, "red1", {"tests/test_red1.py": FAILING})
    branch(clone, "good", {"a.txt": "a"})
    branch(clone, "red2", {"tests/test_red2.py": FAILING})
    done = land(clone, tmp_path, "red1", "good", "red2")
    assert done.returncode != 0
    assert "not landed: red1: red; failing here" in done.stdout and "not landed: red2: red; failing here" in done.stdout
    assert "a1-r1-prefix1.log" in done.stdout and "fails with red2 alone on master; log " in done.stdout
    assert master_log(bare) == ["work", "work"] and git(bare, "show", "master:a.txt") == "a"
    assert git(bare, "ls-tree", "--name-only", "master", "tests/").split() == ["tests/test_fake.py",
                                                                              "tests/test_mover.py"]


def test_a_failure_that_does_not_recur_on_the_full_train_blames_no_one(project, tmp_path):
    bare, clone = project
    before = git(bare, "rev-parse", "master")
    branch(clone, "flaky", {"tests/test_flaky.py": FLAKY})
    done = land(clone, tmp_path, "flaky")
    assert done.returncode != 0
    assert "not reproduced (flaky or order-dependent), no branch dropped" in done.stdout
    assert "not landed" not in done.stdout
    assert git(bare, "rev-parse", "master") == before


def test_a_failure_only_the_combination_shows_blames_no_one(project, tmp_path):
    bare, clone = project
    before = git(bare, "rev-parse", "master")
    branch(clone, "left", {"a.txt": "a"})
    branch(clone, "right", {"b.txt": "b", "tests/test_together.py": COMBINED})
    done = land(clone, tmp_path, "left", "right")
    assert done.returncode != 0
    assert "not with right alone on master: a combination of left, right, no branch dropped" in done.stdout
    assert "not landed" not in done.stdout
    assert git(bare, "rev-parse", "master") == before


def test_a_local_branch_differing_from_origin_is_refused(project, tmp_path):
    bare, clone = project
    before = git(bare, "rev-parse", "master")
    branch(clone, "feature", {"a.txt": "a"})
    write(clone, {"b.txt": "b"})
    done = land(clone, tmp_path, "feature")
    assert done.returncode != 0
    assert "local feature" in done.stderr and "is 1 ahead, 0 behind origin/feature" in done.stderr
    assert git(bare, "rev-parse", "master") == before


def test_a_branch_listed_twice_is_an_error(project, tmp_path):
    _, clone = project
    done = land(clone, tmp_path, "feature", "feature")
    assert done.returncode != 0
    assert "listed twice" in done.stderr


def test_master_moving_during_the_run_retries_on_the_new_master(project, tmp_path):
    bare, clone = project
    branch(clone, "feature", {"a.txt": "a"})
    other = tmp_path / "other"
    git(tmp_path, "clone", str(bare), str(other))
    done = land(clone, tmp_path, "feature", mover=other)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "retrying" in done.stdout
    assert master_log(bare) == ["work", "other lead", "work"]
    assert git(bare, "show", "master:a.txt") == "a"


def test_dry_run_pushes_nothing_on_green(project, tmp_path):
    bare, clone = project
    before = git(bare, "rev-parse", "master")
    branch(clone, "feature", {"a.txt": "a"})
    done = land(clone, tmp_path, "feature", "--dry-run")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "would land: feature" in done.stdout
    assert git(bare, "rev-parse", "master") == before


def test_an_empty_branch_is_dropped_and_nothing_lands(project, tmp_path):
    bare, clone = project
    before = git(bare, "rev-parse", "master")
    git(clone, "checkout", "-q", "-b", "nothing")
    git(clone, "push", "origin", "nothing")
    done = land(clone, tmp_path, "nothing")
    assert done.returncode != 0
    assert "not landed: nothing: adds nothing to" in done.stdout
    assert git(bare, "rev-parse", "master") == before


def test_retries_must_be_positive(project, tmp_path):
    _, clone = project
    done = land(clone, tmp_path, "feature", "--retries", "0")
    assert done.returncode != 0
    assert "at least 1" in done.stderr
