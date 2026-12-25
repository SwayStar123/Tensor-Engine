"""Merge train: `python tools/land.py BRANCH [BRANCH ...]` squashes each branch, in order, onto origin/master in a
temporary worktree (a conflicting branch is rejected), builds the core, runs the whole suite once on the combined tree
and pushes it (never forced). Nodes that fail on master are excepted and reported (run once per commit and file, cached
under the git directory); the others block.

A red train (blocking nodes, a failed build, a run that did not finish) is blamed only on a reproduced failure: it must
recur on the full train and not on master, else the landing stops with nothing dropped (an order-dependent failure a
branch introduces reads as "not reproduced" and blocks). A linear scan over the prefixes finds the first k where it
recurs; branch k is dropped only if it fails alone on master too, so the blame does not depend on branch order, else
the landing stops (a combination). A tree whose core does not build cannot be scanned: stop. The train is then rebuilt
and rerun until green.

If master moved before the push, the train is re-squashed onto it and pushed with no rerun when master's delta and the
train share no file, else after rerunning only the touched test files; never a second full run. Exits non-zero if a
branch was rejected or dropped, the landing stopped or nothing landed. Logs are numbered by attempt, round and prefix
(a1-r1-full.log, a1-r1-prefix2.log, ...) in one temp directory printed at the start.
Heavy: run it in a sandbox or cloud session, never on the Windows PC."""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

REMOTE = "origin"
SUITE = ["tests"]
BEHAVIOUR = "tests/test_behaviour_dump.py"
# build state that survives a checkout: Lake rebuilds on content hashes
KEEP = ["formal/.lake", "formal/core/.lake", "formal/core/lake-manifest.json"]
TRAILER = re.compile(r"^(Co-Authored-By|Claude-Session|Signed-off-by):.*$", re.M | re.I)
# loaded into the pytest run (`-p`): on the controller, every collected node and every node's outcome, as JSON
REPORTER = """import json, os, pytest
collected, done, failed = set(), set(), set()

@pytest.hookimpl(optionalhook=True)
def pytest_xdist_node_collection_finished(node, ids):
    collected.update(ids)

def pytest_collectreport(report):
    if report.failed:
        failed.add(report.nodeid)

def pytest_runtest_logreport(report):
    if report.failed:
        failed.add(report.nodeid)
    if report.when == "call" or report.outcome != "passed":
        done.add(report.nodeid)

def pytest_sessionfinish(session):
    if not hasattr(session.config, "workerinput"):
        with open(os.environ["LAND_REPORT"], "w") as out:
            json.dump({"unreported": sorted(collected - done), "failed": sorted(failed)}, out)
"""


class Stop(Exception):
    """The landing stops with nothing pushed and no further branch blamed."""


class Run(NamedTuple):
    failed: set[str]
    unreported: set[str]
    problem: str | None     # why the run did not finish, else None


@dataclass
class Fault:
    kind: str       # "tests" (blocking nodes), "build" (core build) or "crash" (run did not finish)
    what: str
    files: list[str]
    red: set[str]
    log: Path
    env: dict | None    # the core's environment on the tree the fault was found on, if it built


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)


def git(*args: str, cwd: Path | None = None) -> str:
    done = run(["git", *args], cwd)
    if done.returncode:
        sys.exit(f"land: git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def stage(text: str) -> None:
    print(f"land: {text}", flush=True)


def checkout(worktree: Path, sha: str) -> None:
    """Detach at ``sha`` with nothing left over but Lake's state: environment() rebuilds the core for every tree."""
    git("checkout", "--detach", "--force", sha, cwd=worktree)
    git("reset", "--hard", cwd=worktree)
    git("clean", "-fdx", *(arg for path in KEEP for arg in ("-e", path)), cwd=worktree)


def remove_worktree(caller: Path, worktree: Path) -> None:
    if run(["git", "worktree", "remove", "--force", str(worktree)], caller).returncode:
        shutil.rmtree(worktree, ignore_errors=True)
        run(["git", "worktree", "prune"], caller)


def commit_message(caller: Path, base: str, tip: str, branch: str) -> str:
    span = f"{base}..{tip}"
    subjects = git("log", "--no-merges", "--reverse", "--format=%s", span, cwd=caller).splitlines()
    bodies = git("log", "--no-merges", "--format=%B", span, cwd=caller)
    trailers = {line.lower(): line for line in map(str.strip, bodies.splitlines()) if TRAILER.match(line)}
    parts = [subjects[0]] if len(subjects) == 1 else [branch, "\n".join(f"- {s}" for s in subjects)]
    return "\n\n".join([*parts, "\n".join(trailers.values())]) + "\n"


def environment(worktree: Path, log: Path) -> dict | None:
    """The environment with the core built in ``worktree``, or None (output in ``log``) if the build failed."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(worktree), os.environ.get("PYTHONPATH")]))}
    built = run([sys.executable, "tools/build_core.py"], worktree, env)
    log.write_text(built.stdout + built.stderr, encoding="utf-8")
    if built.returncode:
        stage(f"build_core failed in {worktree}: see {log}")
        return None
    return env


def pytest(worktree: Path, env: dict, selected: list[str], workers: int, log: Path, scratch: Path,
           empty_ok: bool) -> Run:
    """Run ``selected``: the nodes that fail (or error, collection included), the collected nodes never reported, and
    why the run did not finish. Exit 5 (nothing collected) is a run without failures only if ``empty_ok`` (selected
    files), else it did not finish."""
    plugin, report = scratch / "plugin", log.with_suffix(".json")
    plugin.mkdir(exist_ok=True)
    (plugin / "land_report.py").write_text(REPORTER, encoding="utf-8")
    report.unlink(missing_ok=True)
    env = {**env, "LAND_REPORT": str(report), "PYTHONPATH": os.pathsep.join([str(plugin), env["PYTHONPATH"]])}
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-p", "land_report", "-n", str(workers),
               "--dist", "loadfile", f"--basetemp={scratch / ('basetemp-' + log.stem)}", *selected]
    with log.open("w", encoding="utf-8") as out:
        code = subprocess.run(command, cwd=worktree, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
    lines = log.read_text(encoding="utf-8").strip().splitlines()
    stage(f"pytest log {log}: {lines[-1] if lines else '(empty)'}")
    if code == 5 and empty_ok:
        return Run(set(), set(), None)
    outcome = json.loads(report.read_text(encoding="utf-8")) if report.exists() else None
    if code not in (0, 1):
        problem = f"exit {code}"
    elif outcome is None:
        problem = "no report"
    elif code == 1 and not outcome["failed"]:
        problem = "exit 1 without a failed node"
    elif outcome["unreported"]:
        problem = f"{len(outcome['unreported'])} nodes unreported, e.g. {outcome['unreported'][:3]}"
    else:
        problem = None
    return Run(set(outcome["failed"]) if outcome else set(), set(outcome["unreported"]) if outcome else set(), problem)


def finished(done: Run, log: Path) -> set[str]:
    if done.problem:
        sys.exit(f"land: the run on master did not finish ({done.problem}): see {log}")
    return done.failed


def base_failures(caller: Path, base: str, files: set[str], workers: int, logs: Path, tag: str,
                  scratch: Path) -> set[str]:
    """The nodes of ``files`` seen failing on master ``base``, run once per (commit, file) and cached. One that passes
    on a rerun is flaky there: reported, still excepted."""
    cache = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=caller)) / "land" / f"{base}.json"
    try:
        known = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        known = {}      # (none yet, or another landing's write cut short)
    if missing := sorted(files - known.keys()):
        worktree = scratch / "base"
        git("worktree", "add", "--detach", str(worktree), base, cwd=caller)
        try:
            log = logs / f"{tag}-base.log"
            env = environment(worktree, logs / f"{tag}-base-build.log")
            if env is None:
                sys.exit(f"land: master {base[:10]} does not build: see {logs / (tag + '-base-build.log')}")
            present = [file for file in missing if (worktree / file).exists()]
            stage(f"running {len(present)} file(s) with a failure on master {base[:10]}")
            failed = finished(pytest(worktree, env, present, workers, log, scratch, True), log) if present else set()
            if failed:
                again = logs / f"{tag}-base-rerun.log"
                rerun = sorted({node.split("::")[0] for node in failed})
                passed = failed - finished(pytest(worktree, env, rerun, workers, again, scratch, True), again)
                for node in sorted(passed):
                    stage(f"flaky on master {base[:10]} (failed once, passed on rerun), excepted: {node}")
        finally:
            remove_worktree(caller, worktree)
        for file in missing:
            known[file] = sorted(node for node in failed if node.split("::")[0] == file)
        cache.parent.mkdir(exist_ok=True)
        written = cache.with_name(f"{cache.name}.{os.getpid()}")
        written.write_text(json.dumps(known, indent=0, sort_keys=True), encoding="utf-8")
        os.replace(written, cache)
    else:
        stage(f"master {base[:10]}'s result for these files is cached")
    return {node for file in files for node in known[file]}


def full_run(caller: Path, worktree: Path, base: str, workers: int, logs: Path, tag: str, scratch: Path,
             selected: list[str]) -> Fault | None:
    """Build and run ``selected`` (the whole suite, or the touched files) on the combined tree: the fault found there,
    or None when green (nodes failing on master too are excepted and reported)."""
    build_log = logs / f"{tag}-full-build.log"
    env = environment(worktree, build_log)
    if env is None:
        return Fault("build", "core build failed on the combined tree", [], set(), build_log, None)
    log = logs / f"{tag}-full.log"
    stage(f"verifying {' '.join(selected)} on the combined tree")
    full = pytest(worktree, env, selected, workers, log, scratch, selected != SUITE)
    if full.problem:
        files = sorted({node.split("::")[0] for node in full.unreported}) or list(selected)
        return Fault("crash", f"run did not finish ({full.problem})", files, set(), log, env)
    if not full.failed:
        return None
    files = {node.split("::")[0] for node in full.failed}
    excepted = full.failed & base_failures(caller, base, files, workers, logs, tag, scratch)
    for node in sorted(excepted):
        stage(f"excepted (fails on master {base[:10]} too): {node}")
    if not (red := full.failed - excepted):
        return None
    return Fault("tests", "red; failing here and not on master: " + ", ".join(sorted(red)),
                 sorted({node.split("::")[0] for node in red}), red, log, env)


def still_fails(fault: Fault, worktree: Path, workers: int, scratch: Path, log: Path, env: dict | None = None) -> bool:
    """Whether ``fault`` recurs on the tree checked out in ``worktree`` (``env``: its core, if already built). Raises
    Stop if the core does not build for a fault that is not a build fault: such a tree cannot be evaluated."""
    if fault.kind == "build":
        return environment(worktree, log) is None
    build_log = log.with_name(f"{log.stem}-build.log")
    if (env := env or environment(worktree, build_log)) is None:
        raise Stop(f"cannot evaluate '{fault.what}' on a tree whose core does not build, no branch dropped: "
                   f"see {build_log}")
    present = [file for file in fault.files if (worktree / file).exists()]
    if not present:
        stage("files absent on this tree: not failing")
        return False
    done = pytest(worktree, env, present, workers, log, scratch, fault.files != SUITE)
    return bool(done.failed & fault.red) if fault.kind == "tests" else done.problem is not None


def blame(worktree: Path, base: str, tips: dict[str, str], train: list[tuple[str, str]], fault: Fault, workers: int,
          scratch: Path, logs: Path, tag: str) -> tuple[str, str]:
    """The branch to drop and why. Raises Stop if the fault does not recur on the full train, recurs on master, or first
    recurs on a prefix whose last branch does not fail alone on master (a combination)."""
    if not still_fails(fault, worktree, workers, scratch, logs / f"{tag}-rerun.log", fault.env):
        raise Stop(f"not reproduced (flaky or order-dependent), no branch dropped: {fault.what}; see {fault.log}")
    checkout(worktree, base)
    master_log = logs / f"{tag}-master.log"
    if still_fails(fault, worktree, workers, scratch, master_log):
        raise Stop(f"master's own fault, no branch dropped: {fault.what}; see {master_log}")
    first, seen = len(train), fault.log
    for k, (branch, sha) in enumerate(train[:-1], 1):
        checkout(worktree, sha)
        stage(f"scan: the fault on the first {k} squash(es), up to {branch}")
        if still_fails(fault, worktree, workers, scratch, seen := logs / f"{tag}-prefix{k}.log"):
            first = k
            break
    else:
        seen = fault.log
    branch, where = train[first - 1][0], f"first fails on the first {first} squash(es); log {seen}"
    if first == 1:
        return branch, f"{fault.what}; {where}"
    checkout(worktree, base)
    alone = logs / f"{tag}-alone.log"
    if run(["git", "merge", "--squash", tips[branch]], worktree).returncode == 0 and \
            still_fails(fault, worktree, workers, scratch, alone):
        return branch, f"{fault.what}; {where}; and fails with {branch} alone on master; log {alone}"
    raise Stop(f"{fault.what} first fails on the first {first} squash(es) but not with {branch} alone on master: a "
               f"combination of {', '.join(name for name, _ in train[:first])}, no branch dropped; see {seen}")


def squash_train(caller: Path, worktree: Path, scratch: Path, base: str, tips: dict[str, str],
                 dropped: dict[str, str]) -> list[tuple[str, str]]:
    """Squash each branch not dropped onto ``base``, in order; a conflicting or empty one is dropped. The (branch,
    commit) pairs of the train."""
    checkout(worktree, base)
    train = []
    for branch, tip in tips.items():
        if branch in dropped:
            continue
        squash = run(["git", "merge", "--squash", tip], worktree)
        if squash.returncode:
            paths = git("diff", "--name-only", "--diff-filter=U", cwd=worktree).split()
            dropped[branch] = f"conflict with {base[:10]} in: {' '.join(paths)}" if paths else squash.stderr.strip()
            git("reset", "--hard", "HEAD", cwd=worktree)
        elif run(["git", "diff", "--cached", "--quiet"], worktree).returncode == 0:
            dropped[branch] = f"adds nothing to {base[:10]}"
        else:
            message = scratch / "message.txt"
            message.write_text(commit_message(caller, base, tip, branch), encoding="utf-8")
            git("commit", "-F", str(message), cwd=worktree)
            train.append((branch, git("rev-parse", "HEAD", cwd=worktree)))
            stage(f"squashed {branch} ({tip[:10]}) onto {base[:10]} as {train[-1][1][:10]}")
    return train


def attempt(args: argparse.Namespace, caller: Path, logs: Path, number: int, base: str, tips: dict[str, str],
            dropped: dict[str, str], selected: list[str]) -> tuple[list[tuple[str, str]], str | None]:
    """One landing attempt on ``base``, verifying ``selected`` (the suite, or the touched test files, or nothing): the
    (branch, commit) train that was pushed or verified (empty if every branch was rejected or dropped) and the master
    that refused the push, if any. Branches rejected or dropped as culprits are added to ``dropped``; Stop propagates
    when no branch can be blamed."""
    with tempfile.TemporaryDirectory(prefix="land-") as tmp:
        scratch = Path(tmp)
        worktree = scratch / "worktree"
        git("worktree", "add", "--detach", str(worktree), base, cwd=caller)
        try:
            rounds = 0
            while train := squash_train(caller, worktree, scratch, base, tips, dropped):
                files = selected if selected == SUITE else [file for file in selected if (worktree / file).exists()]
                if not files:
                    break
                rounds += 1
                tag = f"a{number}-r{rounds}"
                if not (fault := full_run(caller, worktree, base, args.workers, logs, tag, scratch, files)):
                    break
                bad, reason = blame(worktree, base, tips, train, fault, args.workers, scratch, logs, tag)
                dropped[bad] = reason
                stage(f"dropped {bad}, rebuilding the train")
            else:
                return [], None
            sha = train[-1][1]
            stage(f"verified {sha[:10]}")
            if args.dry_run:
                return train, None
            pushed = run(["git", "push", REMOTE, f"{sha}:refs/heads/master"], worktree)
            if pushed.returncode:
                git("fetch", REMOTE, "master", cwd=caller)
                if (moved := git("rev-parse", f"{REMOTE}/master", cwd=caller)) == base:
                    sys.exit(f"land: push refused with master unmoved: {pushed.stderr.strip()}")
                return train, moved
            stage(f"pushed {sha[:10]} to {REMOTE}/master")
            return train, None
        finally:
            remove_worktree(caller, worktree)


def touched(caller: Path, base: str, moved: str, train: list[tuple[str, str]]) -> list[str]:
    """The files to verify on the train re-squashed onto ``moved`` (master since ``base``): none if master's delta and
    the train's share no file, else the test files either changed plus the behaviour dump."""
    theirs = set(git("diff", "--name-only", base, moved, cwd=caller).splitlines())
    ours = set(git("diff", "--name-only", base, train[-1][1], cwd=caller).splitlines())
    if not theirs & ours:
        return []
    return sorted({file for file in theirs | ours if fnmatch.fnmatch(file, "tests/test_*.py")} | {BEHAVIOUR})


def land(args: argparse.Namespace, caller: Path, logs: Path, dropped: dict[str, str]) -> list[tuple[str, str]]:
    """The train that landed (or would, with --dry-run): attempts on a master that moved only verify what it touched."""
    git("fetch", REMOTE, "master", *args.branches, cwd=caller)
    tips = {}
    for branch in args.branches:
        tips[branch] = git("rev-parse", f"{REMOTE}/{branch}", cwd=caller)
        local = run(["git", "rev-parse", "--verify", "-q", f"refs/heads/{branch}"], caller).stdout.strip()
        if local and local != tips[branch]:
            behind, ahead = git("rev-list", "--left-right", "--count", f"{tips[branch]}...{local}", cwd=caller).split()
            sys.exit(f"land: local {branch} ({local[:10]}) is {ahead} ahead, {behind} behind {REMOTE}/{branch} "
                     f"({tips[branch][:10]}): push or reset it")
    base, selected = git("rev-parse", f"{REMOTE}/master", cwd=caller), SUITE
    for number in range(1, args.retries + 1):
        train, moved = attempt(args, caller, logs, number, base, tips, dropped, selected)
        if moved is None:
            return train
        selected = touched(caller, base, moved, train)
        stage(f"master moved to {moved[:10]} (attempt {number}/{args.retries}): re-squashing the train onto it")
        base = moved
    stage("master kept moving; nothing landed")
    return []


def positive(text: str) -> int:
    if int(text) < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return int(text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branches", nargs="+", metavar="BRANCH")
    parser.add_argument("--retries", type=positive, default=3)
    parser.add_argument("--workers", type=positive, default=max(1, (os.cpu_count() or 1) - 2))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(set(args.branches)) != len(args.branches):
        parser.error("a branch is listed twice")
    caller = Path(git("rev-parse", "--show-toplevel"))
    logs = Path(tempfile.mkdtemp(prefix="land-logs-"))
    stage(f"logs in {logs}")
    dropped, train = {}, []
    try:
        train = land(args, caller, logs, dropped)
    except Stop as stopped:
        stage(f"stopped: {stopped}")
    verb = "would land" if args.dry_run else "landed"
    for branch, sha in train:
        stage(f"{verb}: {branch} as {sha[:10]}")
    for branch, reason in dropped.items():
        stage(f"not landed: {branch}: {reason}")
    return 0 if train and not dropped else 1


if __name__ == "__main__":
    sys.exit(main())
