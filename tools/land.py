"""Merge train: land ready branches on origin/master. `python tools/land.py BRANCH [BRANCH ...]` squashes each branch,
in order, onto the current master in a temporary worktree (one commit per branch; a conflicting branch is rejected and
the train goes on), builds the core and runs the whole suite once on the combined tree. Only nodes that fail there and
pass on master block; master's own failures are excepted and reported (the files holding a failure also run on master,
twice; a node failing once only is flaky there, reported and not excepted; results cached per master commit under the
git directory).

A red train (blocking nodes, a failed core build, or a run that crashed: unreported nodes or an exit code other than 0
or 1) is blamed only on a reproduced failure. The fault is first rerun on the full train; if it does not recur the
landing stops ("not reproduced") with no branch dropped. Otherwise a linear scan over the prefix trees (master plus the
first k squashes, k = 1..n-1; not a bisection, since a later branch may mask a fault) names the first k where the fault
recurs (blocking nodes failing, the build failing, the crashed files' run not finishing); that branch is dropped and
the train rebuilt and fully rerun until green or empty. A fault on the full train and on no proper prefix is blamed on
the last branch if it recurs with that branch alone on master, else it is a combination: the landing stops without
blaming a branch. The pushed tree is the one that passed a full run, pushed
(never forced) only while master has not moved, else rebuilt and rerun on the new master. Outcomes come from a
reporting plugin, not pytest's text. Exits non-zero if a branch was rejected or dropped, the landing stopped or nothing
landed. Logs are numbered by attempt, round and prefix (a1-r1-full.log, a1-r1-prefix2.log, ...), each drop names its
log, and they all stay in one temp directory printed at the start.
Heavy: run it in a sandbox or cloud session, never on the Windows PC."""
from __future__ import annotations

import argparse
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
    """Detach at ``sha`` with nothing left over: environment() rebuilds the core (tensor_engine/_core) for every tree,
    so no build output needs to survive."""
    git("checkout", "--detach", "--force", sha, cwd=worktree)
    git("reset", "--hard", cwd=worktree)
    git("clean", "-fdx", cwd=worktree)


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


def pytest(worktree: Path, env: dict, selected: list[str], workers: int, log: Path, scratch: Path) -> Run:
    """Run ``selected``: the nodes that fail (or error, collection included), the collected nodes never reported, and
    why the run did not finish. Exit 5 (nothing collected) is a run without failures."""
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
    if code == 5:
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
    """The nodes of ``files`` that fail on master ``base`` and fail again on a rerun, run once per (commit, file) and
    cached. A node failing once only is flaky there: reported, not excepted."""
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
            failed = finished(pytest(worktree, env, present, workers, log, scratch), log) if present else set()
            if failed:
                again = logs / f"{tag}-base-rerun.log"
                rerun = sorted({node.split("::")[0] for node in failed})
                stable = failed & finished(pytest(worktree, env, rerun, workers, again, scratch), again)
                for node in sorted(failed - stable):
                    stage(f"flaky on master {base[:10]} (failed once, passed on rerun), not excepted: {node}")
                failed = stable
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


def full_run(caller: Path, worktree: Path, base: str, workers: int, logs: Path, tag: str,
             scratch: Path) -> Fault | None:
    """Build and run the whole suite on the combined tree: the fault found there, or None when green (nodes failing on
    master too are excepted and reported)."""
    build_log = logs / f"{tag}-full-build.log"
    env = environment(worktree, build_log)
    if env is None:
        return Fault("build", "core build failed on the combined tree", [], set(), build_log)
    log = logs / f"{tag}-full.log"
    full = pytest(worktree, env, ["tests"], workers, log, scratch)
    if full.problem:
        files = sorted({node.split("::")[0] for node in full.unreported}) or ["tests"]
        return Fault("crash", f"run did not finish ({full.problem})", files, set(), log)
    if not full.failed:
        return None
    files = {node.split("::")[0] for node in full.failed}
    excepted = full.failed & base_failures(caller, base, files, workers, logs, tag, scratch)
    for node in sorted(excepted):
        stage(f"excepted (fails on master {base[:10]} too): {node}")
    if not (red := full.failed - excepted):
        return None
    return Fault("tests", "red; failing here and not on master: " + ", ".join(sorted(red)),
                 sorted({node.split("::")[0] for node in red}), red, log)


def still_fails(fault: Fault, worktree: Path, workers: int, scratch: Path, log: Path) -> bool:
    """Whether ``fault`` recurs on the tree checked out in ``worktree``. A tree that does not build cannot run tests:
    reported, and counted as not failing."""
    if fault.kind == "build":
        return environment(worktree, log) is None
    env = environment(worktree, log.with_name(f"{log.stem}-build.log"))
    present = [file for file in fault.files if (worktree / file).exists()]
    if env is None or not present:
        stage(f"nothing to rerun on this tree ({'no build' if env is None else 'files absent'}): not failing")
        return False
    done = pytest(worktree, env, present, workers, log, scratch)
    return bool(done.failed & fault.red) if fault.kind == "tests" else done.problem is not None


def blame(worktree: Path, base: str, tips: dict[str, str], train: list[tuple[str, str]], fault: Fault, workers: int,
          scratch: Path, logs: Path, tag: str) -> tuple[str, str]:
    """The branch to drop and why. Raises Stop if the fault does not recur on the full train, or recurs there and on no
    proper prefix and not with the last branch alone on master (a combination)."""
    if not still_fails(fault, worktree, workers, scratch, logs / f"{tag}-rerun.log"):
        raise Stop(f"not reproduced (flaky or order-dependent), no branch dropped: {fault.what}; see {fault.log}")
    for k, (branch, sha) in enumerate(train[:-1], 1):
        checkout(worktree, sha)
        stage(f"scan: the fault on the first {k} squash(es), up to {branch}")
        log = logs / f"{tag}-prefix{k}.log"
        if still_fails(fault, worktree, workers, scratch, log):
            return branch, f"{fault.what}; first fails on the first {k} squash(es); log {log}"
    last = train[-1][0]
    if len(train) == 1:
        return last, f"{fault.what}; the only branch in the train; log {fault.log}"
    checkout(worktree, base)
    log = logs / f"{tag}-alone.log"
    if run(["git", "merge", "--squash", tips[last]], worktree).returncode == 0 and \
            still_fails(fault, worktree, workers, scratch, log):
        return last, f"{fault.what}; fails with {last} alone on master; log {log}"
    raise Stop(f"{fault.what} reproduces on the full train, on no proper prefix and not with {last} alone on master: "
               f"a combination of {', '.join(branch for branch, _ in train)}, no branch dropped; see {fault.log}")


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


def attempt(args: argparse.Namespace, caller: Path, logs: Path, number: int,
            dropped: dict[str, str]) -> list[tuple[str, str]] | None:
    """One landing attempt: the (branch, commit) train that passed a full run (empty if every branch was rejected or
    dropped), or None if master moved. Branches rejected or dropped as culprits are added to ``dropped``; Stop
    propagates when no branch can be blamed."""
    git("fetch", REMOTE, "master", *args.branches, cwd=caller)
    base = git("rev-parse", f"{REMOTE}/master", cwd=caller)
    tips = {}
    for branch in args.branches:
        tips[branch] = git("rev-parse", f"{REMOTE}/{branch}", cwd=caller)
        local = run(["git", "rev-parse", "--verify", "-q", f"refs/heads/{branch}"], caller).stdout.strip()
        if local and local != tips[branch]:
            behind, ahead = git("rev-list", "--left-right", "--count", f"{tips[branch]}...{local}", cwd=caller).split()
            sys.exit(f"land: local {branch} ({local[:10]}) is {ahead} ahead, {behind} behind {REMOTE}/{branch} "
                     f"({tips[branch][:10]}): push or reset it")
    with tempfile.TemporaryDirectory(prefix="land-") as tmp:
        scratch = Path(tmp)
        worktree = scratch / "worktree"
        git("worktree", "add", "--detach", str(worktree), base, cwd=caller)
        try:
            rounds = 0
            while train := squash_train(caller, worktree, scratch, base, tips, dropped):
                rounds += 1
                tag = f"a{number}-r{rounds}"
                if not (fault := full_run(caller, worktree, base, args.workers, logs, tag, scratch)):
                    break
                bad, reason = blame(worktree, base, tips, train, fault, args.workers, scratch, logs, tag)
                dropped[bad] = reason
                stage(f"dropped {bad}, rebuilding the train")
            else:
                return []
            sha = train[-1][1]
            stage(f"full run green on {sha[:10]}")
            if args.dry_run:
                return train
            pushed = run(["git", "push", REMOTE, f"{sha}:refs/heads/master"], worktree)
            if pushed.returncode:
                git("fetch", REMOTE, "master", cwd=caller)
                if git("rev-parse", f"{REMOTE}/master", cwd=caller) != base:
                    return None
                sys.exit(f"land: push refused with master unmoved: {pushed.stderr.strip()}")
            stage(f"pushed {sha[:10]} to {REMOTE}/master")
            return train
        finally:
            remove_worktree(caller, worktree)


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
        for number in range(1, args.retries + 1):
            if (train := attempt(args, caller, logs, number, dropped)) is not None:
                break
            stage(f"master moved (attempt {number}/{args.retries}), retrying on the new master")
        else:
            train = []
            stage("master kept moving; nothing landed")
    except Stop as stopped:
        train = []
        stage(f"stopped: {stopped}")
    verb = "would land" if args.dry_run else "landed"
    for branch, sha in train:
        stage(f"{verb}: {branch} as {sha[:10]}")
    for branch, reason in dropped.items():
        stage(f"not landed: {branch}: {reason}")
    return 0 if train and not dropped else 1


if __name__ == "__main__":
    sys.exit(main())
