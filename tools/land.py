"""Merge train: land ready branches on origin/master. `python tools/land.py BRANCH [BRANCH ...]` squashes each branch,
in order, onto the current master in a temporary worktree (one commit per branch; a conflicting branch is rejected and
the train goes on), builds the core and runs the whole suite once on the combined tree. Only nodes that fail there and
pass on master block; master's own failures are excepted and reported (the files holding a failure also run on master,
their result cached per master commit under the git directory). A blocking failure is bisected: the failing nodes'
files run on prefix trees (master plus the first k squashes), the first k where one fails names the culprit, which is
dropped and reported, and the train is rebuilt and fully rerun until green or empty. The pushed tree is the one that
passed a full run, pushed (never forced) only while master has not moved, else rebuilt and rerun on the new master.
Outcomes come from a reporting plugin, not pytest's text; a run that leaves a collected node unreported (crashed
workers) stops the landing. Exits non-zero if a branch was rejected or dropped or nothing landed.
Heavy: run it in a sandbox or cloud session, never on the Windows PC."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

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


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)


def git(*args: str, cwd: Path | None = None) -> str:
    done = run(["git", *args], cwd)
    if done.returncode:
        sys.exit(f"land: git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def stage(text: str) -> None:
    print(f"land: {text}", flush=True)


def commit_message(caller: Path, base: str, tip: str, branch: str) -> str:
    span = f"{base}..{tip}"
    subjects = git("log", "--no-merges", "--reverse", "--format=%s", span, cwd=caller).splitlines()
    bodies = git("log", "--no-merges", "--format=%B", span, cwd=caller)
    trailers = {line.lower(): line for line in map(str.strip, bodies.splitlines()) if TRAILER.match(line)}
    title = subjects[0] if len(subjects) == 1 else branch
    return f"{title}\n\n" + "\n".join(f"- {s}" for s in subjects) + "\n\n" + "\n".join(trailers.values()) + "\n"


def environment(worktree: Path) -> dict:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(worktree), os.environ.get("PYTHONPATH")]))}
    built = run([sys.executable, "tools/build_core.py"], worktree, env)
    if built.returncode:
        sys.exit(f"land: build_core failed in {worktree}:\n{built.stdout}{built.stderr}")
    return env


def pytest(worktree: Path, env: dict, selected: list[str], workers: int, log: Path, scratch: Path) -> set[str]:
    """The nodes that fail (or error, collection included) running ``selected``. A run that did not finish (another
    exit code, a failure without its node, a collected node never reported) stops the landing."""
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
    outcome = json.loads(report.read_text(encoding="utf-8")) if report.exists() else None
    if code not in (0, 1) or outcome is None or code == 1 and not outcome["failed"] or outcome["unreported"]:
        unreported = f"{len(outcome['unreported'])} nodes unreported, e.g. {outcome['unreported'][:3]}" if outcome \
            else "no report"
        sys.exit(f"land: the run in {worktree} did not finish (exit {code}; {unreported}): see {log}")
    return set(outcome["failed"])


def base_failures(caller: Path, base: str, files: set[str], workers: int, log: Path, scratch: Path) -> set[str]:
    """The nodes of ``files`` that fail on master ``base``, run once per (commit, file) and cached."""
    cache = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=caller)) / "land" / f"{base}.json"
    try:
        known = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        known = {}      # (none yet, or another landing's write cut short)
    if missing := sorted(files - known.keys()):
        worktree = scratch / "base"
        git("worktree", "add", "--detach", str(worktree), base, cwd=caller)
        try:
            present = [file for file in missing if (worktree / file).exists()]
            stage(f"running {len(present)} file(s) with a failure on master {base[:10]}")
            failed = pytest(worktree, environment(worktree), present, workers,
                            log.with_name(log.stem + "-base.log"), scratch) if present else set()
        finally:
            if run(["git", "worktree", "remove", "--force", str(worktree)], caller).returncode:
                run(["git", "worktree", "prune"], caller)
        for file in missing:
            known[file] = sorted(node for node in failed if node.split("::")[0] == file)
        cache.parent.mkdir(exist_ok=True)
        written = cache.with_name(f"{cache.name}.{os.getpid()}")
        written.write_text(json.dumps(known, indent=0, sort_keys=True), encoding="utf-8")
        os.replace(written, cache)
    else:
        stage(f"master {base[:10]}'s result for these files is cached")
    return {node for file in files for node in known[file]}


def run_tests(caller: Path, worktree: Path, base: str, workers: int, log: Path, scratch: Path) -> set[str]:
    """The nodes that fail on the whole suite of the combined tree and not on master."""
    failed = pytest(worktree, environment(worktree), ["tests"], workers, log, scratch)
    if not failed:
        return set()
    excepted = failed & base_failures(caller, base, {node.split("::")[0] for node in failed}, workers, log, scratch)
    for node in sorted(excepted):
        stage(f"excepted (fails on master {base[:10]} too): {node}")
    return failed - excepted


def squash_train(caller: Path, worktree: Path, scratch: Path, base: str, tips: dict[str, str],
                 dropped: dict[str, str]) -> list[tuple[str, str]]:
    """Squash each branch not dropped onto ``base``, in order; a conflicting or empty one is dropped. The (branch,
    commit) pairs of the train."""
    git("checkout", "--detach", base, cwd=worktree)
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


def culprit(worktree: Path, train: list[tuple[str, str]], red: set[str], workers: int, log: Path,
            scratch: Path) -> str:
    """The first branch whose prefix tree (master plus its squashes) fails a node of ``red``, else the last."""
    files = sorted({node.split("::")[0] for node in red})
    for k, (branch, sha) in enumerate(train[:-1], 1):
        git("checkout", "--detach", sha, cwd=worktree)
        present = [file for file in files if (worktree / file).exists()]
        stage(f"bisect: {len(present)} file(s) on the first {k} squash(es), up to {branch}")
        failed = pytest(worktree, environment(worktree), present, workers,
                        log.with_name(f"{log.stem}-prefix{k}.log"), scratch) if present else set()
        if failed & red:
            return branch
    return train[-1][0]


def attempt(args: argparse.Namespace, caller: Path, log: Path,
            dropped: dict[str, str]) -> tuple[str, list[tuple[str, str]]]:
    """One landing attempt: ('landed' | 'dry' | 'empty' | 'moved', the train that passed). Branches rejected or
    dropped as culprits are added to ``dropped``."""
    git("fetch", REMOTE, "master", *args.branches, cwd=caller)
    base = git("rev-parse", f"{REMOTE}/master", cwd=caller)
    tips = {}
    for branch in args.branches:
        tips[branch] = git("rev-parse", f"{REMOTE}/{branch}", cwd=caller)
        local = run(["git", "rev-parse", "--verify", "-q", f"refs/heads/{branch}"], caller).stdout.strip()
        if local and local != tips[branch]:
            sys.exit(f"land: local {branch} ({local[:10]}) differs from {REMOTE}/{branch} ({tips[branch][:10]}): push it")
    with tempfile.TemporaryDirectory(prefix="land-") as tmp:
        scratch = Path(tmp)
        worktree = scratch / "worktree"
        git("worktree", "add", "--detach", str(worktree), base, cwd=caller)
        try:
            while train := squash_train(caller, worktree, scratch, base, tips, dropped):
                if not (red := run_tests(caller, worktree, base, args.workers, log, scratch)):
                    break
                bad = culprit(worktree, train, red, args.workers, log, scratch)
                dropped[bad] = "red; failing here and not on master: " + ", ".join(sorted(red))
                stage(f"dropped {bad}, rebuilding the train")
            else:
                return "empty", []
            sha = train[-1][1]
            stage(f"full run green on {sha[:10]}")
            if args.dry_run:
                return "dry", train
            pushed = run(["git", "push", REMOTE, f"{sha}:refs/heads/master"], worktree)
            if pushed.returncode:
                git("fetch", REMOTE, "master", cwd=caller)
                if git("rev-parse", f"{REMOTE}/master", cwd=caller) != base:
                    return "moved", []
                sys.exit(f"land: push refused with master unmoved: {pushed.stderr.strip()}")
            stage(f"pushed {sha[:10]} to {REMOTE}/master")
            return "landed", train
        finally:
            removed = run(["git", "worktree", "remove", "--force", str(worktree)], caller)
            if removed.returncode:
                stage(f"worktree remove failed: {removed.stderr.strip()}")
                run(["git", "worktree", "prune"], caller)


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
    caller = Path(git("rev-parse", "--show-toplevel"))
    handle, name = tempfile.mkstemp(prefix="land-", suffix=".log")
    os.close(handle)
    dropped, train = {}, []
    for tries in range(1, args.retries + 1):
        status, train = attempt(args, caller, Path(name), dropped)
        if status != "moved":
            break
        stage(f"master moved (attempt {tries}/{args.retries}), retrying on the new master")
    else:
        stage("master kept moving; nothing landed")
    verb = "would land" if args.dry_run else "landed"
    for branch, sha in train:
        stage(f"{verb}: {branch} as {sha[:10]}")
    for branch, reason in dropped.items():
        stage(f"not landed: {branch}: {reason}")
    return 0 if train and not dropped else 1


if __name__ == "__main__":
    sys.exit(main())
