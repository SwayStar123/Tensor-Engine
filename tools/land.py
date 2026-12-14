"""Land a branch on origin/master: squash it onto the current master in a temporary worktree, build the core, run the
change-based tests (`tools/affected.py`) on the combined tree and push only when they pass and master has not moved
(never force). Retries on a moved master. Exits non-zero on a conflict, red tests or exhausted retries, pushing nothing.
Heavy: run it in a sandbox or cloud session, never on the Windows PC."""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REMOTE = "origin"
TRAILER = re.compile(r"^(Co-Authored-By|Claude-Session|Signed-off-by):.*$", re.M | re.I)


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


def run_tests(worktree: Path, base: str, workers: int, log: Path, scratch: Path) -> bool:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(worktree), os.environ.get("PYTHONPATH")]))}
    built = run([sys.executable, "tools/build_core.py"], worktree, env)
    if built.returncode:
        sys.exit(f"land: build_core failed:\n{built.stdout}{built.stderr}")
    affected = run([sys.executable, "tools/affected.py", base, "HEAD"], worktree, env)
    selected = affected.stdout.splitlines()
    if affected.returncode or not selected:
        sys.exit(f"land: tools/affected.py selected nothing or failed ({affected.returncode}): {affected.stderr}")
    stage(f"selected {'the whole suite' if selected == ['tests'] else f'{len(selected)} test files'}")
    pytest = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-n", str(workers), "--dist", "loadfile",
              f"--basetemp={scratch / 'basetemp'}", *selected]
    with log.open("w", encoding="utf-8") as out:
        code = subprocess.run(pytest, cwd=worktree, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
    lines = log.read_text(encoding="utf-8").strip().splitlines()
    stage(f"pytest log {log}: {lines[-1] if lines else '(empty)'}")
    return code == 0


def attempt(args: argparse.Namespace, caller: Path, log: Path) -> str:
    """One landing attempt: 'landed', 'moved' (master advanced under us) or the reason it stopped."""
    git("fetch", REMOTE, "master", args.branch, cwd=caller)
    base = git("rev-parse", f"{REMOTE}/master", cwd=caller)
    tip = git("rev-parse", f"{REMOTE}/{args.branch}", cwd=caller)
    local = run(["git", "rev-parse", "--verify", "-q", f"refs/heads/{args.branch}"], caller).stdout.strip()
    if local and local != tip:
        sys.exit(f"land: local {args.branch} ({local[:10]}) differs from {REMOTE}/{args.branch} ({tip[:10]}): push it")
    with tempfile.TemporaryDirectory(prefix="land-") as tmp:
        scratch = Path(tmp)
        worktree = scratch / "worktree"
        git("worktree", "add", "--detach", str(worktree), base, cwd=caller)
        try:
            squash = run(["git", "merge", "--squash", tip], worktree)
            if squash.returncode:
                paths = git("diff", "--name-only", "--diff-filter=U", cwd=worktree).split()
                return f"conflict with master {base[:10]} in: {' '.join(paths)}" if paths else squash.stderr.strip()
            if run(["git", "diff", "--cached", "--quiet"], worktree).returncode == 0:
                return f"{args.branch} adds nothing to master {base[:10]}"
            message = scratch / "message.txt"
            message.write_text(commit_message(caller, base, tip, args.branch), encoding="utf-8")
            git("commit", "-F", str(message), cwd=worktree)
            sha = git("rev-parse", "HEAD", cwd=worktree)
            stage(f"squashed {args.branch} ({tip[:10]}) onto master {base[:10]} as {sha[:10]}")
            if not run_tests(worktree, base, args.workers, log, scratch):
                return "red: nothing pushed"
            if args.dry_run:
                return "dry run: green, nothing pushed"
            pushed = run(["git", "push", REMOTE, f"{sha}:refs/heads/master"], worktree)
            if pushed.returncode:
                git("fetch", REMOTE, "master", cwd=caller)
                moved = git("rev-parse", f"{REMOTE}/master", cwd=caller) != base
                return "moved" if moved else f"push refused with master unmoved: {pushed.stderr.strip()}"
            stage(f"pushed {sha[:10]} to {REMOTE}/master")
            return "landed"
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
    parser.add_argument("branch")
    parser.add_argument("--retries", type=positive, default=3)
    parser.add_argument("--workers", type=positive, default=max(1, (os.cpu_count() or 1) - 2))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    caller = Path(git("rev-parse", "--show-toplevel"))
    handle, name = tempfile.mkstemp(prefix="land-", suffix=".log")
    os.close(handle)
    for tries in range(1, args.retries + 1):
        result = attempt(args, caller, Path(name))
        if result == "landed":
            return 0
        if result != "moved":
            stage(result)
            return 0 if result.startswith("dry run") else 1
        stage(f"master moved (attempt {tries}/{args.retries}), retrying on the new master")
    stage("master kept moving; nothing landed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
