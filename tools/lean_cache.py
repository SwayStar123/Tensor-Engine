"""Share the Lean build outputs (`formal/.lake/build`) between machines through `lean-cache/<commit>` branches.

    python tools/lean_cache.py fetch      # Mathlib cache, then the build of the nearest cached ancestor of HEAD
    python tools/lean_cache.py publish    # after `lake build` at a master commit: push it as `lean-cache/<commit>`

Sound because Lake rebuilds from its traces (source, import and toolchain hashes), never from file times.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "formal"
BUILD = FORMAL / ".lake" / "build"
PREFIX = "lean-cache/"
TARGETS = tomllib.loads((FORMAL / "lakefile.toml").read_text())["defaultTargets"]


def git(*args: str, env: dict | None = None) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True,
                          env=None if env is None else {**os.environ, **env}).stdout.strip()


def lake(*args: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(["lake", *args], cwd=FORMAL, **kwargs)


def cached_commits(remote: str) -> list[str]:
    """Source commits with a published build."""
    refs = git("ls-remote", "--heads", remote, f"{PREFIX}*").splitlines()
    return [line.split("\t")[1].removeprefix(f"refs/heads/{PREFIX}") for line in refs]


def is_ancestor(commit: str, head: str) -> int:
    """0: an ancestor, 1: not one, otherwise `commit` is not in this clone."""
    status = subprocess.run(["git", "merge-base", "--is-ancestor", commit, head], cwd=ROOT, capture_output=True)
    return status.returncode


def nearest(commits: list[str], head: str) -> str | None:
    """The cached ancestor of `head` (or `head` itself) whose `formal/` differs from `head`'s in the fewest files (what
    Lake rebuilds from), then with the fewest commits between them. Commits missing from the clone are skipped."""
    distance = {}
    for commit in commits:
        if is_ancestor(commit, head) == 0:
            changed = len(git("diff", "--name-only", commit, head, "--", "formal").splitlines())
            distance[commit] = (changed, int(git("rev-list", "--count", f"{commit}..{head}")))
    return min(distance, key=distance.get) if distance else None


def nearest_cached(remote: str, head: str) -> str | None:
    """`nearest` over the remote's builds, deepening a shallow clone until some cached commit is a known ancestor."""
    commits = cached_commits(remote)
    depth = 100
    while not any(is_ancestor(c, head) == 0 for c in commits) and (
            unknown := [c for c in commits if is_ancestor(c, head) != 1]):
        if git("rev-parse", "--is-shallow-repository") != "true":
            break               # the history is complete: these commits belong to no ancestry of HEAD
        before = git("rev-list", "--count", head)
        print(f"{len(unknown)} cached commits are not in this shallow clone: deepening by {depth}", file=sys.stderr)
        git("fetch", f"--deepen={depth}", remote)
        if git("rev-list", "--count", head) == before:
            raise SystemExit(f"cannot deepen the clone to reach {len(unknown)} cached commits: fetch the full history")
        depth *= 4
    return nearest(commits, head)


def fetch(remote: str) -> None:
    lake("exe", "cache", "get", check=True)
    commit = nearest_cached(remote, git("rev-parse", "HEAD"))
    if commit is None:
        print("no published build is an ancestor of HEAD: `lake build` builds the project from scratch")
        return
    git("fetch", "--depth=1", remote, f"refs/heads/{PREFIX}{commit}:refs/remotes/{remote}/{PREFIX}{commit}")
    staging = BUILD.with_name("build.restoring")      # a failed extraction leaves the old build in place
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    archive = subprocess.Popen(["git", "archive", f"refs/remotes/{remote}/{PREFIX}{commit}"], cwd=ROOT,
                               stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(staging)], stdin=archive.stdout, check=True)
    if archive.wait():
        raise SystemExit("git archive failed")
    shutil.rmtree(BUILD, ignore_errors=True)
    staging.rename(BUILD)
    print(f"restored the build of {commit[:12]} ({git('rev-list', '--count', f'{commit}..HEAD')} commits behind HEAD)")


def publish(remote: str) -> None:
    if git("status", "--porcelain", "--", "formal"):
        raise SystemExit("formal/ has uncommitted changes: commit them, rebuild, then publish")
    if lake("build", "--no-build", *TARGETS, capture_output=True).returncode:
        raise SystemExit(f"the build is not up to date: run `lake build {' '.join(TARGETS)}` in formal/ first")
    head = git("rev-parse", "HEAD")
    git("fetch", remote, "master")
    if subprocess.run(["git", "merge-base", "--is-ancestor", head, "FETCH_HEAD"], cwd=ROOT).returncode:
        raise SystemExit(f"HEAD is not a commit of {remote}/master: only master builds are published")
    base = nearest_cached(remote, head)
    parents = []
    if base is None:
        print("WARNING: no earlier published build is an ancestor of HEAD: this publish uploads the full build "
              "(~268 MB)", file=sys.stderr)
    else:       # parent: the push then sends only the artifacts the base build lacks
        git("fetch", "--depth=1", remote, f"refs/heads/{PREFIX}{base}:refs/remotes/{remote}/{PREFIX}{base}")
        parents = ["-p", f"refs/remotes/{remote}/{PREFIX}{base}"]
    with tempfile.TemporaryDirectory() as tmp:
        index = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        git("--work-tree", str(BUILD), "add", "--all", "--force", "--", ".", ":!*.setup.json", env=index)
        tree = git("write-tree", env=index)
    commit = git("commit-tree", tree, *parents, "-m", f"Lean build of {head}")
    git("push", remote, f"{commit}:refs/heads/{PREFIX}{head}")
    print(f"published the build of {head[:12]} as {PREFIX}{head}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("fetch", "publish"))
    parser.add_argument("--remote", default="origin")
    args = parser.parse_args()
    {"fetch": fetch, "publish": publish}[args.command](args.remote)


if __name__ == "__main__":
    main()
