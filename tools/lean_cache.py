"""Share the Lean build outputs (`formal/.lake/build`) between machines through `lean-cache/<platform>/<commit>`
branches.

    python tools/lean_cache.py fetch      # Mathlib cache, then the build of the nearest cached ancestor of HEAD
    python tools/lean_cache.py publish    # after `lake build` at a master commit: push it as its branch

Sound because Lake rebuilds from its traces (source, import and toolchain hashes), never from file times. The platform
is in the branch name because native objects (the `primcheck*` executables) are only trusted on their own platform.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "formal"
BUILD = FORMAL / ".lake" / "build"
PREFIX = f"lean-cache/{platform.system().lower()}-{platform.machine().lower()}/"
IDENTITY = {f"GIT_{who}_{field}": value for who in ("AUTHOR", "COMMITTER")
            for field, value in (("NAME", "lean-cache"), ("EMAIL", "lean-cache@localhost"))}
LAKE_NEEDS_BUILD = 3        # exit code of `lake build --no-build` when something would be built
TARGETS = tomllib.loads((FORMAL / "lakefile.toml").read_text())["defaultTargets"]


def git(*args: str, env: dict | None = None) -> str:
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          env=None if env is None else {**os.environ, **env})
    if done.returncode:
        raise SystemExit(f"`git {' '.join(args)}` failed ({done.returncode}):\n{done.stderr.strip()}")
    return done.stdout.strip()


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


def store_dir() -> Path:
    """The cache's own bare repository (shared by worktrees): its depth-1 fetches never make the clone shallow, and a
    fetch downloads one build, not the chain of builds behind it."""
    path = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")) / "lean-cache.git"
    if not path.exists():
        git("init", "--bare", "--quiet", str(path))
    return path


def store(*args: str, env: dict | None = None) -> str:
    return git("--git-dir", str(store_dir()), *args, env=env)


def fetch_build(remote: str, commit: str) -> str:
    """The published build of ``commit``, fetched into the store: its ref there."""
    ref = f"refs/builds/{commit}"
    store("fetch", "--quiet", "--depth=1", git("remote", "get-url", remote), f"+refs/heads/{PREFIX}{commit}:{ref}")
    return ref


def recover_swap() -> None:
    """After an interrupted swap only `build.old` may remain: it is the build, put back; next to a build it is stale."""
    old = BUILD.with_name("build.old")
    if not old.exists():
        return
    if BUILD.exists():
        shutil.rmtree(old)
    else:
        old.rename(BUILD)


def swap_in(staging: Path) -> None:
    """Put ``staging`` in place of the build; if that fails or is interrupted, the old build is put back."""
    old = BUILD.with_name("build.old")
    try:
        if BUILD.exists():
            BUILD.rename(old)
        staging.rename(BUILD)
    except BaseException:
        if old.exists() and not BUILD.exists():
            old.rename(BUILD)
        raise
    shutil.rmtree(old, ignore_errors=True)


def build_is_current() -> bool:
    """Whether `lake build --no-build` has nothing to build for HEAD."""
    check = lake("build", "--no-build", *TARGETS, capture_output=True, text=True)
    if check.returncode not in (0, LAKE_NEEDS_BUILD):
        raise SystemExit(f"`lake build --no-build` failed ({check.returncode}):\n{check.stdout}{check.stderr}")
    return check.returncode == 0


def fetch(remote: str) -> None:
    recover_swap()
    lake("exe", "cache", "get", check=True)
    commit = nearest_cached(remote, git("rev-parse", "HEAD"))
    if commit is None:
        print("no published build is an ancestor of HEAD: `lake build` builds the project from scratch")
        return
    replacing = BUILD.exists()
    if replacing and build_is_current():
        print("the local build is up to date for HEAD: kept")
        return
    ref = fetch_build(remote, commit)
    staging = BUILD.with_name("build.restoring")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        archive = subprocess.Popen(["git", "--git-dir", str(store_dir()), "archive", ref], stdout=subprocess.PIPE)
        tar = subprocess.run(["tar", "-x", "-C", str(staging)], stdin=archive.stdout)
        archive.stdout.close()          # a tar that stopped early ends git archive (SIGPIPE) instead of blocking it
        if archive.wait() or tar.returncode:
            raise SystemExit(f"extracting the build of {commit[:12]} failed: the old build is unchanged")
        swap_in(staging)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(f"restored the build of {commit[:12]} ({git('rev-list', '--count', f'{commit}..HEAD')} commits behind HEAD)"
          + (", replacing the local build, which was not up to date for HEAD" if replacing else ""))


def publish(remote: str) -> None:
    if git("status", "--porcelain", "--", "formal"):
        raise SystemExit("formal/ has uncommitted changes: commit them, rebuild, then publish")
    if not build_is_current():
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
        parents = ["-p", fetch_build(remote, base)]
    with tempfile.TemporaryDirectory() as tmp:
        index = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        store("--work-tree", str(BUILD), "add", "--all", "--force", "--", ".", ":!*.setup.json", env=index)
        tree = store("write-tree", env=index)
    commit = store("commit-tree", tree, *parents, "-m", f"Lean build of {head}", env=IDENTITY)
    store("push", "--quiet", git("remote", "get-url", remote), f"{commit}:refs/heads/{PREFIX}{head}")
    print(f"published the build of {head[:12]} as {PREFIX}{head}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("fetch", "publish"))
    parser.add_argument("--remote", default="origin")
    args = parser.parse_args()
    {"fetch": fetch, "publish": publish}[args.command](args.remote)


if __name__ == "__main__":
    main()
