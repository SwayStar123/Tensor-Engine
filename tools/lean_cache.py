"""Share the project's Lean build outputs (`formal/.lake/build`) between machines through git branches.

    python tools/lean_cache.py fetch      # Mathlib cache, then the build of the nearest cached ancestor of HEAD
    python tools/lean_cache.py publish    # after `lake build` at a master commit: push it as `lean-cache/<commit>`

Each published build is one commit on branch `lean-cache/<source commit>` whose tree is `formal/.lake/build`, without
the `*.setup.json` Lake rewrites for every compile, and whose parent is the nearest earlier published build: the chain
holds build trees only, and a publish uploads only the changed artifacts (57 MB after train 5a rebuilt 372 modules; a
full build packs to 268 MB, which an orphan commit would upload every time). Branches cannot be deleted from cloud
VMs, so only commits of the remote's master are published; a branch's fetch restores its nearest cached master
ancestor. Restoring is sound because Lake decides what to rebuild from its traces (hashes of each module's source,
imports and toolchain), never from file times: after a fetch, `lake build` rebuilds exactly the modules whose inputs
differ from the cached commit's."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "formal"
BUILD = FORMAL / ".lake" / "build"
PREFIX = "lean-cache/"
TARGETS = ("TensorEngine", "rulecheck", "primcheck", "primcheck_norm", "primcheck_attention", "primcheck_elementwise",
           "primcheck_updates", "primcheck_recurrence", "primcheck_sinkhorn", "primcheck_hyper_residual")


def git(*args: str, env: dict | None = None) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True,
                          env=None if env is None else {**os.environ, **env}).stdout.strip()


def cached_commits(remote: str) -> list[str]:
    """Source commits with a published build."""
    refs = git("ls-remote", "--heads", remote, f"{PREFIX}*").splitlines()
    return [line.split("\t")[1].removeprefix(f"refs/heads/{PREFIX}") for line in refs]


def nearest(commits: list[str], head: str) -> str | None:
    """The cached ancestor of `head` (or `head` itself) whose `formal/` differs from `head`'s in the fewest files (what
    Lake rebuilds from), then with the fewest commits between them."""
    distance, unknown = {}, []
    for commit in commits:
        status = subprocess.run(["git", "merge-base", "--is-ancestor", commit, head], cwd=ROOT,
                                capture_output=True).returncode
        if status == 0:
            changed = len(git("diff", "--name-only", commit, head, "--", "formal").splitlines())
            distance[commit] = (changed, int(git("rev-list", "--count", f"{commit}..{head}")))
        elif status != 1:       # 1: not an ancestor; otherwise the commit is not in this clone
            unknown.append(commit)
    if unknown:
        print(f"{len(unknown)} cached commits are not in this clone's history (shallow clone?); "
              "`git fetch --unshallow` lets them count", file=sys.stderr)
    return min(distance, key=distance.get) if distance else None


def fetch(remote: str) -> None:
    subprocess.run(["lake", "exe", "cache", "get"], cwd=FORMAL, check=True)
    commit = nearest(cached_commits(remote), git("rev-parse", "HEAD"))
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
    if subprocess.run(["lake", "build", "--no-build", *TARGETS], cwd=FORMAL, capture_output=True).returncode:
        raise SystemExit(f"the build is not up to date: run `lake build {' '.join(TARGETS)}` in formal/ first")
    head = git("rev-parse", "HEAD")
    git("fetch", remote, "master")
    if subprocess.run(["git", "merge-base", "--is-ancestor", head, "FETCH_HEAD"], cwd=ROOT).returncode:
        raise SystemExit(f"HEAD is not a commit of {remote}/master: only master builds are published")
    base = nearest(cached_commits(remote), head)
    parents = []
    if base is not None:      # parent: the push then sends only the artifacts the base build lacks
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
