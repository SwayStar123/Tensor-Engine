"""A branch's review verdict as a GitHub commit status on its exact head sha (a separate agent reviews every change
before it merges).

    python tools/verdict.py post SHA success|failure --task ID --branch BRANCH [--context te/statement-review]

The reviewer posts it (`te/review`; `te/statement-review` too when the branch changes `formal/TensorEngine/Proofs` or
`Core`); `post` refuses when origin/BRANCH is no longer SHA. `tools/train.py` squashes a branch only with a success in
each required context at its head (`missing`). A verdict carries forward only over a merge of master that was
conflict-free and whose tree is `git merge-tree`'s: a merge commit's own edits are unreviewed. ``TE_GITHUB_REPO``
(owner/name) overrides the repository read from origin's URL."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REVIEW, STATEMENT = "te/review", "te/statement-review"
STATEMENT_PATHS = ("formal/TensorEngine/Proofs/", "formal/TensorEngine/Core/")


def run(repo: Path, *cmd: str) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=repo, text=True, capture_output=True)


def git(repo: Path, *args: str) -> str:
    done = run(repo, "git", *args)
    if done.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def slug(repo: Path) -> str:
    if name := os.environ.get("TE_GITHUB_REPO"):
        return name
    url = git(repo, "remote", "get-url", "origin")
    if not (found := re.search(r"github\.com[:/]([^/]+/[^/]+?)(\.git)?/?$", url)):
        raise RuntimeError(f"origin ({url}) is not a GitHub repository: set TE_GITHUB_REPO")
    return found.group(1)


def gh(repo: Path, *args: str) -> str:
    done = run(repo, "gh", "api", *args)
    if done.returncode:
        raise RuntimeError(f"gh api {args[0]} failed: {done.stderr.strip()}")
    return done.stdout


def statuses(repo: Path, sha: str) -> dict[str, str]:
    """The latest state per context at ``sha``."""
    combined = json.loads(gh(repo, f"repos/{slug(repo)}/commits/{sha}/status"))
    return {status["context"]: status["state"] for status in combined["statuses"]}


def required(repo: Path, base: str, sha: str) -> list[str]:
    changed = git(repo, "diff", "--name-only", "--no-renames", f"{base}...{sha}").splitlines()
    return [REVIEW, *([STATEMENT] if any(path.startswith(STATEMENT_PATHS) for path in changed) else [])]


def passed(repo: Path, sha: str, context: str, master: str) -> bool:
    """A success in ``context`` at ``sha``, or carried over conflict-free merges of master (an ancestor of
    ``master``) whose tree is merge-tree's."""
    while True:
        state = statuses(repo, sha).get(context)
        if state is not None:
            return state == "success"
        parents = git(repo, "rev-list", "--parents", "-n", "1", sha).split()[1:]
        if len(parents) != 2 or run(repo, "git", "merge-base", "--is-ancestor", parents[1], master).returncode:
            return False
        merged = run(repo, "git", "merge-tree", "--write-tree", *parents)
        if merged.returncode or merged.stdout.split()[0] != git(repo, "rev-parse", f"{sha}^{{tree}}"):
            return False
        sha = parents[0]


def missing(repo: Path, base: str, sha: str) -> list[str]:
    """The required contexts without a success at ``sha``."""
    return [context for context in required(repo, base, sha) if not passed(repo, sha, context, base)]


def post(repo: Path, sha: str, state: str, task: str, branch: str, context: str) -> None:
    git(repo, "fetch", "origin", branch)
    if (head := git(repo, "rev-parse", f"origin/{branch}")) != sha:
        sys.exit(f"verdict: origin/{branch} moved to {head[:10]}: the verdict on {sha[:10]} is not posted")
    gh(repo, f"repos/{slug(repo)}/statuses/{sha}", "-f", f"state={state}", "-f", f"context={context}",
       "-f", f"description=task {task}")
    print(f"verdict: {context} {state} on {sha[:10]} ({branch})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    posting = commands.add_parser("post")
    posting.add_argument("sha")
    posting.add_argument("state", choices=("success", "failure"))
    posting.add_argument("--task", required=True)
    posting.add_argument("--branch", required=True)
    posting.add_argument("--context", choices=(REVIEW, STATEMENT), default=REVIEW)
    args = parser.parse_args()
    repo = Path(git(Path.cwd(), "rev-parse", "--show-toplevel"))
    post(repo, git(repo, "rev-parse", args.sha), args.state, args.task, args.branch, args.context)


if __name__ == "__main__":
    main()
