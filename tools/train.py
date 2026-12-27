"""The merge train, resumable: `python tools/train.py start N BRANCH [BRANCH ...]` pins origin/master and the branch
tips, checks master's copy of this file out under ~/train/N/runner (``TRAIN_HOME`` moves ~/train) and starts it as an
enabled systemd unit (`--foreground`: in this shell), which runs `run N` through the phases, the state in
~/train/N/state.json, so a restarted box continues where it stopped:

- build: squash each branch alone onto the base (its own tree; one without its review's success at its head,
  `tools/verdict.py`, one conflicting with master or adding nothing is skipped), then the rest in order into the train
  tree (a conflicting one skipped).
- preflight (minutes): the `generated` checks (`tools/regen.py`) on each branch alone, in parallel with master's when
  its baseline lacks them; a branch failing one master passes is skipped. The train tree: build the core, run the
  checks, `tools/regen.py --stale` with their failures (the generators they name, their readers, the unchecked ones),
  commit what it rewrote as the runner's commit, and refuse if a check still fails where master passes.
- verify: the whole suite on the train tree, checkpointed (`tests/verdicts.py`: a killed run resumes from its
  verdicts). Excepted: the tree's `tests/known_reds.txt` and master's failures in its baseline. The other failures
  rerun once in parallel (workers split) on the train tree (a pass: flaky, reported with both logs), on each branch
  alone on master, and on master for those its baseline lacks; a branch reproducing one is dropped, a failure master
  also fails is excepted and reported, and one no single branch reproduces drops the branch ending the shortest failing
  prefix (bisection; each prefix built and regenerated as the train). After a drop the train is rebuilt (squashes
  are three-way merges: it differs from the verified tree only in the dropped branches' and the generated files) and
  the next round reruns only the units that failed or read a changed file (or started a process), keeping the others'
  verdicts (`tests.verdicts carry`; all rerun when the core changed).
- land: write the tables from the run (`file_times.json` with the measured wall time on the reference box, from a
  whole round only; `file_memory.json`, `file_reads.json`) and drop the known reds that passed, into the runner's
  commit; push one squash commit per branch and that commit, never forced, then record the pushed sha's baseline.

Master's baseline: ~/train/baselines/<sha>.json, {"whole", "ran", "failed"}: a landed train's run (whole) or the nodes
judging ran on master (partial), so a master sha's tests run once. Refusals (the train stops, nothing pushed): no
branch squashed or every branch dropped, a core or regen failure, generated files stale after regen, stale base (master
moved before verification ended), a run that does not finish, tree mismatch (the train tree, its verdicts or the
runner's commit differ from what was verified), moved master. Never resolves a conflict, edits hand-written code or
decides a finding. `start N --baseline` runs the suite on master alone, records its baseline and writes
~/train/N/known_reds.txt (its failures that failed again) for a reviewed PR: the only way ids enter the list. Each
train ends in one line in ~/train/N/report.txt. Heavy: a sandbox or cloud box, never the Windows PC."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import verdict      # tools/verdict.py, beside this file in master's copy

REMOTE = "origin"
HOME = Path(os.environ.get("TRAIN_HOME", Path.home() / "train"))
BASELINES = HOME / "baselines"
KNOWN_REDS = "tests/known_reds.txt"
# what the runner's commit may add after verification: data the run measured, read by no shipped rule
TABLES = ("tests/file_times.json", "tests/file_memory.json", "tests/file_reads.json", KNOWN_REDS)
# build state that survives a checkout: Lake rebuilds on content hashes
KEEP = ["formal/.lake", "formal/core/.lake", "formal/core/lake-manifest.json"]
COPY = ("formal/core/.lake",)       # what a new tree copies from the repository's checkout (a copy: never shared)
TRAILER = re.compile(r"^(Co-Authored-By|Claude-Session|Signed-off-by):.*$", re.M | re.I)
PHASES = ("build", "preflight", "verify", "land")
STALLS = 2      # segments in a row that add no verdict before the run counts as not finishing
REFUSED = 2     # the exit code of a refusal, which is final: the unit does not restart on it
MARGIN_GIB = 1.5    # the box's memory less this is split between parallel runs (`tests/schedule.py`'s margin)


class Refused(Exception):
    """The train stops here with nothing pushed."""


def run(cmd: list[str], cwd: Path, env: dict | None = None, log: Path | None = None) -> subprocess.CompletedProcess:
    if log is None:
        return subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)
    with log.open("a", encoding="utf-8") as out:
        return subprocess.run(cmd, cwd=cwd, env=env, text=True, stdout=out, stderr=subprocess.STDOUT)


def git(cwd: Path, *args: str) -> str:
    done = run(["git", *args], cwd)
    if done.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed in {cwd}: {done.stderr.strip()}")
    return done.stdout.strip()


def say(n: int, text: str) -> None:
    print(f"train {n}: {text}", flush=True)


def memory_gib() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30


class Train:
    def __init__(self, n: int):
        self.n, self.dir = n, HOME / str(n)
        self.state_file = self.dir / "state.json"
        self.state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.repo, self.tree, self.logs = Path(self.state["repo"]), self.dir / "tree", self.dir / "logs"
        self.trees = self.dir / "trees"     # each branch alone on master, a prefix, master

    @property
    def verdicts(self) -> Path:
        return self.dir / f"verdicts-{self.state.get('round', 1)}.jsonl"

    def save(self) -> None:
        temp = self.state_file.with_suffix(".tmp")
        temp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
        os.replace(temp, self.state_file)

    def env(self, tree: Path) -> dict:
        path = os.pathsep.join(filter(None, [str(tree), os.environ.get("PYTHONPATH")]))
        return {**os.environ, "PYTHONPATH": path, "DISK_CACHE_ROOT": str(self.dir / "cache" / tree.name)}

    def master(self) -> str:
        git(self.repo, "fetch", REMOTE, "master")
        return git(self.repo, "rev-parse", f"{REMOTE}/master")

    def unmoved(self, refusal: str) -> None:
        if (master := self.master()) != self.state["base"]:
            raise Refused(f"{refusal}: {REMOTE}/master is {master[:10]}, the train's base {self.state['base'][:10]}")

    def as_built(self) -> None:
        """The train tree is the commit build made, with no tracked file modified."""
        head = git(self.tree, "rev-parse", "HEAD")
        if head != self.state["built"] or git(self.tree, "status", "--porcelain", "--untracked-files=no"):
            raise Refused(f"tree mismatch: {self.tree} is not the built {self.state['built'][:10]} (HEAD {head[:10]}"
                          ", or modified files)")

    def python(self, tree: Path, *args: str, log: Path | None = None) -> subprocess.CompletedProcess:
        return run([sys.executable, *args], tree, self.env(tree), log)

    # trees

    def checkout(self, tree: Path, commit: str) -> None:
        """``tree`` at ``commit``, clean but for the build state."""
        if not tree.exists():
            git(self.repo, "worktree", "add", "--detach", str(tree), commit)
            for path in COPY:
                if (self.repo / path).exists():
                    shutil.copytree(self.repo / path, tree / path, symlinks=True)
        git(tree, "checkout", "--detach", "--force", commit)
        git(tree, "clean", "-fdx", *(arg for path in KEEP for arg in ("-e", path)))

    def squash(self, tree: Path, branch: str) -> str | None:
        """Squash ``branch`` onto ``tree``'s HEAD as one commit; why not, when it does not."""
        tip = self.state["tips"][branch]
        done = run(["git", "merge", "--squash", tip], tree)
        if done.returncode:
            paths = git(tree, "diff", "--name-only", "--diff-filter=U").split()
            git(tree, "reset", "--hard", "HEAD")
            return f"conflict in: {' '.join(paths)}" if paths else done.stderr.strip()
        if run(["git", "diff", "--cached", "--quiet"], tree).returncode == 0:
            return "adds nothing"
        git(tree, "commit", "-m", self.message(branch, tip))
        return None

    def compose(self, tree: Path, branches: list[str]) -> list[list[str]]:
        """``tree`` at the base with ``branches`` squashed in order (a conflicting one skipped): [branch, commit]."""
        self.checkout(tree, self.state["base"])
        squashed = []
        for branch in branches:
            if reason := self.squash(tree, branch):
                self.state["skipped"][branch] = reason
            else:
                squashed.append([branch, git(tree, "rev-parse", "HEAD")])
        return squashed

    def message(self, branch: str, tip: str) -> str:
        span = f"{self.state['base']}..{tip}"
        subjects = git(self.repo, "log", "--no-merges", "--reverse", "--format=%s", span).splitlines()
        bodies = git(self.repo, "log", "--no-merges", "--format=%B", span)
        trailers = {line.lower(): line for line in map(str.strip, bodies.splitlines()) if TRAILER.match(line)}
        parts = [subjects[0]] if len(subjects) == 1 else [branch, "\n".join(f"- {s}" for s in subjects)]
        return "\n\n".join([*parts, "\n".join(trailers.values())]).strip() + "\n"

    def core(self, tree: Path, tag: str) -> None:
        log = self.logs / f"core-{tag}.log"
        if self.python(tree, "tools/build_core.py", log=log).returncode:
            raise Refused(f"core build failed: see {log}")

    # build

    def build(self) -> None:
        self.unmoved("stale base")
        self.logs.mkdir(parents=True, exist_ok=True)
        self.state.update(skipped={}, alone={}, generated=False)
        for k, (branch, tip) in enumerate(self.state["tips"].items()):
            if unreviewed := verdict.missing(self.repo, self.state["base"], tip):
                self.state["skipped"][branch] = f"no {' or '.join(unreviewed)} success at {tip[:10]}"
                continue
            alone = self.trees / f"b{k}"
            self.checkout(alone, self.state["base"])
            if reason := self.squash(alone, branch):
                self.state["skipped"][branch] = reason
            else:
                self.state["alone"][branch] = [str(alone), git(alone, "rev-parse", "HEAD")]
        self.state["train"] = self.compose(self.tree, list(self.state["alone"]))
        if not self.state["train"] and not self.state["baseline"]:
            raise Refused("no branch squashed")
        if self.state["baseline"]:
            self.core(self.tree, "build")
        self.state["built"] = git(self.tree, "rev-parse", "HEAD")

    # preflight

    def preflight(self) -> None:
        self.unmoved("stale base")
        alone = {branch: Path(tree) for branch, (tree, _) in self.state["alone"].items()}
        for branch, tree in alone.items():
            self.core(tree, tree.name)
        runs = {branch: (tree, None) for branch, tree in alone.items()}
        if not self.baseline()["whole"]:
            runs["master"] = (self.master_tree(), None)
        checks = self.parallel(runs, "generated")
        if "master" in checks:
            self.note_baseline(self.state["base"], checks["master"], whole=False)
        excepted, stale = self.excepted(self.tree), {}
        for branch in alone:
            if checks[branch] is None or set(checks[branch]["failed"]) - excepted:
                failed = "did not finish" if checks[branch] is None else \
                    ", ".join(sorted(set(checks[branch]["failed"]) - excepted))
                stale[branch] = f"stale generated files alone on master: {failed} " \
                                f"(see {self.logs / f'generated-{branch}.log'})"
        if stale.keys() & {branch for branch, _ in self.state["train"]}:
            kept = [branch for branch in alone if branch not in stale]
            for branch in kept:
                self.state["skipped"].pop(branch, None)     # a conflict with a stale branch is tried again
            self.state["train"] = self.compose(self.tree, kept)
        self.state["skipped"].update(stale)
        if not self.state["train"]:
            raise Refused("no branch squashed")
        self.state["generated"] = self.assemble(self.tree, "train")
        self.state["built"] = git(self.tree, "rev-parse", "HEAD")

    def assemble(self, tree: Path, tag: str) -> bool:
        """Build ``tree``'s core and regenerate what its `generated` checks find stale, as the runner's commit;
        whether there is one. Refused when a check master passes still fails."""
        self.core(tree, tag)
        if not (tree / "tools/regen.py").exists():
            return False
        check = self.parallel({tag: (tree, None)}, "generated")[tag]
        if check is None:
            raise Refused(f"the generated checks did not finish: see {self.logs / f'generated-{tag}.log'}")
        log = self.logs / f"regen-{tag}.log"
        if self.python(tree, "tools/regen.py", "--stale", *check["failed"], log=log).returncode:
            raise Refused(f"regen failed: see {log}")
        generated = bool(git(tree, "status", "--porcelain"))
        if generated:
            self.core(tree, f"{tag}-rebuild")
            git(tree, "add", "-A")
            git(tree, "commit", "-m", f"Train {self.n}: generated files")
        if generated or check["failed"]:
            again = self.parallel({tag: (tree, None)}, "generated-again")[tag]
            if again is None or (stale := set(again["failed"]) - self.excepted(tree)):
                raise Refused(f"generated files stale after regen: {', '.join(sorted(stale)) if again else 'the check'}"
                              f" (see {self.logs / f'generated-again-{tag}.log'})")
        return generated

    # runs

    def pytest(self, tree: Path, args: list[str], log: Path) -> subprocess.Popen:
        with log.open("a", encoding="utf-8") as out:
            return subprocess.Popen(
                [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--dist", "loadfile",
                 "--continue-on-collection-errors", f"--basetemp={self.dir / ('basetemp-' + log.stem)}", *args],
                cwd=tree, env=self.env(tree), text=True, stdout=out, stderr=subprocess.STDOUT)

    def summary(self, verdicts: Path, tree: Path) -> dict:
        """Master's reading of ``verdicts`` (the runner's copy of `tests/verdicts.py`, not the train's)."""
        runner = self.state["runner"]
        done = run([sys.executable, "-m", "tests.verdicts", "summary", str(verdicts), str(tree)], Path(runner),
                   {**os.environ, "PYTHONPATH": runner})
        if done.returncode:
            raise RuntimeError(f"tests.verdicts summary {verdicts} failed: {done.stdout}{done.stderr}")
        return json.loads(done.stdout)

    def parallel(self, runs: dict[str, tuple[Path, list[str] | None]], tag: str) -> dict[str, dict | None]:
        """Run each ``label: (tree, node ids)`` at once (None: the `generated` checks), the workers and memory split;
        each one's summary, None when it did not finish. Logs: logs/<tag>-<label>.{log,jsonl}."""
        share = ["-n", str(max(1, self.state["workers"] // len(runs)))]
        if len(runs) > 1:
            share.append(f"--memory-budget={(memory_gib() - MARGIN_GIB) / len(runs):.1f}")
        started, results = {}, {}
        for label, (tree, nodes) in runs.items():
            verdicts, log = self.logs / f"{tag}-{label}.jsonl", self.logs / f"{tag}-{label}.log"
            verdicts.unlink(missing_ok=True)
            log.unlink(missing_ok=True)
            if nodes is None:
                selection = ["-m", "generated", "tests"]
            else:
                listed = self.logs / f"{tag}-{label}.nodes"
                listed.write_text("\n".join(nodes) + "\n", encoding="utf-8")
                files = sorted({node.split("::")[0] for node in nodes if (tree / node.split("::")[0]).exists()})
                if not files:
                    results[label] = {"failed": [], "passed": []}       # none of their files is there
                    continue
                selection = [f"--nodes-from={listed}", *files]
            started[label] = (self.pytest(tree, [*share, f"--verdicts={verdicts}", *selection], log), tree, verdicts)
        for label, (process, tree, verdicts) in started.items():
            ended = process.wait() in (0, 1, 5)
            summary = self.summary(verdicts, tree) if ended and verdicts.exists() else None
            results[label] = summary if summary and summary["missing"] == 0 and summary["segments"] else None
        return results

    def master_tree(self) -> Path:
        tree = self.trees / "master"
        if not tree.exists() or git(tree, "rev-parse", "HEAD") != self.state["base"]:
            self.checkout(tree, self.state["base"])
            self.core(tree, "master")
        return tree

    # master's baseline

    def baseline(self, sha: str | None = None) -> dict:
        path = BASELINES / f"{sha or self.state['base']}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else \
            {"whole": False, "ran": [], "failed": []}

    def note_baseline(self, sha: str, summary: dict | None, whole: bool, flaky: set[str] = frozenset()) -> None:
        """Add a finished run on ``sha`` (its failures that are not ``flaky``) to its baseline."""
        if summary is None:
            return
        known = self.baseline(sha)
        known["whole"] = known["whole"] or whole
        known["ran"] = sorted({*known["ran"], *summary["failed"], *summary["passed"]})
        known["failed"] = sorted({*known["failed"], *summary["failed"]} - set(summary["passed"]) - flaky)
        BASELINES.mkdir(parents=True, exist_ok=True)
        temp = BASELINES / f"{sha}.json.tmp"
        temp.write_text(json.dumps(known), encoding="utf-8")
        os.replace(temp, BASELINES / f"{sha}.json")

    def excepted(self, tree: Path) -> set[str]:
        """The failures a train may have: ``tree``'s known reds and master's in its baseline (none: a baseline's)."""
        if self.state["baseline"]:
            return set()
        return known_reds(tree / KNOWN_REDS) | set(self.baseline()["failed"])

    # verify

    def suite(self) -> dict:
        """The whole suite on the train tree, resumed from the round's verdicts; their summary."""
        stalls, seen = 0, -1
        while True:
            self.state["segments"] = segment = self.state.get("segments", 0) + 1
            self.save()
            resume = [f"--resume-from={self.verdicts}"] if self.verdicts.exists() else []
            log = self.logs / f"verify-{segment}.log"
            say(self.n, f"verifying (round {self.state.get('round', 1)}, segment {segment}, log {log})")
            code = self.pytest(self.tree, ["-n", str(self.state["workers"]), f"--verdicts={self.verdicts}", *resume,
                                           "--record-reads", "tests"], log).wait()
            ended = code in (0, 1) or code == 5 and bool(resume)
            summary = self.summary(self.verdicts, self.tree) if self.verdicts.exists() else \
                {"verdicts": 0, "missing": None}
            if ended and summary["missing"] == 0 and summary["segments"]:
                if not summary["whole"]:
                    raise Refused(f"the run left test files uncollected: see {log}")
                break
            stalls = stalls + 1 if summary["verdicts"] == seen else 0
            seen = summary["verdicts"]
            if stalls >= STALLS:
                raise Refused(f"the run does not finish ({summary['missing']} units without a verdict): see {log}")
        if summary["tree"] != git(self.tree, "rev-parse", "HEAD^{tree}"):
            raise Refused(f"tree mismatch: the verdicts are of tree {summary['tree']}")
        return summary

    def verify(self) -> None:
        self.unmoved("stale base")
        if "dropping" in self.state:
            self.rebuild()      # a drop cut short
        self.as_built()
        while True:
            summary = self.suite()
            if summary["carried"] is None:
                self.state.setdefault("wall", summary["wall"])
            failed = set(summary["failed"])
            reds = known_reds(self.tree / KNOWN_REDS) if not self.state["baseline"] else set()
            judged = self.judge(sorted(failed - self.excepted(self.tree)))
            masters = (failed & set(self.baseline()["failed"])) - reds if not self.state["baseline"] else set()
            logs = [str(self.logs / f"verify-{k}.log") for k in range(1, self.state["segments"] + 1)]
            rerun = str(self.logs / f"blame-{self.state.get('round', 1)}-train.log")
            self.state["verified"] = {
                "tree": summary["tree"], "failed": sorted(failed), "red": judged["red"],
                "cleared": sorted(reds & set(summary["passed"])), "masters": sorted(masters),
                "listed": sorted(reds - known_reds_at(self.repo, self.state["base"])), "logs": logs,
                "flaky": [[node, *logs, rerun] for node in judged["flaky"]]}
            if not judged["drop"]:
                return
            self.state["dropping"] = judged["drop"]
            self.save()
            self.rebuild()

    def judge(self, nodes: list[str]) -> dict:
        """Rerun ``nodes`` (failures not excepted) at once on the train tree, each branch alone on master and master
        (those its baseline lacks, which it records): the flaky ones, the red ones (a baseline's), the branches to
        drop."""
        judged = {"flaky": [], "red": [], "drop": {}}
        if not nodes:
            return judged
        known = self.baseline()
        unknown = [node for node in nodes if not known["whole"] and node not in known["ran"]]
        runs = {"train": (self.tree, nodes)}
        if not self.state["baseline"]:
            runs |= {branch: (Path(self.state["alone"][branch][0]), nodes) for branch, _ in self.state["train"]}
            if unknown:
                runs["master"] = (self.master_tree(), unknown)
        tag = f"blame-{self.state.get('round', 1)}"
        say(self.n, f"rerunning {len(nodes)} failure(s) on {', '.join(runs)} (logs {self.logs / tag}-*)")
        results = self.parallel(runs, tag)
        if "master" in runs:
            self.note_baseline(self.state["base"], results["master"], whole=False)

        def failing(label: str) -> set[str]:        # an unfinished run fails them all
            return set(nodes) if results[label] is None else set(results[label]["failed"]) & set(nodes)

        rest = failing("train")
        judged["flaky"] = sorted(set(nodes) - rest)
        if self.state["baseline"]:
            judged["red"] = sorted(rest)
            return judged
        rest -= set(self.baseline()["failed"])      # master's: excepted, reported by `verify`
        for branch, _ in self.state["train"]:
            if mine := rest & failing(branch):
                judged["drop"][branch] = f"fails alone on master: {', '.join(sorted(mine))} " \
                                         f"(see {self.logs / f'{tag}-{branch}.log'})"
        if combined := rest - {node for branch in judged["drop"] for node in failing(branch)}:
            branch, log = self.bisect(sorted(combined))
            judged["drop"].setdefault(branch, f"first fails {', '.join(sorted(combined))} in the train up to it "
                                              f"(see {log})")
        return judged

    def bisect(self, nodes: list[str]) -> tuple[str, Path]:
        """The branch ending the shortest prefix of the train that fails one of ``nodes`` (the whole train does), and
        the log showing it."""
        train = [branch for branch, _ in self.state["train"]]
        low, high, log = 1, len(train), self.logs / f"blame-{self.state.get('round', 1)}-train.log"
        while low < high:
            middle = (low + high) // 2
            tag, tree = f"bisect-{self.state.get('round', 1)}-{middle}", self.trees / "prefix"
            say(self.n, f"bisecting: the train up to {train[middle - 1]}")
            self.compose(tree, train[:middle])
            try:
                self.assemble(tree, tag)
                result = self.parallel({"prefix": (tree, nodes)}, tag)["prefix"]
                fails = result is None or bool(set(result["failed"]) & set(nodes))
            except Refused:
                fails = True
            if fails:
                high, log = middle, self.logs / f"{tag}-prefix.log"
            else:
                low = middle + 1
        return train[high - 1], log

    def rebuild(self) -> None:
        """Drop ``state["dropping"]``, rebuild and regenerate the train, and seed the next round with the verdicts that
        carry over."""
        dropping, verified = self.state["dropping"], self.verdicts
        self.state["skipped"].update(dropping)
        say(self.n, f"dropping {', '.join(dropping)}")
        self.state["train"] = self.compose(self.tree, [branch for branch, _ in self.state["train"]
                                                       if branch not in dropping])
        if not self.state["train"]:
            raise Refused("every branch dropped")
        self.state["generated"] = self.assemble(self.tree, f"round-{self.state.get('round', 1) + 1}")
        self.state["built"] = git(self.tree, "rev-parse", "HEAD")
        self.state["round"] = self.state.get("round", 1) + 1
        self.verdicts.unlink(missing_ok=True)
        done = self.python(self.tree, "-m", "tests.verdicts", "carry", str(verified), str(self.verdicts))
        if done.returncode:
            raise RuntimeError(f"tests.verdicts carry failed: {done.stdout}{done.stderr}")
        say(self.n, f"round {self.state['round']}: {len(json.loads(done.stdout))} units rerun, the rest carried")
        del self.state["dropping"]
        self.save()

    # land

    def land(self) -> None:
        head = git(self.tree, "rev-parse", "HEAD")
        if not self.state.get("final") and head != self.state["built"] and self.tables_only(head):
            self.state["final"] = head      # committed, then killed before the state was saved
        if final := self.state.get("final"):
            if run(["git", "merge-base", "--is-ancestor", final, self.master()], self.repo).returncode == 0:
                self.landed(final)
                return      # pushed, then killed before the state was saved
        else:
            self.unmoved("moved master")
            tracked = git(self.tree, "ls-files", "--", *TABLES).split()
            if tracked:
                git(self.tree, "checkout", "HEAD", "--", *tracked)     # a tables step cut short
            self.as_built()
            verified = self.state["verified"]
            if git(self.tree, "rev-parse", "HEAD^{tree}") != verified["tree"]:
                raise Refused("tree mismatch: the built tree is not the verified one")
            done = self.python(self.tree, "-m", "tests.verdicts", "tables", str(self.verdicts),
                               log=self.logs / "tables.log")
            if done.returncode:
                raise RuntimeError(f"tests.verdicts tables failed: see {self.logs / 'tables.log'}")
            shrink(self.tree / KNOWN_REDS, set(verified["cleared"]))
            changed = git(self.tree, "diff", "--name-only", "HEAD").split()
            if stray := sorted(set(changed) - set(TABLES)):
                raise Refused(f"tree mismatch: the tables step changed {', '.join(stray)}")
            if changed:
                git(self.tree, "add", "--", *changed)
                amend = ["--amend"] if self.state["generated"] else []
                git(self.tree, "commit", *amend, "-m", f"Train {self.n}: generated files and the run's tables")
            self.state["final"] = git(self.tree, "rev-parse", "HEAD")
            self.save()
        final = self.state["final"]
        if git(self.tree, "rev-parse", "HEAD") != final or not self.tables_only(final):
            raise Refused(f"tree mismatch: {final[:10]} is not the verified tree plus the tables")
        self.unmoved("moved master")
        pushed = run(["git", "push", REMOTE, f"{final}:refs/heads/master"], self.tree)
        if pushed.returncode:
            self.unmoved("moved master")
            raise RuntimeError(f"push refused with master unmoved: {pushed.stderr.strip()}")
        say(self.n, f"pushed {final[:10]} to {REMOTE}/master")
        self.landed(final)

    def landed(self, final: str) -> None:
        """The pushed sha's baseline: the verified run's failures (its tables change no test's outcome)."""
        verified = self.state["verified"]
        flaky = {node for node, *_ in verified["flaky"]}
        self.note_baseline(final, {"failed": verified["failed"], "passed": []}, whole=True, flaky=flaky)

    def tables_only(self, commit: str) -> bool:
        """``commit`` is the runner's commit on the built tree: its parent is built's (an amend of the generated
        commit) or built, and it changes nothing but the tables."""
        parents = (self.state["built"], git(self.tree, "rev-parse", f"{self.state['built']}~1"))
        return git(self.tree, "rev-parse", f"{commit}~1") in parents[:1 + self.state["generated"]] and \
            set(git(self.tree, "diff", "--name-only", self.state["built"], commit).split()) <= set(TABLES)

    def reds(self) -> None:
        """A baseline's list: the failures that failed again (flaky ones reported); and master's baseline."""
        verified = self.state["verified"]
        flaky = {node for node, *_ in verified["flaky"]}
        self.note_baseline(self.state["base"], {"failed": verified["failed"], "passed": []}, whole=True, flaky=flaky)
        written = self.dir / "known_reds.txt"
        written.write_text(HEADER + "".join(f"{node}\n" for node in verified["red"]), encoding="utf-8")
        say(self.n, f"wrote {written}: commit it as {KNOWN_REDS} through a reviewed PR")

    def report(self) -> str:
        state, verified = self.state, self.state.get("verified", {})
        parts = [f"train {self.n} {datetime.datetime.now(datetime.UTC):%Y-%m-%d %H:%M}Z base {state['base'][:10]}"]
        if state["phase"] == "refused":
            parts.append(f"refused: {state['refused']}")
        elif state["baseline"]:
            parts.append(f"baseline: {len(verified['red'])} reds in {self.dir / 'known_reds.txt'}")
        else:
            final = state["final"]
            landed = [f"{branch}={sha[:10]}" for branch, sha in state["train"]]
            runner = [f"runner={final[:10]}"] if final != state["train"][-1][1] else []
            parts.append("landed " + " ".join(landed + runner))
            parts.append(f"cleared {len(verified['cleared'])} known reds")
            parts += [f"listed by the train: {node}" for node in verified["listed"]]
            parts += [f"fails on master too, not listed: {node}" for node in verified["masters"]]
        parts += [f"skipped {branch} ({reason})" for branch, reason in state.get("skipped", {}).items()]
        parts += [f"flaky {node} ({', '.join(logs)})" for node, *logs in verified.get("flaky", [])]
        if state.get("round", 1) > 1:
            parts.append(f"{state['round']} rounds")
        if state.get("wall") is not None:
            parts.append(f"wall {state['wall']:.0f} s")
        return "; ".join(parts)

    def run(self, until: str | None) -> int:
        phases = ("build", "verify", "reds") if self.state["baseline"] else PHASES
        while self.state["phase"] in phases:
            phase = self.state["phase"]
            say(self.n, phase)
            try:
                getattr(self, phase)()
            except Refused as refused:
                self.state.update(phase="refused", refused=str(refused))
            else:
                following = phases.index(phase) + 1
                self.state["phase"] = phases[following] if following < len(phases) else "done"
            self.save()
            if self.state["phase"] in ("done", "refused"):
                line = self.report()
                with (self.dir / "report.txt").open("a", encoding="utf-8") as out:
                    out.write(line + "\n")
                say(self.n, line)
            if phase == until:
                break
        return REFUSED if self.state["phase"] == "refused" else 0


HEADER = """\
# Node ids failing on master (one per line): a train passes when its failures are a subset. The train runner removes
# the ids that pass; ids enter only through a reviewed PR (`python tools/train.py start N --baseline` writes the list).
"""


def known_reds(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")}


def known_reds_at(repo: Path, commit: str) -> set[str]:
    shown = run(["git", "show", f"{commit}:{KNOWN_REDS}"], repo)
    return {line.strip() for line in shown.stdout.splitlines() if line.strip() and not line.startswith("#")} \
        if shown.returncode == 0 else set()


def shrink(path: Path, cleared: set[str]) -> None:
    if cleared and path.exists():
        kept = [line for line in path.read_text(encoding="utf-8").splitlines(keepends=True)
                if line.strip() not in cleared]
        path.write_text("".join(kept), encoding="utf-8")


def unit_text(n: int, python: str, runner: Path, env_file: Path, user: bool) -> str:
    return f"""[Unit]
Description=Tensor Engine train {n}
Wants=network-online.target
After=network-online.target
StartLimitIntervalSec=3600
StartLimitBurst=3

[Service]
Type=simple
WorkingDirectory={runner}
EnvironmentFile={env_file}
ExecStart={python} {runner / 'tools' / 'train.py'} run {n}
SuccessExitStatus={REFUSED}
Restart=on-failure
RestartSec=60
OOMPolicy=continue
StandardOutput=append:{runner.parent / 'runner.log'}
StandardError=inherit

[Install]
WantedBy={'default.target' if user else 'multi-user.target'}
"""


def env_file_text() -> str:
    quoted = {name: value.replace("\\", "\\\\").replace('"', '\\"') for name, value in os.environ.items()
              if "\n" not in value and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)}
    return "".join(f'{name}="{value}"\n' for name, value in sorted(quoted.items()))


def start(args: argparse.Namespace) -> int:
    if not args.branches and not args.baseline:
        sys.exit("train: name the branches, or --baseline")
    directory = HOME / str(args.n)
    if directory.exists():
        sys.exit(f"train: {directory} exists (resume it with `run {args.n}`)")
    repo = Path(git(Path.cwd(), "rev-parse", "--show-toplevel"))
    git(repo, "fetch", REMOTE, "master", *args.branches)
    tips = {}
    for branch in args.branches:
        tips[branch] = git(repo, "rev-parse", f"{REMOTE}/{branch}")
        local = run(["git", "rev-parse", "--verify", "-q", f"refs/heads/{branch}"], repo).stdout.strip()
        if local and local != tips[branch]:
            sys.exit(f"train: local {branch} ({local[:10]}) differs from {REMOTE}/{branch} ({tips[branch][:10]}): "
                     "push or reset it")
    base = git(repo, "rev-parse", f"{REMOTE}/master")
    directory.mkdir(parents=True)
    runner = directory / "runner"
    git(repo, "worktree", "add", "--detach", str(runner), base)
    state = {"n": args.n, "repo": str(repo), "base": base, "tips": tips, "baseline": args.baseline,
             "workers": args.workers, "runner": str(runner), "phase": "build"}
    (directory / "state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
    command = [sys.executable, str(runner / "tools" / "train.py"), "run", str(args.n),
               *(["--until", args.until] if args.until else [])]
    if args.foreground:
        return subprocess.run(command, cwd=runner).returncode
    if shutil.which("systemctl") is None:
        sys.exit("train: no systemctl here: run with --foreground")
    user = os.geteuid() != 0
    env_file = directory / "env"
    env_file.touch(mode=0o600)
    env_file.write_text(env_file_text(), encoding="utf-8")
    units = Path.home() / ".config/systemd/user" if user else Path("/etc/systemd/system")
    units.mkdir(parents=True, exist_ok=True)
    name = f"train-{args.n}.service"
    (units / name).write_text(unit_text(args.n, sys.executable, runner, env_file, user), encoding="utf-8")
    systemctl = ["systemctl", *(["--user"] if user else [])]
    if user:
        subprocess.run(["loginctl", "enable-linger"], check=True)
    for action in (["daemon-reload"], ["enable", "--now", name]):
        subprocess.run([*systemctl, *action], check=True)
    print(f"train {args.n}: started {name}; follow {directory / 'runner.log'}, state in {directory / 'state.json'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    begin = commands.add_parser("start")
    begin.add_argument("n", type=int)
    begin.add_argument("branches", nargs="*", metavar="BRANCH")
    begin.add_argument("--baseline", action="store_true", help="run master alone and write its known reds")
    begin.add_argument("--workers", type=int, default=14)
    begin.add_argument("--foreground", action="store_true", help="run here instead of as a systemd unit")
    begin.add_argument("--until", choices=(*PHASES, "reds"), help="with --foreground, stop after this phase")
    resume = commands.add_parser("run")
    resume.add_argument("n", type=int)
    resume.add_argument("--until", choices=(*PHASES, "reds"), help="stop after this phase")
    status = commands.add_parser("status")
    status.add_argument("n", type=int)
    args = parser.parse_args()
    if args.command == "start":
        if len(set(args.branches)) != len(args.branches) or (args.baseline and args.branches):
            parser.error("a branch is listed twice, or branches with --baseline")
        if args.until and not args.foreground:
            parser.error("--until needs --foreground")
        return start(args)
    train = Train(args.n)
    if args.command == "status":
        print(json.dumps(train.state, indent=1))
        return 0
    if Path(__file__).resolve() != (Path(train.state["runner"]) / "tools" / "train.py").resolve():
        print(f"train {args.n}: refused: run master's copy, {train.state['runner']}/tools/train.py", flush=True)
        return REFUSED
    return train.run(args.until)


if __name__ == "__main__":
    sys.exit(main())
