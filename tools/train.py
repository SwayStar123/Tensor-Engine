"""The merge train, resumable: `python tools/train.py start N BRANCH [BRANCH ...]` pins origin/master and the branch
tips, checks master's copy of this file out under ~/train/N/runner (``TRAIN_HOME`` moves ~/train) and starts it as a
systemd unit (`--foreground`: in this shell) running `run N` through the phases, state in ~/train/N/state.json:

- build: squash each branch alone onto master in its own tree (skipped: no review success at its head,
  `tools/verdict.py`; a conflict; nothing added), then all in order into the train tree. Trees of one digest of what the
  core build reads (`core_key`) share one build (~/train/N/cores), in every phase; preflight builds distinct ones in
  parallel.
- preflight: the `generated` checks on each branch alone and on master, in parallel; a branch failing one master
  passes is skipped. On the train: rerun the generators of the failed checks (`tools/regen.py --stale`; never a
  golden), commit what they wrote; refuse if one still fails.
- cost: paired timings (`tests/suite_budget.py`): added or changed tests on each branch alone on master, less
  changed or deleted tests on master. Land moves changed rows by their paired differences. A branch changing a shared
  helper (any other `tests/` file but the tables) is not timed: the post-merge budget check judges it.
  Branches with identical master files share a mirror only within one equal-width cohort.
  A branch over its band or raising `tests/suite_budget.json` is dropped with its number before verification.
- verify: the pre-merge selection (`tools/premerge.py`: the units the train's change can reach, else the whole
  suite), checkpointed (`tests/verdicts.py`). Excepted: master's `tests/known_reds.txt`, its baseline
  and what this train saw fail on master. Each other failure reruns, its node alone, on the train (passing there and
  in its unit: flaky), then on master, then on each branch alone (failing alone: again with its unit; Lean items one
  at a time across the trees): master failing it excepts it (reported, never blamed); a branch reproducing it is
  dropped; else bisection over prefixes drops the branch ending the shortest failing one. A drop starts a new round.
  Until land writes the tables, the rows test misses no row for a unit without one on the base
  (`schedule.ROWS_BASE`); a stale or deleted row fails it. With no branch to drop for a failure, a branch adding a
  unit land can write no row for (failed once, nothing ran, Lean skipped or no peak reading) is dropped.
- land: re-squash onto a moved master (`follow`); write the tables, drop the known reds that passed, check the tests
  reading the tables on that commit (master's failures excepted); push one commit per branch plus the runner's.
- postmerge: the whole suite on the pushed master, once: a normal run, its tables (the suite budget ratcheted down
  to them, committed by the next train); or when `premerge.due` (master `REFRESH` commits past its newest coverage
  map, or that map selects the whole suite), in map mode (`tests/map_mode.py`, whose times are not the suite's: no
  tables, the ratchet waits for the next normal run), storing the map the next trains select from. A failure marks
  that master red (~/train/red/<sha>): the next train runs the whole suite and must pass it; master's tables over the
  budget mark it over (~/train/over/<sha>, reported: a slowdown through code unchanged tests run, fixed or reverted).
  No train starts on a master whose post-merge run has not finished.

Master's baseline, ~/train/baselines/<sha>.json: the nodes seen failing on that sha twice (once, then on a rerun
there). First run on a box: nothing to seed. Setup: the box's clone as in CLAUDE.md (venv, elan, core and Lean cache
built: new trees copy its formal/core/.lake) and `gh auth login` (its own config) for the te/review statuses. The
systemd unit gets only the start shell's non-secret `ENV` variables (~/train/N/env), so no R2 keys: Lean builds
locally. Without systemd: `start --foreground` (the whole shell environment) under a detached `boat exec`.

A refusal stops with nothing pushed. The train never resolves a conflict, edits hand-written code or decides a
finding. `start N --baseline` runs master alone and writes ~/train/N/known_reds.txt (failures that failed again) for a
reviewed PR. Each train writes a line of ~/train/N/report.txt when it lands and when it ends."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import premerge     # tools/premerge.py, beside this file in master's copy
import verdict      # tools/verdict.py, beside this file in master's copy
from tests import child_process     # (`premerge` put this file's repository on the path)

ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location("core_sources", ROOT / "tensor_engine" / "core_sources.py")
core_sources = importlib.util.module_from_spec(_SPEC)       # by path, as `build_core`
_SPEC.loader.exec_module(core_sources)

REMOTE = "origin"
HOME = Path(os.environ.get("TRAIN_HOME", Path.home() / "train"))
BASELINES = HOME / "baselines"
KNOWN_REDS = "tests/known_reds.txt"
# what the runner's commit may add after verification: data the run measured, read by no shipped rule
# the post-merge run's measurements (``TABLES_HOME``) and the runner's commit's
BUDGET = "tests/suite_budget.json"
MEASURED = ("tests/file_times.json", "tests/file_memory.json", BUDGET)
TABLES = (*MEASURED, KNOWN_REDS)
# build state that survives a checkout: Lake rebuilds on content hashes
KEEP = ["formal/.lake", "formal/core/.lake", "formal/core/lake-manifest.json"]
COPY = ("formal/core/.lake",)       # what a new tree copies from the repository's checkout (a copy: never shared)
CORE_OUT = "tensor_engine/_core"    # what `tools/build_core.py` writes
CORE_BUILDER = ("tools/build_core.py", "tensor_engine/core_sources.py")
TRAILER = re.compile(r"^(Co-Authored-By|Claude-Session|Signed-off-by):.*$", re.M | re.I)
PHASES = ("build", "preflight", "cost", "verify", "land", "postmerge")
REDS = HOME / "red"        # <sha>: the nodes that master's post-merge run failed twice
OVER = HOME / "over"       # <sha>: why that master's post-merge tables are over the suite budget
RUNNING = HOME / "postmerge"    # <sha>: that master's post-merge run has not finished; no train starts on it
TABLES_HOME = HOME / "tables"   # <sha>/: the tables of that master's post-merge run
STALLS = 2      # segments in a row that add no verdict before the run counts as not finishing
OVER_EXIT = 3   # `tests.suite_budget check`'s exit code for tables over the budget
REFUSED = 2     # the exit code of a refusal, which is final: the unit does not restart on it
MOVES = 3       # re-squashes onto a moved master before the train gives up
TEST_FILE = re.compile(r"tests/test_\w+\.py")
BUDGET_GATE = "tests/test_file_times.py::test_the_tables_stay_within_the_suite_budget"
BEHAVIOUR = "tests/test_behaviour_dump.py"      # the derivation golden's check, rerun after any re-squash that overlaps
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")     # torch's and numpy's intra-op threads
# what the systemd unit's environment keeps from the start shell (~/train/N/env): never a secret
ENV = re.compile(r"PATH|HOME|LANG|LC_\w+|VIRTUAL_ENV|ELAN_HOME|TRAIN_HOME")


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


def core_key(tree: Path) -> str | None:
    """A digest of what `tools/build_core.py` reads in ``tree``: the Lake package `formal/core`, the toolchain pin, the
    core's import closure and the C shim. None, its build not shared, when its builder is not the runner's (it may read
    more) or an input is missing (the build reports it)."""
    formal = tree / "formal"
    package = sorted(path for path in (formal / "core").rglob("*") if path.is_file()
                     and ".lake" not in path.relative_to(formal).parts and path.name != "lake-manifest.json")
    try:
        if any((tree / path).read_bytes() != (ROOT / path).read_bytes() for path in CORE_BUILDER):
            return None
        shim = formal / core_sources.SHIM.relative_to(core_sources.FORMAL)
        sources = core_sources.closure(core_sources.ENTRY, formal, shim, *package)
    except (FileNotFoundError, UnicodeDecodeError):
        return None
    names = [path.relative_to(formal).as_posix() for path in package]
    return hashlib.sha256("\0".join([sources, *names]).encode()).hexdigest()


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
        env = {**os.environ, "PYTHONPATH": path, "DISK_CACHE_ROOT": str(self.dir / "cache" / tree.name)}
        env.pop(premerge.schedule.ROWS_BASE, None)
        if not (self.state.get("baseline") or "final" in self.state):     # the tables are yet to be written
            env[premerge.schedule.ROWS_BASE] = self.state["base"]
        return env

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
        """Build ``tree``'s core, or copy the one this train built from the same inputs."""
        log, key, out = self.logs / f"core-{tag}.log", core_key(tree), tree / CORE_OUT
        stored = self.dir / "cores" / key if key else None
        if stored and stored.exists():
            shutil.rmtree(out, ignore_errors=True)
            shutil.copytree(stored, out)
            with log.open("a", encoding="utf-8") as stream:
                stream.write(f"reused the core {key}\n")
            return
        if self.python(tree, "tools/build_core.py", log=log).returncode:
            raise Refused(f"core build failed: see {log}")
        if stored:      # renamed into place whole: a copy cut short is never reused
            temp = stored.with_suffix(".tmp")
            shutil.rmtree(temp, ignore_errors=True)
            shutil.copytree(out, temp)
            os.replace(temp, stored)

    def cores(self, trees: dict[str, Path]) -> None:
        """`core` for each tree (by tag): distinct keys in parallel, at most a quarter of the cores at once."""
        groups = {}
        for tag, tree in trees.items():
            groups.setdefault(core_key(tree) or tag, []).append((tree, tag))
        with ThreadPoolExecutor(max(1, min(len(groups), child_process.cores() // 4))) as pool:
            list(pool.map(lambda group: [self.core(*built) for built in group], groups.values()))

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
        trees = {tree.name: tree for tree in alone.values()} | {"master": self.master_checkout()}
        self.cores(trees)
        runs = {label: (tree, None) for label, tree in trees.items()}
        checks = finished(self.parallel(runs, "generated"), runs, "generated")
        self.on_master(set(checks["master"]["failed"]), sorted(checks["master"]["failed"]), "generated")
        excepted, stale = self.excepted(), {}
        for branch, tree in alone.items():
            if failed := sorted(set(checks[tree.name]["failed"]) - excepted):
                stale[branch] = f"stale generated files alone on master: {', '.join(failed)} " \
                                f"(see {self.logs / f'generated-{tree.name}.log'})"
        kept = [branch for branch in alone if branch not in stale]
        for branch in kept:
            self.state["skipped"].pop(branch, None)     # a conflict with a stale branch is tried again
        self.state["train"] = self.compose(self.tree, kept)     # (also undoes an assemble cut short)
        self.state["skipped"].update(stale)
        if not self.state["train"]:
            raise Refused("no branch squashed")
        self.state["generated"] = self.assemble(self.tree, "train")
        self.state["built"] = git(self.tree, "rev-parse", "HEAD")

    # cost

    def cost(self) -> None:
        """Each branch's paired test cost (`tests.suite_budget.costs`, once per cohort): a branch above its noise band,
        or raising `tests/suite_budget.json`, is dropped with its number before verification. A branch changing a shared
        helper would need the whole suite paired: not timed, judged by the post-merge budget check (owner,
        2026-12-30)."""
        if "dropping" in self.state:
            self.rebuild(round_=False)      # a drop cut short
        self.unmoved("stale base")
        self.as_built()
        changed_tests, trees, refused = {}, {}, {}
        self.state["costs"] = {}
        (self.logs / "cost-files.json").unlink(missing_ok=True)
        for branch, _ in self.state["train"]:
            root, commit = self.state["alone"][branch]
            tree = Path(root)
            changed = git(self.repo, "diff", "--name-status", "--no-renames", self.state["base"], commit).splitlines()
            paths = {path for _, path in map(str.split, changed)}
            if BUDGET in paths and (raises := self.budget_raised(tree)):
                refused[branch] = f"raises {BUDGET}: {', '.join(raises)}"
            if any(p.startswith("tests/") and p not in TABLES and not TEST_FILE.fullmatch(p) for p in paths):
                self.state["costs"][branch] = "not timed (shared helper: judged post-merge)"
                continue
            changed_tests[branch] = sorted(path for path in paths if TEST_FILE.fullmatch(path))
            trees[branch] = tree
        branch_side = {b: [p for p in paths if (trees[b] / p).exists()] for b, paths in changed_tests.items()}
        none = "not timed: no test units on the branch (delta <= 0)"
        self.state["costs"].update({b: none for b, paths in branch_side.items() if not paths})
        if any(branch_side.values()):
            self.time_costs(changed_tests, trees, branch_side)
        for manifest, mirror in self.cost_inputs():
            verdict = json.loads(self.budget_tool("costs", manifest, mirror))
            self.state["costs"].update(verdict["costs"])
            for branch, reason in verdict["refused"].items():
                refused[branch] = f"{refused[branch]}; {reason}" if branch in refused else reason
        if refused:
            self.state["dropping"] = refused
            self.save()
            say(self.n, f"dropping {', '.join(refused)}: test cost above its noise band or a raised budget")
            self.rebuild(round_=False)

    def time_costs(self, changed_tests: dict, trees: dict, branch_side: dict) -> None:
        """Run the plan, each session on an empty disk cache (both sides build what they read: an added reader of a
        shared entry pays its build, overstating only), and save each cohort's verdict paths for scoring and landing."""
        master = self.master_tree()
        sides = {b: (paths, [p for p in changed_tests[b] if (master / p).exists()])
                 for b, paths in branch_side.items()}
        rows = premerge.schedule.read(premerge.schedule.FILE_TIMES)["seconds"]
        runs, queue, cohorts = {}, [], []
        for i, (width, branches, mirror) in enumerate(plan(sides, rows, self.state["workers"])):
            labels, entries = [], {}
            for branch, paths in branches.items():
                label = trees[branch].name
                labels.append(label)
                runs[label] = (trees[branch], paths)
                entries[branch] = [str(self.logs / f"cost-{label}.jsonl"), changed_tests[branch]]
            control = "-"
            if mirror:
                label = f"master-{i}"
                labels.append(label)
                runs[label] = (master, mirror)
                control = str(self.logs / f"cost-{label}.jsonl")
            queue.append((width, labels))
            cohorts.append([control, entries])
        finished(self.parallel(runs, "cost", queue, private_cache=True), runs, "cost")
        (self.logs / "cost-files.json").write_text(json.dumps(cohorts), encoding="utf-8")

    def cost_inputs(self):
        """One FILES MASTER pair per cohort still on the train, for both costs and adjust."""
        listed = self.logs / "cost-files.json"
        if not listed.exists():
            return
        order = {b: i for i, (b, _) in enumerate(self.state["train"])}
        inputs = []
        for i, (master, entries) in enumerate(json.loads(listed.read_text(encoding="utf-8"))):
            if kept := {b: entry for b, entry in entries.items() if b in order}:
                files = self.logs / f"cost-cohort-{i}.json"
                files.write_text(json.dumps(kept), encoding="utf-8")
                inputs.append((min(order[b] for b in kept), str(files), master))
        # Adjust floors each row as it goes: order cohorts by first survivor, not dispatch weight.
        for _, files, master in sorted(inputs):
            yield files, master

    def budget_tool(self, *args: str) -> str:
        """`python -m tests.suite_budget ARGS` in master's copy (the runner's): its output."""
        done = run([sys.executable, "-m", "tests.suite_budget", *args], Path(self.state["runner"]),
                   {**os.environ, "PYTHONPATH": self.state["runner"]})
        if done.returncode:
            raise RuntimeError(f"tests.suite_budget {' '.join(args)} failed: {done.stdout}{done.stderr}")
        return done.stdout

    def budget_raised(self, tree: Path) -> list[str]:
        """What ``tree``'s budget raises over the base's (a budget only lowers; a wider band is the owner's call)."""
        if not (tree / BUDGET).exists():
            return ["deletes it"]
        (base := self.logs / "budget-base.json").write_text(
            git(self.repo, "show", f"{self.state['base']}:{BUDGET}"), encoding="utf-8")
        return json.loads(self.budget_tool("raised", str(base), str(tree / BUDGET)))

    def assemble(self, tree: Path, tag: str) -> bool:
        """Build ``tree``'s core; rerun the generators of its failing `generated` checks (`regen.py --stale`) and
        commit what they wrote as the runner's commit; whether there is one. Refused when a check still fails."""
        self.core(tree, tag)
        check = finished(self.parallel({tag: (tree, None)}, "generated"), [tag], "generated")[tag]
        if not (stale := sorted(set(check["failed"]) - self.excepted())):
            return False
        log = self.logs / f"regen-{tag}.log"
        outputs = self.python(tree, "tools/regen.py", "--outputs", *stale)
        if outputs.returncode or self.python(tree, "tools/regen.py", "--stale", *stale, log=log).returncode:
            raise Refused(f"regen failed: {outputs.stdout}{outputs.stderr} (see {log})")
        git(tree, "add", "--all", "--", *outputs.stdout.split())
        if stray := git(tree, "diff", "--name-only") + git(tree, "ls-files", "--others", "--exclude-standard"):
            raise Refused(f"regen wrote outside its generators' outputs: {' '.join(stray.split())}")
        if generated := bool(git(tree, "diff", "--cached", "--name-only")):
            self.core(tree, f"{tag}-rebuild")
            git(tree, "commit", "-m", f"Train {self.n}: generated files")
        again = finished(self.parallel({tag: (tree, None)}, "generated-again"), [tag], "generated-again")[tag]
        if still := sorted(set(again["failed"]) - self.excepted()):
            raise Refused(f"generated files stale after regen: {', '.join(still)} "
                          f"(see {self.logs / f'generated-again-{tag}.log'})")
        return generated

    # runs

    def pytest(self, tree: Path, args: list[str], log: Path, env: dict | None = None) -> subprocess.Popen:
        with log.open("a", encoding="utf-8") as out:
            return subprocess.Popen(
                [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--dist", "loadfile",
                 "--continue-on-collection-errors", f"--basetemp={self.dir / ('basetemp-' + log.stem)}", *args],
                cwd=tree, env=self.env(tree) | (env or {}), text=True, stdout=out,
                stderr=subprocess.STDOUT)

    def summary(self, verdicts: Path, tree: Path) -> dict:
        """Master's reading of ``verdicts`` (the runner's copy of `tests/verdicts.py`, not the train's)."""
        runner = self.state["runner"]
        done = run([sys.executable, "-m", "tests.verdicts", "summary", str(verdicts), str(tree)], Path(runner),
                   {**os.environ, "PYTHONPATH": runner})
        if done.returncode:
            raise RuntimeError(f"tests.verdicts summary {verdicts} failed: {done.stdout}{done.stderr}")
        return json.loads(done.stdout)

    def parallel(self, runs: dict[str, tuple[Path, list[str] | None]], tag: str,
                 cohorts: list[tuple[int, list[str]]] | None = None, *,
                 private_cache: bool = False) -> dict[str, dict | None]:
        """Run node ids (None: the generated checks) in (width, labels) cohorts, default each run alone at an equal
        width: at most `workers` pytest workers at once, the rest queued. A cohort starts whole, unless wider than
        that (its sessions then queue singly). No reservation: a deferred wide cohort waits while narrower ones
        backfill. Every session's intra-op threads are capped at cores // `workers`; multi-session runs split memory
        by width and set TE_BOX_WORKERS. Logs: logs/<tag>-<label>.{log,jsonl}. Return each session's summary or None
        if unfinished."""
        slots = self.state["workers"]
        if cohorts is None:
            cohorts = [(max(1, slots // len(runs)), [label]) for label in runs]
        cohorts = [(width, group) for width, labels in cohorts
                   for group in ([labels] if width * len(labels) <= slots else [[label] for label in labels])]
        widths = {label: width for width, labels in cohorts for label in labels}
        # in the session's environment: the conftest caps xdist workers only, after pytest's plugins are imported
        memory, env = None, dict.fromkeys(THREADS, str(max(1, child_process.cores() // slots)))
        if len(runs) > 1:
            memory = self.budget() / min(sum(widths.values()), slots)
            env |= {"TE_LEAN_LOCK": str(HOME / "lean.lock"), "TE_BOX_WORKERS": str(slots)}
        jobs, results = {}, {}
        for label, (tree, nodes) in runs.items():
            verdicts, log = self.logs / f"{tag}-{label}.jsonl", self.logs / f"{tag}-{label}.log"
            verdicts.unlink(missing_ok=True)
            log.unlink(missing_ok=True)
            files = sorted({node.split("::")[0] for node in nodes or () if (tree / node.split("::")[0]).exists()})
            if nodes is None:
                selection = ["-m", "generated", "tests"]
            elif not files:
                results[label] = {"failed": [], "passed": []}       # none of their files is there
                continue
            elif all("::" not in node for node in nodes):
                selection = files       # whole files
            else:
                listed = self.logs / f"{tag}-{label}.nodes"
                listed.write_text("\n".join(nodes) + "\n", encoding="utf-8")
                selection = [f"--nodes-from={listed}", *files]
            share = ["-n", str(widths[label])] + ([f"--memory-budget={memory * widths[label]:.1f}"] if memory else [])
            extra = env.copy()
            if private_cache:
                cache = self.dir / "cache" / tag / label
                if cache.exists():
                    shutil.rmtree(cache)
                extra["DISK_CACHE_ROOT"] = str(cache)
            jobs[label] = (tree, [*share, f"--verdicts={verdicts}", *selection], log, extra)

        waiting = [[label for label in labels if label in jobs] for _, labels in cohorts]
        running, ended = {}, {}
        while waiting or running:
            free = slots - sum(widths[label] for label in running)
            deferred = []
            for group in waiting:
                needed = sum(widths[label] for label in group)
                if running and needed > free:
                    deferred.append(group)
                    continue
                for label in group:
                    running[label] = self.pytest(*jobs[label])
                free -= needed
            waiting = deferred
            if running:
                time.sleep(0.2)
            for label, process in list(running.items()):
                if (code := process.poll()) is not None:
                    del running[label]
                    ended[label] = code
        for label, code in ended.items():
            verdicts = self.logs / f"{tag}-{label}.jsonl"
            summary = self.summary(verdicts, runs[label][0]) if code in (0, 1, 5) and verdicts.exists() else None
            results[label] = summary if summary and summary["missing"] == 0 and summary["segments"] else None
        return results

    def budget(self) -> float:
        """The suite's default `--memory-budget` here (the runner's `tests.schedule`: the cgroup cap counts)."""
        code = "from tests import schedule; print(schedule.memory_gib() - schedule.MARGIN_GIB)"
        done = run([sys.executable, "-c", code], Path(self.state["runner"]),
                   {**os.environ, "PYTHONPATH": self.state["runner"]})
        if done.returncode:
            raise RuntimeError(f"the memory budget: {done.stderr.strip()}")
        return float(done.stdout)

    def master_checkout(self) -> Path:
        tree = self.trees / "master"
        if not tree.exists() or git(tree, "rev-parse", "HEAD") != self.state["base"]:
            self.checkout(tree, self.state["base"])
        return tree

    def master_tree(self) -> Path:
        tree = self.master_checkout()
        self.core(tree, "master")       # (a build cut short is finished)
        return tree

    # master's failures

    def baseline(self) -> set[str]:
        """The nodes failing twice on the base (~/train/baselines/<sha>.json), excepted by every train on it."""
        path = BASELINES / f"{self.state['base']}.json"
        return set(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else set()

    def on_master(self, failed: set[str], nodes: list[str], tag: str) -> None:
        """``failed`` were seen failing on master once: never blamed on this train's branches (reported); rerun there
        on ``nodes``, those failing again join the base's baseline."""
        if not failed:
            return
        self.state["masters"] = sorted({*self.state.get("masters", []), *failed})
        again = finished(self.parallel({"master": (self.master_tree(), nodes)}, f"{tag}-again"), ["master"],
                         f"{tag}-again")["master"]
        if twice := failed & set(again["failed"]):
            BASELINES.mkdir(parents=True, exist_ok=True)
            temp = BASELINES / f"{self.state['base']}.json.tmp"
            temp.write_text(json.dumps(sorted(self.baseline() | twice)), encoding="utf-8")
            os.replace(temp, BASELINES / f"{self.state['base']}.json")

    def excepted(self) -> set[str]:
        """The failures a train may have: master's `tests/known_reds.txt`, baseline and failures seen in this train
        (none: a baseline's)."""
        if self.state["baseline"]:
            return set()
        excepted = known_reds_at(self.repo, self.state["base"]) | self.baseline() | set(self.state.get("masters", []))
        return excepted - self.red()

    def red(self) -> set[str]:
        """The nodes the base's post-merge run failed twice: a train on it runs the whole suite and must pass them."""
        path = REDS / self.state["base"]
        return set(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else set()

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
                                           *self.selected()], log).wait()
            ended = code in (0, 1) or code == 5 and bool(resume)
            summary = self.summary(self.verdicts, self.tree) if self.verdicts.exists() else \
                {"verdicts": 0, "missing": None}
            if ended and summary["missing"] == 0 and summary["segments"]:
                if not summary["whole"] and self.selected() == ["tests"]:
                    raise Refused(f"the run left test files uncollected: see {log}")
                break
            stalls = stalls + 1 if summary["verdicts"] == seen else 0
            seen = summary["verdicts"]
            if stalls >= STALLS:
                raise Refused(f"the run does not finish ({summary['missing']} units without a verdict): see {log}")
        if summary["tree"] != git(self.tree, "rev-parse", "HEAD^{tree}"):
            raise Refused(f"tree mismatch: the verdicts are of tree {summary['tree']}")
        return summary

    def selected(self) -> list[str]:
        """The pre-merge selection of the built tree (`tools/premerge.py`; a baseline: the whole suite), made once per
        built tree: its pytest arguments."""
        if self.state["baseline"]:
            return ["tests"]
        if self.state.get("selection", {}).get("built") != self.state["built"]:
            data, why = premerge.latest(self.repo, self.state["base"])
            if red := self.red():
                data, why = None, f"master is red after its post-merge run ({len(red)} nodes)"
            chosen = premerge.select(self.tree, data, "HEAD", why)
            self.state["selection"] = {"built": self.state["built"], "full": chosen.full,
                                       "args": ["tests"] if chosen.full else chosen.args(), "why": chosen.why}
            say(self.n, f"pre-merge: the whole suite ({chosen.full})" if chosen.full else
                f"pre-merge: {len(chosen.args())} files and units selected")
            self.save()
        return self.state["selection"]["args"]

    def verify(self) -> None:
        if "dropping" in self.state:
            self.rebuild()      # a drop cut short
        self.as_built()
        while True:
            summary = self.suite()
            self.state["wall"] = summary["wall"]
            failed = set(summary["failed"])
            if still := sorted(failed & self.red()):
                raise Refused(f"master's post-merge reds still fail: {', '.join(still)}")
            judged = self.judge(summary, sorted(failed - self.excepted()))
            reds = known_reds_at(self.repo, self.state["base"]) if not self.state["baseline"] else set()
            logs = [str(self.logs / f"verify-{k}.log") for k in range(1, self.state["segments"] + 1)]
            rerun = str(self.logs / f"blame-{self.state.get('round', 1)}-train.log")
            self.state["flaky"] = self.state.get("flaky", []) + [[node, *logs, rerun] for node in judged["flaky"]]
            self.state["verified"] = {
                "tree": summary["tree"], "failed": sorted(failed), "red": judged["red"],
                "cleared": sorted(reds & set(summary["passed"])),
                "masters": sorted(failed & (self.excepted() - reds)) if not self.state["baseline"] else [],
                "listed": sorted(known_reds(self.tree / KNOWN_REDS) - reds), "logs": logs}
            if not (drop := judged["drop"] or self.unrowed(summary)):
                return
            self.state["dropping"] = drop
            self.save()
            self.rebuild()

    def unrowed(self, summary: dict) -> dict:
        """The branches adding a unit the land can write no time or memory row for (`schedule.update_tables`), which
        `tables_hold` would refuse: each whose tree alone collects it (master does not); for a unit none does, the one
        ending the shortest prefix of the train that does."""
        if self.state["baseline"]:
            return {}
        rowless = set()
        for table, key, without in zip(MEASURED, ("seconds", "units"), ("unsettled", "unmeasured")):
            rows = json.loads(git(self.repo, "show", f"{self.state['base']}:{table}"))[key]
            rowless |= set(summary[without]) - rows.keys()
        if not rowless:
            return {}

        def collected(tree: Path) -> set[str]:
            """The units ``tree`` collects of the rowless units' files, and those files."""
            files = sorted({path for path in map(premerge.schedule.file_of, rowless) if (tree / path).exists()})
            if not files:
                return set()
            done = self.python(tree, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                               "--continue-on-collection-errors", *files)
            nodes = [line for line in done.stdout.splitlines() if line.startswith("tests/") and "::" in line]
            if done.returncode not in (0, 1, 5):
                raise RuntimeError(f"collecting in {tree.name} failed: {done.stdout}{done.stderr}")
            return {*map(premerge.schedule.unit_of, nodes), *map(premerge.schedule.file_of, nodes)}

        new = rowless - collected(self.master_tree())
        found = {branch: new & collected(Path(self.state["alone"][branch][0])) for branch, _ in self.state["train"]}
        if rest := new - set().union(*found.values()):
            log = self.logs / f"verify-{self.state['segments']}.log"

            def collecting(trees: dict[str, Path], of: set[str], name: str) -> dict:
                return {label: (of & collected(tree), log) for label, tree in trees.items()}

            branch, _ = self.bisect(sorted(rest), collecting, log)
            found[branch] |= rest
        return {branch: f"adds units the land can write no row for (failed, not run, Lean skipped or no peak reading): "
                        f"{', '.join(sorted(units))}" for branch, units in found.items() if units}

    def judge(self, summary: dict, nodes: list[str]) -> dict:
        """Rerun ``nodes`` (failures not excepted) on the train tree, then on master, then on each branch alone on
        master: the flaky ones (a pass on the train), the red ones (a baseline's), the branches to drop. A node master
        fails is never blamed on a branch (`on_master`). Branches rerun `workers` at a time, each wave only the nodes no
        earlier one reproduced (a branch not rerun on a node it also breaks fails the next round).

        A rerun selects the failing node ids only (a fixture or collection error is one: a bare file id selects its
        file). Alone, a node may miss what its unit sets up or leaves behind, so: one passing alone on the train reruns
        there with its unit, and only if it fails so is its unit its context; one failing alone elsewhere counts only
        if it fails with its unit too."""
        judged = {"flaky": [], "red": [], "drop": {}}
        if not nodes:
            return judged
        tag, ordered = f"blame-{self.state.get('round', 1)}", set()

        def with_units(of: set[str]) -> set[str]:
            return of | {node for unit in summary["units"].values() if set(unit) & of for node in unit}

        def rerun(runs: dict[str, tuple[Path, set[str]]], name: str) -> dict:
            say(self.n, f"rerunning on {', '.join(runs)} (logs {self.logs / name}-*)")
            listed = {label: (tree, sorted(context)) for label, (tree, context) in runs.items()}
            results, excepted = finished(self.parallel(listed, name), runs, name), self.excepted()
            for result in results.values():
                failed, passed = set(result["failed"]), set(result["passed"])
                # a bare file id (a collection error) passes if its file ran with no failure but excepted ones
                passed |= {premerge.schedule.file_of(node) for node in passed | failed & excepted}
                passed -= failed | {premerge.schedule.file_of(node) for node in failed - excepted}
                result.update(failed=failed, passed=passed)
            return results

        def failing(trees: dict[str, Path], of: set[str], name: str) -> dict[str, tuple[set[str], Path]]:
            """The nodes of ``of`` each tree fails, and the log showing it."""
            context = of - ordered | with_units(of & ordered)
            first = rerun({label: (tree, context) for label, tree in trees.items()}, name)
            doubted = {label: first[label]["failed"] & (of - ordered) for label in trees}
            again = {label: (trees[label], with_units(found)) for label, found in doubted.items() if found}
            second = rerun(again, f"{name}-unit") if again else {}
            found = {}
            for label in trees:
                confirmed = doubted[label] & second[label]["failed"] if label in second else set()
                log = self.logs / f"{name}{'-unit' if confirmed else ''}-{label}.log"
                found[label] = confirmed | first[label]["failed"] & of & ordered, log
            return found

        def on_train(context: set[str], name: str) -> dict:
            result = rerun({"train": (self.tree, context)}, name)["train"]
            if unrun := sorted(set(nodes) & context - result["passed"] - result["failed"]):
                raise Refused(f"the rerun did not run {', '.join(unrun)}: see {self.logs / f'{name}-train.log'}")
            return result

        passed = set(nodes) & on_train(set(nodes), tag)["passed"]
        if passed:
            ordered |= passed & on_train(with_units(passed), f"{tag}-unit")["failed"]
        judged["flaky"] = sorted(passed - ordered)
        rest = set(nodes) - set(judged["flaky"])
        if self.state["baseline"]:
            judged["red"] = sorted(rest)
            return judged
        if not rest:
            return judged
        masters = failing({"master": self.master_tree()}, rest, tag)["master"][0]
        self.on_master(masters, sorted(with_units(masters)), tag)
        rest -= masters
        alone = [(branch, Path(self.state["alone"][branch][0])) for branch, _ in self.state["train"]]
        unattributed, slots = set(rest), self.state["workers"]
        while unattributed and alone:
            wave, alone = alone[:slots], alone[slots:]
            found, reproduced = failing({tree.name: tree for _, tree in wave}, unattributed, tag), set()
            for branch, tree in wave:
                mine, log = found[tree.name]
                if mine := unattributed & mine:
                    reproduced |= mine
                    judged["drop"][branch] = f"fails alone on master: {', '.join(sorted(mine))} (see {log})"
            unattributed -= reproduced
        if rest and not judged["drop"]:     # (with a drop, the next round shows what remains)
            log = self.logs / f"{tag}{'-unit' if rest & ordered else ''}-train.log"
            branch, log = self.bisect(sorted(rest), failing, log)
            judged["drop"][branch] = f"first fails {', '.join(sorted(rest))} in the train up to it (see {log})"
        return judged

    def bisect(self, nodes: list[str], failing, log: Path) -> tuple[str, Path]:
        """The branch ending the shortest prefix of the train that fails one of ``nodes`` (`judge`'s ``failing``; the
        whole train does, ``log``), and the log showing it."""
        train = [branch for branch, _ in self.state["train"]]
        low, high = 1, len(train)
        while low < high:
            middle = (low + high) // 2
            tag, tree = f"bisect-{self.state.get('round', 1)}-{middle}", self.trees / "prefix"
            say(self.n, f"bisecting: the train up to {train[middle - 1]}")
            self.compose(tree, train[:middle])
            self.assemble(tree, tag)
            found, shown = failing({"prefix": tree}, set(nodes), tag)["prefix"]
            if found:
                high, log = middle, shown
            else:
                low = middle + 1
        return train[high - 1], log

    def rebuild(self, round_: bool = True) -> None:
        """Drop ``state["dropping"]``, rebuild and regenerate the train; the next round (``round_``) runs the whole
        suite."""
        dropping = self.state["dropping"]
        self.state["skipped"].update(dropping)
        say(self.n, f"dropping {', '.join(dropping)}")
        self.state["train"] = self.compose(self.tree, [branch for branch, _ in self.state["train"]
                                                       if branch not in dropping])
        if not self.state["train"]:
            raise Refused("every branch dropped")
        self.state["generated"] = self.assemble(self.tree, f"round-{self.state.get('round', 1) + round_}")
        self.state["built"] = git(self.tree, "rev-parse", "HEAD")
        self.state["round"] = self.state.get("round", 1) + round_
        self.verdicts.unlink(missing_ok=True)
        del self.state["dropping"]
        self.save()

    # land

    def land(self) -> None:
        head = git(self.tree, "rev-parse", "HEAD")
        if not self.state.get("final") and head != self.state["built"] and self.tables_only(head):
            self.state["final"] = head      # committed, then killed before the state was saved
        master = self.master()
        if final := self.state.get("final"):
            if run(["git", "merge-base", "--is-ancestor", final, master], self.repo).returncode == 0:
                return      # pushed, then killed before the state was saved
            if master != self.state["base"]:
                del self.state["final"]     # moved since: re-squashed below
                final = None
        if not final:
            self.follow()
            tracked = git(self.tree, "ls-files", "--", *TABLES).split()
            if tracked:
                git(self.tree, "checkout", "HEAD", "--", *tracked)     # a tables step cut short
            self.as_built()
            verified = self.state["verified"]
            if git(self.tree, "rev-parse", "HEAD^{tree}") != verified["tree"]:
                raise Refused("tree mismatch: the built tree is not the verified one")
            self.write_tables()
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
        self.tables_hold()
        pushed = run(["git", "push", REMOTE, f"{final}:refs/heads/master"], self.tree)
        if pushed.returncode:      # a restart re-squashes onto a master that moved
            raise RuntimeError(f"push refused: {pushed.stderr.strip()}")
        say(self.n, f"pushed {final[:10]} to {REMOTE}/master")

    def write_tables(self) -> None:
        """Overlay landing branches' paired differences, then verification rows, on the base's tables."""
        base = TABLES_HOME / self.state["base"]
        for table in MEASURED[:2]:
            if (measured := base / Path(table).name).exists():
                shutil.copy(measured, self.tree / table)
        tables = [("suite_budget", "adjust", files, master) for files, master in self.cost_inputs()]
        tables.append(("verdicts", "tables", str(self.verdicts)))
        if (budget := base / Path(BUDGET).name).exists():
            tables.append(("suite_budget", "lower", str(budget)))
        for module, *args in tables:
            done = self.python(self.tree, "-m", f"tests.{module}", *args, log=self.logs / "tables.log")
            if done.returncode:
                raise RuntimeError(f"tests.{module} {args[0]} failed: see {self.logs / 'tables.log'}")

    def follow(self) -> None:
        """Re-squash the verified train onto a master that moved (a conflict refuses); rerun the test files either
        side changed and the derivation golden's check when their changes share a file, else nothing (land.py's
        rule). The re-squashed tree counts as verified only once that rerun passed (``pending``: a restart reruns)."""
        while (master := self.master()) != self.state["base"] or "pending" in self.state:
            if master != self.state["base"]:
                moves = self.state["moves"] = self.state.get("moves", 0) + 1
                if moves > MOVES:
                    raise Refused(f"moved master: {REMOTE}/master moved {MOVES} times")
                old, branches = self.state["base"], [branch for branch, _ in self.state["train"]]
                ours = set(git(self.tree, "diff", "--name-only", old, self.state["train"][-1][1]).split())
                theirs = set(git(self.repo, "diff", "--name-only", old, master).split())
                say(self.n, f"master moved to {master[:10]}: re-squashing the train onto it")
                self.state["base"] = master
                self.state.pop("masters", None)     # seen failing on the old base
                self.state["train"] = self.compose(self.tree, branches)
                if [branch for branch, _ in self.state["train"]] != branches:
                    missing = set(branches) - set(dict(self.state["train"]))
                    raise Refused(f"moved master: {', '.join(missing)} conflicts")
                self.state["generated"] = self.assemble(self.tree, f"moved-{moves}")
                self.state["built"] = git(self.tree, "rev-parse", "HEAD")
                self.state["pending"] = sorted({path for path in ours | theirs if re.fullmatch(
                    r"tests/test_\w+\.py", path)} | {BEHAVIOUR}) if ours & theirs else []
                self.save()
            self.as_built()
            tag = f"moved-{self.state['moves']}"
            result = finished(self.parallel({"train": (self.tree, self.state["pending"])}, tag), ["train"], tag)
            if failed := sorted(set(result["train"]["failed"]) - self.excepted()):
                raise Refused(f"moved master: the re-squashed train fails {', '.join(failed)} (see "
                              f"{self.logs / f'{tag}-train.log'})")
            self.state["verified"]["tree"] = git(self.tree, "rev-parse", "HEAD^{tree}")
            del self.state["pending"]
            self.save()

    def postmerge(self) -> None:
        """The whole suite on the pushed master: a normal run giving its tables (``TABLES_HOME``/<sha>, committed by
        the next train), or when `premerge.due`, a map-mode run (`tests/map_mode.py`) giving the next trains' map
        (`premerge.store`). A failure that fails again rerun with its unit outside map mode and is not excepted marks
        the commit red (``REDS``/<sha>: the nodes); one passing there is flaky or fails only under map mode. A unit
        failing in a map's run, excepted or not, or without a record (its worker crashed: a restart resumes the run
        across sessions) is always selected."""
        sha, out = self.state["final"], self.dir / "postmerge"
        verdicts, log = out / "verdicts.jsonl", self.logs / "postmerge.log"
        resume = verdicts.exists()
        self.checkout(self.tree, sha)
        if not resume:
            shutil.rmtree(out, ignore_errors=True)
            (out / "reads").mkdir(parents=True)
            self.state["mapping"] = premerge.due(self.tree, sha)
            self.save()
        mapping = self.state["mapping"]
        self.core(self.tree, "postmerge")    # the clean checkout removed the built core
        RUNNING.mkdir(parents=True, exist_ok=True)
        (RUNNING / sha).touch()
        env = {**self.env(self.tree), **({"TE_COVERAGE_MAP": str(out / "reads")} if mapping else {})}
        say(self.n, f"post-merge: the whole suite on {sha[:10]}{f' in map mode ({mapping})' if mapping else ''} "
                    f"(log {log})")
        with log.open("a", encoding="utf-8") as stream:
            code = subprocess.run(
                [sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
                 *(["-p", "tests.map_mode"] if mapping else []), "--dist", "loadfile", "-n", str(self.state["workers"]),
                 f"--basetemp={self.dir / 'basetemp-postmerge'}", f"--verdicts={verdicts}",
                 *([f"--resume-from={verdicts}"] if resume else []), "tests"],
                cwd=self.tree, env=env, text=True, stdout=stream, stderr=subprocess.STDOUT).returncode
        summary = self.summary(verdicts, self.tree) if verdicts.exists() else None
        if code not in (0, 1) or summary is None or summary["missing"] or not summary["whole"]:
            raise RuntimeError(f"the post-merge run did not finish (exit {code}): see {log}")    # a restart resumes
        excepted = self.excepted() | known_reds_at(self.repo, sha)
        if failed := sorted(set(summary["failed"]) - excepted):
            units = sorted({node for unit in summary["units"].values() if set(unit) & set(failed) for node in unit})
            again = finished(self.parallel({"postmerge": (self.tree, units)}, "postmerge-again"), ["postmerge"],
                             "postmerge-again")["postmerge"]
            passed = sorted(set(failed) - set(again["failed"]))
            if mapping:
                self.state["map_only"] = passed
            else:
                self.state["flaky"] = self.state.get("flaky", []) + [[node, str(log)] for node in passed]
            if red := sorted(set(failed) & set(again["failed"])):
                REDS.mkdir(parents=True, exist_ok=True)
                (REDS / sha).write_text(json.dumps(red), encoding="utf-8")
                self.state["postmerge"] = f"red ({', '.join(red)}; see {log})"
                say(self.n, f"post-merge: master {sha[:10]} is red: the next train runs the whole suite and must pass "
                            f"{', '.join(red)}")
        if mapping:      # a failing unit's record stops where it failed
            unmapped = {premerge.schedule.unit_of(node) for node in summary["failed"]} | {
                unit for unit, nodes in summary["units"].items() if set(nodes) & set(summary["failed"])}
            premerge.store(premerge.build(out / "reads", sha, unmapped, set(summary["units"])))
        self.tables(None if mapping else verdicts, sha)
        self.state.setdefault("postmerge", f"green ({'mapped' if mapping else 'tables'})")
        (RUNNING / sha).unlink(missing_ok=True)

    def tables(self, verdicts: Path | None, sha: str) -> None:
        """A normal post-merge run's tables (``TABLES_HOME``/<sha>), the suite budget ratcheted down to them; master's
        tables (with a map-mode run's ``verdicts`` None: as committed) over the budget mark it over (``OVER``/<sha>)."""
        if verdicts is not None:
            done = self.python(self.tree, "-m", "tests.verdicts", "tables", str(verdicts), log=self.logs / "tables.log")
            if done.returncode:
                git(self.tree, "checkout", "HEAD", "--", *MEASURED)
                return
            ratchet = self.python(self.tree, "-m", "tests.suite_budget", "ratchet", log=self.logs / "ratchet.log")
            if ratchet.returncode:
                raise RuntimeError(f"tests.suite_budget ratchet failed: see {self.logs / 'ratchet.log'}")
        check = self.python(self.tree, "-m", "tests.suite_budget", "check")
        if check.returncode not in (0, OVER_EXIT):
            raise RuntimeError(f"tests.suite_budget check failed: {check.stdout}{check.stderr}")
        if check.returncode == OVER_EXIT:       # slower through code unchanged tests run: master's, not a train's
            OVER.mkdir(parents=True, exist_ok=True)
            (OVER / sha).write_text(check.stdout + check.stderr, encoding="utf-8")
            self.state["over"] = (check.stdout + check.stderr).strip()
        if verdicts is not None:
            (TABLES_HOME / sha).mkdir(parents=True, exist_ok=True)
            for table in MEASURED:
                shutil.copy(self.tree / table, TABLES_HOME / sha / Path(table).name)
            git(self.tree, "checkout", "HEAD", "--", *MEASURED)

    def tables_hold(self) -> None:
        """The tests reading the tables (`schedule.FILE_TIMES`, `FILE_MEMORY`), written after verification, pass on
        the final commit, master's failures excepted (a gate red on master blocks once it leaves its known reds; the
        budget's, when master is over budget already: ``OVER``)."""
        readers = run(["git", "grep", "-lE", r"\bFILE_(TIMES|MEMORY)\b", "--", "tests/test_*.py"], self.tree)
        result = finished(self.parallel({"final": (self.tree, readers.stdout.split())}, "tables"), ["final"],
                          "tables")["final"]
        excepted = self.excepted() | ({BUDGET_GATE} if (OVER / self.state["base"]).exists() else set())
        if failed := sorted(set(result["failed"]) - excepted):
            raise Refused(f"the run's tables fail {', '.join(failed)}: see {self.logs / 'tables-final.log'}")

    def tables_only(self, commit: str) -> bool:
        """``commit`` is built (no table changed) or the runner's commit on it: its parent is built's (an amend of the
        generated commit) or built, and it changes nothing but the tables."""
        if commit == self.state["built"]:
            return True
        parents = (self.state["built"], git(self.tree, "rev-parse", f"{self.state['built']}~1"))
        return git(self.tree, "rev-parse", f"{commit}~1") in parents[:1 + self.state["generated"]] and \
            set(git(self.tree, "diff", "--name-only", self.state["built"], commit).split()) <= set(TABLES)

    def reds(self) -> None:
        """A baseline's list and master's baseline: the failures that failed again (flaky ones reported)."""
        verified = self.state["verified"]
        BASELINES.mkdir(parents=True, exist_ok=True)
        (BASELINES / f"{self.state['base']}.json").write_text(json.dumps(verified["red"]), encoding="utf-8")
        written = self.dir / "known_reds.txt"
        written.write_text(HEADER + "".join(f"{node}\n" for node in verified["red"]), encoding="utf-8")
        say(self.n, f"wrote {written}: commit it as {KNOWN_REDS} through a reviewed PR")

    def report(self) -> str:
        state, verified = self.state, self.state.get("verified", {})
        parts = [f"train {self.n} {datetime.datetime.now(datetime.UTC):%Y-%m-%d %H:%M}Z base {state['base'][:10]}"]
        if state.get("postmerge"):
            parts.append(f"post-merge {state['postmerge']}")
        if state.get("over"):
            parts.append(f"master over the suite budget ({state['over']}): fix or revert before the next train")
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
        parts += [f"flaky {node} ({', '.join(logs)})" for node, *logs in state.get("flaky", [])]
        parts += [f"flaky or fails only under map mode (always selected) {node}" for node in state.get("map_only", [])]
        if state.get("round", 1) > 1:
            parts.append(f"{state['round']} rounds")
        parts += [f"cost {branch} {cost}" if isinstance(cost, str) else
                  f"cost {branch} {cost['delta']:+.1f} worker-s (band {cost['band']:.1f})"
                  for branch, cost in state.get("costs", {}).items()]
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
            if self.state["phase"] in ("done", "refused") or phase == "land":       # landed, then ended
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


def plan(sides: dict[str, tuple[list[str], list[str]]], rows: dict, workers: int) -> list[tuple[int, dict, list[str]]]:
    """Group (branch files, master files) into cohorts, heaviest side first: at most workers - 1 branches per
    mirror (one on a single worker). Width is ceil(heaviest member's weight × workers / total), capped by
    workers // members and the largest member's unit count. A file without rows weighs the median file and
    imposes no unit cap."""
    files = {}
    for unit, (seconds, _) in rows.items():
        path = premerge.schedule.file_of(unit)
        weight, units = files.get(path, (0, 0))
        files[path] = (weight + round(10 * seconds), units + 1)     # integer deciseconds
    median = sorted(weight for weight, _ in files.values())[len(files) // 2] if files else 10
    unknown = (median, workers)  # no width can exceed the worker count

    groups = {}
    for branch, (alone, master) in sides.items():
        if alone:
            groups.setdefault(tuple(sorted(master)), {})[branch] = alone
    estimates, total = [], 0
    for master, branches in groups.items():
        limit = max(1, workers - 1) if master else 1
        names = list(branches)
        for start in range(0, len(names), limit):
            batch = {b: branches[b] for b in names[start:start + limit]}
            members = list(batch.values())
            if master:
                members.append(master)
            heaviest = units = 0
            for paths in members:
                weights, counts = zip(*(files.get(path, unknown) for path in paths))
                weight = sum(weights)
                total += weight
                heaviest = max(heaviest, weight)
                units = max(units, sum(counts))
            cap = min(workers // len(members), units)
            estimates.append((heaviest, cap, batch, list(master)))

    cohorts = []
    for weight, cap, batch, master in sorted(estimates, key=lambda e: -e[0]):
        width = (weight * workers + total - 1) // total if total else 1
        cohorts.append((max(1, min(cap, width)), batch, master))
    return cohorts


def finished(results: dict, labels, tag: str) -> dict:
    """``results``, refused when a run of ``labels`` did not finish (no verdict is read from a crash)."""
    if unfinished := [label for label in labels if results[label] is None]:
        raise Refused(f"{', '.join(unfinished)} did not finish: see logs/{tag}-*.log")
    return results


def ids(text: str) -> set[str]:
    return {line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")}


def known_reds(path: Path) -> set[str]:
    return ids(path.read_text(encoding="utf-8")) if path.exists() else set()


def known_reds_at(repo: Path, commit: str) -> set[str]:
    shown = run(["git", "show", f"{commit}:{KNOWN_REDS}"], repo)
    return ids(shown.stdout) if shown.returncode == 0 else set()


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
              if "\n" not in value and ENV.fullmatch(name)}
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
    if (RUNNING / base).exists():
        sys.exit(f"train: the post-merge run of master {base[:10]} has not finished")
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
        if args.workers < 1:
            parser.error("--workers must be at least 1")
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
