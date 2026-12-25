"""The merge train, resumable: `python tools/train.py start N BRANCH [BRANCH ...]` pins origin/master and the branch
tips, checks master's copy of this file out under ~/train/N/runner (``TRAIN_HOME`` moves ~/train) and starts it as an
enabled systemd unit (`--foreground`: in this shell), which runs `run N` through the phases, the state in
~/train/N/state.json, so a restarted box continues where it stopped:

- build: squash each branch onto the base in order (one without its review's success at its head, `tools/verdict.py`,
  a conflicting one or one adding nothing is skipped), build the core, run `tools/regen.py` and commit what it
  rewrote as the runner's commit.
- verify: the whole suite on the train tree, checkpointed (`tests/verdicts.py`: a killed run resumes from its
  verdicts). Failures listed in the tree's `tests/known_reds.txt` are excepted; the others rerun once at `-n 4`, and a
  pass there is reported flaky with both logs; a failure again is red.
- land: write the tables from the run (`file_times.json` with the measured wall time on the reference box,
  `file_memory.json`, `file_reads.json`) and drop the known reds that passed, into the runner's commit; push one squash
  commit per branch and that commit, never forced.

Refusals (the train stops, nothing pushed): no branch squashed, a core or regen failure, stale base (master moved
before verification ended), a run that does not finish, red, tree mismatch (the train tree, its verdicts or the
runner's commit differ from what was verified), moved master. Never resolves a conflict, edits hand-written code or
decides a finding. `start N --baseline` runs the suite on master alone and writes ~/train/N/known_reds.txt (its
failures that failed again) for a reviewed PR: the only way ids enter the list. Each train ends in one line in
~/train/N/report.txt. Heavy: a sandbox or cloud box, never the Windows PC."""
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
KNOWN_REDS = "tests/known_reds.txt"
# what the runner's commit may add after verification: data the run measured, read by no shipped rule
TABLES = ("tests/file_times.json", "tests/file_memory.json", "tests/file_reads.json", KNOWN_REDS)
# build state that survives a checkout: Lake rebuilds on content hashes
KEEP = ["formal/.lake", "formal/core/.lake", "formal/core/lake-manifest.json"]
TRAILER = re.compile(r"^(Co-Authored-By|Claude-Session|Signed-off-by):.*$", re.M | re.I)
PHASES = ("build", "verify", "land")
STALLS = 2      # segments in a row that add no verdict before the run counts as not finishing
REFUSED = 2     # the exit code of a refusal, which is final: the unit does not restart on it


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


class Train:
    def __init__(self, n: int):
        self.n, self.dir = n, HOME / str(n)
        self.state_file = self.dir / "state.json"
        self.state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.repo, self.tree, self.logs = Path(self.state["repo"]), self.dir / "tree", self.dir / "logs"
        self.verdicts = self.dir / "verdicts.jsonl"

    def save(self) -> None:
        temp = self.state_file.with_suffix(".tmp")
        temp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
        os.replace(temp, self.state_file)

    def env(self) -> dict:
        path = os.pathsep.join(filter(None, [str(self.tree), os.environ.get("PYTHONPATH")]))
        return {**os.environ, "PYTHONPATH": path, "DISK_CACHE_ROOT": str(self.dir / "cache")}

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

    def python(self, *args: str, log: Path | None = None) -> subprocess.CompletedProcess:
        return run([sys.executable, *args], self.tree, self.env(), log)

    # build

    def build(self) -> None:
        self.unmoved("stale base")
        if not self.tree.exists():
            git(self.repo, "worktree", "add", "--detach", str(self.tree), self.state["base"])
        git(self.tree, "checkout", "--detach", "--force", self.state["base"])
        git(self.tree, "clean", "-fdx", *(arg for path in KEEP for arg in ("-e", path)))
        self.logs.mkdir(exist_ok=True)
        train, skipped = [], {}
        for branch, tip in self.state["tips"].items():
            if unreviewed := verdict.missing(self.repo, self.state["base"], tip):
                skipped[branch] = f"no {' or '.join(unreviewed)} success at {tip[:10]}"
                continue
            squash = run(["git", "merge", "--squash", tip], self.tree)
            if squash.returncode:
                paths = git(self.tree, "diff", "--name-only", "--diff-filter=U").split()
                skipped[branch] = f"conflict in: {' '.join(paths)}" if paths else squash.stderr.strip()
                git(self.tree, "reset", "--hard", "HEAD")
            elif run(["git", "diff", "--cached", "--quiet"], self.tree).returncode == 0:
                skipped[branch] = "adds nothing"
            else:
                git(self.tree, "commit", "-m", self.message(branch, tip))
                train.append([branch, git(self.tree, "rev-parse", "HEAD")])
                say(self.n, f"squashed {branch} ({tip[:10]}) as {train[-1][1][:10]}")
        self.state.update(train=train, skipped=skipped, generated=False)
        if not train and not self.state["baseline"]:
            raise Refused("no branch squashed")
        self.core("build")
        if not self.state["baseline"] and (self.tree / "tools/regen.py").exists():
            if self.python("tools/regen.py", log=self.logs / "regen.log").returncode:
                raise Refused(f"regen failed: see {self.logs / 'regen.log'}")
            if git(self.tree, "status", "--porcelain"):
                self.core("rebuild")
                git(self.tree, "add", "-A")
                git(self.tree, "commit", "-m", f"Train {self.n}: generated files")
                self.state["generated"] = True
        self.state["built"] = git(self.tree, "rev-parse", "HEAD")

    def message(self, branch: str, tip: str) -> str:
        span = f"{self.state['base']}..{tip}"
        subjects = git(self.repo, "log", "--no-merges", "--reverse", "--format=%s", span).splitlines()
        bodies = git(self.repo, "log", "--no-merges", "--format=%B", span)
        trailers = {line.lower(): line for line in map(str.strip, bodies.splitlines()) if TRAILER.match(line)}
        parts = [subjects[0]] if len(subjects) == 1 else [branch, "\n".join(f"- {s}" for s in subjects)]
        return "\n\n".join([*parts, "\n".join(trailers.values())]).strip() + "\n"

    def core(self, tag: str) -> None:
        log = self.logs / f"core-{tag}.log"
        if self.python("tools/build_core.py", log=log).returncode:
            raise Refused(f"core build failed: see {log}")

    # verify

    def pytest(self, args: list[str], log: Path) -> bool:
        """Whether the session ran to its end: exit 0, 1 (a test failed) or 5 (nothing left to run, when resuming)."""
        code = self.python("-m", "pytest", "-p", "no:cacheprovider", "--dist", "loadfile",
                           "--continue-on-collection-errors", f"--basetemp={self.dir / ('basetemp-' + log.stem)}",
                           *args, log=log).returncode
        return code in (0, 1) or (code == 5 and any(arg.startswith("--resume-from") for arg in args))

    def summary(self, verdicts: Path) -> dict:
        """Master's reading of ``verdicts`` (the runner's copy of `tests/verdicts.py`, not the train's)."""
        runner = self.state["runner"]
        done = run([sys.executable, "-m", "tests.verdicts", "summary", str(verdicts), str(self.tree)], Path(runner),
                   {**os.environ, "PYTHONPATH": runner})
        if done.returncode:
            raise RuntimeError(f"tests.verdicts summary {verdicts} failed: {done.stdout}{done.stderr}")
        return json.loads(done.stdout)

    def verify(self) -> None:
        self.unmoved("stale base")
        self.as_built()
        stalls, seen = 0, -1
        while True:
            self.state["segments"] = segment = self.state.get("segments", 0) + 1
            self.save()
            resume = [f"--resume-from={self.verdicts}"] if self.verdicts.exists() else []
            log = self.logs / f"verify-{segment}.log"
            say(self.n, f"verifying (segment {segment}, log {log})")
            ended = self.pytest(["-n", str(self.state["workers"]), f"--verdicts={self.verdicts}", *resume,
                                 "--record-reads", "tests"], log)
            summary = self.summary(self.verdicts) if self.verdicts.exists() else {"verdicts": 0, "missing": None}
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
        failed = set(summary["failed"])
        reds = set() if self.state["baseline"] else known_reds(self.tree / KNOWN_REDS)
        listed = sorted(reds - known_reds_at(self.repo, self.state["base"]))
        unlisted = sorted(failed - reds)
        passed = set(self.rerun(unlisted)) if unlisted else set()
        again = set(unlisted) - passed
        logs = [str(self.logs / f"verify-{k}.log") for k in range(1, segment + 1)]
        self.state["verified"] = {
            "tree": summary["tree"], "wall": summary["wall"], "failed": sorted(failed), "red": sorted(again),
            "cleared": sorted(reds & set(summary["passed"])), "listed": listed, "logs": logs,
            "flaky": [[node, *logs, str(self.logs / "rerun.log")] for node in sorted(passed)]}
        if again and not self.state["baseline"]:
            raise Refused(f"red: {', '.join(sorted(again))}; see {', '.join(logs)} and {self.logs / 'rerun.log'}")

    def rerun(self, nodes: list[str]) -> list[str]:
        """The ``nodes`` that pass on one rerun at `-n 4` (none when it does not finish)."""
        verdicts, log = self.logs / "rerun.jsonl", self.logs / "rerun.log"
        verdicts.unlink(missing_ok=True)
        log.unlink(missing_ok=True)
        selection = self.logs / "rerun.args"
        selection.write_text("\n".join(nodes) + "\n", encoding="utf-8")
        say(self.n, f"rerunning {len(nodes)} unlisted failure(s) at -n {self.state['rerun_workers']} (log {log})")
        ended = self.pytest(["-n", str(self.state["rerun_workers"]), f"--verdicts={verdicts}", f"@{selection}"], log)
        if not ended or not verdicts.exists() or (summary := self.summary(verdicts))["missing"] != 0 \
                or not summary["segments"]:
            return []
        return [node for node in nodes if node in summary["passed"]]

    # land

    def land(self) -> None:
        head = git(self.tree, "rev-parse", "HEAD")
        if not self.state.get("final") and head != self.state["built"] and self.tables_only(head):
            self.state["final"] = head      # committed, then killed before the state was saved
        if final := self.state.get("final"):
            if run(["git", "merge-base", "--is-ancestor", final, self.master()], self.repo).returncode == 0:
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
            done = self.python("-m", "tests.verdicts", "tables", str(self.verdicts), log=self.logs / "tables.log")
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

    def tables_only(self, commit: str) -> bool:
        """``commit`` is the runner's commit on the built tree: its parent is built's (an amend of the generated
        commit) or built, and it changes nothing but the tables."""
        parents = (self.state["built"], git(self.tree, "rev-parse", f"{self.state['built']}~1"))
        return git(self.tree, "rev-parse", f"{commit}~1") in parents[:1 + self.state["generated"]] and \
            set(git(self.tree, "diff", "--name-only", self.state["built"], commit).split()) <= set(TABLES)

    def reds(self) -> None:
        """A baseline's list: the failures that failed again (flaky ones reported)."""
        written = self.dir / "known_reds.txt"
        written.write_text(HEADER + "".join(f"{node}\n" for node in self.state["verified"]["red"]), encoding="utf-8")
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
        parts += [f"skipped {branch} ({reason})" for branch, reason in state.get("skipped", {}).items()]
        parts += [f"flaky {node} ({', '.join(logs)})" for node, *logs in verified.get("flaky", [])]
        if "wall" in verified:
            parts.append(f"wall {verified['wall']:.0f} s")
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
             "workers": args.workers, "rerun_workers": 4, "runner": str(runner), "phase": "build"}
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
