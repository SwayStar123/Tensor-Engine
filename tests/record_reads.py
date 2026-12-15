"""`--record-reads FILE`: what each test file reads, for `tools/affected.py` to select on.

``{"fingerprints": {key: digest}, "uncovered": {test file: why the record does not vouch for it}, "session":
[keys of every test file], "runs": {test file: [its other keys]}}``. The controller runs each test file's pytest in a
fresh process under `strace` (`tests.strace_reads`: the kernel's view of every process of its tree, whatever program).
A key is "c:path" (content read: opened for reading, executed, read as a link, with the interpreter named in a script's
shebang), "l:path" (listed), "p:path" (existence, type, mode or size seen: a stat, a failed open) or "a:path" (an
ancestor of an accessed path: its type and link target); its fingerprint (`tests.fingerprint`) is the disk's at the end
of the recording. Bytecode is a read of its source; a path is charged both as written and with its symlinks resolved.
Not accesses: the run's own directories and the bytecode.

Before the first test file starts the controller lists every path under the root but `.git`'s inside (its `lstat`). A
path written during the recording, or that differs at its end from its start, is volatile. One that did not exist at
the start and was written is created by the run: its readers get its writers' accesses (a reader of a directory, those
of the writers of its entries) and its fingerprint is not kept. One that existed (a directory: its type, mode and
entries) is raced: its readers are uncovered, as are the readers of one that appeared with no writer, a test file whose
process ended abnormally or before every item finished, one with an item that did not pass or with none, and one whose
trace cannot be parsed. `.git` is taken to exist at the start.
"""
import itertools
import json
import os
import posixpath
import shutil
import stat
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

from tests import fingerprint, strace_reads

OPTION = "--record-reads"
STATUS = "TE_RECORD_STATUS"     # where a recording's test file process reports whether its items finished
STRACE = ("strace", "-f", "--seccomp-bpf", "-y", "-s", "65535", "-e", f"trace={strace_reads.TRACED}")
GIT = ".git"
STABLE, CREATED, RACED, APPEARED = "stable", "created", "raced", "appeared"


def addoption(parser) -> None:
    parser.addoption(OPTION, metavar="FILE", help="write which repository files each test file reads to FILE "
                     "(`tools/affected.py` selects on it); the whole suite, each test file in a process of its own "
                     "under strace")


def configure(config) -> None:
    """In a `--record-reads` run, the controller runs each test file in a process of its own under strace, which reports
    whether its items finished."""
    if config.getoption("record_reads", None):
        if shutil.which("strace") is None:
            import pytest
            raise pytest.UsageError("--record-reads needs strace on the PATH")
        config.pluginmanager.register(Controller(config), "read_stamp")
    elif STATUS in os.environ:
        config.pluginmanager.register(Status(os.environ.pop(STATUS)), "read_stamp")


def recording(config) -> bool:
    return config.pluginmanager.has_plugin("read_stamp")


def inside(path: str, directory: str) -> bool:
    return path == directory or path.startswith(directory + "/")


class Status:
    """A recording's test file process: reports to ``path`` whether every item finished, and passed."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.collected: set[str] = set()
        self.torn: set[str] = set()
        self.unrun = False      # an item did not pass or was deselected

    def pytest_collection_finish(self, session):
        self.collected = {item.nodeid for item in session.items}

    def pytest_runtest_logreport(self, report):
        """An item is finished when its teardown reported, and passed when no phase did otherwise."""
        if report.when == "teardown":
            self.torn.add(report.nodeid)
        if report.outcome != "passed":
            self.unrun = True

    def pytest_deselected(self, items):
        self.unrun = True

    def pytest_sessionfinish(self, session):
        self.path.write_text(json.dumps({"collected": len(self.collected), "torn": len(self.torn),
                                         "unrun": self.unrun}))


def describe(status: os.stat_result) -> tuple:
    """What differs between two looks at a path: its type and mode, and but for a directory its size, modification time
    and inode."""
    mode = stat.S_IMODE(status.st_mode)
    if stat.S_ISDIR(status.st_mode):
        return "d", mode
    return fingerprint.type_of(status.st_mode), mode, status.st_size, status.st_mtime_ns, status.st_ino


def walk(root: str, skipped: set[str]) -> dict[str, tuple]:
    """{path: (`describe`, a directory's entries)} of every path under ``root`` ("." itself), `.git`'s inside, bytecode
    directories and ``skipped`` apart."""
    found, pending = {}, ["."]
    while pending:
        path = pending.pop()
        full = root if path == "." else f"{root}/{path}"
        try:
            with os.scandir(full) as scanned:
                entries = list(scanned)
            found[path] = describe(os.lstat(full)), fingerprint.named(entries)
        except OSError:
            continue
        for entry in entries:
            child = entry.name if path == "." else f"{path}/{entry.name}"
            if entry.name == fingerprint.PYCACHE or child in skipped:
                continue
            try:
                status = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISDIR(status.st_mode) and child != GIT:
                pending.append(child)
            else:
                found[child] = describe(status), None
    return found


class Found(NamedTuple):
    written: str                # the path as written (the first charged one, when that is outside the repository)
    charged: list[str]          # every repository path the access is charged to
    identities: set[str]        # the paths whose state it depends on: its directories resolved, the whole resolved


class Paths:
    """The repository-relative paths of the accesses of a recording, without the run's own directories and bytecode."""

    def __init__(self, root: str, dropped: set[str]):
        self.root, self.dropped = root, dropped
        self.directories: dict[str, str] = {}

    def relative(self, absolute: str) -> str | None:
        if not inside(absolute, self.root):
            return None
        path = absolute[len(self.root) + 1:] or "."
        return None if any(inside(path, directory) for directory in self.dropped) else path

    def resolved(self, absolute: str) -> set[str]:
        """The repository paths ``absolute`` is with its directories resolved and with the whole resolved."""
        directory, name = posixpath.split(absolute)
        if directory not in self.directories:
            self.directories[directory] = os.path.realpath(directory)
        both = {os.path.realpath(absolute), posixpath.join(self.directories[directory], name)}
        return {path for path in map(self.relative, both) if path is not None}

    def identities(self, path: str) -> set[str]:
        """The identity of a repository path (its directories resolved)."""
        return self.resolved(posixpath.join(self.root, path))

    def of(self, access: strace_reads.Access) -> Found | None:
        """What an access charges, bytecode being its source's (the rest of a `__pycache__` charges nothing)."""
        parts = access.path.split("/")
        if fingerprint.PYCACHE in parts:
            pyc = parts[-2:-1] == [fingerprint.PYCACHE] and parts[-1].endswith(".pyc")
            if access.kind != strace_reads.CONTENT or not pyc:
                return None
            parts = [*parts[:-2], parts[-1].split(".")[0] + ".py"]
        written = posixpath.normpath("/".join(parts))
        identities = self.resolved(written)
        charged = sorted({*identities, *filter(None, [self.relative(written)])})
        return Found(self.relative(written) or charged[0], charged, identities) if charged else None


def ancestors(path: str) -> list[str]:
    """The directories above a path, nearest first (not the repository root)."""
    parts = path.split("/")
    return ["/".join(parts[:end]) for end in range(len(parts) - 1, 0, -1)]


def _status(code: int, row: dict | None) -> str | None:
    """Why a test file's process leaves its record incomplete, else None."""
    if row is not None and not row["collected"]:
        return f"it collected no item (exit {code})"
    if code not in (0, 1):
        return f"its process ended with exit {code}"
    if row is None or row["collected"] != row["torn"]:
        return f"its process ended before every item finished (exit {code})"
    if row["unrun"]:
        return "an item was skipped, failed, xfailed or deselected"
    return None


class Controller:
    """A `--record-reads` run: each test file's pytest in a process of its own under strace, their accesses merged into
    the record."""

    def __init__(self, config):
        self.config = config
        self.root = str(config.rootpath.resolve())
        self.target = (config.invocation_params.dir / config.getoption("record_reads")).resolve()
        self.base = Path()
        self.files: list[str] = []
        self.seen: set[str] = set()
        self.start: dict[str, tuple] = {}
        self.indices: dict[str, int] = {}
        self.exits: dict[str, int] = {}

    def pytest_collectreport(self, report):
        self.seen.add(report.nodeid)

    def pytest_runtestloop(self, session):
        if session.testsfailed or self.config.option.collectonly:
            return None
        from tools.affected import suite
        self.files = suite(Path(self.root))
        reached = self.seen | {item.nodeid.split("::")[0] for item in session.items}
        if missing := sorted(set(self.files) - reached):
            raise RuntimeError(f"--record-reads needs the whole suite; {missing[:5]} were not collected")
        self.run_files(session)
        return True

    def _peak_gib(self, memory: dict, file: str) -> float:
        """A test file's process's recorded peak (`tests/file_memory.json`): a fresh worker's and its largest unit's."""
        from tests.schedule import file_of
        return memory["fresh"] + max((row[0] for unit, row in memory["units"].items() if file_of(unit) == file),
                                     default=0)

    def dropped(self) -> set[str]:
        """The run's own directories and files inside the repository."""
        return {path.relative_to(self.root).as_posix() for path in (self.base, self.target)
                if path.is_relative_to(self.root)}

    def run_files(self, session) -> None:
        """Run each test file in a fresh pytest process under strace with a disk cache of its own (no memory or cached
        value carries across files, and no sibling test file is collected), longest recorded first, as many at once as
        there are cores and their recorded peaks fit the memory budget (``--memory-budget``); each one's exit status
        kept."""
        from tests.child_process import cores
        from tests.conftest import memory_gib
        from tests.schedule import FILE_MEMORY, FILE_TIMES, MARGIN_GIB, read
        config = self.config
        times, memory = read(FILE_TIMES)["seconds"], read(FILE_MEMORY)
        files = sorted(self.files, key=lambda file: -sum(row[0] for unit, row in times.items()
                                                         if unit.split("::")[0] == file))
        budget = config.getoption("memory_budget", None) or memory_gib() - MARGIN_GIB
        self.base, slots, started = Path(config._tmp_path_factory.getbasetemp()), cores(), itertools.count()
        begun = time.perf_counter()
        self.start = walk(self.root, self.dropped())
        print(f"--record-reads: listed {len(self.start)} paths in {time.perf_counter() - begun:.1f} s", flush=True)
        running: dict[str, tuple[subprocess.Popen, float]] = {}
        while files or running:
            held = sum(peak for _, peak in running.values())
            while files and len(running) < slots and (not running or held + self._peak_gib(memory, files[0]) <= budget):
                file = files.pop(0)
                index = self.indices[file] = next(started)
                # (one thread each: as many children as cores)
                # (libuv, which the verified core links, would otherwise run file operations through io_uring, unseen)
                env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **os.environ, "UV_USE_IO_URING": "0",
                       STATUS: str(self.base / f"file-{index}.status"),
                       "DISK_CACHE_ROOT": str(self.base / f"file-{index}-cache")}
                env.pop("PYTHONPYCACHEPREFIX", None)        # (bytecode beside its source, where it is seen)
                command = [*STRACE, "-o", str(self.base / f"file-{index}.trace"), sys.executable, "-m", "pytest",
                           "-p", "no:cacheprovider", "-q", f"--basetemp={self.base / f'file-{index}'}",
                           *(f"--ignore={other}" for other in self.files if other != file), file]
                with (self.base / f"file-{index}.log").open("w") as log:
                    running[file] = (subprocess.Popen(command, cwd=self.root, env=env, stdout=log,
                                                      stderr=subprocess.STDOUT), self._peak_gib(memory, file))
                held += running[file][1]
            for file, (child, _) in list(running.items()):
                if child.poll() is not None:
                    self.exits[file] = child.returncode
                    print(f"{file}: exit {child.returncode}", flush=True)
                    del running[file]
            if running:
                time.sleep(0.5)
        session.testsfailed = sum(code != 0 for code in self.exits.values())

    def trace(self, file: str) -> set | str:
        """The accesses of a test file's process tree, or why its trace cannot be read."""
        trace = self.base / f"file-{self.indices[file]}.trace"
        try:
            return strace_reads.accesses(trace, self.root)
        except ValueError as error:
            return str(error)
        finally:
            trace.unlink(missing_ok=True)

    def pytest_sessionfinish(self, session):
        """The merge of every test file's process into the record."""
        if not self.exits:
            return
        paths = Paths(self.root, self.dropped())
        traces, statuses = {}, {}
        for file in self.exits:
            traces[file] = self.trace(file)
            status = self.base / f"file-{self.indices[file]}.status"
            statuses[file] = json.loads(status.read_text()) if status.exists() else None
        runs, uncovered = Ledger(self.root, self.start, paths).combine(traces, self.exits, statuses)
        for file, why in uncovered.items():
            print(f"--record-reads: {file} is not covered by the record: {why}", flush=True)
        covered = [reads for file, reads in runs.items() if file not in uncovered]
        shared = set.intersection(*covered) if covered else set()
        used = set().union(*covered) if covered else set()
        self.target.write_text("")      # (its directory's listing, fingerprinted next, has it)
        self.target.write_text(json.dumps({
            "fingerprints": {key: fingerprint.fingerprint(key[0], f"{self.root}/{key[2:]}") for key in sorted(used)},
            "uncovered": uncovered, "session": sorted(shared),
            "runs": {file: sorted(reads - shared) for file, reads in sorted(runs.items())}}, indent=0) + "\n")


LISTING, PATH, TYPE = "listing", "path", "type"       # what a read sees of a path: its entries, itself, its type


def view(state, level: str):
    """The part of a path's state (None, an errno, or (`describe`, entries)) a read of ``level`` sees."""
    if not isinstance(state, tuple):
        return state
    return state if level == LISTING else state[0] if level == PATH else state[0][0]


class Ledger:
    """Who wrote what during a recording, and which paths are volatile (see the module docstring)."""

    def __init__(self, root: str, start: dict[str, tuple], paths: Paths):
        self.root, self.start, self.paths = root, start, paths
        self.writers, self.entries = defaultdict(set), defaultdict(set)
        self.states: dict[tuple[str, str], str] = {}
        self.kept: dict[str, set[str]] = {}
        self.links: dict[str, dict[str, str]] = {}
        self.why: dict[str, str] = {}

    def now(self, identity: str, level: str):
        full = self.root if identity == "." else f"{self.root}/{identity}"
        status = fingerprint.status(full, False)
        if not isinstance(status, os.stat_result):
            return status
        pruned = identity == GIT or identity.startswith(GIT + "/")
        return describe(status), fingerprint.listing(full) if level == LISTING and not pruned and stat.S_ISDIR(
            status.st_mode) else None

    def state(self, identity: str, level: str) -> str:
        """Whether a path is stable, created by the run, raced or appeared, as a read of ``level`` sees it."""
        if (identity, level) not in self.states:
            now = self.now(identity, level)
            pruned = identity == GIT or identity.startswith(GIT + "/")
            start = now if pruned else self.start.get(identity)
            if start is None:
                found = CREATED if self.writers.get(identity) else APPEARED if now is not None else STABLE
            else:
                differs = view(start, level) != view(now, level)
                found = RACED if self.writers.get(identity) or differs else STABLE
            self.states[identity, level] = found
        return self.states[identity, level]

    def combine(self, traces: dict, exits: dict[str, int], statuses: dict) -> tuple:
        """({test file: its keys}, {test file: why it is uncovered}). A test file's keys are the stable ones its process
        tree made, and those of every test file that wrote a path it read (transitively)."""
        reads = {}
        for file, trace in traces.items():
            reads[file] = []
            if reason := (trace if isinstance(trace, str) else _status(exits[file], statuses[file])):
                self.why[file] = reason
            for access in () if isinstance(trace, str) else sorted(trace):
                if (found := self.paths.of(access)) is None:
                    continue
                if access.kind == strace_reads.WRITE:
                    for identity in found.identities:
                        self.writers[identity].add(file)
                        self.entries[identity.rpartition("/")[0] or "."].add(file)
                else:
                    reads[file].append((access.kind, found))
        for file, made in reads.items():
            self.kept[file], self.links[file], above = set(), {}, set()
            for kind, found in made:
                self.read(file, LISTING if kind == strace_reads.LISTING else PATH,
                          {f"{kind[0]}:{path}" for path in found.charged}, found.written, found.identities)
                for parent in set(ancestors(found.written)) - above:
                    above.add(parent)
                    self.read(file, TYPE, {f"a:{parent}"}, parent, self.paths.identities(parent))
        runs, uncovered = {}, {}
        for file in traces:
            seen, stack = set(), [file]
            while stack:
                if (reached := stack.pop()) not in seen:
                    seen.add(reached)
                    stack += self.links[reached]
            runs[file] = set().union(*(self.kept[reached] for reached in seen))
            if file in self.why:
                uncovered[file] = self.why[file]
            elif cause := next((reached for reached in sorted(seen) if reached in self.why), None):
                uncovered[file] = f"depends on {cause}, which {self.why[cause]}"
        return runs, dict(sorted(uncovered.items()))

    def read(self, file: str, level: str, keys: set[str], path: str, identities: set[str]) -> None:
        """Keep ``keys`` of a read of ``path`` when every identity is stable, and link ``file`` to their writers (of a
        directory's entries too, if it listed it)."""
        states = {self.state(identity, level) for identity in identities}
        for identity in identities:
            writers = self.writers.get(identity, set())
            for writer in writers | (self.entries.get(identity, set()) if level == LISTING else set()):
                self.links[file].setdefault(writer, path)
        if RACED in states:
            self.why.setdefault(file, f"reads {path}, which changed while the recording ran")
        elif APPEARED in states:
            self.why.setdefault(file, f"reads {path}, which appeared while the recording ran and nothing wrote it")
        elif states <= {STABLE}:
            self.kept[file] |= keys
