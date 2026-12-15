"""`--record-reads FILE`: what each test file reads, for `tools/affected.py` to select on.

``{"fingerprints": {key: digest}, "uncovered": {test file: why the record does not vouch for it}, "session":
[keys of every test file], "runs": {test file: [its other keys]}, "builds": {sidecar: inputs}, "products": {path:
sidecar}}``. The controller runs each test file's pytest in a fresh process under `strace` (`tests.strace_reads`: the
kernel's view of every process of its tree, whatever program). A key is "c:path" (content read: opened for reading,
executed, read as a link, with the interpreter named in a script's shebang), "l:path" (listed), "p:path" (existence,
type, mode or size seen: a stat, a failed open, an open or exec that succeeded) or "a:path" (a directory or link on the
way to an accessed path: its type and link target); a path is named as `tests.scope` has it. A key's fingerprint
(`tests.fingerprint`) is the disk's at the end of the recording, the start's for a path the run created. Bytecode is a
read of its source; a path is charged as the kernel resolved it (as written where a link leaves the tracked trees). Not
accesses: the run's own directories and the bytecode. What the ledger (`tests.read_ledger`) cannot vouch for makes a
test file uncovered, as do a process that ended abnormally or before every item finished, an item that did not pass,
none, and a trace that cannot be parsed. ``builds`` and ``products`` are `tests.build_sidecar`'s.

The controller does not import the test modules: the collection of the whole suite it runs under only counts them."""
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests import build_sidecar, fingerprint, read_ledger, strace_reads
from tests.scope import Paths, Scope

OPTION = "--record-reads"
STATUS = "TE_RECORD_STATUS"     # where a recording's test file process reports whether its items finished


def addoption(parser) -> None:
    parser.addoption(OPTION, metavar="FILE", help="write which repository files each test file reads to FILE "
                     "(`tools/affected.py` selects on it); the whole suite, each test file in a process of its own "
                     "under strace")


def configure(config) -> None:
    """In a `--record-reads` run, the controller runs each test file in a process of its own under strace, which reports
    whether its items finished."""
    if config.getoption("record_reads", None):
        if shutil.which("strace") is None:
            raise pytest.UsageError("--record-reads needs strace on the PATH")
        config.pluginmanager.register(Controller(config), "read_stamp")
    elif STATUS in os.environ:
        config.pluginmanager.register(Status(os.environ.pop(STATUS)), "read_stamp")


def recording(config) -> bool:
    return config.pluginmanager.has_plugin("read_stamp")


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


def outcome(code: int, row: dict | None) -> str | None:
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
        self.modules: set[str] = set()
        self.files: list[str] = []
        self.start: dict[str, tuple] = {}
        self.indices: dict[str, int] = {}
        self.exits: dict[str, int] = {}

    @pytest.hookimpl(tryfirst=True)
    def pytest_make_collect_report(self, collector):
        """A test module is counted, not imported: its top level runs only in its own traced process."""
        from _pytest.reports import CollectReport
        if isinstance(collector, pytest.Module):
            self.modules.add(collector.nodeid)
            return CollectReport(collector.nodeid, "passed", None, [])
        return None

    def pytest_runtestloop(self, session):
        if session.testsfailed or self.config.option.collectonly:
            return None
        from tools.affected import suite
        self.files = suite(Path(self.root))
        if missing := sorted(set(self.files) - self.modules):
            raise pytest.UsageError(f"--record-reads needs the whole suite; {missing[:5]} were not collected")
        if extra := sorted(self.modules - set(self.files)):
            raise pytest.UsageError(f"--record-reads: pytest collected {extra[:5]}, which the suite does not have")
        session.testscollected = len(self.files)
        self.run_files(session)
        return True

    def _peak_gib(self, memory: dict, file: str) -> float:
        """A test file's process's recorded peak (`tests/file_memory.json`): a fresh worker's and its largest unit's."""
        from tests.schedule import file_of
        return memory["fresh"] + max((row[0] for unit, row in memory["units"].items() if file_of(unit) == file),
                                     default=0)

    def dropped(self, scope: Scope) -> set[str]:
        """The named run's own directories and files inside the tracked trees."""
        return {named for path in (self.base, self.target) if (named := scope.named(str(path)))}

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
        scope = Scope(self.root)
        begun = time.perf_counter()
        self.start = read_ledger.snapshot(scope, self.dropped(scope))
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
                command = [*strace_reads.COMMAND, "-o", str(self.base / f"file-{index}.trace"), sys.executable, "-m",
                           "pytest", "-p", "no:cacheprovider", "-q", f"--basetemp={self.base / f'file-{index}'}",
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
        scope = Scope(self.root)
        traces, reasons = {}, {}
        for file in self.exits:
            traces[file] = self.trace(file)
            status = self.base / f"file-{self.indices[file]}.status"
            reasons[file] = outcome(self.exits[file], json.loads(status.read_text()) if status.exists() else None)
        runs, uncovered, initial = read_ledger.Ledger(scope, self.start, Paths(scope, self.dropped(scope))).combine(
            traces, reasons)
        for file, why in uncovered.items():
            print(f"--record-reads: {file} is not covered by the record: {why}", flush=True)
        covered = [reads for file, reads in runs.items() if file not in uncovered]
        shared = set.intersection(*covered) if covered else set()
        used = set().union(*covered) if covered else set()
        sidecars = [path for path in self.start if path.rpartition("/")[2] == build_sidecar.NAME]
        self.target.write_text("")      # (its directory's listing, fingerprinted next, has it)
        self.target.write_text(json.dumps({
            "fingerprints": {key: fingerprint.absent(key[0]) if key in initial else scope.fingerprint(key)
                             for key in sorted(used)},
            "uncovered": uncovered, "session": sorted(shared),
            "runs": {file: sorted(reads - shared) for file, reads in sorted(runs.items())},
            **build_sidecar.recorded(scope, sidecars, {key[2:] for key in used})}, indent=0) + "\n")
