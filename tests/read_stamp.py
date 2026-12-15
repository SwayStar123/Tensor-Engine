"""What a cached result depends on, and what a test file reads.

Stamps: `install` records, in every Python process that has it, each file opened for reading, each directory listed
(not the import machinery's), each executable started and each `.so` loaded; with ``DISK_CACHE_JOURNAL`` set it appends
them at exit to that file (`tests.disk_cache`'s build children). A stamp holds while those files and the distribution
versions are as recorded (compared without importing: a module without a distribution, not imported in the checking
process, is not compared). Limits: stat-only probes (but the core's library, which `tests.disk_cache` stamps) are not
seen, and a same-size edit within one clock tick of a digest taken (digests are memoised on mtime and size). A
``DISK_CACHE_ROOT`` shared by checkouts with different sources rebuilds its entries alternately (sound, slow).

`--record-reads FILE` writes what `tools/affected.py` selects on: ``{"blobs": {tracked file: "mode git-blob"},
"uncovered": {test file: why the record does not vouch for it}, "session": [accesses of every test file], "runs":
{test file: [its other accesses]}}``. The controller runs each test file's pytest in a fresh process under `strace`
(`tests.strace_reads`: the kernel's view of every process of its tree, whatever program), and an access is "c:path"
(content read: opened for reading, executed, read as a link, with an interpreter named in a script's shebang), "l:path"
(listed), "p:path" (existence, type, mode or size seen: a stat, a failed open, a stat of an entry listed) or, of an
untracked path, "a:", "d:", "f:" or "e:path" (what the probe found: absent, directory, file, present). Bytecode is a
read of its source; a path is charged both as written and with its symlinks resolved. Not accesses: the interpreter's
environments, bytecode, the run's own directory. An untracked path that exists when read links the reader to every test
file that wrote it (the writer's accesses count for the reader); one nothing wrote leaves the reader uncovered, as do a
process that ended abnormally or before every item finished, and an item that did not pass. The core's library is a read
of `tensor_engine/core.py`.
"""
import atexit
import contextlib
import functools
import hashlib
import importlib.metadata
import itertools
import json
import os
import posixpath
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from tests import strace_reads

JOURNAL = "DISK_CACHE_JOURNAL"
OPTION = "--record-reads"
STATUS = "TE_RECORD_STATUS"     # where a recording's test file process reports whether its items finished
# (os.spawn* and pty.spawn fork and exec: the exec event is theirs)
SPAWNS = ("subprocess.Popen", "os.system", "os.posix_spawn", "os.exec")
LISTINGS = ("os.listdir", "os.scandir")
PROGRAMS = (*SPAWNS, "ctypes.dlopen")
# the audit events `_record` reads (it returns first on any other: `sys._getframe` alone fires per import)
EVENTS = frozenset({"open", "ctypes.dlopen", *LISTINGS, *SPAWNS})
REPO = Path(__file__).resolve().parents[1]
STRACE = ("strace", "-f", "-ff", "--seccomp-bpf", "-qq", "-y", "-s", "65535", "-e", f"trace={strace_reads.TRACED}")
PROBES = {strace_reads.ABSENT: "a", strace_reads.DIR: "d", strace_reads.FILE: "f", strace_reads.PRESENT: "e"}
_files: set[str] = set()
_versions: dict[str, str] = {}      # merged in from the entries a process read (`merge`)
_digests: dict[tuple, str] = {}


class _Private(threading.local):
    depth = 0       # > 0 while this thread reads for this module's own purposes (digests, hooks): not a read


_own = _Private()
installed = False


@contextlib.contextmanager
def _private():
    _own.depth += 1
    try:
        yield
    finally:
        _own.depth -= 1


def _by_import_machinery(directory) -> bool:
    """Whether ``directory`` is on `sys.path` and the audited call comes from importlib, `importlib.metadata` or
    `pkgutil` (their directory caches and scans are not reads of the build)."""
    if os.path.abspath(directory) not in {os.path.abspath(entry or ".") for entry in sys.path}:
        return False
    frame = sys._getframe(3)       # (the audited call's: `_record` and `_event` are above this)
    for _ in range(8):
        if frame is None:
            return False
        name = frame.f_code.co_filename
        if name.startswith("<frozen importlib") or "/importlib/" in name or name.endswith("pkgutil.py"):
            return True
        frame = frame.f_back
    return False


def _reads(mode, flags: int) -> bool:
    """Whether an `open` event reads."""
    if isinstance(mode, str):
        return "r" in mode or "+" in mode
    return flags & os.O_ACCMODE != os.O_WRONLY


def _program(event: str, args: tuple) -> tuple:
    """(program, working directory or None) of a spawn event."""
    if event == "os.system":
        return None, None
    argv = args[1]
    command = [argv] if isinstance(argv, (str, bytes)) else list(argv or ())
    return args[0] or (command[0] if command else None), args[2] if event == "subprocess.Popen" else None


def _record(event: str, args: tuple) -> None:
    if event in EVENTS and args and not _own.depth:
        with _private():        # (what handling an event does is no event)
            _event(event, args)


def _event(event: str, args: tuple) -> None:
    cwd = None
    if event in SPAWNS:
        path, cwd = _program(event, args)
    else:
        path = args[0]
    if not isinstance(path, (str, bytes, os.PathLike)):
        return      # (a descriptor, dlopen of the process itself, a shell command line)
    if event in PROGRAMS and os.sep not in os.fsdecode(path):
        return      # (a program or library found on a search path)
    name = os.path.abspath(os.path.join(os.fsdecode(cwd), os.fsdecode(path)) if cwd else os.fsdecode(path))
    if event == "open" and not _reads(args[1], args[2]):
        return
    if event in LISTINGS and _by_import_machinery(path):
        return
    _files.add(name)


def install() -> None:
    """Record this process's reads from now on (idempotent); call it before anything is imported."""
    global installed
    if installed:
        return
    installed = True
    sys.addaudithook(_record)
    if journal := os.environ.get(JOURNAL):
        atexit.register(_flush, journal)


def addoption(parser) -> None:
    parser.addoption(OPTION, metavar="FILE", help="write which repository files each test file reads to FILE "
                     "(`tools/affected.py` selects on it); the whole suite, from a clean working tree, each test file "
                     "in a process of its own under strace")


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


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True, text=True).stdout


def _tracked(root: Path, target: Path) -> dict[str, str]:
    """{tracked file: "mode blob"}; a dirty tree (but for the record itself) cannot be recorded."""
    skipped = {target.relative_to(root).as_posix()}
    dirty = [line[3:] for line in _git(root, "status", "--porcelain").splitlines() if line[3:] not in skipped]
    if dirty:
        raise RuntimeError(f"--record-reads needs a clean working tree; changed: {dirty[:5]}")
    listed = _git(root, "ls-files", "-s", "-z").split("\0")
    return {line.split("\t", 1)[1]: " ".join(line.split()[:2]) for line in listed if line}


def _inside(path: str, directory: str) -> bool:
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


class _Paths:
    """The repository-relative paths of the accesses of a recording: lexically as written and with symlinks resolved,
    without what is not the repository's state (an interpreter's environment, bytecode, the run's own directories)."""

    def __init__(self, root: Path, skipped: tuple[str, ...]):
        self.root, self.skipped = str(root), skipped
        self.environments = tuple(os.path.realpath(prefix) + os.sep
                                  for prefix in {sys.prefix, sys.base_prefix, sys.exec_prefix})
        self.directories: dict[str, str] = {}

    def resolved(self, path: str) -> str:
        directory, name = posixpath.split(path)
        if name in ("", ".", ".."):
            return os.path.realpath(path)
        if directory not in self.directories:
            self.directories[directory] = os.path.realpath(directory)
        real = posixpath.join(self.directories[directory], name)
        return os.path.realpath(real) if os.path.islink(real) else real

    def of(self, access: strace_reads.Access):
        """The (kind, path, state) of each repository path ``access`` touched; bytecode is a read of its source."""
        for absolute in {posixpath.normpath(access.path), self.resolved(access.path)}:
            if absolute.startswith(self.environments):
                continue
            if not _inside(absolute, self.root):
                continue
            path = absolute[len(self.root) + 1:] or "."
            if any(_inside(path, directory) for directory in self.skipped):
                continue
            parts = path.split("/")
            if "__pycache__" not in parts:
                yield access.kind, path, access.state
            elif access.kind == strace_reads.CONTENT and parts[-2:-1] == ["__pycache__"] and parts[-1].endswith(".pyc"):
                yield access.kind, "/".join([*parts[:-2], parts[-1].split(".")[0] + ".py"]), ""


class Controller:
    """A `--record-reads` run: each collected test file's pytest in a process of its own under strace, their accesses
    merged into the record."""

    def __init__(self, config):
        self.config = config
        invoked = config.invocation_params.dir
        self.root = Path(_git(invoked, "rev-parse", "--show-toplevel").strip()).resolve()
        self.target = (invoked / config.getoption("record_reads")).resolve()
        self.blobs = _tracked(self.root, self.target)
        self.base = Path()
        self.indices: dict[str, int] = {}
        self.exits: dict[str, int] = {}

    def pytest_runtestloop(self, session):
        if session.testsfailed or self.config.option.collectonly:
            return None
        self.run_files(session)
        return True

    def _peak_gib(self, memory: dict, file: str) -> float:
        """A test file's process's recorded peak (`tests/file_memory.json`): a fresh worker's and its largest unit's."""
        from tests.schedule import file_of
        return memory["fresh"] + max((row[0] for unit, row in memory["units"].items() if file_of(unit) == file),
                                     default=0)

    def run_files(self, session) -> None:
        """Run each collected test file in a fresh pytest process under strace with a disk cache of its own (no memory
        or cached value carries across files, and no sibling test file is collected), longest recorded first, as many
        at once as there are cores and their recorded peaks fit the memory budget (``--memory-budget``); each one's exit
        status kept."""
        from tests.child_process import cores
        from tests.conftest import memory_gib
        from tests.schedule import FILE_MEMORY, FILE_TIMES, MARGIN_GIB, read
        config = self.config
        times, memory = read(FILE_TIMES)["seconds"], read(FILE_MEMORY)
        everyone = sorted({item.nodeid.split("::")[0] for item in session.items})
        files = sorted(everyone, key=lambda file: -sum(row[0] for unit, row in times.items()
                                                       if unit.split("::")[0] == file))
        budget = config.getoption("memory_budget", None) or memory_gib() - MARGIN_GIB
        self.base, slots, started = Path(config._tmp_path_factory.getbasetemp()), cores(), itertools.count()
        running: dict[str, tuple[subprocess.Popen, float]] = {}
        while files or running:
            held = sum(peak for _, peak in running.values())
            while files and len(running) < slots and (not running or held + self._peak_gib(memory, files[0]) <= budget):
                file = files.pop(0)
                index = self.indices[file] = next(started)
                # (one thread each: as many children as cores)
                env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **os.environ,
                       STATUS: str(self.base / f"file-{index}.status"),
                       "DISK_CACHE_ROOT": str(self.base / f"file-{index}-cache")}
                env.pop("PYTHONPYCACHEPREFIX", None)        # (bytecode beside its source, where it is seen)
                command = [*STRACE, "-o", str(self.base / f"file-{index}.trace"), sys.executable, "-m", "pytest",
                           "-p", "no:cacheprovider", "-q", f"--basetemp={self.base / f'file-{index}'}",
                           *(f"--ignore={other}" for other in everyone if other != file), file]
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

    def trace(self, file: str, paths: _Paths) -> tuple[set, set] | str:
        """(the reads, the writes) of a test file's process tree, or why its trace cannot be read."""
        prefix = str(self.base / f"file-{self.indices[file]}.trace")
        try:
            found = strace_reads.accesses(prefix, str(self.root))
        except ValueError as error:
            return str(error)
        finally:
            for trace in self.base.glob(f"file-{self.indices[file]}.trace.*"):
                trace.unlink()
        touched = {made for access in found for made in paths.of(access)}
        return ({made for made in touched if made[0] != strace_reads.WRITE},
                {path for kind, path, _ in touched if kind == strace_reads.WRITE})

    def pytest_sessionfinish(self, session):
        """The merge of every test file's process into the record; a test file the run never reached refuses it."""
        if not self.exits:
            return
        from tensor_engine import core
        from tools.affected import suite
        blobs = _tracked(self.root, self.target)
        if blobs != self.blobs:
            raise RuntimeError("--record-reads: the tracked files changed during the run")
        options = {name: self.config.getini(name) for name in ("testpaths", "python_files", "norecursedirs")}
        if missing := sorted(suite(blobs, options) - self.exits.keys()):
            raise RuntimeError(f"--record-reads needs the whole suite; no item ran of {missing[:5]}")
        library, source = core.LIBRARY.parent.resolve(), Path(core.__file__).resolve()
        derived = ({library.relative_to(self.root).as_posix(): source.relative_to(self.root).as_posix()}
                   if library.is_relative_to(self.root) else {})
        base = self.base.relative_to(self.root).as_posix() if self.base.is_relative_to(self.root) else None
        paths = _Paths(self.root, (base,) if base else ())
        traces, statuses = {}, {}
        for file in self.exits:
            traces[file] = self.trace(file, paths)
            status = self.base / f"file-{self.indices[file]}.status"
            statuses[file] = json.loads(status.read_text()) if status.exists() else None
        runs, uncovered = _combine(traces, blobs, self.exits, statuses, derived)
        for file, why in uncovered.items():
            print(f"--record-reads: {file} is not covered by the record: {why}", flush=True)
        covered = [reads for file, reads in runs.items() if file not in uncovered]
        shared = set.intersection(*covered) if covered else set()
        self.target.write_text(json.dumps({
            "blobs": blobs, "uncovered": uncovered, "session": sorted(shared),
            "runs": {file: sorted(reads - shared) for file, reads in sorted(runs.items())}}, indent=0) + "\n")


def _status(code: int, row: dict | None) -> str | None:
    """Why a test file's process leaves its record incomplete, else None."""
    if code not in (0, 1):
        return f"its process ended with exit {code}"
    if row is None or row["collected"] != row["torn"]:
        return f"its process ended before every item finished (exit {code})"
    if row["unrun"]:
        return "an item was skipped, failed, xfailed or deselected"
    return None


def _encode(kind: str, tracked: bool, state: str, path: str) -> str:
    if kind == strace_reads.PROBE:
        return f"p:{path}" if tracked else f"{PROBES[state]}:{path}"
    return f"{kind[0]}:{path}"


def _combine(traces: dict, blobs: dict[str, str], exits: dict[str, int], statuses: dict, derived: dict[str, str]
             ) -> tuple:
    """({test file: accesses}, {test file: why it is uncovered}). A test file's accesses are what its process tree made,
    an untracked path being kept only as a probe (with what it found: gone or not, a path nobody wrote is a state of the
    checkout). An access of a path another test file wrote (made it appear, or an entry of it appear) adds that file's
    accesses; an untracked path that exists and nobody wrote leaves the reader uncovered (a directory probed apart);
    ``derived`` maps the run's own products to the tracked file they are built from, and packaging metadata is the run's
    own."""
    from tools.affected import kinds
    known = {".", *kinds(blobs)}
    writers, entries = defaultdict(set), defaultdict(set)
    for file, trace in traces.items():
        for path in () if isinstance(trace, str) else trace[1]:
            writers[path].add(file)
            entries[path.rpartition("/")[0] or "."].add(file)
    kept, links, why = {}, {}, {}
    for file, trace in traces.items():
        kept[file], links[file] = set(), {}
        if reason := (trace if isinstance(trace, str) else _status(exits[file], statuses[file])):
            why[file] = reason
        for kind, path, state in () if isinstance(trace, str) else trace[0]:
            for directory, source in derived.items():
                if _inside(path, directory):
                    kind, path, state = strace_reads.CONTENT, source, ""
            if any(part.endswith(".egg-info") for part in path.split("/")):
                continue
            made = writers[path] | (entries[path] if kind == strace_reads.LISTING else set())
            tracked = path in known
            if tracked or kind == strace_reads.PROBE and (state == strace_reads.ABSENT or not made):
                kept[file].add(_encode(kind, tracked, state, path))
            elif not made and kind != strace_reads.PROBE:
                why.setdefault(file, f"reads untracked {path}")
            for writer in made - {file}:
                links[file].setdefault(writer, path)
    runs, uncovered = {}, {}
    for file in traces:
        seen, stack = set(), [file]
        while stack:
            if (reached := stack.pop()) not in seen:
                seen.add(reached)
                stack += links[reached]
        runs[file] = set().union(*(kept[reached] for reached in seen))
        if file in why:
            uncovered[file] = why[file]
        elif cause := next((reached for reached in sorted(seen) if reached in why), None):
            uncovered[file] = f"depends on {cause}, which {why[cause]}"
    return runs, dict(sorted(uncovered.items()))


@functools.cache
def _dist_version(distribution: str) -> str:
    return importlib.metadata.version(distribution)


@functools.cache
def _distributions() -> dict[str, list[str]]:
    return importlib.metadata.packages_distributions()


def module_version(name: str) -> str | None:
    """The version of the module's distribution, else the ``__version__`` of the module if this process imported it;
    nothing is imported."""
    if found := _distributions().get(name):
        return _dist_version(found[0])
    version = getattr(sys.modules.get(name), "__version__", None)
    return None if version is None else str(version)


def _third_party() -> dict[str, str]:
    """The versions of the top-level modules this process imported that are neither the standard library's nor the
    repository's."""
    found = {}
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if "." in name or name in sys.stdlib_module_names or not file or Path(file).resolve().is_relative_to(REPO):
            continue
        try:
            version = module_version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        if version is not None:
            found[name] = version
    return found


def record() -> dict:
    """What this process has read: {"files": absolute paths (opened, imported, listed), "versions": {module:
    version}}."""
    modules = {getattr(module, "__file__", None) for module in list(sys.modules.values())}
    return {"files": sorted(_files | {os.path.abspath(file) for file in modules if file}),
            "versions": {**_third_party(), **_versions}}


def _flush(journal: str) -> None:
    """Append this process's `record` to ``journal`` in one write, which is atomic on an append-only descriptor."""
    fd = os.open(journal, os.O_WRONLY | os.O_APPEND)
    try:
        os.write(fd, (json.dumps(record()) + "\n").encode())
    finally:
        os.close(fd)


def journal(path: Path) -> dict:
    """The union of the records every process appended to ``path``."""
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {"files": sorted({file for line in lines for file in line["files"]}),
            "versions": {name: version for line in lines for name, version in line["versions"].items()}}


def merge(root: Path, recorded: dict) -> None:
    """Count the reads of a stamp under ``root`` (an entry this process used) as this process's own."""
    _files.update(str(root / name) for name in recorded["files"])
    _versions.update(recorded["versions"])


def _digest(path: Path) -> str:
    """The SHA-256 of a file, of a directory's sorted entry names (not hidden, not bytecode's), or 'missing'."""
    try:
        status = path.stat()
    except OSError:
        return "missing"
    key = (str(path), status.st_mtime_ns, status.st_size)
    if key not in _digests:
        with _private():
            if path.is_dir():
                names = sorted(name for name in os.listdir(path) if name != "__pycache__" and not name.startswith("."))
                _digests[key] = hashlib.sha256("\0".join(names).encode()).hexdigest()
            else:
                _digests[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return _digests[key]


def stamp(root: Path, recorded: dict, keep: Callable[[str, bool], bool], extra: tuple[Path, ...] = ()) -> dict:
    """The digests of the ``recorded`` files (and ``extra`` paths) under ``root`` that ``keep(relative path, is a
    directory)``, and the recorded versions."""
    root, files = root.resolve(), {}
    for path in [*recorded["files"], *map(str, extra)]:
        try:
            name = Path(os.path.realpath(path)).relative_to(root)
        except ValueError:
            continue
        if keep(name.as_posix(), (root / name).is_dir()):
            files[name.as_posix()] = _digest(root / name)
    return {"files": files, "versions": recorded["versions"]}


def modified_since(root: Path, recorded: dict, start: int) -> bool:
    """Whether a stamped file or directory was modified at or after ``start`` (an mtime from the file system's
    clock)."""
    return any(file.exists() and file.stat().st_mtime_ns >= start
               for file in (root / name for name in recorded["files"]))


def holds(root: Path, recorded: dict) -> bool:
    """Whether every stamped path of ``root`` still has its digest and every module its version."""
    if any(_digest(root / name) != digest for name, digest in recorded["files"].items()):
        return False
    return all(module_version(name) in (None, version) for name, version in recorded["versions"].items())
