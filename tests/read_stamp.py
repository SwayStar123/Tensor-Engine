"""What a cached result depends on: the repository files a process and its descendants have read, and the versions of
the third-party modules they imported. `install` records, from then on, every file the process opens for reading, every
directory it lists (not the import machinery's listings of a `sys.path` directory), every executable it starts and the
`.so` it loads; with ``DISK_CACHE_JOURNAL`` set it appends them at exit to that file (`sitecustomize` in a build child's
path installs it in every Python descendant). A stamp holds while those files and the distribution versions are as
recorded (compared without importing: a module without a distribution, not imported in the checking process, is not
compared). Limits: stat-only probes (but the core's library, which `tests.disk_cache` stamps) are not seen, and a
same-size edit within one clock tick of a digest taken (digests are memoised on mtime and size). A ``DISK_CACHE_ROOT``
shared by checkouts with different sources rebuilds its entries alternately (sound, slow).

`--record-reads FILE` also writes what `tools/affected.py` selects on: ``{"blobs": {tracked file: git blob},
"uncovered": {test file: why the record does not vouch for it}, "roots": [repository directories that were on
`sys.path`], "session": [reads of every test file], "runs": {test file: [its other reads]}}``, a read being a path, a
directory listed ("dir/"), the existence of a directory or of a missing path ("path?"), a top-level module name looked
for ("import:name") or the whole repository ("**"). The
controller runs each test file in a fresh pytest process (`run_files`, its own disk cache), so a test file's reads are
everything its process and their descendants read: opens (also `r+`), listings, bytecode loaded (charged to its source),
the files of a stamp consumed by `merge`, paths that did not exist (a path read when it appears) and the probes
`os.stat`, `os.lstat` and `os.access` make (`exists`, `is_file`, ...). A fork child
leaves its row at each new read, as its parent may kill it; every process leaves one before an exec. A descendant is
found by ancestry (the id each process puts in its environment: its pid and a nonce); a spawn no recording process
answers (`-I`, `-S`, an explicit environment, a program that is not Python, a run with its own `--record-reads`) is
charged as reading the whole repository. An untracked file that exists when read links the reader to every test file
that wrote it (the writer's reads count for the reader); one nothing created leaves the reader uncovered, as do a
process that ended abnormally or before every item finished, and an item that did not pass. Files outside the
repository, the interpreter's environments and bytecode are not reads.
"""
import atexit
import contextlib
import functools
import hashlib
import importlib.metadata
import itertools
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

JOURNAL = "DISK_CACHE_JOURNAL"
OPTION = "--record-reads"
RECORDING = "TE_RECORD_READS"       # the output file, passed on to every process of a recording run
ANCESTOR = "TE_RECORD_ANCESTOR"     # the id of the nearest recording process, which a descendant inherits
TOP = "TE_RECORD_TOP"               # the controller's id
TEST = "TE_RECORD_TEST"             # the test file the controller runs in a process (`run_files`), which it inherits
# (os.spawn* and pty.spawn fork and exec: the exec event is theirs)
SPAWNS = ("subprocess.Popen", "os.system", "os.posix_spawn", "os.exec")
# audit events creating or replacing a path -> the index of that path in their arguments
WRITES = {"os.mkdir": 0, "os.rename": 1}
LISTINGS = ("os.listdir", "os.scandir")
IMPORT = "import:"      # a read: the top-level module name an import looked for
PROGRAMS = (*SPAWNS, "ctypes.dlopen")
# the audit events `_record` reads (it returns first on any other: `sys._getframe` alone fires per import)
EVENTS = frozenset({"open", "ctypes.dlopen", *LISTINGS, *SPAWNS, *WRITES})
FIELDS = ("reads", "existing", "writes", "created")
# (a process with its own --record-reads is a controller of its own tree: its conftest installs this module from there)
SITECUSTOMIZE = """import importlib.machinery, importlib.util, os, sys
if not any(arg == {option!r} or arg.startswith({option!r} + "=") for arg in sys.argv):
    module = sys.modules.get("tests.read_stamp")
    if module is None:
        spec = importlib.util.spec_from_file_location("tests.read_stamp", {path!r})
        module = importlib.util.module_from_spec(spec)
        sys.modules["tests.read_stamp"] = module
        spec.loader.exec_module(module)
    module.install({root!r})
here = os.path.abspath(os.path.dirname(__file__))
spec = importlib.machinery.PathFinder.find_spec(
    "sitecustomize", [p for p in sys.path if os.path.abspath(p or ".") != here])
if spec is not None:
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
"""
REPO = Path(__file__).resolve().parents[1]
WRITING = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
_files: set[str] = set()
_versions: dict[str, str] = {}      # merged in from the entries a process read (`merge`)
_digests: dict[tuple, str] = {}


class _Private(threading.local):
    depth = 0       # > 0 while this thread reads for this module's own purposes (digests, git, rows): not a read


_own = _Private()
_recording: "_Recording | None" = None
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


def _opened(mode, flags: int) -> tuple[bool, bool]:
    """(reads, writes) of an `open` event."""
    if isinstance(mode, str):
        return "r" in mode or "+" in mode, bool(set(mode) & set("wax+"))
    access = flags & os.O_ACCMODE
    return access != os.O_WRONLY, access != os.O_RDONLY or bool(flags & (os.O_CREAT | os.O_TRUNC | os.O_APPEND))


def _command(event: str, args: tuple) -> tuple:
    """(program, argv, working directory or None) of a spawn event."""
    if event == "os.system":
        return None, [args[0]], None
    cwd = args[2] if event == "subprocess.Popen" else None
    argv = args[1]
    command = [argv] if isinstance(argv, (str, bytes)) else list(argv or ())
    return args[0] or (command[0] if command else None), command, cwd


def _record(event: str, args: tuple) -> None:
    if event in EVENTS and args and not _own.depth:
        with _private():        # (what handling an event does is no event)
            _event(event, args)


def _event(event: str, args: tuple) -> None:
    cwd = None
    if event in SPAWNS:
        path, command, cwd = _command(event, args)
        if _recording is not None:
            _spawned(command, cwd, event == "os.exec")
    elif event in WRITES:
        if _recording is not None and isinstance(path := args[WRITES[event]], (str, bytes, os.PathLike)):
            _wrote(os.path.abspath(os.fsdecode(path)))
        return
    else:
        path = args[0]
    if not isinstance(path, (str, bytes, os.PathLike)):
        return      # (a descriptor, dlopen of the process itself, a shell command line)
    if event in PROGRAMS and os.sep not in os.fsdecode(path):
        return      # (a program or library found on a search path)
    name = os.path.abspath(os.path.join(os.fsdecode(cwd), os.fsdecode(path)) if cwd else os.fsdecode(path))
    if event == "open":
        reads, writes = _opened(args[1], args[2])
        if writes and _recording is not None:
            _wrote(name)
        if not reads:
            return
    elif event in LISTINGS and _by_import_machinery(path):
        return
    _files.add(name)
    if _recording is not None:
        _charge(name, "/" if event in LISTINGS else "")


class _Probing:
    """`os.stat`, `os.lstat` and `os.access` (what `exists`, `is_file` and `Path.exists` reach) charging the probe of an
    in-repository path: of a file as a read, of a directory or a missing path as its existence ("path?")."""

    def __init__(self, real: Callable):
        self.real = real
        functools.update_wrapper(self, real)

    def __call__(self, path, *args, **kwargs):
        try:
            return self.real(path, *args, **kwargs)
        finally:
            if not _own.depth and isinstance(path, (str, bytes, os.PathLike)):
                with _private():
                    name = os.path.abspath(os.fsdecode(path))
                    _charge(name, "" if os.path.isfile(name) else "?")


class _Attempts:
    """A finder at the front of `sys.meta_path` noting every top-level module name an import looks for (it finds
    nothing): a file of that name added to a `sys.path` directory later would be found."""

    @staticmethod
    def find_spec(name, path=None, target=None):
        if _recording is not None and not _own.depth:
            read = IMPORT + name.partition(".")[0]
            if read not in _recording.reads:
                with _recording.lock, _private():
                    _recording.reads.add(read)
                    _recording.roots |= _roots()
                    _eager()


def _roots() -> set[str]:
    """The repository directories on `sys.path` now."""
    return {relative for entry in sys.path if isinstance(entry, str)
            and (relative := _relative(os.path.abspath(entry or "."))) is not None}


class _Recording:
    """The state of a `--record-reads` run in this process."""

    def __init__(self, target: Path, root: Path, controller: bool):
        self.target, self.root, self.controller = target, root, controller
        self.process = _process_id()
        # the nearest recording process above this one ("": none)
        self.ancestor = os.environ.get(ANCESTOR, "")
        self.test = os.environ.get(TEST)        # the test file the run's process for it was running ("": none)
        self.top = False                        # the process running `test` for the controller
        self.forked = False                     # a fork child: its row is left at each new read or spawn (`_eager`)
        self.cwd = os.path.realpath(os.getcwd())        # where it started, as a spawn's working directory
        self.names: dict[str, str | None] = {}  # absolute path -> repository path (`_relative`)
        self.environments = tuple(os.path.realpath(prefix) + os.sep
                                  for prefix in {sys.prefix, sys.base_prefix, sys.exec_prefix})
        self.exits: dict[str, int] = {}         # the controller's: each test file's process's exit status
        self.blobs: dict[str, str] = {}
        self.finished = False
        self.lock = threading.RLock()           # (a thread's read and another's leaving)
        self.parts = target.with_name(target.name + ".parts")
        self.site = self.parts / "site"
        self.clear()

    def clear(self) -> None:
        """Forget what this process has read, written and spawned (a fork child's start)."""
        self.reads: set[str] = set()            # "dir/": listed
        self.existing: set[str] = set()         # the reads that found their path existing
        self.roots: set[str] = set()            # the repository directories that were on `sys.path`
        self.writes: set[str] = set()
        self.created: set[str] = set()          # the writes that found their path missing
        self.spawns: list[tuple[str, list[str]]] = []   # (working directory, arguments) of each child
        self.collected: set[str] = set()        # the items this process collected, and those whose teardown reported
        self.torn: set[str] = set()
        self.unrun = False                      # an item did not pass or was deselected


def _relative(name: str) -> str | None:
    """The repository-relative path of an absolute path, else None: outside it, in an interpreter's environment, bytecode
    or a pseudo-name such as ``<string>`` (cached). Strings only: `Path()` would import inside the audit hook."""
    names = _recording.names
    if name not in names:
        try:
            real = os.path.realpath(name)
            relative = os.path.relpath(real, _recording.root)
            outside = relative == os.pardir or relative.startswith(os.pardir + os.sep)
        except (ValueError, OSError):
            real, relative, outside = "", "", True
        base = os.path.basename(name)
        pseudo = base.startswith("<") and base.endswith(">")
        skipped = outside or pseudo or real.startswith(_recording.environments) or "__pycache__" in real.split(os.sep)
        names[name] = None if skipped else relative.replace(os.sep, "/")
    return names[name]


def _charge(name: str, suffix: str = "") -> None:
    """Charge a read of the absolute path ``name`` to this process, ``suffix`` "/" for a directory listed and "?" for
    its existence only; bytecode is a read of its source."""
    directory, file = os.path.split(name)
    if not suffix and file.endswith(".pyc") and os.path.basename(directory) == "__pycache__":
        name = os.path.join(os.path.dirname(directory), file.split(".")[0] + ".py")
    if (relative := _relative(name)) is None:
        return
    read = relative + suffix
    existing = os.path.lexists(name)
    with _recording.lock:
        grew = read not in _recording.reads or existing and read not in _recording.existing
        _recording.reads.add(read)
        if existing:
            _recording.existing.add(read)
        if grew:
            _eager()


def _wrote(name: str) -> None:
    """Note a write of the absolute path ``name`` (created if it was missing)."""
    if (relative := _relative(name)) is None:
        return
    created = not os.path.lexists(name)
    with _recording.lock:
        grew = relative not in _recording.writes or created and relative not in _recording.created
        _recording.writes.add(relative)
        if created:
            _recording.created.add(relative)
        if grew:
            _eager()


def _spawned(command: list, cwd, leave: bool) -> None:
    """A child process: noted with its working directory and arguments, which the merge matches to the row it leaves
    if it records; if not, it is charged as reading the whole repository. An exec first leaves this row, as the process
    image is gone after it."""
    with _recording.lock:
        _recording.spawns.append((os.path.realpath(os.fsdecode(cwd) if cwd else os.getcwd()),
                                  [os.fsdecode(argument) for argument in command[1:]]))
        if leave:
            _leave()
        else:
            _eager()


def requested(argv: list[str]) -> tuple[str, bool] | None:
    """The FILE of ``--record-reads`` in ``argv`` (explicit: this process is a controller), else the one an ancestor's
    run passed on in the environment."""
    for position, argument in enumerate(argv):
        if argument == OPTION and position + 1 < len(argv):
            return os.path.abspath(argv[position + 1]), True
        if argument.startswith(OPTION + "="):
            return os.path.abspath(argument.split("=", 1)[1]), True
    return (os.environ[RECORDING], False) if RECORDING in os.environ else None


def recording() -> bool:
    return _recording is not None


def _git(root: Path, *args: str) -> str:
    with _private():
        return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True, text=True).stdout


def _tracked(root: Path, target: Path) -> dict[str, str]:
    """{tracked file: blob hash}; a dirty tree (but for the record itself) cannot be recorded."""
    skipped = {target.relative_to(root).as_posix()}
    dirty = [line[3:] for line in _git(root, "status", "--porcelain").splitlines() if line[3:] not in skipped]
    if dirty:
        raise RuntimeError(f"--record-reads needs a clean working tree; changed: {dirty[:5]}")
    return {line.split("\t", 1)[1]: line.split()[1] for line in _git(root, "ls-files", "-s").splitlines()}


def _start(target: str, controller: bool, root: Path) -> None:
    """Record from now on: the controller (the process the option came to by its command line, whatever run it was
    started in) refuses a dirty tree and starts the parts directory; any process of the run, a descendant included,
    leaves its row there."""
    global _recording
    _recording = _Recording(Path(target), Path(root).resolve(), controller)
    os.environ[ANCESTOR] = _recording.process
    if controller:
        os.environ[TOP] = _recording.process
        os.environ.pop(TEST, None)
        shutil.rmtree(_recording.parts, ignore_errors=True)
        _recording.blobs = _tracked(_recording.root, _recording.target)
        _recording.site.mkdir(parents=True)
        (_recording.site / "sitecustomize.py").write_text(
            SITECUSTOMIZE.format(option=OPTION, path=__file__, root=str(_recording.root)))
        # every descendant, by any route (spawn, fork_exec), installs from these; an enclosing run's site is dropped
        enclosing = os.path.join(os.environ.get(RECORDING, "") + ".parts", "site")
        inherited = [entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry != enclosing]
        os.environ[RECORDING] = target
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_recording.site), *inherited]))
    os.register_at_fork(after_in_child=_forked)
    os._exit = _flushing(os._exit)
    sys.meta_path.insert(0, _Attempts)
    for name in ("stat", "lstat", "access"):
        probing = _Probing(getattr(os, name))
        for supported in (os.supports_dir_fd, os.supports_fd, os.supports_follow_symlinks, os.supports_effective_ids):
            if probing.real in supported:       # (`shutil` and others look the function up in these)
                supported.add(probing)
        setattr(os, name, probing)
    atexit.register(_leave)


def _forked() -> None:
    """A fork child starts its own row, charging the test file its parent ran."""
    recording = _recording
    recording.controller, recording.top, recording.forked = False, False, True
    recording.ancestor, recording.process = recording.process, _process_id()
    recording.cwd = os.path.realpath(os.getcwd())
    os.environ[ANCESTOR] = recording.process
    recording.clear()
    recording.lock = threading.RLock()
    _leave()        # (its row exists from the start: descendants it leaves rows for are found through it)


def _flushing(real: Callable) -> Callable:
    """`os._exit` leaving this process's row first (a fork child exits through it, past `atexit`)."""
    def wrapper(status):
        try:
            _leave()
        finally:
            real(status)
    return wrapper


def _leave() -> None:
    """Leave this process's row beside the output file, whole or not at all (a process killed while leaving it keeps
    its last one)."""
    recording = _recording
    with recording.lock, _private():
        if recording.finished:
            return
        if (main := getattr(sys.modules.get("__main__"), "__file__", None)) and (
                relative := _relative(os.path.abspath(main))) is not None:
            recording.reads.add(relative)       # (a script is not opened through an audited call)
            recording.existing.add(relative)
        row = {"process": recording.process, "ancestor": recording.ancestor, "cwd": recording.cwd,
               "test": recording.test, "top": recording.top, "forked": recording.forked,
               "argv": sys.orig_argv[1:], "spawns": [list(spawn) for spawn in recording.spawns],
               "roots": sorted(recording.roots), "collected": len(recording.collected), "torn": len(recording.torn), "unrun": recording.unrun,
               **{field: sorted(getattr(recording, field)) for field in FIELDS}}
        recording.roots |= _roots()
        recording.parts.mkdir(exist_ok=True)
        part = recording.parts / f"{recording.process}.json"
        temporary = part.with_suffix(".tmp")
        temporary.write_text(json.dumps(row))
        os.replace(temporary, part)


def _process_id() -> str:
    """This process's id in its row: its pid and a nonce (a pid is reused over a long run)."""
    return f"{os.getpid()}-{os.urandom(6).hex()}"


def _eager() -> None:
    """A fork child's row left now: the process that forked it may kill it (a budget, a planted crash) past `atexit`
    and `os._exit`, and its reads so far must stay charged."""
    if _recording.forked:
        _leave()


def addoption(parser) -> None:
    parser.addoption(OPTION, metavar="FILE", help="write which repository files each test file reads to FILE "
                     "(`tools/affected.py` selects on it); the whole suite, from a clean working tree, each test file "
                     "in a process of its own")


def configure(config) -> None:
    """In a recording run, the controller runs each test file in a process of its own (`run_files`), which reports
    whether its items finished."""
    if _recording is None:
        return
    if _recording.ancestor == os.environ.get(TOP) and _recording.test is not None:
        _recording.top = True
    config.pluginmanager.register(hooks(), "read_stamp")


def hooks():
    """The controller's loop (`run_files`) and every process's report of its items; pytest is imported here, not in
    every process this module records."""
    import pytest

    class Hooks:
        @pytest.hookimpl(tryfirst=True)
        def pytest_runtestloop(self, session):
            if not _recording.controller or session.testsfailed or session.config.option.collectonly:
                return None
            run_files(session)
            return True

        def pytest_collection_finish(self, session):
            _recording.collected = {item.nodeid for item in session.items}

        def pytest_runtest_logreport(self, report):
            """An item is finished when its teardown reported, and passed when no phase did otherwise."""
            if report.when == "teardown":
                _recording.torn.add(report.nodeid)
            if report.outcome != "passed":
                _recording.unrun = True

        def pytest_deselected(self, items):
            _recording.unrun = True

        def pytest_sessionfinish(self, session):
            finish(session)

    return Hooks()


def _peak_gib(memory: dict, file: str) -> float:
    """A test file's process's recorded peak (`tests/file_memory.json`): a fresh worker's and its largest unit's."""
    from tests.schedule import file_of
    return memory["fresh"] + max((row[0] for unit, row in memory["units"].items() if file_of(unit) == file), default=0)


def run_files(session) -> None:
    """Run each collected test file in a fresh pytest process with a disk cache of its own (no memory or cached value
    carries across files), longest recorded first, as many at once as there are cores and their recorded peaks fit the
    memory budget (``--memory-budget``); each one's exit status kept."""
    from tests.child_process import cores
    from tests.conftest import memory_gib
    from tests.schedule import FILE_MEMORY, FILE_TIMES, MARGIN_GIB, read
    config = session.config
    times, memory = read(FILE_TIMES)["seconds"], read(FILE_MEMORY)
    files = sorted({item.nodeid.split("::")[0] for item in session.items},
                   key=lambda file: -sum(row[0] for unit, row in times.items() if unit.split("::")[0] == file))
    budget = config.getoption("memory_budget", None) or memory_gib() - MARGIN_GIB
    base, slots, started = Path(config._tmp_path_factory.getbasetemp()), cores(), itertools.count()
    running: dict[str, tuple[subprocess.Popen, float]] = {}
    while files or running:
        held = sum(peak for _, peak in running.values())
        while files and len(running) < slots and (not running or held + _peak_gib(memory, files[0]) <= budget):
            file, index = files.pop(0), next(started)
            # (one thread each: as many children as cores)
            env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **os.environ, TEST: file,
                   "DISK_CACHE_ROOT": str(base / f"file-{index}-cache")}
            command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q",
                       f"--basetemp={base / f'file-{index}'}", file]
            with (base / f"file-{index}.log").open("w") as log:
                running[file] = (subprocess.Popen(command, cwd=_recording.root, env=env, stdout=log,
                                                  stderr=subprocess.STDOUT), _peak_gib(memory, file))
            held += running[file][1]
        for file, (child, _) in list(running.items()):
            if child.poll() is not None:
                _recording.exits[file] = child.returncode
                print(f"{file}: exit {child.returncode}", flush=True)
                del running[file]
        if running:
            time.sleep(0.5)
    session.testsfailed = sum(code != 0 for code in _recording.exits.values())


def finish(session) -> None:
    """A process's end of the run: leave its row; the controller merges every process's into FILE. A test file the run
    never reached refuses the record."""
    _leave()
    if not _recording.controller or session.config.option.collectonly:
        return
    from tools.affected import TEST_FILE
    recording = _recording
    recording.finished = True
    root, rows = recording.root, [json.loads(part.read_text()) for part in recording.parts.glob("*.json")]
    shutil.rmtree(recording.parts)
    blobs = _tracked(root, recording.target)
    if blobs != recording.blobs:
        raise RuntimeError("--record-reads: the tracked files changed during the run")
    missing = sorted(file for file in blobs if TEST_FILE.fullmatch(file) and file not in recording.exits)
    if missing:
        raise RuntimeError(f"--record-reads needs the whole suite; no item ran of {missing[:5]}")
    from tensor_engine import core
    base = Path(session.config._tmp_path_factory.getbasetemp())
    derived = tuple(relative for path in (recording.parts, base, core.LIBRARY.parent)
                    if (relative := _relative(str(path))) is not None)
    runs, uncovered = _combine(rows, blobs, recording.exits, derived)
    roots = sorted({root_dir for row in rows for root_dir in row["roots"]})
    for file, why in uncovered.items():
        print(f"--record-reads: {file} is not covered by the record: {why}", flush=True)
    covered = [reads for file, reads in runs.items() if file not in uncovered]
    session_reads = set.intersection(*covered) if covered else set()
    recording.target.write_text(json.dumps({
        "blobs": blobs, "uncovered": uncovered, "roots": roots, "session": sorted(session_reads),
        "runs": {file: sorted(reads - session_reads) for file, reads in sorted(runs.items())}}, indent=0) + "\n")


def _status(code: int, row: dict | None) -> str | None:
    """Why a test file's process leaves its record incomplete, else None."""
    if code not in (0, 1):
        return f"its process ended with exit {code}"
    if row is None or row["collected"] != row["torn"]:
        return f"its process ended before every item finished (exit {code})"
    if row["unrun"]:
        return "an item was skipped, failed, xfailed or deselected"
    return None


def _combine(rows: list[dict], blobs: dict[str, str], exits: dict[str, int], derived: tuple[str, ...]) -> tuple:
    """({test file: reads}, {test file: why it is uncovered}). A test file reads everything its process, its fork
    children and its spawned descendants read; a spawn no recording process answers reads the whole repository. A read
    of a path adds the reads of each other test file that wrote it (made it appear: a probe; made an entry of it
    appear: a listing); an untracked one that exists and no process
    created leaves the reader uncovered (a directory probed apart); `derived` (prefixes) and packaging metadata are the run's own products."""
    from tools.affected import ancestors
    known = {".", *blobs, *(parent for name in blobs for parent in ancestors(name))}
    flats, answered, children = {}, set(), defaultdict(list)
    for row in rows:
        children[row["ancestor"]].append(row)

    def flat(row: dict) -> dict[str, set[str]]:
        """Everything the process and its descendants did; a spawn none of its children answers reads the whole
        repository."""
        if row["process"] not in flats:
            own = flats[row["process"]] = {field: set(row[field]) for field in FIELDS}
            below = children[row["process"]]
            spawned = [child for child in below if not child["forked"]]
            for cwd, arguments in row["spawns"]:
                answer = next((child for child in spawned if child["cwd"] == cwd and child["argv"] == arguments
                               and id(child) not in answered), None)
                if answer is None:
                    own["reads"].add("**")
                else:
                    answered.add(id(answer))
            for child in below:
                for field in FIELDS:
                    own[field] |= flat(child)[field]
        return flats[row["process"]]

    tops = {row["test"]: row for row in rows if row["top"]}
    trees = {file: flat(tops[file]) if file in tops else {field: set() for field in FIELDS} for file in exits}
    writers, creators, children = defaultdict(set), defaultdict(set), defaultdict(set)
    for file, tree in trees.items():
        for path in tree["writes"]:
            writers[path].add(file)
        for path in tree["created"]:
            creators[path].add(file)
            children[path.rpartition("/")[0] or "."].add(file)
    kept, why, links = {}, {}, {}
    for file in trees:
        if reason := _status(exits[file], tops.get(file)):
            why[file] = reason
    for file, tree in trees.items():
        kept[file], links[file] = set(), {}
        for read in tree["reads"]:
            path = read.removesuffix("/").removesuffix("?") or "."
            # whom the read depends on: the writers of a path, those who made a path appear, those who made an entry
            made, sources = creators[path], {"/": children, "?": creators}.get(read[-1:], writers)[path]
            if read.endswith("/"):
                made = made | children[path]
            if read == "**" or read.startswith(IMPORT):
                kept[file].add(read)
                continue
            if path.startswith(derived) or any(part.endswith(".egg-info") for part in path.split("/")):
                continue
            if path in known or read not in tree["existing"]:
                kept[file].add(read)        # (a path that did not exist: a read of it when it appears)
            elif not made:
                if not read.endswith("?"):      # (a directory probed: only its appearing could matter, and no diff has it)
                    why.setdefault(file, f"reads untracked {path}")
                continue
            for writer in sources - {file}:
                links[file].setdefault(writer, path)
    runs, uncovered = {}, {}
    for file in trees:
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


def install(root: Path = REPO) -> None:
    """Record this process's reads from now on (idempotent); call it before anything is imported. A build child
    journals its reads and, in a recording, leaves its row too."""
    global installed
    if installed:
        return
    installed = True
    sys.addaudithook(_record)
    if journal := os.environ.get(JOURNAL):
        atexit.register(_flush, journal)
    if found := requested(sys.argv):
        _start(*found, root)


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
    if _recording is not None:
        for name in recorded["files"]:
            _charge(os.path.join(root, name), "/" if (root / name).is_dir() else "")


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
