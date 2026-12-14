"""What a cached result depends on: the repository files a process and its descendants have read, and the versions of
the third-party modules they imported. `install` records, from then on, every file the process opens for reading, every
directory it lists (not the import machinery's listings of a `sys.path` directory), every executable it starts and the
`.so` it loads; with ``DISK_CACHE_JOURNAL`` set it appends them at exit to that file (`sitecustomize` in a build child's
path installs it in every Python descendant). A stamp holds while those files and the distribution versions are as
recorded (compared without importing: a module without a distribution, not imported in the checking process, is not
compared). Limits: stat-only probes (but the core's library, which `tests.disk_cache` stamps) are not seen, and a
same-size edit within one clock tick of a digest taken (digests are memoised on mtime and size). A ``DISK_CACHE_ROOT``
shared by checkouts with different sources rebuilds its entries alternately (sound, slow).

`--record-reads FILE` also writes what `tools/affected.py` selects on: ``{"blobs": {tracked file: git blob}, "unrun":
[test files with an item that did not pass, or whose process ended abnormally], "session": [reads of every test file],
"runs": {test file: [its other reads]}, "edges": {module: [reads its body made]}, "code": {file: [reads its code
made]}}``, a read being a file, a directory listed ("dir/") or a tree read whole ("dir/**"). The controller runs each
test file in a fresh pytest process (`run_files`), so no value computed for one test file is served to another: a
test file's reads are everything its process and their descendants read (opens, listings, the module files of each
import statement or `importlib.import_module` call, cached or not, and the files of a stamp consumed by `merge`), but
inside pytest's own code. A read is also charged to the innermost repository file executing it ("code") and, made
while a repository module executes its body, to that module ("edges"). The digests this module takes are not reads.
A build child's reads reach the parent through its journal and `merge`. Every descendant records (the controller's
environment carries the option and a `sitecustomize`) and leaves a row beside FILE, which the controller merges; a
fork child leaves its row at each new read, as its parent may kill it. A process's descendants are found by ancestry
(the id each process puts in its environment: its pid and a nonce, as pids are reused); a spawn no recording process
answers (`-I`, `-S`, an explicit environment, a program that is not Python, a run with its own `--record-reads`) is
charged as reading the whole repository.
"""
import atexit
import builtins
import functools
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

JOURNAL = "DISK_CACHE_JOURNAL"
OPTION = "--record-reads"
RECORDING = "TE_RECORD_READS"       # the output file, passed on to every process of a recording run
ANCESTOR = "TE_RECORD_ANCESTOR"     # the id of the nearest recording process, which a descendant inherits
TOP = "TE_RECORD_TOP"               # the controller's id
TEST = "TE_RECORD_TEST"             # the test file the controller runs in a process (`run_files`), which it inherits
SPAWNS = ("subprocess.Popen", "os.system", "os.posix_spawn")
# the audit events `_record` reads (it returns first on any other: `sys._getframe` alone fires per import)
EVENTS = frozenset({"open", "os.listdir", "os.scandir", "ctypes.dlopen", "os.exec", *SPAWNS})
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
_own = [0]        # > 0 while this module reads for its own purposes (digests, git): not a read of the process
_recording: "_Recording | None" = None
installed = False


def _by_import_machinery(directory) -> bool:
    """Whether ``directory`` is on `sys.path` and the audited call comes from importlib, `importlib.metadata` or
    `pkgutil` (their directory caches and scans are not reads of the build)."""
    if os.path.abspath(directory) not in {os.path.abspath(entry or ".") for entry in sys.path}:
        return False
    frame = sys._getframe(2)
    for _ in range(8):
        if frame is None:
            return False
        name = frame.f_code.co_filename
        if name.startswith("<frozen importlib") or "/importlib/" in name or name.endswith("pkgutil.py"):
            return True
        frame = frame.f_back
    return False


def _record(event: str, args: tuple) -> None:
    if event not in EVENTS or not args or _own[0]:
        return
    if _recording is not None and event in SPAWNS:
        _spawned(sys._getframe(1), event, args)
    path = args[0]
    if event == "subprocess.Popen":
        if path is None and isinstance(args[1], (list, tuple)) and args[1]:
            path = args[1][0]
        if isinstance(path, (str, os.PathLike)) and os.sep in os.fspath(path):
            path = os.path.join(args[2] or "", path)     # relative to the child's working directory
        else:
            return      # (a program found on PATH, a shell command line)
    if not isinstance(path, (str, os.PathLike)):
        return      # (a descriptor, dlopen of the process itself)
    if event == "open":
        mode, flags = args[1], args[2]
        if (set(mode) & set("wax") if isinstance(mode, str) else flags & WRITING):
            return
    elif event in ("os.listdir", "os.scandir"):
        if _by_import_machinery(path):
            return
    elif event not in ("ctypes.dlopen", "subprocess.Popen", "os.exec", "os.posix_spawn"):
        return
    _files.add(os.path.abspath(path))
    if _recording is not None and event in ("open", "os.listdir", "os.scandir"):
        _charge(sys._getframe(1), [os.fspath(path)])


class _Recording:
    """The state of a `--record-reads` run in this process."""

    def __init__(self, target: Path, root: Path, controller: bool):
        self.target, self.root, self.controller = target, root, controller
        self.process = _process_id()
        # the nearest recording process above this one ("": none)
        self.ancestor = os.environ.get(ANCESTOR, "")
        self.test = os.environ.get(TEST)        # the test file the run's process for it was running ("": none)
        self.top = False                        # the process running `test` for the controller, or its fork child
        self.forked = False                     # a fork child: its row is left at each new read or spawn (`_eager`)
        self.runs: set[str] = set()             # every read ("dir/": listed, "dir/**": read whole)
        self.modules: dict[str, set[str]] = {}  # module -> the reads its body made
        self.code: dict[str, set[str]] = {}     # file -> the reads its code made (innermost repository frame)
        self.names: dict[str, str | None] = {}
        self.reads: dict[str, str | None] = {}  # path -> its read (`_read`)
        self.sites: dict[tuple, tuple] = {}     # an import call site charged -> (its code, the modules it found)
        self.importing = 0                      # import calls in progress (a module body may be executing)
        # (file starting it, working directory, arguments) of each child; file None: started by pytest's own code
        self.spawns: list[tuple[str | None, str, list[str]]] = []
        self.unrun: set[str] = set()            # test files with a skipped, failed, xfailed or deselected item
        self.ran: set[str] = set()
        self.exits: dict[str, int] = {}         # the controller's: each test file's process's exit status
        self.blobs: dict[str, str] = {}
        self.finished = False
        self.lock = threading.RLock()           # (a thread's read and another's leaving)
        self.parts = target.with_name(target.name + ".parts")
        self.site = self.parts / "site"


def _relative(filename: str) -> str | None:
    """The repository-relative path of a code or module file, else None (cached). Strings only: `Path()` imports on
    3.12, re-entering the import hook."""
    names = _recording.names
    if filename not in names:
        try:
            relative = os.path.relpath(os.path.realpath(filename), _recording.root)
            outside = relative == os.pardir or relative.startswith(os.pardir + os.sep)
        except (ValueError, OSError):
            relative, outside = "", True
        names[filename] = None if filename.startswith("<") or outside or relative.endswith((".pyc", ".so")) \
            else relative.replace(os.sep, "/")
    return names[filename]


def _source(frame) -> str | None:
    """The repository file executing ``frame`` or the innermost one above it (this module's frames do not count); none
    inside pytest, whose own reads and imports are not the suite's; "" outside any repository file."""
    while frame is not None:
        name = frame.f_code.co_filename
        if "/_pytest/" in name:
            return None
        if name != __file__ and (source := _relative(name)) is not None:
            return source
        frame = frame.f_back
    return ""


def _read(target: str) -> str | None:
    """The read of ``target`` ("dir/" for a directory listed), None outside the repository (cached: one stat per path,
    not per read)."""
    target = os.path.abspath(target)       # (a relative path names another file under another working directory)
    if target not in _recording.reads:
        read = _relative(target)
        _recording.reads[target] = read + "/" if read is not None and os.path.isdir(target) else read
    return _recording.reads[target]


def _charge(frame, targets) -> None:
    """Charge the repository ``targets`` read at ``frame`` to this process (none inside pytest's own code), to the
    file executing it and, while an import may be in progress or the read is new, to the module whose body executes
    there (no stack walk when none is in the repository)."""
    reads = {read for target in targets if (read := _read(target)) is not None}
    if not reads or (source := _source(frame)) is None:
        return
    with _recording.lock:
        grew = not reads <= _recording.runs
        _recording.runs |= reads
        for table, key in ((_recording.code, source),
                           (_recording.modules, _executing_module(frame) if grew or _recording.importing else None)):
            if key and not reads - {key} <= table.get(key, set()):
                table.setdefault(key, set()).update(reads - {key})
                grew = True
        if grew:
            _eager()


def _executing_module(frame) -> str | None:
    """The innermost repository module executing its body (an import in progress) at ``frame``, else None; a script
    run as ``__main__`` is no module."""
    while frame is not None:
        code = frame.f_code
        if (code.co_name == "<module>" and code.co_filename != __file__ and frame.f_globals.get("__name__") != "__main__"
                and (module := _relative(code.co_filename))):
            return module
        frame = frame.f_back
    return None


def _modules(name: str, fromlist, level: int, package) -> list[str]:
    """The modules an import loads: each dotted prefix of its resolved name and each imported submodule."""
    if level:
        try:
            name = importlib.util.resolve_name("." * level + name, package)
        except (ImportError, ValueError):
            return []
    parts = name.split(".")
    wanted = [".".join(parts[:end]) for end in range(1, len(parts) + 1)]
    return wanted + [f"{name}.{item}" for item in fromlist or () if isinstance(item, str)]


def _imported(real: Callable, *args):
    """``real(*args)``, counted as an import in progress."""
    _recording.importing += 1
    try:
        return real(*args)
    finally:
        _recording.importing -= 1


def _importing(real):
    def wrapper(name, globals=None, locals=None, fromlist=(), level=0):
        loaded = _imported(real, name, globals, locals, fromlist, level)
        frame = sys._getframe(1) if sys._getframe(0).f_back else None     # (None: called from C)
        while frame is not None and frame.f_back is not None and globals is not None and frame.f_globals is not globals:
            frame = frame.f_back        # past a wrapper of `__import__` (the suite's own `derive_cache.noting`)
        package = (globals or {}).get("__package__") or (globals or {}).get("__name__", "")
        listed = fromlist if type(fromlist) is tuple else tuple(item for item in fromlist or () if isinstance(item, str))
        _charge_site(frame, (name, listed, level, package), lambda: _modules(name, fromlist, level, package))
        return loaded
    return wrapper


def _importing_module(real):
    def wrapper(name, package=None):
        loaded = _imported(real, name, package)
        if sys._getframe(0).f_back:
            _charge_site(sys._getframe(1), (name, package),
                         lambda: _modules(name, (), len(name) - len(name.lstrip(".")), package))
        return loaded
    return wrapper


def _charge_site(frame, call: tuple, modules: Callable[[], list[str]]) -> None:
    """Charge the files of an import's ``modules()`` to its importer. A call site (code, offset, arguments and, while
    an import is in progress, the module whose body executes) in a repository file other than this one charges once,
    and again only once one of its modules is no longer the object it found (a stand-in replaced, a submodule bound
    late)."""
    code = frame.f_code if frame is not None else None
    site = None
    if code is not None and code.co_filename != __file__ and _relative(code.co_filename) is not None:
        site = (id(code), frame.f_lasti, *call, _executing_module(frame) if _recording.importing else None)
    held = _recording.sites.get(site)
    if held is not None and all(sys.modules.get(name) is module for name, module in held[1]):
        return
    found = [(name, sys.modules.get(name)) for name in modules()]
    _charge(frame, [file for _, module in found if (file := getattr(module, "__file__", None))])
    if site is not None:
        _recording.sites[site] = (code, found)       # (the code held: its id stays unique)


def _spawned(frame, event: str, args: tuple) -> None:
    """A child process: noted with the file that started it. If it or its descendants record they leave rows the merge
    matches to it; if not, it is charged as reading the whole repository."""
    if event == "subprocess.Popen":
        argv, cwd, env = args[1], args[2], args[3]
    elif event == "os.posix_spawn":
        (argv, env), cwd = args[1:], None
    else:
        argv, cwd, env = [args[0]], None, None       # os.system: a shell command line
    if JOURNAL in (os.environ if env is None else env):     # (a build child journals; `merge` charges it)
        return
    command = [argv] if isinstance(argv, (str, bytes)) else list(argv or ())
    with _recording.lock:
        _recording.spawns.append((_source(frame), os.path.realpath(os.fsdecode(cwd) if cwd else os.getcwd()),
                                  [os.fsdecode(argument) for argument in command[1:]]))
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
    _own[0] += 1
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True, text=True).stdout
    finally:
        _own[0] -= 1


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
    builtins.__import__ = _importing(builtins.__import__)
    importlib.import_module = _importing_module(importlib.import_module)
    atexit.register(_leave)


def _forked() -> None:
    """A fork child starts its own row, charging the test file its parent ran."""
    recording = _recording
    recording.controller, recording.ancestor, recording.process = False, recording.process, _process_id()
    os.environ[ANCESTOR] = recording.process
    recording.runs, recording.modules, recording.code = set(), {}, {}
    recording.ran, recording.unrun, recording.spawns = set(), set(), []
    recording.sites = {}        # (its row charges again what the parent's already did)
    recording.lock = threading.RLock()
    recording.forked = True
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
    with recording.lock:
        if recording.finished:
            return
        if not recording.top and (main := getattr(sys.modules.get("__main__"), "__file__", None)):
            if (relative := _relative(main)) is not None:
                recording.runs.add(relative)
        row = {"process": recording.process, "ancestor": recording.ancestor, "cwd": os.path.realpath(os.getcwd()),
               "test": recording.test, "top": recording.top, "forked": recording.forked,
               "argv": sys.orig_argv[1:], "spawns": [list(spawn) for spawn in recording.spawns],
               "unrun": sorted(recording.unrun), "ran": sorted(recording.ran), "runs": sorted(recording.runs),
               "modules": _sorted(recording.modules), "code": _sorted(recording.code)}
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
    parser.addoption(OPTION, metavar="FILE", help="write which repository files each test file, module body and code "
                     "file reads to FILE (`tools/affected.py` selects on it); the whole suite, from a clean working "
                     "tree, each test file in a process of its own")


def configure(config) -> None:
    """In a recording run, the controller runs each test file in a process of its own (`run_files`), which reports
    the test files that ran."""
    if _recording is None:
        return
    if _recording.ancestor == os.environ.get(TOP) and _recording.test is not None:
        _recording.top = True
    config.pluginmanager.register(hooks(), "read_stamp")


def hooks():
    """The controller's loop (`run_files`) and every process's test files that ran; pytest is imported here, not in
    every process this module records."""
    import pytest

    class Hooks:
        @pytest.hookimpl(tryfirst=True)
        def pytest_runtestloop(self, session):
            if not _recording.controller or session.testsfailed or session.config.option.collectonly:
                return None
            run_files(session)
            return True

        def pytest_runtest_logreport(self, report):
            """Its file ran, and is not covered by the record if an item did not pass."""
            file = report.nodeid.split("::")[0]
            _recording.ran.add(file)
            if report.outcome != "passed":
                _recording.unrun.add(file)

        def pytest_deselected(self, items):
            _recording.unrun.update(item.nodeid.split("::")[0] for item in items)

        def pytest_sessionfinish(self, session):
            finish(session)

    return Hooks()


def _peak_gib(memory: dict, file: str) -> float:
    """A test file's process's recorded peak (`tests/file_memory.json`): a fresh worker's and its largest unit's."""
    from tests.schedule import file_of
    return memory["fresh"] + max((row[0] for unit, row in memory["units"].items() if file_of(unit) == file), default=0)


def run_files(session) -> None:
    """Run each collected test file in a fresh pytest process (no memory carries across files), longest recorded first,
    as many at once as there are cores and their recorded peaks fit the memory budget; each one's exit status kept."""
    from tests.schedule import FILE_MEMORY, FILE_TIMES, MARGIN_GIB, read
    from tests.conftest import memory_gib
    times, memory = read(FILE_TIMES)["seconds"], read(FILE_MEMORY)
    files = sorted({item.nodeid.split("::")[0] for item in session.items},
                   key=lambda file: -sum(row[0] for unit, row in times.items() if unit.split("::")[0] == file))
    budget, logs = memory_gib() - MARGIN_GIB, Path(session.config._tmp_path_factory.getbasetemp())
    running: dict[str, tuple[subprocess.Popen, float]] = {}
    while files or running:
        held = sum(peak for _, peak in running.values())
        while files and len(running) < (os.cpu_count() or 1) and (
                not running or held + _peak_gib(memory, files[0]) <= budget):
            file = files.pop(0)
            index = len(_recording.exits) + len(running)
            log = (logs / f"file-{index}.log").open("w")
            command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q",
                       f"--basetemp={logs / f'file-{index}'}", file]
            running[file] = (subprocess.Popen(command, cwd=_recording.root, env={**os.environ, TEST: file},
                                              stdout=log, stderr=subprocess.STDOUT), _peak_gib(memory, file))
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
    """A process's end of the run: leave its row; the controller merges every process's into FILE, keeping tracked
    files and their directories. A test file whose process ended abnormally is not covered by the record; one the run
    never reached refuses it."""
    _leave()
    if not _recording.controller or hasattr(session.config, "workerinput") or session.config.option.collectonly:
        return
    _recording.finished = True
    root, rows = _recording.root, [json.loads(part.read_text()) for part in _recording.parts.glob("*.json")]
    shutil.rmtree(_recording.parts)
    blobs = _tracked(root, _recording.target)
    if blobs != _recording.blobs:
        raise RuntimeError("--record-reads: the tracked files changed during the run")
    top = [row for row in rows if row["top"]]
    crashed = {file for file, code in _recording.exits.items() if code not in (0, 1)}
    ran = {file for row in top for file in row["ran"]}
    missing = sorted(file for file in blobs if re.fullmatch(r"(.*/)?test_[^/]*\.py", file) and file not in ran | crashed)
    if missing:
        raise RuntimeError(f"--record-reads needs the whole suite; no item ran of {missing[:5]}")
    runs, modules, code = _combine(rows, blobs)
    for file in crashed:
        print(f"--record-reads: {file}'s process ended abnormally; it is not covered by the record", flush=True)
    session_reads = set.intersection(*runs.values()) if runs else set()
    unrun = {file for row in top for file in row["unrun"]} | crashed
    _recording.target.write_text(json.dumps({
        "blobs": blobs, "unrun": sorted(unrun), "session": sorted(session_reads),
        "runs": _sorted({file: reads - session_reads for file, reads in runs.items()}),
        "edges": _sorted(modules), "code": _sorted(code)}, indent=0) + "\n")


def _sorted(table: dict[str, set[str]]) -> dict[str, list[str]]:
    return {key: sorted(reads) for key, reads in sorted(table.items()) if reads}


def _combine(rows: list[dict], blobs: dict[str, str]) -> tuple[dict, dict, dict]:
    """({test file: reads}, {module: reads}, {file: reads}): everything the process running a test file, its fork
    children and its spawned descendants read, under that test file; every process's module bodies' and code files'
    reads. A spawn no recording process answers is charged as reading the whole repository (to its test file and the
    file starting it)."""
    known = set(blobs) | {parent.as_posix() for name in blobs for parent in Path(name).parents}
    runs, modules, code, flats, answered = {}, {}, {}, {}, set()

    def keep(read: str) -> str | None:
        path = read.removesuffix("**").rstrip("/")
        if read == "**" or path in known:
            return read
        # (an untracked tree: its tracked ancestor)
        for parent in Path(path).parents if read.endswith("/**") else ():
            if parent.as_posix() in known:
                return "**" if parent.as_posix() == "." else f"{parent.as_posix()}/**"
        return None

    def add(table: dict, key: str, reads) -> None:
        if key in blobs:
            table.setdefault(key, set()).update(kept for read in reads if (kept := keep(read)) and kept != key)

    children: dict[str, list[dict]] = {}
    for row in rows:
        children.setdefault(row["ancestor"], []).append(row)
        for table, name in ((modules, "modules"), (code, "code")):
            for key, reads in row[name].items():
                add(table, key, reads)

    def same(row: dict, spawn: list) -> bool:
        return row["argv"] == spawn[2] and row["cwd"] == spawn[1]

    def flat(row: dict) -> set[str]:
        """Everything the process and its descendants read: a spawn none of its children answers (one child each),
        the whole repository."""
        if row["process"] not in flats:
            own = flats[row["process"]] = set(row["runs"])
            below = [child for child in children.get(row["process"], ()) if not child["top"]]
            spawned = [child for child in below if not child["forked"]]
            for spawn in row["spawns"]:
                if answer := next((child for child in spawned if same(child, spawn) and id(child) not in answered),
                                  None):
                    answered.add(id(answer))
                elif spawn[0] is not None:
                    own.add("**")
                    add(code, spawn[0], {"**"})
            for child in below:
                own |= flat(child)
        return flats[row["process"]]

    for row in rows:
        if row["top"]:
            add(runs, row["test"], flat(row))
    return runs, modules, code


def install(root: Path = REPO) -> None:
    """Record this process's reads from now on (idempotent); call it before anything is imported. A build child
    journals its reads instead of recording edges."""
    global installed
    if installed:
        return
    installed = True
    sys.addaudithook(_record)
    if journal := os.environ.get(JOURNAL):
        atexit.register(_flush, journal)
    elif found := requested(sys.argv):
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
        frame = sys._getframe(1)
        consumers = {__file__, frame.f_code.co_filename}
        while frame is not None and frame.f_code.co_filename in consumers:
            frame = frame.f_back
        _charge(frame, [os.path.join(root, name) for name in recorded["files"]])


def _digest(path: Path) -> str:
    """The SHA-256 of a file, of a directory's sorted entry names (not hidden, not bytecode's), or 'missing'."""
    try:
        status = path.stat()
    except OSError:
        return "missing"
    key = (str(path), status.st_mtime_ns, status.st_size)
    if key not in _digests:
        _own[0] += 1
        try:
            if path.is_dir():
                names = sorted(name for name in os.listdir(path) if name != "__pycache__" and not name.startswith("."))
                _digests[key] = hashlib.sha256("\0".join(names).encode()).hexdigest()
            else:
                _digests[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        finally:
            _own[0] -= 1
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
