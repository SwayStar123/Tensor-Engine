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
[test files with an item that did not pass], "edges": {file: [reads]}}``, a read being a file, a directory listed
("dir/") or a tree read whole ("dir/**"). Global edges, not per test. Each import statement or `importlib.import_module`
call (cached or not; relative names resolved) is charged to the repository file executing it, each read open or listing
to the innermost repository frame (a module's source read by the import machinery is not an open), and the files of a
stamp consumed by `merge` to the innermost repository frame outside this module and its caller. The digests this module
takes are not reads. A build child's reads reach the parent through its journal and `merge`. Every descendant records
(the controller's environment carries the option and a `sitecustomize`; a fork child resets at fork and flushes in
`os._exit`) and leaves a row beside FILE, which the controller merges: a Python child's reads also go to the files that
started it (found by ancestry: the pid each process puts in its environment), and a child no recording process answers
(`-I`, `-S`, an explicit environment, a program that is not Python, a run with its own `--record-reads`) is charged as
reading the whole repository.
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
from collections.abc import Callable
from pathlib import Path

JOURNAL = "DISK_CACHE_JOURNAL"
OPTION = "--record-reads"
RECORDING = "TE_RECORD_READS"       # the output file, passed on to every process of a recording run
ANCESTOR = "TE_RECORD_ANCESTOR"     # the pid of the nearest recording process, which a descendant inherits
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
        self.edges: dict[str, set[str]] = {}     # file -> files ("dir/": listed, "dir/**": read whole)
        self.names: dict[str, str | None] = {}
        self.reads: dict[str, str | None] = {}   # path -> its read (`_read`)
        self.sites: dict[tuple, tuple] = {}      # an import call site charged -> (its code, the modules it found)
        self.parents: set[str] = set()           # the file that forked this process
        # the nearest recording process above this one (0: none)
        self.ancestor = int(os.environ.get(ANCESTOR, 0))
        # (file, working directory, arguments) of each child
        self.spawns: list[tuple[str | None, str, list[str]]] = []
        self.unrun: set[str] = set()             # test files with a skipped, failed, xfailed or deselected item
        self.ran: set[str] = set()
        self.blobs: dict[str, str] = {}
        self.finished = False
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
    """Charge the repository ``targets`` to the repository file ``_source`` finds above ``frame`` (no stack walk when
    none is in the repository)."""
    reads = {read for target in targets if (read := _read(target)) is not None}
    if reads and (source := _source(frame)) is not None:
        _recording.edges.setdefault(source, set()).update(reads - {source})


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


def _importing(real):
    def wrapper(name, globals=None, locals=None, fromlist=(), level=0):
        loaded = real(name, globals, locals, fromlist, level)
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
        loaded = real(name, package)
        if sys._getframe(0).f_back:
            _charge_site(sys._getframe(1), (name, package),
                         lambda: _modules(name, (), len(name) - len(name.lstrip(".")), package))
        return loaded
    return wrapper


def _charge_site(frame, call: tuple, modules: Callable[[], list[str]]) -> None:
    """Charge the files of an import's ``modules()`` to its importer. A call site (code, offset and arguments) in a
    repository file other than this one charges its own file each time, so it is charged again only once one of
    its modules is no longer the object it found (a stand-in replaced, a submodule bound late)."""
    code = frame.f_code if frame is not None else None
    site = (id(code), frame.f_lasti, *call) \
        if code is not None and code.co_filename != __file__ and _relative(code.co_filename) is not None else None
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
    _recording.spawns.append((_source(frame), os.path.realpath(os.fsdecode(cwd) if cwd else os.getcwd()),
                              [os.fsdecode(argument) for argument in command[1:]]))


def requested(argv: list[str]) -> tuple[str, bool] | None:
    """The FILE of ``--record-reads`` in ``argv`` (explicit: this process is a controller), else the one an ancestor's
    run passed on in the environment."""
    for position, argument in enumerate(argv):
        if argument == OPTION and position + 1 < len(argv):
            return os.path.abspath(argv[position + 1]), True
        if argument.startswith(OPTION + "="):
            return os.path.abspath(argument.split("=", 1)[1]), True
    return (os.environ[RECORDING], False) if RECORDING in os.environ else None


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
    leaves its edges there."""
    global _recording
    _recording = _Recording(Path(target), Path(root).resolve(), controller)
    os.environ[ANCESTOR] = str(os.getpid())
    if controller:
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
    """A fork child starts its own row, its edges charged also to the file that forked it."""
    recording = _recording
    recording.controller, recording.ancestor = False, os.getppid()
    os.environ[ANCESTOR] = str(os.getpid())
    recording.edges, recording.ran, recording.unrun, recording.spawns = {}, set(), set(), []
    recording.sites = {}        # (its row charges again what the parent's already did)
    recording.parents = {source} if (source := _source(sys._getframe(1))) else set()


def _flushing(real: Callable) -> Callable:
    """`os._exit` leaving this process's row first (a fork child exits through it, past `atexit`)."""
    def wrapper(status):
        try:
            _leave()
        finally:
            real(status)
    return wrapper


def _leave() -> None:
    """Leave this process's edges beside the output file."""
    recording = _recording
    if recording.finished:
        return
    if not recording.controller and (main := getattr(sys.modules.get("__main__"), "__file__", None)):
        if (relative := _relative(main)) is not None:
            recording.edges.setdefault("", set()).add(relative)
    row = {"pid": os.getpid(), "ancestor": recording.ancestor, "cwd": os.path.realpath(os.getcwd()),
           "parents": sorted(recording.parents),
           "argv": sys.orig_argv[1:], "spawns": [list(spawn) for spawn in recording.spawns],
           "unrun": sorted(recording.unrun), "ran": sorted(recording.ran),
           "edges": {file: sorted(reads) for file, reads in recording.edges.items()}}
    recording.parts.mkdir(exist_ok=True)
    (recording.parts / f"{os.getpid()}.json").write_text(json.dumps(row))


def addoption(parser) -> None:
    parser.addoption(OPTION, metavar="FILE", help="write which repository file imports, opens or lists which to FILE "
                     "(`tools/affected.py` selects on it); the whole suite, from a clean working tree")


def note(report) -> None:
    """A test report: its file ran, and is not covered by the record if an item did not pass."""
    if _recording is not None:
        file = report.nodeid.split("::")[0]
        _recording.ran.add(file)
        if report.outcome != "passed":
            _recording.unrun.add(file)


def deselected(items) -> None:
    if _recording is not None:
        _recording.unrun.update(item.nodeid.split("::")[0] for item in items)


def finish(session) -> None:
    """A process's end of the run: leave its edges; the controller merges every process's into FILE, keeping tracked
    files and their directories, and refuses a run that did not reach every test file."""
    if _recording is None:
        return
    _leave()
    if not _recording.controller or hasattr(session.config, "workerinput"):
        return
    _recording.finished = True
    root, rows = _recording.root, [json.loads(part.read_text()) for part in _recording.parts.glob("*.json")]
    shutil.rmtree(_recording.parts)
    blobs = _tracked(root, _recording.target)
    if blobs != _recording.blobs:
        raise RuntimeError("--record-reads: the tracked files changed during the run")
    ran = {file for row in rows for file in row["ran"]}
    missing = sorted(file for file in blobs if re.fullmatch(r"(.*/)?test_[^/]*\.py", file) and file not in ran)
    if missing:
        raise RuntimeError(f"--record-reads needs the whole suite; no item ran of {missing[:5]}")
    merged = _combine(rows, blobs, root)
    unrun = {file for row in rows for file in row["unrun"]}
    edges = {source: sorted(reads) for source, reads in sorted(merged.items()) if reads}
    _recording.target.write_text(json.dumps({"blobs": blobs, "unrun": sorted(unrun), "edges": edges}, indent=0) + "\n")


def _combine(rows: list[dict], blobs: dict[str, str], root: Path) -> dict[str, set[str]]:
    """{tracked file: reads}: each process's edges under the file executing them, and with everything its descendants
    read under the files that started it. A child no recording process answers is charged as reading the whole repo."""
    known = set(blobs) | {parent.as_posix() for name in blobs for parent in Path(name).parents}
    by_pid, merged, flats, answered = {row["pid"]: row for row in rows}, {}, {}, set()

    def keep(read: str) -> str | None:
        path = read.removesuffix("**").rstrip("/")
        if read == "**" or path in known:
            return read
        # (an untracked tree: its tracked ancestor)
        for parent in Path(path).parents if read.endswith("/**") else ():
            if parent.as_posix() in known:
                return "**" if parent.as_posix() == "." else f"{parent.as_posix()}/**"
        return None

    def add(source: str, reads: set[str]) -> None:
        if source in blobs:
            merged.setdefault(source, set()).update(reads - {source})

    children: dict[int, list[dict]] = {}
    for row in rows:
        children.setdefault(row["ancestor"], []).append(row)

    def same(row: dict, spawn: list) -> bool:
        return row["argv"] == spawn[2] and row["cwd"] == spawn[1]

    def flat(row: dict) -> set[str]:
        if row["pid"] in flats:
            return flats[row["pid"]]
        own = flats[row["pid"]] = set()
        for source, reads in row["edges"].items():
            kept = {read for read in map(keep, reads) if read}
            own |= kept | ({source} if source else set())
            add(source, kept)
        below = [child for child in children.get(row["pid"], ()) if not child["parents"]]
        for child in children.get(row["pid"], ()):
            own |= flat(child)
        for spawn in row["spawns"]:
            if answer := next((child for child in below if same(child, spawn) and id(child) not in answered), None):
                answered.add(id(answer))
            elif spawn[0] is not None:        # no process answered it: it read what it likes
                own.add("**")
                add(spawn[0], {"**"})
        return own

    for row in rows:
        flat(row)
    for row in rows:
        spawns = by_pid.get(row["ancestor"], {"spawns": ()})["spawns"]
        exact = [spawn[0] for spawn in spawns if same(row, spawn)]
        for starter in row["parents"] or exact or {spawn[0] for spawn in spawns}:
            add(starter or "", flats[row["pid"]])
    return merged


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
