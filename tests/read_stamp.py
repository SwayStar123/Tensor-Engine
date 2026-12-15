"""What a cached result depends on, and what a test file reads.

Stamps: `install` records, in every Python process that has it, each file opened for reading, each directory listed
(not the import machinery's), each executable started and each `.so` loaded; with ``DISK_CACHE_JOURNAL`` set it appends
them at exit to that file (`tests.disk_cache`'s build children). A stamp holds while those files and the distribution
versions are as recorded (compared without importing: a module without a distribution, not imported in the checking
process, is not compared). Limits: stat-only probes (but the core's library, which `tests.disk_cache` stamps) are not
seen, and a same-size edit within one clock tick of a digest taken (digests are memoised on mtime and size). A
``DISK_CACHE_ROOT`` shared by checkouts with different sources rebuilds its entries alternately (sound, slow).
"""
import atexit
import contextlib
import functools
import hashlib
import importlib.metadata
import json
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path

JOURNAL = "DISK_CACHE_JOURNAL"
# (os.spawn* and pty.spawn fork and exec: the exec event is theirs)
SPAWNS = ("subprocess.Popen", "os.system", "os.posix_spawn", "os.exec")
LISTINGS = ("os.listdir", "os.scandir")
PROGRAMS = (*SPAWNS, "ctypes.dlopen")
# the audit events `_record` reads (it returns first on any other: `sys._getframe` alone fires per import)
EVENTS = frozenset({"open", "ctypes.dlopen", *LISTINGS, *SPAWNS})
REPO = Path(__file__).resolve().parents[1]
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
