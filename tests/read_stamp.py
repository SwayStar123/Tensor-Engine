"""What a cached result depends on: the repository files a process and its descendants have read, and the versions of
the third-party modules they imported. `install`, with ``DISK_CACHE_JOURNAL`` set, records from then on every file the
process opens for reading, every directory it lists (not the import machinery's listings of a `sys.path` directory),
every executable it starts and the `.so` it loads, and appends them at exit to that file (`sitecustomize` in a build
child's path installs it in every Python descendant); elsewhere nothing reads them, and an audit hook would run on every
`id()` of the process. A stamp holds while those files and the distribution versions are as
recorded (compared without importing: a module without a distribution, not imported in the checking process, is not
compared). Limits: stat-only probes (but the core's library, which `tests.disk_cache` stamps) are not seen, and a
same-size edit within one clock tick of a digest taken (digests are memoised on mtime and size). A ``DISK_CACHE_ROOT``
shared by checkouts with different sources rebuilds its entries alternately (sound, slow).
"""
import atexit
import functools
import hashlib
import importlib.metadata
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

JOURNAL = "DISK_CACHE_JOURNAL"
# the audit events `_record` reads (it returns first on any other)
EVENTS = frozenset({"open", "os.listdir", "os.scandir", "ctypes.dlopen", "os.exec", "subprocess.Popen",
                    "os.posix_spawn"})
REPO = Path(__file__).resolve().parents[1]
WRITING = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
_files: set[str] = set()
_versions: dict[str, str] = {}      # merged in from the entries a process read (`merge`)
_digests: dict[tuple, str] = {}
_own = [0]        # > 0 while this module reads for its own purposes (digests): not a read of the process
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


def install(journaled: bool = True) -> None:
    """Record this process's reads from now on and append them to ``DISK_CACHE_JOURNAL`` at exit, where it is set
    (idempotent; ``journaled=False`` records without one, for a process reading `_files` itself); call it before
    anything is imported."""
    global installed
    journal = os.environ.get(JOURNAL)
    if installed or journaled and not journal:
        return
    installed = True
    sys.addaudithook(_record)
    if journal:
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
    """What this process has read: {"files": absolute paths (imported, in the entries it read, and opened or listed
    where `install` recorded them), "versions": {module: version}}."""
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
