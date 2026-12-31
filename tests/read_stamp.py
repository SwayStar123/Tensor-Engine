"""What a cached result depends on: the repository files a process and its descendants have read, and the versions of
the third-party modules they imported. `install` records from then on every file the process opens for reading, every
directory it lists (not the import machinery's listings of a `sys.path` directory), every executable it starts and the
`.so` it loads; with ``DISK_CACHE_JOURNAL`` set it appends them at exit to that file (`sitecustomize` in a build child's
path installs it in every Python descendant). Only journaled processes and the coverage map (`tests.map_mode`) install
it: elsewhere its audit hook would run on every `id()` of the process. A stamp holds while those files and the distribution versions are as
recorded (compared without importing: a module without a distribution, not imported in the checking process, is not
compared). Limits: stat-only probes (but the core's library, which `tests.disk_cache` stamps) are not seen.
As with the read itself, assume no concurrent writes during an observation. A ``DISK_CACHE_ROOT``
shared by checkouts with different sources rebuilds its entries alternately (sound, slow).
"""
import atexit
import functools
import hashlib
import importlib.metadata
import json
import os
import stat
import sys
from contextvars import ContextVar
from pathlib import Path

JOURNAL = "DISK_CACHE_JOURNAL"
BUILD_ROOT = "DISK_CACHE_BUILD_ROOT"
_root = os.environ.get(BUILD_ROOT)
_complete = True
INCOMPLETE = frozenset({"os.fork", "os.forkpty", "tests.disk_cache.failed", "tests.disk_cache.unstable"})
_observed: dict[str, str] = {}     # absolute path -> digest when read in a build; "" on disagreement
# the audit events `_record` reads (it returns first on any other)
EVENTS = frozenset({"open", "os.listdir", "os.scandir", "ctypes.dlopen", "os.exec", "subprocess.Popen",
                    "os.posix_spawn"})
REPO = Path(__file__).resolve().parents[1]
WRITING = os.O_WRONLY | os.O_TRUNC
_files: set[str] = set()
_versions: dict[str, str] = {}      # merged in from the entries a process read (`merge`)
_own = ContextVar("digesting", default=False)    # ignore a digest's own reads, not another thread's
installed = False


def _by_import_machinery(directory) -> bool:
    """Only importlib's own finder cache. Application discovery (e.g. pkgutil) is a real read."""
    if os.path.abspath(directory) not in {os.path.abspath(entry or ".") for entry in sys.path}:
        return False
    frame = sys._getframe(2)
    while frame is not None:
        module = (frame.f_globals.get("__name__") or "").partition(".")[0]
        if module not in ("os", "pathlib", "glob"):
            # Stop at the listing's caller: repository initializers also have importlib ancestors.
            return module in ("importlib", "_frozen_importlib_external") and frame.f_code.co_name == "_fill_cache"
        frame = frame.f_back
    return False


def _record(event: str, args: tuple) -> None:
    global _complete
    if event in INCOMPLETE:
        _complete = False     # enclosing builders cannot certify a failed child or an unjournalled fork
        return
    if event not in EVENTS or not args or _own.get():
        return
    path = args[0]
    if event == "open":
        mode, flags = args[1], args[2]
        if (set(mode) & set("wax") and "+" not in mode if isinstance(mode, str) else flags & WRITING):
            return
    if event == "subprocess.Popen" and path is None and isinstance(args[1], (list, tuple)) and args[1]:
        path = args[1][0]
    if path is None and event in ("os.listdir", "os.scandir"):
        path = "."
    if isinstance(path, int):
        # A descriptor may have been opened before this recording. In particular os.listdir and
        # os.scandir accept a directory fd. Do not treat it as a stable argument across processes.
        try:
            path = os.readlink(f"/proc/self/fd/{path}")
        except OSError:
            _complete = False
            sys.audit("tests.read_stamp.uncertain")
            return
        if not os.path.isabs(path):
            return     # a pipe or socket
        if path.startswith((_root or str(REPO)) + os.sep) or path == (_root or str(REPO)):
            _complete = False
            sys.audit("tests.read_stamp.uncertain")
    if not isinstance(path, (str, bytes, os.PathLike)):
        return     # dlopen of the process itself
    path = os.fsdecode(path)
    if event == "open" and path.endswith(".pyc"):
        # A first source import probes a missing bytecode path then creates it. Stamp the
        # source even if the loader runs bytecode without registering a module.
        caller = sys._getframe(1)
        if (caller.f_code.co_name == "get_data" and caller.f_code.co_filename == "<frozen importlib._bootstrap_external>"
                and caller.f_back and caller.f_back.f_code.co_name == "get_code"
                and isinstance(caller.f_locals.get("self"), importlib.machinery.SourceFileLoader)):
            path = caller.f_locals["self"].path
    if event == "open" and args[1] is None and not os.path.isabs(path) and os.open in os.supports_dir_fd:
        # The os.open audit event omits dir_fd. Even a plausible path relative to cwd is not evidence.
        _complete = False
        sys.audit("tests.read_stamp.uncertain")
        return
    if event == "subprocess.Popen":
        if os.sep not in path:
            return     # a program found on PATH, a shell command line
        path = os.path.join(os.fsdecode(args[2] or ""), path)
    if event in ("os.listdir", "os.scandir") and _by_import_machinery(path):
        return
    # abspath normalizes ".." lexically, before symlinks are traversed. Credit the actual
    # filesystem target and refuse to certify a route whose parents could change its meaning.
    raw = os.fspath(path)
    if not os.path.isabs(raw):
        sys.audit("tests.read_stamp.relative", os.getcwd())
    path = os.path.abspath(raw)
    if os.pardir in raw.split(os.sep):
        target = os.path.realpath(raw)
        if any(p == root or p.startswith(root + os.sep) for p in (path, target)
               for root in filter(None, (_root, str(REPO)))):
            _complete = False
            sys.audit("tests.read_stamp.uncertain")
            _files.add(target)
    _files.add(path)
    if _root and not (path == _root or path.startswith(_root + os.sep)):
        resolved = os.path.realpath(raw)
        if resolved == _root or resolved.startswith(_root + os.sep):
            _complete = False
            _files.add(resolved)
        return
    if _root:
        try:
            digest = _digest(Path(path))
        except OSError:
            digest = ""
        _observe(_observed, path, digest)


def _observe(table, path, digest):
    table[path] = digest if table.get(path, digest) == digest else ""


def install() -> None:
    """Record this process's reads from now on (idempotent); call it before anything is imported. With
    ``DISK_CACHE_JOURNAL`` set the reads are appended to that file at exit."""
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
    # Our own distribution scan is not application discovery (it enumerates sys.path).
    token = _own.set(True)
    try:
        if found := _distributions().get(name):
            return _dist_version(found[0])
    finally:
        _own.reset(token)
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
        os.write(fd, (json.dumps(dict(record(), observed=_observed, complete=_complete)) + "\n").encode())
    finally:
        os.close(fd)


def journal(path: Path) -> dict:
    """The union of the records every process appended to ``path``."""
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    observed = {}
    for line in lines:
        for name, digest in line["observed"].items():
            _observe(observed, name, digest)
    return {"observed": observed, "complete": all(line["complete"] for line in lines),
            "files": sorted({file for line in lines for file in line["files"]}),
            "versions": {name: version for line in lines for name, version in line["versions"].items()}}


def merge(root: Path, recorded: dict) -> None:
    """Count the reads of a stamp under ``root`` (an entry this process used) as this process's own."""
    if _root:
        for name, digest in recorded["files"].items():
            _observe(_observed, str(root / name), digest)
    _files.update(str(root / name) for name in recorded["files"])
    _versions.update(recorded["versions"])


def _digest(path: Path, *, on_link=None) -> str:
    """The mode and digest of a file or directory listing, or the stat error for an inaccessible path."""
    try:
        node = path.lstat()     # a no-follow open distinguishes a missing path from a dangling link
    except OSError as error:
        # Non-strict realpath can return the original spelling after failed
        # traversal. Check for an actual link in the ancestors in that case.
        if on_link is not None and any(parent.is_symlink() for parent in path.parents):
            on_link()
        return f"lstat:{error.errno}"
    if on_link is not None and stat.S_ISLNK(node.st_mode):
        on_link()
    resolved = os.path.realpath(path)
    target = resolved if resolved != str(path) else ""
    try:
        status = path.stat() if stat.S_ISLNK(node.st_mode) else node
    except OSError as error:
        return f"{node.st_mode}:{target}:stat:{error.errno}"
    if not (stat.S_ISDIR(status.st_mode) or stat.S_ISREG(status.st_mode)):
        return ""     # do not digest devices or consume a pipe
    # Do not authorize a hit with an earlier observation, even on the same inode:
    # ordinary writers can restore mtime, and a link target can change outside the directory.
    token = _own.set(True)
    try:
        if stat.S_ISDIR(status.st_mode):
            with os.scandir(path) as entries:
                listing = [(entry.name, entry.inode(), entry.stat(follow_symlinks=False).st_mode,
                            entry.is_dir(), entry.is_file()) for entry in entries]
            # is_dir/is_file follow entry links; a target can change outside this directory.
            if on_link is not None and any(stat.S_ISLNK(entry[2]) for entry in listing):
                on_link()
            digest = hashlib.sha256(json.dumps(listing).encode())
        else:
            digest = hashlib.sha256(path.read_bytes())
        return f"{node.st_mode, status.st_mode}:{target}:{digest.hexdigest()}"
    except OSError:
        return ""   # cannot certify this observation
    finally:
        _own.reset(token)


def stamp(root: Path, recorded: dict, extra: tuple[Path, ...] = ()) -> dict:
    """The digests of all recorded paths and extras under root, and the recorded versions."""
    root, files = root.resolve(), {}
    for path in [*recorded["files"], *map(str, extra)]:
        # Credit changes to both the path that was opened and the file it resolved to.
        for source in {path, os.path.realpath(path)}:
            try:
                name = Path(source).relative_to(root).as_posix()
            except ValueError:
                continue
            _observe(files, name, _digest(root / name))
            if source == path and path in recorded.get("observed", {}):
                _observe(files, name, recorded["observed"][path])
    return {"files": files, "versions": recorded["versions"]}


def modified_since(root: Path, recorded: dict, start: int) -> bool:
    """Whether a stamped file or directory was modified at or after ``start`` (an mtime from the file system's
    clock)."""
    return any(file.exists() and file.stat().st_mtime_ns >= start
               for file in (root / name for name in recorded["files"]))


def holds(root: Path, recorded: dict) -> bool:
    """Whether every stamped path of ``root`` still has its digest and every module its version."""
    try:
        if any(not digest or _digest(root / name) != digest for name, digest in recorded["files"].items()):
            return False
    except OSError:
        return False
    return all(module_version(name) in (None, version) for name, version in recorded["versions"].items())
