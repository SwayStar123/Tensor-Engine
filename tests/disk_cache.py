"""A build shared by the xdist workers of one run: an entry per (name, key) under pytest's shared temp root, written
atomically by the one worker that holds the entry's lock; the others wait and read it."""
import functools
import hashlib
import importlib
import importlib.metadata
import json
import mmap
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import filelock

from tests import cached
from tests.child_process import REPO, child_env

# conftest sets it per worker; None: every call builds. Entries are pickles, so the root must be private to the user.
ROOT: Path | None = Path(os.environ["DISK_CACHE_ROOT"]).resolve() if "DISK_CACHE_ROOT" in os.environ else None
# the third-party modules `default_sources` import (`test_disk_cache` checks it against their import statements)
THIRD_PARTY = ("filelock", "highspy", "mpmath", "numpy", "pytest", "scipy", "torch")
DECLARED: dict[str, str] = {}   # entry name -> the fixture declaring its build (`tests.prebuild.shared_build`)
reading: frozenset | None = None    # the builds the running test requests; None: not a test run (a builder, a tool)


def module_version(name: str) -> str:
    """The module's ``__version__``, else its distribution's version (looked up by the module's name)."""
    return str(getattr(importlib.import_module(name), "__version__", None)  # test-select: THIRD_PARTY only
                or importlib.metadata.version(name))


def build_key(files, root: Path | None = REPO) -> str:
    """The digest of every file's path (relative to ``root``; absolute without one) and bytes, the interpreter and the
    versions of `THIRD_PARTY`, never every distribution on ``sys.path``, which differs between processes (a stray
    ``*.egg-info``). Accepted limits: a transitive dependency upgraded alone (sympy under the same torch) and a module
    imported dynamically are not keyed."""
    digest = hashlib.sha256()
    for file in sorted(files):
        name = file.relative_to(root) if root is not None else file.resolve()
        digest.update(name.as_posix().encode() + b"\0" + file.read_bytes() + b"\0")
    digest.update(sys.version.encode())
    for name in THIRD_PARTY:
        digest.update(f"{name}=={module_version(name)}\0".encode())
    return digest.hexdigest()


def default_sources() -> list[Path]:  # test-select: read as the cache key, not run
    """What the rulecheck corpus reads: the engine package, the tests helpers and `test_rulecheck.py`."""
    package = [p for p in (REPO / "tensor_engine").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    helpers = [p for p in (REPO / "tests").glob("*.py") if not p.name.startswith("test_") and p.name != "conftest.py"]
    return [*package, *helpers, REPO / "tests" / "test_rulecheck.py"]


@functools.cache
def source_key(variable: str = "DISK_CACHE_SOURCE_KEY", sources=default_sources) -> str:
    """The key of ``sources()``, or the environment's ``variable``: conftest fixes it once per run, so a file edited or
    a package installed while the run goes on cannot give its workers different keys (and the corpus two builds)."""
    return os.environ.get(variable) or build_key(sources())


def _read(path: Path) -> memoryview | None:
    """The entry's body, or None when it is missing or does not match its checksum."""
    try:
        with open(path, "rb") as file:      # mapped, not read: the workers share the pages
            data = memoryview(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))
    except (FileNotFoundError, ValueError):     # missing, or empty (nothing to map)
        return None
    body = data[64:]
    return body if hashlib.sha256(body).hexdigest().encode() == data[:64] else None


_BUILD = ("import importlib, json, pathlib, sys\n"
          "module, function = sys.argv[1].split(':')\n"
          "body = getattr(importlib.import_module(module), function)(*json.loads(sys.argv[2]))\n"
          "loaded = [getattr(m, '__file__', None) for m in list(sys.modules.values())]\n"
          "cache = importlib.import_module('tests.disk_cache')\n"
          "cache.check_keyed(loaded)\n"
          "cache.write(pathlib.Path(sys.argv[3]), body)\n")


def check_keyed(loaded=None, keyed=None) -> None:
    """Raise if a repository module this build process imported (``loaded``: their files; default: `sys.modules`'s;
    files read without an import are not seen) is not among the sources its entry is keyed on (``keyed``: resolved
    paths; default: ``DISK_CACHE_SOURCES``'s, unset outside a `payload` build). Builders that spawn processes call it
    in each."""
    if keyed is None:
        if "DISK_CACHE_SOURCES" not in os.environ:
            return
        keyed = {Path(p) for p in json.loads(Path(os.environ["DISK_CACHE_SOURCES"]).read_text())}
    files = loaded if loaded is not None else [getattr(m, "__file__", None) for m in list(sys.modules.values())]
    files = {Path(f).resolve() for f in files if f and os.path.isabs(f)}   # torch's op namespaces name relative files
    outside = sorted(str(f) for f in files if f.is_relative_to(REPO) and f not in keyed)
    if outside:
        raise RuntimeError(f"the build loaded repository files its entry is not keyed on: {outside}")


def check_declared(name: str) -> None:
    """Raise if a test that does not request the build declaring the entry ``name`` reads it."""
    if reading is not None and DECLARED.get(name) not in reading:
        raise RuntimeError(f"the entry {name!r} is read in a test only by one that requests its build's fixture "
                           f"({DECLARED.get(name) or 'none declares it'}; `tests.prebuild.shared_build`)")


def entry(name: str, builder: str, parse=lambda body: body):
    """The accessor of an entry: ``parse(payload(name, builder))``, kept until the module's end (`tests.cached`), each
    call checked as `payload` checks (so cache an entry's reads here, never around `payload`)."""
    load = cached.cache(lambda: parse(payload(name, builder)))

    def read():
        check_declared(name)
        return load()
    return read


def payload(name: str, builder: str, args: tuple = (), sources=None) -> memoryview | bytes:
    """The bytes ``module:function(*args)`` returns, shared through an entry keyed on ``builder``, ``args`` and the
    ``sources`` (default: `default_sources`); the build fails if it imports a repository module outside them. It runs
    in a fresh interpreter, so no patch of the caller reaches it, and the worker that waited keeps no build memory. In a
    test run, only a test that requests the build declaring ``name`` reads it."""
    check_declared(name)
    module, function = builder.split(":")
    if ROOT is None:
        return getattr(importlib.import_module(module), function)(*args)  # test-select: the caller's own module
    sources = None if sources is None else list(sources)
    keyed = source_key() if sources is None else build_key(sources, None)
    sources = default_sources() if sources is None else sources
    key = hashlib.sha256("\0".join([keyed, builder, json.dumps(args)]).encode()).hexdigest()

    def build(temp: Path) -> None:
        listing = Path(f"{temp}.sources")
        listing.write_text(json.dumps([str(p.resolve()) for p in sources]))
        try:
            done = subprocess.run([sys.executable, "-c", _BUILD,  # test-select: the caller's own module
                                   builder, json.dumps(args), str(temp)], cwd=REPO,
                                  stderr=subprocess.PIPE, text=True,
                                  env=child_env(DISK_CACHE_ROOT=str(ROOT), DISK_CACHE_SOURCES=str(listing)))
        finally:
            listing.unlink(missing_ok=True)
        if done.returncode:
            raise RuntimeError(f"building {name} with {builder} failed:\n{done.stderr}")
    return shared(ROOT / "disk_cache" / f"{name}-{key}.bin", build)


def shared(path: Path, build) -> memoryview:
    """The entry at ``path`` (a file under `ROOT`): read, else built by the one process holding its lock
    (``build(temp)`` writes the checksum and body to the file ``temp``, as `write` does; the others wait and read it),
    then moved into place atomically."""
    body = _read(path)
    if body is not None:
        return body
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with filelock.FileLock(f"{path}.lock"):
        body = _read(path)              # another worker may have built it while this one waited
        if body is None:
            fd, temp = tempfile.mkstemp(dir=path.parent)
            os.close(fd)
            try:
                build(Path(temp))
                # on Windows this fails while another process maps a damaged entry being rebuilt (a rare, loud failure)
                os.replace(temp, path)
            finally:
                Path(temp).unlink(missing_ok=True)
            body = _read(path)
            if body is None:
                raise RuntimeError(f"the entry {path.name} does not match its checksum right after it was built")
    return body


def write(path: Path, body: bytes) -> None:
    """Write an entry: its body after the body's checksum (what `_read` checks)."""
    path.write_bytes(hashlib.sha256(body).hexdigest().encode() + body)
