"""A build shared by the xdist workers of one run: an entry per (name, key) under pytest's shared temp root, written
atomically by the first worker to ask, which holds the entry's lock; the others wait and read it."""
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
import pytest

from tests import cached
from tests.child_process import REPO, child_env

# conftest sets it per worker; None: every call builds. Entries are pickles, so the root must be private to the user.
ROOT: Path | None = Path(os.environ["DISK_CACHE_ROOT"]).resolve() if "DISK_CACHE_ROOT" in os.environ else None
# the third-party modules `default_sources` import (`test_disk_cache` checks it against their import statements)
THIRD_PARTY = ("_pytest", "filelock", "highspy", "numpy", "pytest", "scipy", "torch", "xdist")
RUN_NONCE = pytest.StashKey[str]()  # controller-generated, even when xdist's run UID is supplied by the user


def module_version(name: str) -> str:
    """The module's ``__version__``, else its distribution's version (looked up by the module's name)."""
    return str(getattr(importlib.import_module(name), "__version__", None)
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


def default_sources() -> list[Path]:
    """What the rulecheck corpus reads: the engine package, the tests helpers and `test_rulecheck.py`."""
    package = [p for p in (REPO / "tensor_engine").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    helpers = [p for p in (REPO / "tests").glob("*.py") if not p.name.startswith("test_") and p.name != "conftest.py"]
    return [*package, *helpers, REPO / "tests" / "test_rulecheck.py"]


@functools.cache
def source_key() -> str:
    """`default_sources`' key, or ``DISK_CACHE_SOURCE_KEY``: conftest fixes it once per run, so a file edited or a
    package installed while the run goes on cannot give its workers different keys (and the corpus two builds)."""
    return os.environ.get("DISK_CACHE_SOURCE_KEY") or build_key(default_sources())


def run_root(config) -> Path:
    """The run's base temp (an xdist worker's parent)."""
    base = config._tmp_path_factory.getbasetemp()
    return base.parent if hasattr(config, "workerinput") else base


def cache_root(config) -> Path:
    """Where the processes of a run share entries: ``DISK_CACHE_ROOT``, else `run_root`."""
    if "DISK_CACHE_ROOT" in os.environ:
        return Path(os.environ["DISK_CACHE_ROOT"]).resolve()
    return run_root(config)


def _read(path: Path) -> memoryview | None:
    """The entry's body, or None when it is missing or does not match its checksum."""
    try:
        with open(path, "rb") as file:      # mapped, not read: the workers share the pages
            data = memoryview(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))
    except (FileNotFoundError, ValueError):     # missing, or empty (nothing to map)
        return None
    body = data[64:]
    return body if hashlib.sha256(body).hexdigest().encode() == data[:64] else None


_BUILD = ("import hashlib, importlib, json, sys\n"
          "module, function = sys.argv[1].split(':')\n"
          "body = getattr(importlib.import_module(module), function)(*json.loads(sys.argv[2]))\n"
          "loaded = [getattr(m, '__file__', None) for m in list(sys.modules.values())]\n"
          "importlib.import_module('tests.disk_cache').check_keyed(loaded)\n"
          "open(sys.argv[3], 'wb').write(hashlib.sha256(body).hexdigest().encode() + body)\n")


def check_keyed(loaded=None) -> None:
    """Raise if a repository module this build process imported (``loaded``: their files; default: `sys.modules`'s;
    files read without an import are not seen) is not among the sources its entry is keyed on (``DISK_CACHE_SOURCES``;
    unset outside a `payload` build). Builders that spawn processes call it in each."""
    if "DISK_CACHE_SOURCES" not in os.environ:
        return
    keyed = set(json.loads(Path(os.environ["DISK_CACHE_SOURCES"]).read_text()))
    files = loaded if loaded is not None else [getattr(m, "__file__", None) for m in list(sys.modules.values())]
    files = {Path(f).resolve() for f in files if f and os.path.isabs(f)}   # torch's op namespaces name relative files
    outside = sorted(str(f) for f in files if f.is_relative_to(REPO) and str(f) not in keyed)
    if outside:
        raise RuntimeError(f"the build loaded repository files its entry is not keyed on: {outside}")


def entry(name: str, builder: str, parse=lambda body: body):
    """The accessor of an entry: ``parse(payload(name, builder))``, kept until the module's end (`tests.cached`)."""
    return cached.cache(lambda: parse(payload(name, builder)))


def payload(name: str, builder: str, args: tuple = (), sources=None, env=None, wait: bool = True
            ) -> memoryview | bytes | None:
    """The bytes ``module:function(*args)`` returns, shared through an entry keyed on ``builder``, ``args``, ``env``
    and the ``sources`` (default: `default_sources`); the build fails if it imports a repository module outside them. It
    runs in a fresh interpreter, so no patch of the caller reaches it, and the worker that waited keeps no build memory.
    ``env``: variables set in that interpreter over the caller's, None unsetting one (a numerical configuration),
    which then builds even without a root (every call rebuilds without one). ``wait`` False: None while another caller
    builds the entry, instead of waiting for it."""
    module, function = builder.split(":")
    if ROOT is None and env is None:
        return getattr(importlib.import_module(module), function)(*args)
    sources = None if sources is None else list(sources)
    keyed = source_key() if sources is None else build_key(sources, None)
    sources = default_sources() if sources is None else sources
    env = dict(sorted((env or {}).items()))
    if owned := {"DISK_CACHE_ROOT", "DISK_CACHE_SOURCES"} & env.keys():
        raise ValueError(f"env sets the cache's own variables {sorted(owned)}")
    key = hashlib.sha256("\0".join([keyed, builder, json.dumps(args), json.dumps(env)]).encode()).hexdigest()
    if ROOT is None:
        with tempfile.TemporaryDirectory() as root:
            return bytes(_entry(Path(root), name, key, builder, args, sources, env, wait))
    return _entry(ROOT, name, key, builder, args, sources, env, wait)


def _with(base: dict, env: dict) -> dict:
    """``base`` with ``env``'s variables set, and those it maps to None unset."""
    return {**{name: value for name, value in base.items() if name not in env},
            **{name: value for name, value in env.items() if value is not None}}


def _entry(root: Path, name: str, key: str, builder: str, args: tuple, sources: list, env: dict,
           wait: bool) -> memoryview | bytes | None:
    """The entry of ``name`` and ``key`` under ``root``, built by the one caller holding its lock (None for a caller not
    to ``wait`` while another holds it)."""
    folder = root / "disk_cache"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / f"{name}-{key}.bin"
    body = _read(path)
    if body is not None:
        return body
    lock = filelock.FileLock(f"{path}.lock")
    try:
        lock.acquire(timeout=-1 if wait else 0)
    except filelock.Timeout:
        return None
    try:
        body = _read(path)              # another worker may have built it while this one waited
        return _built(path, name, root, builder, args, sources, env) if body is None else body
    finally:
        lock.release()


def _built(path: Path, name: str, root: Path, builder: str, args: tuple, sources: list, env: dict) -> memoryview:
    """``path``'s entry, built now (its caller holds its lock)."""
    fd, temp = tempfile.mkstemp(dir=path.parent)
    os.close(fd)
    listing = Path(f"{temp}.sources")
    listing.write_text(json.dumps([str(p.resolve()) for p in sources]))
    try:
        done = subprocess.run([sys.executable, "-c", _BUILD, builder, json.dumps(args), temp], cwd=REPO,
                              stderr=subprocess.PIPE, text=True,
                              env=_with(child_env(DISK_CACHE_ROOT=str(root), DISK_CACHE_SOURCES=str(listing)), env))
        if done.returncode:
            raise RuntimeError(f"building {name} with {builder} failed:\n{done.stderr}")
        # on Windows this fails while another process maps a damaged entry being rebuilt (a rare, loud failure)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
        listing.unlink(missing_ok=True)
    body = _read(path)
    if body is None:
        raise RuntimeError(f"the entry {path.name} does not match its checksum right after it was built")
    return body
