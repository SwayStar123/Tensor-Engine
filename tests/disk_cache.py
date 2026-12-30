"""A build shared by the xdist workers of one run: an entry per (name, key) under pytest's shared temp root, written
atomically by the first worker to ask, which holds the entry's lock; the others wait and read it. An entry is keyed on
what the build is asked (builder, arguments, env, interpreter) and carries the stamp of the repository files
and third-party versions its build process and their descendants read (`tests.read_stamp`): one whose stamp no longer
holds is rebuilt, so an edit to a file the build never read leaves it valid."""
import hashlib
import importlib
import json
import mmap
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import filelock
import pytest

from tests import cached, read_stamp
from tests.child_process import REPO, child_env

# conftest sets it per worker; None: every call builds. Entries are pickles, so the root must be private to the user.
ROOT: Path | None = Path(os.environ["DISK_CACHE_ROOT"]).resolve() if "DISK_CACHE_ROOT" in os.environ else None
RUN_NONCE = pytest.StashKey[str]()  # controller-generated, even when xdist's run UID is supplied by the user


def build_key(files, root: Path | None = REPO) -> str:
    """The digest of every file's path (relative to ``root``; absolute without one) and bytes."""
    digest = hashlib.sha256()
    for file in sorted(files):
        name = file.relative_to(root) if root is not None else file.resolve()
        digest.update(name.as_posix().encode() + b"\0" + file.read_bytes() + b"\0")
    return digest.hexdigest()


def repo_input(name: str, is_dir: bool) -> bool:
    """Whether a repository path a build read is part of its stamp: not a hidden or bytecode path."""
    return not any(part != "." and part.startswith(".") or part == "__pycache__" for part in name.split("/"))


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
    """The entry's body, or None when it is missing, does not match its checksum or its stamp no longer holds. The file
    is the checksum, the body, the stamp (JSON) and the stamp's length."""
    try:
        with open(path, "rb") as file:      # mapped, not read: the workers share the pages
            data = memoryview(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))
    except (FileNotFoundError, ValueError):     # missing, or empty (nothing to map)
        return None
    end = len(data) - 8 - int.from_bytes(data[-8:], "big")
    if end < 64:
        return None
    body = data[64:end]
    if hashlib.sha256(body).hexdigest().encode() != data[:64]:
        return None
    try:
        recorded = json.loads(bytes(data[end:-8]))
    except ValueError:
        return None
    if not read_stamp.holds(REPO, recorded):
        return None
    read_stamp.merge(REPO, recorded)       # a build that reads this entry depends on what it read
    return body


# every Python descendant journals its reads; then the sitecustomize it shadows runs
SITECUSTOMIZE = """from tests import read_stamp
read_stamp.install()
import importlib.machinery, importlib.util, os, sys
here = os.path.abspath(os.path.dirname(__file__))
spec = importlib.machinery.PathFinder.find_spec("sitecustomize", [p for p in sys.path if os.path.abspath(p or ".") != here])
if spec is not None:
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
"""
_BUILD = ("from tests import read_stamp\n"
          "read_stamp.install()\n"
          "import hashlib, importlib, json, sys\n"
          "module, function = sys.argv[1].split(':')\n"
          "body = getattr(importlib.import_module(module), function)(*json.loads(sys.argv[2]))\n"
          "open(sys.argv[3], 'wb').write(hashlib.sha256(body).hexdigest().encode() + body)\n")


def entry(name: str, builder: str, parse=lambda body: body):
    """The accessor of an entry: ``parse(payload(name, builder))``, kept until the module's end (`tests.cached`)."""
    return cached.cache(lambda: parse(payload(name, builder)))


def payload(name: str, builder: str, args: tuple = (), env=None, wait: bool = True) -> memoryview | bytes | None:
    """The bytes ``module:function(*args)`` returns, shared through an entry keyed on ``builder``, ``args``, ``env``,
    the interpreter and the core's sources digest (none: unavailable), valid while the repository files its build read (a Python process of it and its descendants) are as
    they were. It runs in a fresh interpreter, so no patch of the caller reaches it, and the worker that waited keeps no
    build memory. ``env``: variables set in that interpreter over the caller's, None unsetting one (a numerical
    configuration), which then builds even without a root (every call rebuilds without one). ``wait`` False: None while
    another caller builds the entry, instead of waiting for it."""
    module, function = builder.split(":")
    if ROOT is None and env is None:
        return getattr(importlib.import_module(module), function)(*args)
    env = dict(sorted((env or {}).items()))
    if owned := {"DISK_CACHE_ROOT", read_stamp.JOURNAL, read_stamp.BUILD_ROOT} & env.keys():
        raise ValueError(f"env sets the cache's own variables {sorted(owned)}")
    from tensor_engine import core, core_sources
    built = core_sources.digest() if core.available() else None     # the core the build runs on, by its sources
    key = hashlib.sha256("\0".join([sys.version, builder, json.dumps(args), json.dumps(env),
                                    json.dumps(built)]).encode()).hexdigest()
    if ROOT is None:
        with tempfile.TemporaryDirectory() as root:
            return bytes(_entry(Path(root), name, key, builder, args, env, wait))
    return _entry(ROOT, name, key, builder, args, env, wait)


def _with(base: dict, env: dict) -> dict:
    """``base`` with ``env``'s variables set, and those it maps to None unset."""
    return {**{name: value for name, value in base.items() if name not in env},
            **{name: value for name, value in env.items() if value is not None}}


def _entry(root: Path, name: str, key: str, builder: str, args: tuple, env: dict, wait: bool
           ) -> memoryview | bytes | None:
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
        return _built(path, name, root, builder, args, env) if body is None else body
    finally:
        lock.release()


def _built(path: Path, name: str, root: Path, builder: str, args: tuple, env: dict) -> memoryview | bytes:
    """``path``'s entry, built now (its caller holds its lock); the body alone, stored nowhere, when a file it read was
    modified while it was built."""
    from tensor_engine import core
    fd, temp = tempfile.mkstemp(dir=path.parent)
    os.close(fd)
    journal = Path(f"{temp}.reads")
    journal.touch()
    marker = Path(f"{temp}.start")
    site = Path(tempfile.mkdtemp())
    (site / "sitecustomize.py").write_text(SITECUSTOMIZE)
    try:
        environ = _with(child_env(DISK_CACHE_ROOT=str(root), **{read_stamp.JOURNAL: str(journal),
                                                          read_stamp.BUILD_ROOT: str(REPO)}), env)
        environ["PYTHONPATH"] = os.pathsep.join([str(site), *filter(None, [environ.get("PYTHONPATH")])])
        marker.touch()
        start = marker.stat().st_mtime_ns       # (the file system's clock, as the files' mtimes)
        done = subprocess.run([sys.executable, "-c", _BUILD, builder, json.dumps(args), temp], cwd=REPO,
                              stderr=subprocess.PIPE, text=True, env=environ)
        if done.returncode:
            raise RuntimeError(f"building {name} with {builder} failed (exit {done.returncode}):\n{done.stderr}")
        recorded = read_stamp.journal(journal)
        if not recorded["files"]:
            raise RuntimeError(f"building {name} with {builder} left no record of what it read")
        # the core's library is probed by `exists`, which no audit event reports
        stamped = read_stamp.stamp(REPO, recorded, repo_input, (core.LIBRARY,))
        read_stamp.merge(REPO, stamped)
        if not recorded["complete"]:
            sys.audit("tests.disk_cache.failed", journal)
            return Path(temp).read_bytes()[64:]
        if "" in stamped["files"].values() or read_stamp.modified_since(REPO, stamped, start):
            sys.audit("tests.disk_cache.unstable", journal)
            return Path(temp).read_bytes()[64:]
        recorded = json.dumps(stamped).encode()
        with open(temp, "ab") as file:
            file.write(recorded + len(recorded).to_bytes(8, "big"))
        # on Windows this fails while another process maps a damaged entry being rebuilt (a rare, loud failure)
        os.replace(temp, path)
    except BaseException:
        sys.audit("tests.disk_cache.failed", journal)    # a caught failure can still affect test selection
        raise
    finally:
        Path(temp).unlink(missing_ok=True)
        journal.unlink(missing_ok=True)
        marker.unlink(missing_ok=True)
        # rmtree opens the private site's bytecode directory relative to a descriptor. These
        # are the recorder's own reads, not unresolvable inputs of the calling computation.
        token = read_stamp._own.set(True)
        try:
            shutil.rmtree(site, ignore_errors=True)
        finally:
            read_stamp._own.reset(token)
    body = _read(path)
    if body is None:
        raise RuntimeError(f"the entry {path.name} does not match its checksum right after it was built")
    return body
