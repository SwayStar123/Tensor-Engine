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

ROOT: Path | None = Path(os.environ["DISK_CACHE_ROOT"]) if "DISK_CACHE_ROOT" in os.environ else None  # conftest sets it per worker; None: every call builds
REPO = Path(__file__).resolve().parent.parent


def build_key(files, root: Path = REPO) -> str:
    """The digest of every file's relative path and bytes, the interpreter and the installed distributions."""
    digest = hashlib.sha256()
    for file in sorted(files):
        digest.update(file.relative_to(root).as_posix().encode() + b"\0" + file.read_bytes() + b"\0")
    digest.update(sys.version.encode())
    for name, version in sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()):
        digest.update(f"{name}=={version}\0".encode())
    return digest.hexdigest()


def default_sources() -> list[Path]:
    """What the rulecheck corpus reads: the engine package, and every tests helper (the topic modules, which are
    `test_*.py` files, only through `test_rulecheck.py`)."""
    package = [p for p in (REPO / "tensor_engine").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    tests = [p for p in (REPO / "tests").glob("*.py") if not p.name.startswith("test_") or p.name == "test_rulecheck.py"]
    return [*package, *tests]


@functools.cache
def source_key() -> str:
    return build_key(default_sources())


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
          "open(sys.argv[3], 'wb').write(hashlib.sha256(body).hexdigest().encode() + body)\n")


def payload(name: str, key: str, builder: str, args: tuple = ()) -> memoryview | bytes:
    """The bytes ``module:function(*args)`` returns, shared through the entry ``name`` at ``key``. The builder runs in
    a fresh interpreter, so no patch of the caller reaches it, and the worker that waited on it keeps no build memory."""
    module, function = builder.split(":")
    if ROOT is None:
        return getattr(importlib.import_module(module), function)(*args)
    folder = ROOT / "disk_cache"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}-{key}.bin"
    body = _read(path)
    if body is not None:
        return body
    with filelock.FileLock(f"{path}.lock"):
        body = _read(path)              # another worker may have built it while this one waited
        if body is None:
            fd, temp = tempfile.mkstemp(dir=folder)
            os.close(fd)
            subprocess.run([sys.executable, "-c", _BUILD, builder, json.dumps(args), temp], check=True, cwd=REPO,
                           env={**os.environ, "PYTHONPATH": str(REPO), "DISK_CACHE_ROOT": str(ROOT)})
            os.replace(temp, path)
            body = _read(path)
    return body
