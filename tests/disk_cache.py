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

# conftest sets it per worker; None: every call builds. Entries are pickles, so the root must be private to the user.
ROOT: Path | None = Path(os.environ["DISK_CACHE_ROOT"]).resolve() if "DISK_CACHE_ROOT" in os.environ else None
REPO = Path(__file__).resolve().parent.parent


def build_key(files, root: Path = REPO) -> str:
    """The digest of every file's relative path and bytes, the interpreter and the installed distributions."""
    digest = hashlib.sha256()
    for file in sorted(files):
        digest.update(file.relative_to(root).as_posix().encode() + b"\0" + file.read_bytes() + b"\0")
    digest.update(sys.version.encode())
    named = ((d.metadata["Name"], d.version) for d in importlib.metadata.distributions() if d.metadata is not None)
    for name, version in sorted((n, v) for n, v in named if n):
        digest.update(f"{name}=={version}\0".encode())
    return digest.hexdigest()


def default_sources() -> list[Path]:
    """What the rulecheck corpus reads: the engine package, the tests helpers and `test_rulecheck.py`."""
    package = [p for p in (REPO / "tensor_engine").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    helpers = [p for p in (REPO / "tests").glob("*.py") if not p.name.startswith("test_") and p.name != "conftest.py"]
    return [*package, *helpers, REPO / "tests" / "test_rulecheck.py"]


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
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / f"{name}-{key}.bin"
    body = _read(path)
    if body is not None:
        return body
    with filelock.FileLock(f"{path}.lock"):
        body = _read(path)              # another worker may have built it while this one waited
        if body is None:
            fd, temp = tempfile.mkstemp(dir=folder)
            os.close(fd)
            python_path = os.pathsep.join([str(REPO), *filter(None, [os.environ.get("PYTHONPATH")])])
            try:
                done = subprocess.run([sys.executable, "-c", _BUILD, builder, json.dumps(args), temp], cwd=REPO,
                                      stderr=subprocess.PIPE, text=True,
                                      env={**os.environ, "PYTHONPATH": python_path, "DISK_CACHE_ROOT": str(ROOT)})
                if done.returncode:
                    raise RuntimeError(f"building {name} with {builder} failed:\n{done.stderr}")
                # on Windows this fails while another process maps a damaged entry being rebuilt (a rare, loud failure)
                os.replace(temp, path)
            finally:
                Path(temp).unlink(missing_ok=True)
            body = _read(path)
            if body is None:
                raise RuntimeError(f"the entry {path.name} does not match its checksum right after it was built")
    return body
