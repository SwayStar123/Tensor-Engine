"""Private, persistent memo of successful verified Gaussian quadratures, never a table of float estimates.

The key hashes the loaded core and the entire request (program, parameter box, output slots and grid).
The entry binds the reply to that key: stale, swapped or damaged files are misses. As with the executable,
the owner must trust writers of this directory; the checksum is not authentication. Set TE_QUAD_CACHE to a
private directory to relocate it or to the empty string to disable it. A miss always runs the core.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import warnings
from contextlib import suppress
from pathlib import Path

from . import core


def _store(path: Path, key: bytes, body: bytes) -> None:
    """Atomic replacement: concurrent cold readers may both compute, but never read a partial result."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        entry = Path(tmp) / "reply"
        entry.write_bytes(hashlib.sha256(key + body).digest() + body)
        os.replace(entry, path)


def quad(text: str) -> str:
    root = os.environ.get("TE_QUAD_CACHE")
    if root == "" or core.LIBRARY_HASH is None or os.environ.get("TE_CORE_LOG"):
        return core.ask(text)
    directory = Path(root) if root else Path.home() / ".cache" / "tensor-engine" / "quad"
    key = hashlib.sha256(core.LIBRARY_HASH + text.encode("ascii")).digest()
    path = directory / key.hex()
    try:
        with suppress(FileNotFoundError):
            data = path.read_bytes()
            checksum, body = data[:32], data[32:]
            if hashlib.sha256(key + body).digest() == checksum:
                return body.decode("ascii")
    except OSError as error:
        warnings.warn(f"Cannot read the quadrature cache; running the core: {error}", stacklevel=2)
        return core.ask(text)
    answer = core.ask(text)
    try:
        _store(path, key, answer.encode("ascii"))
    except OSError as error:
        warnings.warn(f"Cannot cache the core's quadrature: {error}", stacklevel=2)
    return answer
