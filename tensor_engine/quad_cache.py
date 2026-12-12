"""Private, persistent memo of successful verified Gaussian quadratures, never a table of float estimates.

The key hashes the loaded core and the entire request (program, parameter box, output slots and grid).
The entry binds the reply to that key: stale, swapped or damaged files are misses. No ownership or permission
check is made: the owner must trust writers of this directory; the checksum is not authentication. Set
TE_QUAD_CACHE to a private directory to relocate it or to the empty string to disable it.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import time
import warnings
from contextlib import suppress
from pathlib import Path

from . import core

# Direct mapped: at most 2^16 slots of 4 KiB, across all core versions. Collisions only cost a miss.
ENTRY_BYTES = 4096
CHECKSUM_BYTES = 32


def lookup(text: str) -> tuple[Path | None, bytes, str | None]:
    root = os.environ.get("TE_QUAD_CACHE")
    if root == "" or core.LIBRARY_HASH is None or os.environ.get("TE_CORE_LOG"):
        return None, b"", None
    key = hashlib.sha256(core.LIBRARY_HASH + text.encode("ascii")).digest()
    path = None
    try:
        directory = Path(root) if root else Path.home() / ".cache" / "tensor-engine" / "quad"
        path = directory / f"te-quad-{key[:2].hex()}.bin"
        with suppress(FileNotFoundError):
            with path.open("rb") as file:
                checksum = file.read(CHECKSUM_BYTES)
                body = file.read(ENTRY_BYTES)
            if hashlib.sha256(key + body).digest() == checksum:
                return path, key, body.decode("ascii")
    except (OSError, RuntimeError) as error:
        warnings.warn(f"Cannot read the quadrature cache; running the core: {error}", stacklevel=2)
    return path, key, None


def store(path: Path, key: bytes, answer: str) -> None:
    """Atomic replacement: concurrent cold readers may both compute, but never read a partial result."""
    body = answer.encode("ascii")
    if len(body) + CHECKSUM_BYTES > ENTRY_BYTES:
        return
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Reclaim staging files abandoned by crashes, not concurrent publications.
        for part in path.parent.glob(".te-quad-*.part"):
            with suppress(FileNotFoundError):
                if time.time() - part.stat().st_mtime > 86400:
                    part.unlink()
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".te-quad-", suffix=".part", delete=False) as f:
            f.write(hashlib.sha256(key + body).digest())
            f.write(body)
        os.replace(f.name, path)
    except OSError as error:
        warnings.warn(f"Cannot cache the core's quadrature: {error}", stacklevel=2)
