"""Identify what a Lean run reads by content, and give Lean tools an environment without the store credentials.

A file's identity is the sha256 of its bytes. A memo maps its stat (inode, size, mtime, ctime) to that hash only to skip
re-reading unchanged files: any rewrite moves mtime, so the memo can only miss a rewrite that forges timestamps.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SHARED = (".so", ".dll", ".dylib")
REPORT = "import os; print(os.environ['LEAN']); print(os.environ['LEAN_SYSROOT'])"


def tool_env() -> dict[str, str]:
    """`os.environ` without the `R2_*` credentials: Lean code (`IO.getEnv`) and its diagnostics could read them."""
    return {name: value for name, value in os.environ.items() if not name.startswith("R2_")}


def lake_path() -> str:
    """The `lake` on PATH (PATHEXT-aware, so a `.cmd` wrapper on Windows is found)."""
    found = shutil.which("lake")
    if found is None:
        raise FileNotFoundError("`lake` is not on PATH")
    return found


def compiler_files(formal: Path) -> list[Path]:
    """The `lean` binary Lake runs from ``formal`` and the shared libraries of its toolchain (Lean's compiler and
    runtime), as Lake detects them: from an empty directory, so no workspace is loaded (~0.06 s)."""
    with tempfile.TemporaryDirectory() as empty:
        done = subprocess.run([lake_path(), "--dir", empty, "env", sys.executable, "-c", REPORT], cwd=formal,
                              env=tool_env(), capture_output=True, text=True, check=True)
    lean, sysroot = (Path(line) for line in done.stdout.splitlines())
    folders = (sysroot / "bin", sysroot / "lib" / "lean")
    return [lean, *sorted(p for d in folders if d.is_dir() for p in d.iterdir() if p.suffix in SHARED)]


def file_digest(path: Path, memo: dict[str, list]) -> str:
    """sha256 of ``path``'s bytes; ``memo`` (path -> [stat identity, hash]) is read and updated."""
    stat = os.stat(path)
    key = [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    cached = memo.get(str(path))
    if cached is not None and cached[0] == key:
        return cached[1]
    with open(path, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    memo[str(path)] = [key, digest]
    return digest


def compiler_digest(formal: Path, memo: dict[str, list]) -> str:
    """One sha256 over the contents of `compiler_files`."""
    parts = "\n".join(f"{p.name} {file_digest(p, memo)}" for p in compiler_files(formal))
    return hashlib.sha256(parts.encode()).hexdigest()
