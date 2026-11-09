"""Identify what a Lean run reads by content, and give Lean tools an environment without the store credentials.

A file's identity is the sha256 of its bytes. A memo maps its stat (inode, size, mtime, ctime) to that hash only to skip
re-reading unchanged files: any rewrite moves mtime, so the memo can only miss a rewrite that forges timestamps. The
memo lives in `formal/.lake/digests.json`, shared by every tool that digests files.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

LIBRARY = re.compile(r".*\.(so(\.\d+)*|dll|dylib|a|lib)")      # shared and static libraries of the toolchain
PROXIES = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")
REPORT = "import os; print(os.environ['LEAN']); print(os.environ['LEAN_SYSROOT'])"


def tool_env() -> dict[str, str]:
    """`os.environ` without the `R2_*` credentials and the userinfo of proxy URLs: Lean code (`IO.getEnv`) and its
    diagnostics could read them."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("R2_")}
    for name in PROXIES:
        if name in env and "@" in (parts := urlsplit(env[name])).netloc:
            env[name] = urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))
    return env


def lake_path() -> str:
    """The `lake` on PATH (PATHEXT-aware, so a `.cmd` wrapper on Windows is found)."""
    found = shutil.which("lake")
    if found is None:
        raise FileNotFoundError("`lake` is not on PATH")
    return found


def compiler_files(formal: Path) -> list[Path]:
    """The `lean` binary Lake runs from ``formal`` first, then every file native objects depend on: the toolchain's
    `bin/` (clang, linker, ...), its libraries and its headers. Lake finds them from an empty directory, so no workspace
    is loaded (~0.06 s)."""
    with tempfile.TemporaryDirectory() as empty:
        done = subprocess.run([lake_path(), "--dir", empty, "env", sys.executable, "-c", REPORT], cwd=formal,
                              env=tool_env(), capture_output=True, text=True, check=True)
    lean, sysroot = (Path(line) for line in done.stdout.splitlines())

    def files(folder: Path, keep=lambda p: True) -> list[Path]:
        return sorted(p for p in folder.iterdir() if p.is_file() and keep(p)) if folder.is_dir() else []

    rest = [*files(sysroot / "bin"), *files(sysroot / "lib" / "lean", lambda p: LIBRARY.fullmatch(p.name)),
            *files(sysroot / "include" / "lean")]
    return [lean, *(p for p in rest if p != lean)]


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
    parts = "\n".join(f"{p.parent.name}/{p.name} {file_digest(p, memo)}" for p in compiler_files(formal))
    return hashlib.sha256(parts.encode()).hexdigest()


@contextlib.contextmanager
def memoised(formal: Path):
    """The digest memo of ``formal`` (a fresh one if the file is missing or unreadable), saved atomically if changed."""
    path = formal / ".lake" / "digests.json"
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        loaded = None
    memo = {k: v for k, v in loaded.items() if isinstance(v, list) and len(v) == 2} if isinstance(loaded, dict) else {}
    before = json.dumps(memo)
    try:
        yield memo
    finally:
        if json.dumps(memo) != before:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(memo), encoding="utf-8")
            os.replace(tmp, path)
