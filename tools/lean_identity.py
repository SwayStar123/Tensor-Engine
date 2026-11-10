"""Identify what a Lean run reads by content, and give Lean tools an environment without the store credentials.

A file's identity is the sha256 of its bytes. On POSIX a memo maps its stat (inode, size, mtime, ctime) to that hash to
skip re-reading unchanged files: ctime is the inode change time, set by the kernel on every write and not settable by
user code, so no replacement, timestamp-preserving or not, keeps the key. On Windows st_ctime is the creation time, so
there is no such key and every file is hashed in full. The memo lives in `formal/.lake/digests.json`, shared by every
tool that digests files. Toolchains must be elan's (immutable): `elan_sysroot` refuses any other.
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


def stat_key_sound(os_name: str) -> bool:
    """Whether a stat key identifies content (see the module docstring)."""
    return os_name != "nt"


STAT_KEY_SOUND = stat_key_sound(os.name)


def tool_env(proxy_credentials: bool = False) -> dict[str, str]:
    """`os.environ` without the `R2_*` credentials and (unless ``proxy_credentials``) the userinfo of proxy URLs: Lean
    code (`IO.getEnv`) and its diagnostics could read them. Only a tool that must authenticate to the proxy itself
    keeps them."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("R2_")}
    for name in () if proxy_credentials else PROXIES:
        if name in env and "@" in (parts := urlsplit(env[name])).netloc:
            env[name] = urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))
    return env


def lake_path() -> str:
    """The `lake` on PATH (PATHEXT-aware, so a `.cmd` wrapper on Windows is found)."""
    found = shutil.which("lake")
    if found is None:
        raise FileNotFoundError("`lake` is not on PATH")
    return found


class ToolchainError(Exception):
    """The toolchain is not one elan installed, so its immutability cannot be assumed."""


def compiler_files(formal: Path) -> list[Path]:
    """The `lean` binary Lake runs from ``formal`` (ToolchainError unless it lies in `LEAN_SYSROOT/bin`) first, then
    every file native objects depend on: the toolchain's `bin/` (clang, linker, ...), `include/lean`, the libraries in
    `lib/lean` and everything else under `lib/` (crt objects, libc++, clang's headers). Lake finds them from an empty
    directory, so no workspace is loaded (~0.06 s)."""
    with tempfile.TemporaryDirectory() as empty:
        done = subprocess.run([lake_path(), "--dir", empty, "env", sys.executable, "-c", REPORT], cwd=formal,
                              env=tool_env(), capture_output=True, text=True, check=True)
    lean, sysroot = (Path(line) for line in done.stdout.splitlines())
    if lean.parent != sysroot / "bin":
        raise ToolchainError(f"{lean} is not in {sysroot / 'bin'}: refusing to hash a toolchain it does not belong to")

    def files(folder: Path, keep=lambda p: True) -> list[Path]:
        return sorted(p for p in folder.iterdir() if p.is_file() and keep(p)) if folder.is_dir() else []

    lib, lean_lib = sysroot / "lib", sysroot / "lib" / "lean"
    rest = [*files(sysroot / "bin"), *files(lean_lib, lambda p: LIBRARY.fullmatch(p.name)),
            *files(sysroot / "include" / "lean"), *sorted(outside(lib, lean_lib))]
    return [lean, *(p for p in rest if p != lean)]


def outside(root: Path, skip: Path):
    """Every regular file under ``root`` except under ``skip`` (pruned, not walked: lib/lean holds ~45k oleans)."""
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if Path(folder, d) != skip]
        yield from (path for name in names if (path := Path(folder, name)).is_file())


def file_digest(path: Path, memo: dict[str, list]) -> str:
    """sha256 of ``path``'s bytes; ``memo`` (path -> [stat identity, hash]) is read and updated where STAT_KEY_SOUND."""
    stat = os.stat(path)
    key = [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    cached = memo.get(str(path))
    if STAT_KEY_SOUND and cached is not None and cached[0] == key:
        return cached[1]
    with open(path, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if STAT_KEY_SOUND:
        memo[str(path)] = [key, digest]
    return digest


def elan_sysroot(files: list[Path]) -> Path:
    """The sysroot of `compiler_files`, checked to be an elan-installed toolchain: a real directory directly under
    `$ELAN_HOME/toolchains` (`elan toolchain link` makes a symlink there, to a mutable build)."""
    sysroot = files[0].parent.parent
    home = Path(os.environ.get("ELAN_HOME") or Path.home() / ".elan")
    toolchains = Path(os.path.realpath(home / "toolchains"))
    if sysroot.is_symlink() or Path(os.path.realpath(sysroot)).parent != toolchains:
        raise ToolchainError(f"{sysroot} is not a toolchain elan installed under {toolchains}: refusing to trust it")
    return sysroot


def compiler_digest(formal: Path, memo: dict[str, list]) -> str:
    """One sha256 over the contents of `compiler_files`."""
    files = compiler_files(formal)
    sysroot = files[0].parent.parent
    names = [(p.relative_to(sysroot) if p.is_relative_to(sysroot) else Path(p.name)).as_posix() for p in files]
    parts = "\n".join(f"{name} {file_digest(p, memo)}" for name, p in zip(names, files))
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
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_text(json.dumps(memo), encoding="utf-8")
                os.replace(tmp, path)
            except OSError as error:      # only a cache: never mask the caller's own exception
                print(f"lean_identity: digest memo not saved: {error}", file=sys.stderr)
