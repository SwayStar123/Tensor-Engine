"""A stand-in `leantar` for tests, and the archives it unpacks (JSON of file name -> hex), so no test needs a toolchain."""
import json
import os
import sys
from pathlib import Path

from tools import lean_artifact

SOURCE = """import json, sys
roots = [arg for before, arg in zip(sys.argv, sys.argv[1:]) if before == "-C"]
for name, body in json.load(open(json.load(sys.stdin)[0]["file"])).items():
    open(roots[0] + "/" + name, "wb").write(bytes.fromhex(body))
"""


def fake_executable(folder: Path, name: str, source: str) -> None:
    """A Python script run by this interpreter, launched as ``name`` (POSIX) or ``name.cmd`` (Windows)."""
    folder.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        (folder / f"{name}.py").write_text(source)
        (folder / f"{name}.cmd").write_text(f'@"{sys.executable}" "{folder / (name + ".py")}" %*\n')
    else:
        (folder / name).write_text(f"#!{sys.executable}\n{source}")
        (folder / name).chmod(0o755)


def install_leantar(sysroot: Path) -> Path:
    """Put the stand-in at ``sysroot``/bin/leantar."""
    fake_executable(sysroot / "bin", "leantar", SOURCE)
    return sysroot / "bin" / "leantar"


def archive(stem: str, olean: bytes | None = None, recorded: bytes | None = None) -> bytes:
    """A module archive in the stand-in `leantar`'s format (JSON: file name -> hex): the trace and ``olean``, which
    the trace records as ``recorded`` (default: itself)."""
    olean = f"{stem} olean".encode() if olean is None else olean
    named = lean_artifact.lake_hash(olean if recorded is None else recorded) + ".olean"
    trace = json.dumps({"depHash": "0" * 16, "outputs": {"o": [named], "m": False}}).encode()
    return json.dumps({f"{stem}.trace": trace.hex(), f"{stem}.olean": olean.hex()}).encode()
