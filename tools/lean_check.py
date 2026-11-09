"""Edit-loop check of one Lean file in `formal/` through Lean's experimental `--incr-save` / `--incr-load` snapshots.

    python tools/lean_check.py <file.lean> [--save]    # --save rolls the snapshot forward to the file as it is now

Edit loop only: a module counts as checked after `lake build`, never after this. Lean maps whatever dependency files are
on disk without checking them against the snapshot, so a fingerprint of every file in `<snap>.deps` (path, inode, size,
ctime_ns), the snapshot's own inode and size, and the config (hashes of lean-toolchain, lakefile.toml and lake-
manifest.json, ELAN_TOOLCHAIN, identity of the lean binary) is stored at save time; a mismatch or a missing file forces
a fresh save. A changed header (imports) needs no entry: Lean itself falls back to a full run. ctime moves even when
Lake hard-links an old cache artifact into place, and a dependency whose ctime is newer than the start of the saving run
is not recorded at all (the snapshot may hold the old olean). Hashing GBs of oleans per check would cost more than the
check saves. Concurrent checks of one file are otherwise not coordinated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

FORMAL = Path(__file__).resolve().parents[1] / "formal"
INCR = FORMAL / ".lake" / "incr"


def dep_rows(deps: Path) -> list | None:
    """One row per dependency file; None when one is gone."""
    paths = sorted(p for entry in json.loads(deps.read_text()) for p in entry.values())
    try:
        return [[p, (s := os.stat(FORMAL / p)).st_ino, s.st_size, s.st_ctime_ns] for p in paths]
    except FileNotFoundError:
        return None


def own_rows(snap: Path) -> list:
    return [[str(f), (s := os.stat(f)).st_ino, s.st_size] for f in (snap, Path(f"{snap}.deps"))]


def config_identity() -> list:
    """Hashes of the Lake config files, the elan override and the stat identity of the lean binary in use."""
    manifest = FORMAL / "lake-manifest.json"
    blobs = [(FORMAL / "lean-toolchain").read_bytes(), (FORMAL / "lakefile.toml").read_bytes(),
             manifest.read_bytes() if manifest.exists() else b""]
    files = [hashlib.sha256(blob).hexdigest() for blob in blobs]
    # elan resolves the toolchain `lake env lean` runs (file and ELAN_TOOLCHAIN) in ms; `lake env` would load Mathlib's
    # workspace (~0.9 s)
    lean = subprocess.run(["elan", "which", "lean"], cwd=FORMAL, capture_output=True, text=True, check=True)
    binary = os.stat(lean.stdout.strip())
    return [files, os.environ.get("ELAN_TOOLCHAIN"), [binary.st_ino, binary.st_size, binary.st_ctime_ns]]


def current(snap: Path, config: list) -> list | None:
    rows = dep_rows(Path(f"{snap}.deps"))
    return None if rows is None else rows + own_rows(snap) + [config]


def lean(source: Path, *flags: str) -> int:
    return subprocess.run(["lake", "env", "lean", *flags, str(source)], cwd=FORMAL).returncode


def fingerprint_path(snap: Path) -> Path:
    return snap.with_name(snap.name + ".fingerprint")


def stored(snap: Path) -> list | None:
    """The snapshot's fingerprint, None when the snapshot is missing or unreadable."""
    try:
        return json.loads(fingerprint_path(snap).read_text()) if snap.exists() else None
    except (OSError, json.JSONDecodeError):
        return None


def save(source: Path, snap: Path, load: bool, config: list) -> int:
    new = snap.with_name(f"{snap.name}.{os.getpid()}.new")
    new_deps, fp = Path(f"{new}.deps"), fingerprint_path(snap)
    start = time.time_ns()
    try:
        code = lean(source, f"--incr-save={new}", *([f"--incr-load={snap}"] if load else []))
        if code not in (0, 1) or not (new.exists() and new_deps.exists()):
            print("lean_check: lean left no snapshot, old one kept", flush=True)
            return code or 1
        fp.unlink(missing_ok=True)      # written last: an interrupted save leaves no valid snapshot
        os.replace(new_deps, f"{snap}.deps")
        os.replace(new, snap)
    finally:
        new.unlink(missing_ok=True)
        new_deps.unlink(missing_ok=True)
    rows = dep_rows(Path(f"{snap}.deps"))
    if rows is None or any(row[3] > start for row in rows):
        print("lean_check: a dependency changed during the run, snapshot not kept fresh", flush=True)
        return code
    tmp = fp.with_name(fp.name + ".tmp")
    tmp.write_text(json.dumps(rows + own_rows(snap) + [config]))
    os.replace(tmp, fp)
    return code


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args(argv)
    if not args.file.resolve().is_relative_to(FORMAL):
        parser.error(f"{args.file} is not under {FORMAL}")
    source = args.file.resolve().relative_to(FORMAL)
    snap = INCR / (".".join(source.with_suffix("").parts) + ".snap")
    snap.parent.mkdir(parents=True, exist_ok=True)
    deps = Path(f"{snap}.deps")
    old, config = stored(snap), config_identity()
    present = old is not None and deps.exists()
    fresh = present and old == current(snap, config)
    if fresh and args.save:
        print("lean_check: saved (rolled forward)", flush=True)
        return save(source, snap, load=True, config=config)
    if fresh:
        print("lean_check: loaded", flush=True)
        return lean(source, f"--incr-load={snap}")
    print("lean_check: stale-resaved" if present else "lean_check: saved", flush=True)
    return save(source, snap, load=False, config=config)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
