"""Edit-loop check of one Lean file in `formal/` through Lean's experimental `--incr-save` / `--incr-load` snapshots.

    python tools/lean_check.py <file.lean> [--save]    # --save rolls the snapshot forward to the file as it is now

Edit loop only: a module counts as checked after `lake build`, never after this. Lean maps whatever dependency files
are on disk without checking them against the snapshot, so a fingerprint (path, inode, size, mtime_ns) of every file
in `<snap>.deps` is stored at save time and a mismatch or a missing file forces a fresh save. Lake in practice
replaces outputs by new files (or hard links to other cache entries), so a changed olean has a new inode; hashing GBs
of oleans per check would cost more than the check saves. A dependency changing while a save runs (a concurrent
`lake build`) leaves no fingerprint, so the next run resaves.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

FORMAL = Path(__file__).resolve().parents[1] / "formal"
INCR = FORMAL / ".lake" / "incr"


def fingerprint(deps: Path) -> list | None:
    """None when a dependency file is gone."""
    paths = sorted(p for entry in json.loads(deps.read_text()) for p in entry.values())
    try:
        return [[p, (s := os.stat(FORMAL / p)).st_ino, s.st_size, s.st_mtime_ns] for p in paths]
    except FileNotFoundError:
        return None


def lean(source: Path, *flags: str) -> int:
    return subprocess.run(["lake", "env", "lean", *flags, str(source)], cwd=FORMAL).returncode


def save(source: Path, snap: Path, load: bool) -> int:
    new = snap.with_name(f"{snap.name}.{os.getpid()}.new")
    new_deps, fp = Path(f"{new}.deps"), fingerprint_path(snap)
    code = lean(source, f"--incr-save={new}", *([f"--incr-load={snap}"] if load else []))
    if code not in (0, 1) or not (new.exists() and new_deps.exists()):
        new.unlink(missing_ok=True)
        new_deps.unlink(missing_ok=True)
        return code or 1
    fp.unlink(missing_ok=True)      # written last: an interrupted save leaves no valid snapshot
    os.replace(new_deps, f"{snap}.deps")
    os.replace(new, snap)
    before = fingerprint(Path(f"{snap}.deps"))
    tmp = fp.with_name(fp.name + ".tmp")
    tmp.write_text(json.dumps(before))
    if fingerprint(Path(f"{snap}.deps")) == before:
        os.replace(tmp, fp)
    else:
        tmp.unlink()
    return code


def fingerprint_path(snap: Path) -> Path:
    return snap.with_name(snap.name + ".fingerprint")


def stored(snap: Path) -> list | None:
    """The snapshot's fingerprint, None when the snapshot is missing or unreadable."""
    try:
        return json.loads(fingerprint_path(snap).read_text()) if snap.exists() else None
    except (OSError, json.JSONDecodeError):
        return None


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
    old = stored(snap)
    present = old is not None and deps.exists()
    fresh = present and old == fingerprint(deps)
    if fresh and args.save:
        print("lean_check: saved (rolled forward)", flush=True)
        return save(source, snap, load=True)
    if fresh:
        print("lean_check: loaded", flush=True)
        return lean(source, f"--incr-load={snap}")
    print("lean_check: stale-resaved" if present else "lean_check: saved", flush=True)
    return save(source, snap, load=False)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
