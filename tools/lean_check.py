"""Edit-loop check of one Lean file in `formal/` through Lean's experimental `--incr-save` / `--incr-load` snapshots.

    python tools/lean_check.py <file.lean> [--save]    # --save rolls the snapshot forward to the file as it is now

Edit loop only: a module counts as checked after `lake build`, never after this. Lean maps whatever dependency files
are on disk without checking them against the snapshot, so a fingerprint (path, size, mtime_ns) of every file in
`<snap>.deps` is stored at save time and a mismatch forces a fresh save. Assumes a rebuild changes mtime (Lake writes
new files); hashing GBs of oleans per check would cost more than the check saves.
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


def fingerprint(deps: Path) -> list:
    paths = sorted(p for entry in json.loads(deps.read_text()) for p in entry.values())
    return [[p, (s := os.stat(FORMAL / p)).st_size, s.st_mtime_ns] for p in paths]


def lean(source: Path, *flags: str) -> int:
    return subprocess.run(["lake", "env", "lean", *flags, str(source)], cwd=FORMAL).returncode


def save(source: Path, snap: Path, load: bool) -> int:
    new = snap.with_name(snap.name + ".new")
    code = lean(source, f"--incr-save={new}", *([f"--incr-load={snap}"] if load else []))
    fp = snap.with_name(snap.name + ".fingerprint")
    new_deps = Path(f"{new}.deps")
    fp.write_text(json.dumps(fingerprint(new_deps)))
    os.replace(new_deps, f"{snap}.deps")
    os.replace(new, snap)
    return code


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args(argv)
    source = args.file.resolve().relative_to(FORMAL)
    snap = INCR / (".".join(source.parts) + ".snap")
    snap.parent.mkdir(parents=True, exist_ok=True)
    fp = snap.with_name(snap.name + ".fingerprint")
    present = snap.exists() and fp.exists() and Path(f"{snap}.deps").exists()
    fresh = present and json.loads(fp.read_text()) == fingerprint(Path(f"{snap}.deps"))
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
