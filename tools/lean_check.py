"""Edit-loop check of one Lean file in `formal/` through Lean's experimental `--incr-save` / `--incr-load` snapshots.

    python tools/lean_check.py <file.lean> [--save]    # --save rolls the snapshot forward to the file as it is now

Edit loop only: a module counts as checked after `lake build`, never after this. Lean maps whatever dependency files are
on disk without checking them against the snapshot, so a fingerprint is stored at save time and a mismatch forces a fresh
save. A snapshot goes stale when the content (sha256, memoised in `.lake/incr/digests.json`) of a dependency or of the
compiler (`lean` and its shared libraries) changes, or lean-toolchain, lakefile.toml, lake-manifest.json, the
LEAN_/LAKE_/ELAN_ environment or the snapshot file itself. A changed header (imports) needs no entry: Lean itself falls
back to a full run. `lake env lean` skips Lake's module setup, so the save path takes the lakefile's `leanOptions`,
plugins and dynlibs from `lake setup-file` and the load path replays them; `moreLeanArgs` / `weakLeanArgs` cannot be
reproduced and are refused. Lean runs without the R2_* credentials. One check of a file at a time (lock file); if a
dependency changed while Lean ran, the result is discarded (exit 3, no snapshot published).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # this checkout, not the editable install
from tools import lean_identity  # noqa: E402

FORMAL = ROOT / "formal"
INCR = FORMAL / ".lake" / "incr"
DISCARDED = 3
UNREPRODUCIBLE = ("moreLeanArgs", "weakLeanArgs")


@contextlib.contextmanager
def locked(path: Path):
    """Exclusive lock on ``path`` until the block ends."""
    with open(path, "ab") as handle:
        if os.name == "nt":
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)  # waits ~10 s, then raises
        else:
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def read_json(path: Path):
    """The JSON in ``path``, None when it is missing or unreadable."""
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def refuse_unreproducible() -> None:
    if (FORMAL / "lakefile.lean").exists():
        raise SystemExit("lean_check: lakefile.lean cannot be read, use lakefile.toml")
    lakefile = tomllib.loads((FORMAL / "lakefile.toml").read_text())
    for table in (lakefile, *lakefile.get("lean_lib", [])):
        if (bad := [key for key in UNREPRODUCIBLE if key in table]):
            raise SystemExit(f"lean_check: lean_check can't reproduce {bad[0]} from the lakefile; use `lake build`")


def dep_digests(deps: Path, memo: dict) -> dict | None:
    """Content hash of every dependency file; None when one is gone."""
    try:
        paths = sorted({p for entry in json.loads(deps.read_text()) for p in entry.values()})
        return {p: lean_identity.file_digest(FORMAL / p, memo) for p in paths}
    except FileNotFoundError:
        return None


def own_rows(snap: Path) -> list:
    return [[str(f), (s := os.stat(f)).st_ino, s.st_size] for f in (snap, Path(f"{snap}.deps"))]


def config_identity(memo: dict) -> list:
    files = [lean_identity.file_digest(FORMAL / name, memo)
             for name in ("lean-toolchain", "lakefile.toml", "lake-manifest.json")]
    env = sorted([k, v] for k, v in lean_identity.tool_env().items() if k.startswith(("LEAN_", "LAKE_", "ELAN_")))
    return [files, env, lean_identity.compiler_digest(FORMAL, memo)]


def current(snap: Path, config: list, memo: dict) -> list | None:
    digests = dep_digests(Path(f"{snap}.deps"), memo)
    return None if digests is None else [digests, own_rows(snap), config]


def setup_args(source: Path) -> list[str]:
    """Lean flags Lake would pass for ``source``: its options, plugins and dynlibs (builds stale imports first)."""
    done = subprocess.run([lean_identity.lake_path(), "setup-file", str(source)], cwd=FORMAL, env=lean_identity.tool_env(),
                          capture_output=True, text=True, check=True)
    setup = json.loads(done.stdout)
    options = [f"-D{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in setup["options"].items()]
    return [*options, *(f"--plugin={p}" for p in setup["plugins"]), *(f"--load-dynlib={p}" for p in setup["dynlibs"])]


def lean(source: Path, *flags: str) -> int:
    return subprocess.run([lean_identity.lake_path(), "env", "lean", *flags, str(source)], cwd=FORMAL,
                          env=lean_identity.tool_env()).returncode


def moved(before: dict, after: dict | None) -> bool:
    """Whether a dependency present in both was rebuilt, or one of ``before`` is gone."""
    return after is None or any(after.get(path, digest) != digest for path, digest in before.items())


def discard() -> int:
    print("lean_check: inputs changed during the check; result discarded", flush=True)
    return DISCARDED


def fingerprint_path(snap: Path) -> Path:
    return snap.with_name(snap.name + ".fingerprint")


def stored(snap: Path) -> dict | None:
    """The snapshot's fingerprint ({"inputs", "args"}), None when the snapshot is missing or the fingerprint unreadable."""
    return read_json(fingerprint_path(snap)) if snap.exists() else None


def save(source: Path, snap: Path, load: bool, config: list, memo: dict, args: list[str]) -> int:
    new = snap.with_name(f"{snap.name}.{os.getpid()}.new")
    new_deps, fp, deps = Path(f"{new}.deps"), fingerprint_path(snap), Path(f"{snap}.deps")
    before = dep_digests(deps, memo) or {}
    try:
        code = lean(source, *args, f"--incr-save={new}", *([f"--incr-load={snap}"] if load else []))
        made = new.exists() and new_deps.exists()
        after = dep_digests(new_deps if made else deps, memo) if made or before else {}
        if moved(before, after):        # checked first: a load of a rebuilt dependency can crash
            return discard()
        if code not in (0, 1) or not made:
            print("lean_check: lean left no snapshot, old one kept", flush=True)
            return code or 1
        fp.unlink(missing_ok=True)      # written last: an interrupted save leaves no valid snapshot
        os.replace(new_deps, deps)
        os.replace(new, snap)
    finally:
        for leftover in snap.parent.glob(f"{new.name}*"):       # also Lean's own temporary after a crash
            leftover.unlink()
    write_atomic(fp, json.dumps({"inputs": [after, own_rows(snap), config], "args": args}))
    return code


def run(source: Path, snap: Path, roll: bool, memo: dict) -> int:
    old, config = stored(snap), config_identity(memo)
    present = old is not None and Path(f"{snap}.deps").exists()

    def fresh() -> bool:
        return present and old["inputs"] == current(snap, config, memo)

    if not roll and fresh():
        print("lean_check: loaded", flush=True)
        before = dep_digests(Path(f"{snap}.deps"), memo)
        code = lean(source, *old["args"], f"--incr-load={snap}")
        return discard() if moved(before, dep_digests(Path(f"{snap}.deps"), memo)) else code
    args = setup_args(source)       # may rebuild imports: freshness is judged after it
    load = fresh()
    print("lean_check: saved (rolled forward)" if load else "lean_check: stale-resaved" if present else "lean_check: saved",
          flush=True)
    return save(source, snap, load, config, memo, args)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args(argv)
    if not args.file.resolve().is_relative_to(FORMAL):
        parser.error(f"{args.file} is not under {FORMAL}")
    refuse_unreproducible()
    source = args.file.resolve().relative_to(FORMAL)
    snap = INCR / (".".join(source.with_suffix("").parts) + ".snap")
    snap.parent.mkdir(parents=True, exist_ok=True)
    memo_path = INCR / "digests.json"
    with locked(snap.with_name(snap.name + ".lock")):
        memo = read_json(memo_path) or {}
        before = json.dumps(memo)
        try:
            return run(source, snap, args.save, memo)
        finally:
            if json.dumps(memo) != before:
                write_atomic(memo_path, json.dumps(memo))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
