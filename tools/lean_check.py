"""Edit-loop check of one Lean file in `formal/` through Lean's experimental `--incr-save` / `--incr-load` snapshots.

    python tools/lean_check.py <file.lean> [--save]    # --save rolls the snapshot forward to the file as it is now

`lean_check` speeds up the edit loop; `python tools/lean_cache.py build` is the verification of record: a proof counts
as checked only after it. Lean maps dependency files without checking them against the snapshot, so every call runs
`lake setup-file` (it rebuilds stale imports like `lake build`) and loads a snapshot only if its stored fingerprint
equals the current one: content (sha256) of its dependencies, the import artifacts and plugins/dynlibs `setup-file`
names, the sources of the target's project imports, the `leanOptions` flags, compiler, lean-toolchain,
lakefile.toml, lake-manifest.json, the LEAN_/LAKE_/ELAN_ environment and the snapshot and its `.deps` (read in full).
Anything else is a fresh save. A change to any of these while Lean ran discards the result (exit 3, nothing
published); after a save, a new dependency must be a pre-run import artifact or lie in the toolchain.
`lean_cache.guard_toolchain(clear=False)` runs first: it refuses a foreign, changed or unrecorded toolchain.

Refused before Lean runs, whatever cannot be reproduced exactly: `moreLeanArgs`/`weakLeanArgs`, `srcDir`,
lakefile.lean, a target behind a symlink, a `setup-file` module name or package other than the path's and the root
package's, and any file in the target's project import closure whose raw text (comments and strings included, so
nothing hides a use) names a way to run code or read inputs while elaborating (`READERS`). Not covered: environment outside LEAN_/LAKE_/ELAN_ and a
file changed and restored within one run. One check per file at a time (lock file), without the R2_* credentials.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import filelock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # this checkout, not the editable install
from tools import lean_cache, lean_identity  # noqa: E402
from tools.lean_import_closure import imports  # noqa: E402

FORMAL = ROOT / "formal"
INCR = FORMAL / ".lake" / "incr"
DISCARDED = "lean_check: inputs changed during the check; result discarded"
UNREPRODUCIBLE = ("moreLeanArgs", "weakLeanArgs")
# evaluation, elaborators, initialisers, file inclusion and the IO / System namespaces: untracked inputs
READERS = re.compile(r"#eval|@\[\s*init|\b(?:run_cmd|run_elab|run_meta|initialize|builtin_\w+|include_str|include_bytes|elab"
                     r"|elab_rules|\w*Elab\w*|IO|System|unsafe\w*|implemented_by|extern)\b")


def read_json(path: Path):
    """The JSON in ``path``; None when it is missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def refuse_unreproducible() -> str:
    """Refuse what the root package's configuration (the owner of every module here) makes unreproducible; its name."""
    if (FORMAL / "lakefile.lean").exists():
        raise SystemExit("lean_check: lakefile.lean cannot be read, use lakefile.toml")
    try:
        lakefile = tomllib.loads((FORMAL / "lakefile.toml").read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise SystemExit(f"lean_check: lakefile.toml is invalid: {error}") from error
    if "name" not in lakefile:
        raise SystemExit("lean_check: lakefile.toml names no package")
    tables = [lakefile, *(t for v in lakefile.values() if isinstance(v, list) for t in v if isinstance(t, dict))]
    for table in tables:
        if (bad := [key for key in UNREPRODUCIBLE if key in table]):
            raise SystemExit(f"lean_check: lean_check can't reproduce {bad[0]} from the lakefile; use `lake build`")
        options = table.get("leanOptions", {})
        if not isinstance(options, dict) or any(isinstance(v, (dict, list)) for v in options.values()):
            raise SystemExit("lean_check: leanOptions must be a table of scalars to be passed as `-D` flags")
        if table.get("srcDir", ".") != ".":
            raise SystemExit("lean_check: srcDir would rename modules; use `lake build`")
    return lakefile["name"]


def source_digests(source: Path) -> dict[str, str]:
    """sha256 of the target and of every project module it imports, transitively; refuses a file that can read files
    or processes while elaborating."""
    found, todo = {}, [source]
    while todo:
        path = todo.pop()
        if path.as_posix() in found:
            continue
        try:
            data = (FORMAL / path).read_bytes()
        except FileNotFoundError:
            raise SystemExit(f"lean_check: {path} is missing") from None
        text = data.decode(errors="replace")
        if (bad := READERS.search(text)):
            raise SystemExit(f"lean_check: {path} names {bad[0]}, which can read inputs lean_check cannot track; use `lake build`")
        found[path.as_posix()] = hashlib.sha256(data).hexdigest()
        todo += [rel for module in imports(text) if (FORMAL / (rel := Path(*module.split(".")).with_suffix(".lean"))).is_file()]
    return found


def imported(sources: dict, source: Path) -> dict:
    """The fingerprint's part of ``sources``: the target itself changes between loads, its imports must not."""
    return {path: digest for path, digest in sources.items() if path != source.as_posix()}


def key(path) -> str:
    return os.path.normcase(os.path.normpath(FORMAL / path))


def digests(paths, memo: dict) -> dict | None:
    """Content hash by normalised path; None when a file is gone."""
    try:
        return {p: lean_identity.file_digest(Path(p), memo) for p in sorted({key(p) for p in paths})}
    except FileNotFoundError:
        return None


def deps_paths(deps: Path) -> list[str] | None:
    """The files a `.deps` names; None when it is missing, truncated or not a list of path tables."""
    doc = read_json(deps)
    if not isinstance(doc, list) or not all(isinstance(e, dict) and all(isinstance(p, str) for p in e.values()) for e in doc):
        return None
    return [p for entry in doc for p in entry.values()]


def own_hashes(snap: Path) -> list[str] | None:
    """sha256 of the snapshot and its `.deps`, always read in full (never the stat memo); None when one is gone."""
    try:
        hashes = []
        for path in (snap, Path(f"{snap}.deps")):
            with open(path, "rb") as handle:
                hashes.append(hashlib.file_digest(handle, "sha256").hexdigest())
        return hashes
    except FileNotFoundError:
        return None


def config_identity(memo: dict) -> list:
    files = [lean_identity.file_digest(FORMAL / name, memo)
             for name in ("lean-toolchain", "lakefile.toml", "lake-manifest.json")]
    env = sorted([k, v] for k, v in lean_identity.tool_env().items() if k.startswith(("LEAN_", "LAKE_", "ELAN_")))
    return [files, env, lean_identity.compiler_digest(FORMAL, memo)]


def lake_setup(source: Path) -> dict | None:
    """`lake setup-file`'s JSON for ``source`` (it builds stale imports first); None when that build fails."""
    # a cache hit restores only `.ilean` unless asked: `lake env lean` finds imports in the build folder, and `--setup`
    # (which names the cached files) cannot be used: Lean 4.34.1 segfaults loading such a snapshot of a Mathlib module
    env = {**lean_identity.tool_env(), "LAKE_RESTORE_ARTIFACTS": "true"}
    done = subprocess.run([lean_identity.lake_path(), "setup-file", str(source)], cwd=FORMAL, env=env,
                          stdout=subprocess.PIPE, text=True)
    return None if done.returncode else json.loads(done.stdout)


def setup_identity(info: dict, memo: dict) -> tuple[dict, dict]:
    """The Lean flags and the identity of what ``lake_setup`` names, and the digest of each named file by path."""
    options = [f"-D{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in info["options"].items()]
    # Lake writes a plugin as a path or as {"path", "initFn"}; Lean takes `--plugin=file[=fn]`
    plugins = [(p, None) if isinstance(p, str) else (p["path"], p.get("initFn")) for p in info["plugins"]]
    libs = [*(path for path, _ in plugins), *info["dynlibs"]]
    flags = [*options, *(f"--plugin={path}" + (f"={fn}" if fn else "") for path, fn in plugins),
             *(f"--load-dynlib={p}" for p in info["dynlibs"])]
    arts = [p for groups in info["importArts"].values() for group in groups for p in group]
    named = digests([*arts, *libs], memo)
    if named is None:
        raise FileNotFoundError("a file named by `lake setup-file` is missing")
    return {"args": flags, "arts": sorted({named[key(p)] for p in arts}), "libs": [named[key(p)] for p in libs]}, named


def lean(source: Path, *flags: str) -> int:
    """Lean names the module from ``source``'s path relative to its working directory, as `run` checks Lake does."""
    return subprocess.run([lean_identity.lake_path(), "env", "lean", *flags, str(source)], cwd=FORMAL,
                          env=lean_identity.tool_env()).returncode


def snapshot_path(source: Path) -> Path:
    """Dotted module path plus a hash of the relative path, so `Foo/Bar.lean` and `Foo.Bar.lean` differ."""
    tag = hashlib.sha256(source.as_posix().encode()).hexdigest()[:8]
    return INCR / f"{'.'.join(source.with_suffix('').parts)}.{tag}.snap"


def save(source: Path, snap: Path, loaded: list | None, config: list, memo: dict, setup: dict, named: dict,
         sysroot: Path, before: dict, sources: dict) -> int:
    """Run Lean and publish its snapshot; ``loaded``: the own hashes of the snapshot it rolls forward from, if any."""
    work = Path(tempfile.mkdtemp(dir=INCR, prefix=f"{snap.name}.tmp"))      # Lean's own temporaries live here too
    new = work / "snap"
    new_deps, fp, deps = Path(f"{new}.deps"), Path(f"{snap}.fingerprint"), Path(f"{snap}.deps")
    try:
        code = lean(source, *setup["args"], f"--incr-save={new}", *([f"--incr-load={snap}"] if loaded else []))
        made = new.exists() and new_deps.exists()
        paths = deps_paths(new_deps) if made else []
        after = digests(paths or [], memo)
        arts = set(setup["arts"])
        # checked before the exit code: a stale load can crash
        if (config_identity(memo) != config or digests(named, memo) != named or source_digests(source) != sources
                or after is None or (loaded and own_hashes(snap) != loaded) or any(
                (d not in arts and not Path(os.path.normcase(os.path.realpath(p))).is_relative_to(sysroot))
                or (p in before and d != before[p])
                for p, d in after.items())):
            print(DISCARDED, flush=True)
            return 3
        if code not in (0, 1) or not made or paths is None:
            print("lean_check: lean left no snapshot, old one kept", flush=True)
            return code or 1
        own = own_hashes(new)       # of the bytes about to be published: a rename keeps them
        fp.unlink(missing_ok=True)      # written last: an interrupted save leaves no valid snapshot
        os.replace(new_deps, deps)
        os.replace(new, snap)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    fp.write_text(json.dumps({"deps": after, "own": own, "config": config, "src": imported(sources, source), **setup}), encoding="utf-8")
    return code


def run(source: Path, snap: Path, roll: bool, memo: dict, sysroot: Path, compiler: str, package: str) -> int:
    config = config_identity(memo)
    if config[2] != compiler:
        raise SystemExit("lean_check: the compiler changed while the toolchain was being checked")
    sources = source_digests(source)
    info = lake_setup(source)
    if info is None:
        return 1        # Lake has printed why the imports do not build, as `lake build` would
    for field, expected in (("name", ".".join(source.with_suffix("").parts)), ("package", package)):
        if info.get(field) != expected:
            raise SystemExit(f"lean_check: lake setup-file names {field} {info.get(field)!r}, not {expected!r}")
    setup, named = setup_identity(info, memo)
    deps = Path(f"{snap}.deps")
    paths = deps_paths(deps) if snap.exists() else None
    now = None if paths is None else digests(paths, memo)
    own = own_hashes(snap) if now is not None else None
    current = None if own is None else {"deps": now, "own": own, "config": config, "src": imported(sources, source), **setup}
    old = read_json(Path(f"{snap}.fingerprint"))
    present = current is not None and isinstance(old, dict) and old.keys() == current.keys()
    fresh = present and old == current
    if fresh and not roll:
        print("lean_check: loaded", flush=True)
        code = lean(source, *setup["args"], f"--incr-load={snap}")
        if (config_identity(memo) != config or digests(now, memo) != now or digests(named, memo) != named
                or source_digests(source) != sources or own_hashes(snap) != own):
            print(DISCARDED, flush=True)
            return 3
        return code
    print("lean_check: saved (rolled forward)" if fresh else "lean_check: stale-resaved" if present else "lean_check: saved",
          flush=True)
    return save(source, snap, own if fresh else None, config, memo, setup, named, sysroot, now or {}, sources)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args(argv)
    if not args.file.resolve().is_relative_to(FORMAL):
        parser.error(f"{args.file} is not under {FORMAL}")
    if Path(os.path.abspath(args.file)) != args.file.resolve():
        raise SystemExit(f"lean_check: {args.file} is or lies behind a symlink; give the real path")
    package = refuse_unreproducible()
    compiler = lean_cache.guard_toolchain(clear=False)[2]        # before any import is built or reused
    sysroot = lean_identity.compiler_files(FORMAL)[0].parent.parent
    source = args.file.resolve().relative_to(FORMAL)
    snap = snapshot_path(source)
    snap.parent.mkdir(parents=True, exist_ok=True)
    name = glob.escape(snap.name)
    # concurrent checks of other files may overwrite each other's memo entries: it is only a cache
    with filelock.FileLock(snap.with_name(snap.name + ".lock")), lean_identity.memoised(FORMAL) as memo:
        for stale in snap.parent.glob(f"{name}.tmp*"):      # of crashed saves
            (shutil.rmtree if stale.is_dir() else os.unlink)(stale)
        return run(source, snap, args.save, memo, Path(os.path.normcase(os.path.realpath(sysroot))), compiler, package)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
