"""The dependency map: what each test file depends on, measured with every test file in its own fresh interpreter.

    python tools/dep_map.py record --out MAP [-j N] [--files tests/test_a.py ...] [-- PYTEST ARGS]
    python tools/dep_map.py merge OUT MAP ...

`record` (clean tree; the map is keyed by HEAD) runs each file as `pytest FILE -p no:xdist` in a child that starts
recording before pytest does, with its own temp dir and `DISK_CACHE_ROOT`, so everything that process does belongs to
that file: the functions it ran (file and qualified name, `sys.monitoring`; a module's import runs its `<module>`), the
modules it imported (names, for one added later), the repository files it opened (content digests), checked
(`os.stat`) and listed (name digests), and the processes it started: a `lake` / `lean` one depends on `formal/`, a
`tests.disk_cache` build on its entry's key sources (the cache's contract), any other on everything. The map also holds
each file's exit status. `tools/test_select.py --map` (`map_select`) reads it; a MAP named *.gz is compressed.

A collection pass first imports every test module in one process (after conftest, as a full run's workers do) and
flags those whose import changes shared state (`fingerprint`); every file's process imports the flagged ones first, so
it starts from the state a full run's does, and their import code is in every file's record.

Assumed: test files are order-independent at run time (a file's outcome in a full run equals its outcome alone after
the flagged imports; e.g. a session fixture's value one file fills and another reads is not seen); an import's side
effects outside `fingerprint` (deeper than a module's globals, inside third-party objects, a module registering into
`tests.cached`) do not reach other files; a test module that starts having side effects after the map is recorded is
caught by the next recording; outside the repository, only what `environment` digests (interpreter, distributions,
`lake`, PYTHONHASHSEED, TE_*) and files read by C code (not `open`) matter; an outcome does not depend on line numbers
of code it does not read as text; the checkout is reached by its own path.
"""
import argparse
import ast
import builtins
import collections
import concurrent.futures
import contextlib
import gzip
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import warnings
from pathlib import Path

import _pytest
import pluggy
import pytest

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[0] = str(ROOT)     # this checkout, as `python -m pytest` from it sees it

from tools import test_select  # noqa: E402

# a change to these selects every test file: the map's recorder and reader, the pins and pytest's configuration
EVERYTHING = frozenset({  # test-select: paths compared, not run
    "tools/__init__.py", "tools/dep_map.py", "tools/test_select.py", "tests/requirements-corpus.txt", "pyproject.toml",
    "pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml", "tox.ini", "setup.cfg"})
MACHINERY = tuple(str(Path(module.__file__).parent) + os.sep for module in (pytest, pluggy, _pytest))
TEST_FILE = re.compile(r"tests/test_\w+\.py")
LEAN = frozenset({"lake", "lean"})
SPAWNS = frozenset({"os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "pty.spawn"})
IMPORTER = "<frozen importlib._bootstrap_external>"     # the import system (also a loader's `get_data`)
STANDARD = str(Path(os.__file__).parent) + os.sep      # the standard library ("<frozen ...>" too), not site-packages
PREIMPORT = "DEP_MAP_PREIMPORT"     # the test modules a file's process imports first (`collection`)
SIZED = (dict, list, set, tuple, frozenset)
# globals a test module's import may grow without changing a result: `tests.cached`'s caches (clearing one recomputes)
REGISTRIES = frozenset({("tests/cached.py", "_caches")})
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC


def environment() -> str:
    """The digest of what a map cannot see: the interpreter and platform, the distributions installed outside the
    repository, whether `lake` is on PATH, and the variables steering the suite (PYTHONHASHSEED, TE_*)."""
    paths = [path for path in sys.path if path and not Path(path).resolve().is_relative_to(ROOT)]
    distributions = sorted({f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions(path=paths)})
    variables = sorted((k, v) for k, v in os.environ.items() if k == "PYTHONHASHSEED" or k.startswith("TE_"))
    facts = [sys.version, sys.platform, platform.machine(), shutil.which("lake") is not None, distributions, variables]
    return hashlib.sha256(json.dumps(facts).encode()).hexdigest()


def digest(path: Path, kind: str) -> str:
    """What a test saw of a path: a file's bytes ("opened"), its kind ("probed"), a directory's names ("listed")."""
    if not path.exists():
        return "absent"
    if kind == "probed":
        return "dir" if path.is_dir() else "file"
    if path.is_dir():
        return hashlib.sha256("\0".join(sorted(os.listdir(path))).encode()).hexdigest()  # test-select: names hashed
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_map(path) -> dict:
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def write_map(path, found: dict):
    with (gzip.open if str(path).endswith(".gz") else open)(path, "wt", encoding="utf-8") as file:
        json.dump(found, file)


def merge(maps: list[dict]) -> dict:
    """Maps of disjoint files measured at one commit, in one environment, with the same pytest arguments."""
    heads = {(m["commit"], m["environment"], tuple(m["args"]), tuple(m["collection"]["flagged"])) for m in maps}
    if len(heads) != 1:
        raise ValueError(f"the maps differ in commit, environment or pytest arguments: {sorted(heads)}")
    files = [file for m in maps for file in m["files"]]
    if len(files) != len(set(files)):
        raise ValueError("a test file is in two maps")
    return {**{key: maps[0][key] for key in ("commit", "environment", "args", "collection")},
            "files": {file: record for m in maps for file, record in sorted(m["files"].items())}}


def repository_file(path) -> str | None:
    """The repository-relative path of a file (not bytecode), or None."""
    prefix = str(ROOT) + os.sep
    return path[len(prefix):].replace(os.sep, "/") if path and path.startswith(prefix) and "__pycache__" not in path \
        else None


class Recorder:
    """Records what this process does in the repository, from its start until `part`."""

    def __init__(self):
        self.files: dict[str, str | None] = {}
        self.found = collections.defaultdict(set)
        self.building = False
        self.recording = True
        self.running = False    # pytest's own reads, probes and listings before its test loop decide collection
        self.tops = {path.stem if path.suffix == ".py" else path.name  # test-select: names only
                     for path in ROOT.iterdir() if path.suffix == ".py" or (path / "__init__.py").exists()}
        events = sys.monitoring.events
        self.tool = next(tool for tool in (4, 3, 5) if sys.monitoring.get_tool(tool) is None)
        sys.monitoring.use_tool_id(self.tool, "dep map")
        for event in (events.PY_START, events.PY_RESUME, events.PY_THROW):
            sys.monitoring.register_callback(self.tool, event, self.started)
        sys.monitoring.set_events(self.tool, events.PY_START | events.PY_RESUME | events.PY_THROW)
        sys.addaudithook(self.audit)
        bootstrap = sys.modules["importlib._bootstrap"]
        self.patch(builtins, "__import__", self.import_statements)
        self.patch(bootstrap, "_gcd_import", self.importlib_imports)
        self.patch(os, "stat", self.probing)
        self.patch(os, "lstat", self.probing)
        import multiprocessing.util
        self.patch(multiprocessing.util, "spawnv_passfds", self.spawning)

    def patch(self, owner, name, wrap):
        setattr(owner, name, wrap(getattr(owner, name)))

    def file(self, path) -> str | None:
        """The repository-relative path of a code object's or module's file, or None."""
        found = self.files.get(path, self)
        if found is self:
            found = self.files[path] = repository_file(path)
        return found

    def path(self, path) -> str | None:
        """The repository-relative form of a path the process touches (relative to its working directory), or None."""
        if isinstance(path, int):
            return None
        full = os.path.abspath(os.fsdecode(os.fspath(path)))
        return "" if full == str(ROOT) else self.file(full)

    def started(self, code, offset, *thrown):
        if (file := self.file(code.co_filename)) is not None:
            self.found["functions"].add(f"{file}:{code.co_qualname}")
        return None if thrown else sys.monitoring.DISABLE      # a throw cannot be disabled

    def touched(self, name, fromlist=()):
        top = name.partition(".")[0]
        names = [name, *(f"{name}.{item}" for item in fromlist or ())] if top in self.tops else [top]
        self.found["imports"].update(names)    # a repository module of such a name, added later, would be imported

    def import_statements(self, original):
        resolve = sys.modules["importlib._bootstrap"]._resolve_name

        def wrapper(name, globals=None, locals=None, fromlist=(), level=0):
            module = original(name, globals, locals, fromlist, level)
            self.touched(resolve(name, (globals or {}).get("__package__") or "", level) if level else name, fromlist)
            return module
        return wrapper

    def importlib_imports(self, original):
        resolve = sys.modules["importlib._bootstrap"]._resolve_name

        def wrapper(name, package=None, level=0):
            module = original(name, package, level)
            self.touched(resolve(name, package, level) if level else name)
            return module
        return wrapper

    def probing(self, original):
        def stat(path, *args, **kwargs):
            if (file := self.path(path)) is not None and not self.machinery():
                self.found["probed"].add(file)
            return original(path, *args, **kwargs)
        return stat

    def spawning(self, original):
        def spawn(*args, **kwargs):
            self.spawned("multiprocessing spawn")
            return original(*args, **kwargs)
        return spawn

    def spawned(self, what):
        """A process whose execution is not recorded: the file depends on everything, unless a module outside the
        repository started it while being imported (a package finding its libraries: the environment's)."""
        if not self.building and not self.initializing():
            self.found["everything"].add(what)

    def initializing(self) -> bool:
        frame = sys._getframe(1)
        while frame is not None:
            file = self.file(frame.f_code.co_filename)
            if file is not None and frame.f_code.co_filename != __file__:
                return False
            if file is None and frame.f_code.co_name == "<module>":
                return True
            frame = frame.f_back
        return False

    def audit(self, event, args):
        if not self.recording:      # (audit hooks stay installed until the interpreter ends)
            return
        if event == "open":
            path, mode, flags = args
            if path is None or (file := self.path(path)) is None or self.machinery():
                return
            if file.endswith(".py") and sys._getframe(1).f_code.co_filename == IMPORTER:     # a module's import
                return
            if file == ".git" or file.startswith(".git/"):
                self.found["everything"].add("reads git metadata")
            write = any(c in mode for c in "wax+") if mode else bool(flags & WRITE_FLAGS)
            self.found["written" if write else "opened"].add(file)
        elif event in ("os.listdir", "os.scandir"):     # the import system's finding modules: `imports` covers it
            if (sys._getframe(1).f_code.co_filename != IMPORTER and not self.machinery()
                    and (file := self.path("." if args[0] is None else args[0])) is not None):
                self.found["listed"].add(file)
        elif event == "subprocess.Popen":
            executable, command = args[0], args[1]
            program = executable or (command if isinstance(command, (str, bytes, os.PathLike)) else command[0])
            name = Path(os.fsdecode(program)).name.removesuffix(".exe")
            if name in LEAN and not self.building:
                self.found["trees"].add("formal/")
            else:
                self.spawned(f"starts {name}")
        elif event in SPAWNS and sys._getframe(1).f_code.co_filename != subprocess.__file__:
            self.spawned(event)

    def machinery(self) -> bool:
        """Whether pytest itself (finding its configuration, rootdir and files) is the caller, before its test loop:
        its outcome is the collection, whose inputs are `EVERYTHING`'s configuration files and the file itself."""
        if self.running:
            return False
        frame = sys._getframe(2)
        while frame is not None and (frame.f_code.co_filename.startswith(("<frozen ", STANDARD))
                                     and "site-packages" not in frame.f_code.co_filename):
            frame = frame.f_back
        return frame is not None and frame.f_code.co_filename.startswith(MACHINERY)

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtestloop(self, session):
        self.running = True

    @pytest.hookimpl(tryfirst=True)
    def pytest_configure(self, config):
        """Before conftest's: a shared build's reader depends on the build's key sources, which only key it."""
        if "tests.disk_cache" not in sys.modules:
            return
        disk_cache, prebuild = sys.modules["tests.disk_cache"], sys.modules["tests.prebuild"]
        sources_of = disk_cache.default_sources
        self.patch(disk_cache, "payload", lambda original: self.reading_build(original, sources_of))
        for owner, name in ((disk_cache, "build_key"), (disk_cache, "default_sources"), (prebuild.Prebuild, "start")):
            self.patch(owner, name, self.keying)

    def reading_build(self, original, sources_of):
        def payload(name, builder, args=(), sources=None):
            sources = None if sources is None else list(sources)
            for source in sources_of() if sources is None else sources:
                if (file := self.path(source)) is not None:
                    self.found["opened"].add(file)
            with self.unrecorded():
                return original(name, builder, args, sources)
        return payload

    def keying(self, original):
        def call(*args, **kwargs):
            with self.unrecorded():
                return original(*args, **kwargs)
        return call

    @contextlib.contextmanager
    def unrecorded(self):
        """Around a key's computation or a build's process: its reads and spawns are the cache's, keyed on sources."""
        outer, self.building = self.building, True
        kept = {kind: set(self.found[kind]) for kind in ("opened", "listed", "probed")}
        try:
            yield
        finally:
            self.building = outer
            self.found.update(kept)

    def part(self, status: int) -> dict:
        sys.monitoring.set_events(self.tool, 0)
        self.recording = False
        found = {kind: sorted(values) for kind, values in self.found.items() if kind in ("functions", "imports",
                                                                                          "written", "trees",
                                                                                          "everything")}
        for kind in ("opened", "probed", "listed"):
            found[kind] = {file: digest(ROOT / file, kind) for file in sorted(self.found[kind])}
        return {"status": status, **found}


def test_files(root: Path = ROOT) -> list[str]:
    found = (root / "tests").glob("test_*.py")  # test-select: names only
    return sorted(path.relative_to(root).as_posix() for path in found)


def code_changes(old: str, new: str) -> set[str] | None:
    """The qualified names (CPython's) of the functions whose bodies alone differ between two versions of a module, or
    None when anything else differs: module-level code, a class body, a signature, a decorator, a docstring."""
    try:
        (old_skeleton, old_bodies), (new_skeleton, new_bodies) = _split(ast.parse(old)), _split(ast.parse(new))
    except SyntaxError:
        return None
    if old_skeleton != new_skeleton:
        return None
    return {name for name in old_bodies.keys() | new_bodies.keys() if old_bodies.get(name) != new_bodies.get(name)}


def _split(tree: ast.Module) -> tuple[str, dict[str, list[str]]]:
    """A module's dump without its function bodies (docstrings kept), and each function's body dump by qualified name
    (a function's dump holds the functions it defines)."""
    bodies = collections.defaultdict(list)

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = child.body
                docstring = isinstance(body[0], ast.Expr) and isinstance(test_select._literal(body[0].value), str)
                kept = body[:1] if docstring else []
                bodies[prefix + child.name].append(ast.dump(ast.Module(body[len(kept):], [])))
                visit(child, f"{prefix}{child.name}.<locals>.")
                child.body = kept
            else:
                visit(child, f"{prefix}{child.name}." if isinstance(child, ast.ClassDef) else prefix)
    visit(tree, "")
    return ast.dump(tree), bodies


class Change:
    """The change from a commit to the working tree, as the map rule reads it."""

    def __init__(self, commit: str, root: Path):
        self.root, self.paths = root, test_select.changed_since(commit, root)
        self.whole, self.bodies, self.added = set(), {}, set()     # see `hit`
        for path in sorted(p for p in self.paths if p.endswith(".py")):
            old = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=root, capture_output=True, text=True,
                                 encoding="utf-8")
            now = root / path
            if old.returncode and now.exists():
                self.added.add(test_select.module_name(path))
                continue
            found = code_changes(old.stdout, now.read_text(encoding="utf-8")) if now.exists() else None
            if found is None:
                self.whole.add(path)
            else:
                self.bodies[path] = found
        self.seen = {}

    def digest(self, path: str, kind: str) -> str:
        if (path, kind) not in self.seen:
            self.seen[path, kind] = digest(self.root / path, kind)
        return self.seen[path, kind]

    def hit(self, record: dict) -> str | None:
        """Why a test file's record meets the change, or None."""
        if record.get("everything"):
            return record["everything"][0]
        for tree in record.get("trees", ()):
            if any(path.startswith(tree) for path in self.paths):
                return f"depends on {tree}"
        for kind, verb in (("opened", "reads"), ("probed", "checks"), ("listed", "lists")):
            for path, seen in record.get(kind, {}).items():
                if self.digest(path, kind) != seen:
                    return f"{verb} {path or '.'}"
        for name in record.get("imports", ()):
            if any(name == module or name.startswith(module + ".") for module in self.added):
                return f"imports {name}, now a repository module"
        for entry in record.get("functions", ()):
            file, _, name = entry.partition(":")
            if file in self.whole:
                return f"runs code of {file}, changed outside function bodies or removed"
            if any(name == changed or name.startswith(changed + ".") for changed in self.bodies.get(file, ())):
                return f"runs {entry}"
        return None


def map_select(dep_map: dict, root: Path = ROOT, sample: bool = False) -> dict[str, str]:
    """The test files to run on the working tree, each with its reason, by a dependency map measured at its commit:
    a file that is new, changed or did not pass at the commit; every file when the environment or an `EVERYTHING` input
    changed; else a file whose record `Change.hit` meets. Refuses a map missing a test file of its commit, unless it is
    a ``sample`` (a mutation check's), whose missing files are selected."""
    commit, files = dep_map["commit"], dep_map["files"]
    measured = {path for path in test_select._git(root, "ls-tree", "--name-only", commit, "tests/")
                if TEST_FILE.fullmatch(path)}
    if (missing := sorted(measured - files.keys())) and not sample:
        raise ValueError(f"the map misses {len(missing)} test files of its commit, e.g. {missing[:3]}")
    tests = test_files(root)
    if dep_map["environment"] != environment():
        return dict.fromkeys(tests, "the environment differs from the map's")
    change = Change(commit, root)
    if hit := sorted(change.paths & EVERYTHING):
        return dict.fromkeys(tests, f"{hit[0]} changed")
    selected = {}
    for test in tests:
        record = files.get(test)
        if record is None:
            selected[test] = "not in the map"
        elif test in change.paths:
            selected[test] = "changed since the map's commit"
        elif record["status"]:
            selected[test] = f"exited {record['status']} at the map's commit"
        elif reason := change.hit(record):
            selected[test] = reason
    return selected


def fingerprint() -> tuple[dict[str, object], dict[str, dict]]:
    """Process-global state a test module's import may change for the files collected with it: torch's threads, RNG,
    default dtype and determinism, numpy's and `random`'s RNG, the environment, `sys.path` (as imports resolve it), the
    warning filters; and each repository module's globals (identity and type of each, the length of a container)."""
    found = {"os.environ": hash(tuple(sorted(os.environ.items()))), "sys.path": tuple(dict.fromkeys(sys.path)),
             "warnings.filters": tuple(map(str, warnings.filters)), "random": hash(random.getstate())}
    if (torch := sys.modules.get("torch")) is not None:
        found |= {"torch threads": (torch.get_num_threads(), torch.get_num_interop_threads()),
                  "torch rng": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                  "torch dtype": str(torch.get_default_dtype()),
                  "torch determinism": torch.are_deterministic_algorithms_enabled()}
    if (numpy := sys.modules.get("numpy")) is not None:
        state = numpy.random.get_state()
        found["numpy rng"] = (hashlib.sha256(state[1].tobytes()).hexdigest(), state[2])
    modules = {file: {name: (id(value), type(value).__name__, len(value) if isinstance(value, SIZED) else -1)
                      for name, value in vars(module).items()
                      if type(value) is not types.ModuleType and (file, name) not in REGISTRIES}
               for module in list(sys.modules.values())
               if (file := repository_file(getattr(module, "__file__", None))) is not None}
    return found, modules


def side_effects(before, after) -> list[str]:
    """What an import changed in ``before``'s state (modules it loaded are new, not changed). A global it added to a
    module with a PEP 562 `__getattr__` is no change when another module holds the same object (a lazy re-export:
    the access it caches returned that object before)."""
    (state, modules), (state_after, modules_after) = before, after
    holders = collections.defaultdict(set)
    for file, globals_ in modules_after.items():
        for value in globals_.values():
            holders[value[0]].add(file)
    changed = [key for key, value in state.items() if state_after.get(key) != value]
    for file, globals_ in modules.items():
        now = modules_after[file]
        lazy = "__getattr__" in globals_
        added = [now[name][0] for name in now.keys() - globals_.keys()]
        if any(now.get(name) != value for name, value in globals_.items()) or any(
                not lazy or holders[key] == {file} for key in added):
            changed.append(f"globals of {file}")
    return changed


def collection(out: str):
    """Import every test module in turn, after conftest (as a full run does), and name those whose import changes
    `fingerprint`: each file's process imports them first, so it starts from the state a full run's does."""
    import tests.conftest  # noqa: F401
    start, flagged = time.monotonic(), {}
    for file in test_files():
        before = fingerprint()
        try:
            importlib.import_module(file.removesuffix(".py").replace("/", "."))  # test-select: test modules
        except (Exception, pytest.skip.Exception):     # its own process reports it
            continue
        if changed := side_effects(before, fingerprint()):
            flagged[file] = changed
    Path(out).write_text(json.dumps({"seconds": round(time.monotonic() - start, 1), "flagged": flagged}))


def child(out: str, file: str, args: list[str]):
    recorder = Recorder()
    for flagged in filter(None, os.environ.get(PREIMPORT, "").split(",")):
        if flagged != file:
            importlib.import_module(flagged.removesuffix(".py").replace("/", "."))  # test-select: test modules
    status = pytest.main([file, "-p", "no:xdist", "-p", "no:cacheprovider", *args],  # test-select: this child's file
                         plugins=[recorder])
    Path(out).write_text(json.dumps(recorder.part(int(status))))


def record(out: str, jobs: int, files: list[str] | None, args: list[str]):
    def git(*command) -> str:
        return subprocess.run(["git", *command], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("dep_map record: needs a clean tree (the map is keyed by HEAD)")
    files = files or test_files()
    with tempfile.TemporaryDirectory(prefix="dep-map-") as scratch:
        command = [sys.executable, __file__, "collection", f"{scratch}/collection.json"]  # test-select: this script
        subprocess.run(command, cwd=ROOT, check=True)
        found = json.loads(Path(scratch, "collection.json").read_text())

        def run(file):
            work = Path(scratch, file.replace("/", "_"))
            (work / "cache").mkdir(parents=True)
            part = work / "part.json"
            command = [  # test-select: this script
                sys.executable, __file__, "child", str(part), file, "--", f"--basetemp={work / 'tmp'}", *args]
            done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                  env={**os.environ, "DISK_CACHE_ROOT": str(work / "cache"),
                                       PREIMPORT: ",".join(sorted(found["flagged"]))})
            if not part.exists():
                raise RuntimeError(f"recording {file} failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
            return file, json.loads(part.read_text())
        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            parts = dict(pool.map(run, files))
    write_map(out, {"commit": git("rev-parse", "HEAD").strip(), "environment": environment(), "args": args,
                    "collection": found, "files": parts})
    failing = sorted(file for file, part in parts.items() if part["status"])
    print(f"collection pass {found['seconds']} s, import side effects: {found['flagged']}")
    print(f"recorded {len(parts)} test files; not passing (always selected): {failing}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    recording = commands.add_parser("record", help="measure a map at HEAD")
    recording.add_argument("--out", required=True)
    recording.add_argument("-j", type=int, default=1, help="test files measured at once")
    recording.add_argument("--files", nargs="+", help="these test files only (default: every one; merge the parts)")
    recording.add_argument("args", nargs="*", help="after --: pytest arguments for every file")
    selecting = commands.add_parser("select", help="the test files a change since the map's commit reaches")
    selecting.add_argument("map")
    merging = commands.add_parser("merge", help="unite maps of disjoint files")
    merging.add_argument("out")
    merging.add_argument("maps", nargs="+")
    commands.add_parser("collection").add_argument("out")     # the collection pass, started by `record`
    one = commands.add_parser("child")      # one file's process, started by `record`
    one.add_argument("part")
    one.add_argument("file")
    one.add_argument("args", nargs="*")
    options = parser.parse_args()
    if options.command == "record":
        record(options.out, options.j, options.files, options.args)
    elif options.command == "select":
        selected = map_select(read_map(options.map))
        for test, reason in selected.items():
            print(f"{test}  {reason}")
        print(f"{len(selected)} of {len(test_files())} test files")
    elif options.command == "merge":
        write_map(options.out, merge([read_map(path) for path in options.maps]))
    elif options.command == "collection":
        collection(options.out)
    else:
        child(options.part, options.file, options.args)


if __name__ == "__main__":
    main()
