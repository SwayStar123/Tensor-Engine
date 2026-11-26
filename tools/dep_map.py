"""The dependency map: what each test file depends on, measured with every test file in its own fresh interpreter.

    python tools/dep_map.py record --out MAP.json.gz [-j N] [--part I/K]     # then: merge PART ... --out MAP
    python tools/dep_map.py select MAP [--workers N]

`record` (clean tree; the map is keyed by HEAD; no narrowing arguments: the full suite at `--replicas full`) first
collects every test file as a full run's worker does (`collection`) and flags the modules whose collection changes
shared state (`fingerprint`). Then it runs each file as `pytest FILE -p no:xdist` in a child, with a worker's thread
share, its own temp dir and `DISK_CACHE_ROOT`, importing the flagged modules in collection order around its own (then
the files that wrote a repository path, and those that saw one, again one at a time). The child records from its start,
so everything that process does belongs to that file: the functions it ran (file and qualified name, `sys.monitoring`; a
module's import runs its `<module>`), the module names it imported or tried to (`missed`: not loaded; for one added
later), the repository paths it opened, or stat'd or `os.access`ed as files (content digests), asked only whether and
what they are or stat'd as directories (`probed`) or listed (name digests), and the processes it started: a `lake` /
`lean` one depends on `formal/`, a `tests.disk_cache` build on its entry's key sources (the cache's contract), a
package's at its own import is the environment's, any other on everything. The map also holds each file's exit status;
`map_select` reads it; a MAP named *.gz is compressed. A map whose commit is not an ancestor of HEAD within `MAX_BEHIND`
first-parent commits selects everything: a test failing at a map's commit is always selected, so a miss lasts until the
next recording. `tools/dep_map_store.py` keeps maps in the R2 bucket and fetches the newest (`newest`).

Assumed: test files are order-independent at run time (a file's outcome in a full run equals its outcome alone after
the flagged imports; e.g. a session fixture's value one file fills and another reads is not seen); a collection's side
effects outside `fingerprint` (inside third-party objects, a module registering into `tests.cached`) do not reach other
files; outside the repository, only what `environment` digests (interpreter, platform, distributions, `lake`, the
thread share, PYTHONHASHSEED, TE_*) matters, GPU / CUDA availability included; repository files read without an `open`
audit event (C readers such as mmap or safetensors) and the stats of `os.scandir` entries are unchanged; an outcome does
not depend on line numbers of code it does not read as text, nor on a path's times, owner or permissions but the
executable bit; the checkout is reached by its own path.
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
import importlib.util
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
from stat import S_ISDIR
from fractions import Fraction
from pathlib import Path, PurePosixPath

import _pytest
import pluggy
import pytest

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[0] = str(ROOT)     # this checkout, as `python -m pytest` from it sees it

from tests.child_process import cores  # noqa: E402
from tools import dep_map_names, test_select  # noqa: E402

# a change to these selects every test file: the map's recorder and reader, the pins, pytest's configuration, and the
# suite's configuration with what it reaches only in a train (xdist, `--shard`, `--select-from-map`), not in a recording
EVERYTHING = frozenset({  # test-select: paths compared, not run
    "tools/dep_map.py", "tools/dep_map_names.py", "tools/test_select.py", "tests/requirements-corpus.txt", "pyproject.toml",
    "pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml", "tox.ini", "setup.cfg", "tests/conftest.py",
    "tests/prebuild.py", "tests/prebuild_watchdog.py", "tests/child_process.py", "tests/disk_cache.py"})
FORMAT = 2     # the records' format (part of `environment`: a map of another format selects everything)
MAX_BEHIND = 20     # first-parent commits from a map's commit to HEAD beyond which `map_select` selects everything
STAT = os.stat     # unrecorded
MACHINERY = tuple(str(Path(module.__file__).parent) + os.sep for module in (pytest, pluggy, _pytest))
OWN = "tools/dep_map.py"
TEST_FILE = re.compile(r"tests/test_\w+\.py")
LEAN = frozenset({"lake", "lean"})
SPAWNS = frozenset({"os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "pty.spawn"})
IMPORTER = "<frozen importlib._bootstrap_external>"     # the import system (also a loader's `get_data`)
STANDARD = str(Path(os.__file__).parent) + os.sep      # the standard library ("<frozen ...>" too), not site-packages
PREIMPORT = "DEP_MAP_PREIMPORT"     # the test modules a file's process imports first (`collection`)
ATOMS = frozenset({int, float, complex, str, bytes, bool, type(None), Fraction})
# a global a test module's import may change without changing a result: `tests.cached`'s list of its caches (a file
# boundary clears each; clearing one only makes it recompute)
REGISTRIES = frozenset({("tests/cached.py", "_caches")})
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
# audit events changing a path (`os.replace` and `os.unlink` raise "os.rename" and "os.remove"): the positions of the
# paths they change (a link's source is unchanged)
CHANGES = {"os.rename": (0, 1), "os.remove": (0,), "os.rmdir": (0,), "os.mkdir": (0,), "shutil.rmtree": (0,),
           "os.truncate": (0,), "os.chmod": (0,), "os.symlink": (1,), "os.link": (1,)}
# the standard library's callers of `os.stat` that answer only whether and what a path is (`probed`)
KIND_QUERIES = frozenset({"exists", "lexists", "_lexists", "isfile", "isdir", "islink", "ismount", "isjunction",
                          "is_file", "is_dir", "is_symlink", "is_mount", "is_junction", "realpath"})


def threads(workers: int) -> str | None:
    """OMP_NUM_THREADS in a run with ``workers`` xdist workers (0: serial), as conftest sets it: the user's, else a
    worker's share of the cores."""
    return os.environ.get("OMP_NUM_THREADS") or (str(max(1, cores() // workers)) if workers else None)


def thread_env(workers: int) -> dict:
    """The environment of a run with ``workers`` xdist workers: the recording's and the selection's collection run in it
    (a test module setting torch's threads at import changes state only from another share)."""
    share = threads(workers)
    return {**os.environ, **({"OMP_NUM_THREADS": share} if share else {})}


def environment(workers: int) -> str:
    """The digest of what a map cannot see: the interpreter and platform, the distributions installed outside the
    repository, whether `lake` is on PATH, the `threads` of a run with ``workers``, and the variables steering the
    suite (PYTHONHASHSEED, TE_*)."""
    paths = [path for path in sys.path if path and not Path(path).resolve().is_relative_to(ROOT)]
    distributions = sorted({f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions(path=paths)})
    variables = sorted((k, v) for k, v in os.environ.items() if k == "PYTHONHASHSEED" or k.startswith("TE_"))
    facts = [FORMAT, sys.version, sys.platform, platform.machine(), platform.processor(), shutil.which("lake") is not None,
             threads(workers), distributions, variables]
    return hashlib.sha256(json.dumps(facts).encode()).hexdigest()


def digest(path: Path, kind: str) -> str:
    """What a test saw of a path: a file's bytes and executable bit ("opened"), its kind ("probed"), a directory's
    names ("listed", or "opened" by a reader)."""
    if not path.exists():
        return "absent"
    if kind == "probed":
        return "dir" if path.is_dir() else "file"
    if path.is_dir():
        return hashlib.sha256("\0".join(sorted(os.listdir(path))).encode()).hexdigest()  # test-select: names hashed
    return hashlib.sha256(path.read_bytes() + b"x" * os.access(path, os.X_OK)).hexdigest()


def read_map(path) -> dict:
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def write_map(path, found: dict):
    with (gzip.open if str(path).endswith(".gz") else open)(path, "wt", encoding="utf-8") as file:
        json.dump(found, file)


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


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
        for module in list(sys.modules.values()):     # imported before recording (by this script): their `<module>` ran
            if (file := repository_file(getattr(module, "__file__", None))) not in (None, OWN):
                self.found["functions"].add(f"{file}:<module>")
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
        self.patch(importlib.util, "find_spec", self.finding)
        for name in ("stat", "lstat", "access"):
            self.patch(os, name, self.probing)
        import multiprocessing.util
        self.patch(multiprocessing.util, "spawnv_passfds", self.spawning)
        self.owners = {}     # class -> whether the repository defines it or a base
        self.watched = self.watching()
        self.patch(bootstrap, "_new_module", lambda original: lambda name: (
            self.watched(name) if name.partition(".")[0] in self.tops else original(name)))
        for module in list(sys.modules.values()):
            if repository_file(getattr(module, "__file__", None)) not in (None, OWN):
                module.__class__ = self.watched
        for name in ("getattr", "hasattr", "setattr", "delattr"):
            self.patch(builtins, name, self.attribute)
        for name in ("vars", "dir"):
            self.patch(builtins, name, self.enumerating)

    def patch(self, owner, name, wrap):
        setattr(owner, name, wrap(getattr(owner, name)))

    def watching(self) -> type:
        """The class of the repository's modules: an attribute read is a read of that global name, and `__dict__`
        (`vars`, `dir`, a star import without `__all__`; not the import system's) reads all of them."""
        recorder, read = self, types.ModuleType.__getattribute__

        class Watched(types.ModuleType):
            def __getattribute__(self, name):
                if recorder.recording and (file := recorder.file(read(self, "__dict__").get("__file__"))) and (
                        name != "__dict__" or not sys._getframe(1).f_code.co_filename.startswith("<frozen ")):
                    recorder.found["globals"].add(f"{file}:{'*' if name == '__dict__' else name}")
                return read(self, name)
        return Watched

    def owned(self, value) -> bool:
        """Whether ``value`` is a class or an instance of one the repository defines (or derives from)."""
        cls = value if isinstance(value, type) else type(value)
        if cls not in self.owners:
            self.owners[cls] = any(self.file(getattr(sys.modules.get(c.__module__), "__file__", None))
                                   for c in cls.__mro__)
        return self.owners[cls]

    def attribute(self, original):
        def call(value, name, *args):
            if self.recording and isinstance(name, str) and not isinstance(value, types.ModuleType) and \
                    self.owned(value):
                self.found["attrs"].add(name)
            return original(value, name, *args)
        return call

    def enumerating(self, original):
        """`vars` / `dir` of a repository class or instance read every attribute; without an argument they read the
        caller's names (a module's: its `__dict__`, `dep_map_names.WHOLE`)."""
        def call(*args):
            if not args:
                frame = sys._getframe(1)
                names = frame.f_locals if frame.f_locals is frame.f_globals else dict(frame.f_locals)
                return names if original.__name__ == "vars" else sorted(names)
            if self.recording and not isinstance(args[0], types.ModuleType) and self.owned(args[0]):
                self.found["wholesale"].add("attrs")
            return original(*args)
        return call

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
        if (file := self.file(code.co_filename)) is not None and file != OWN and self.recording:
            self.found["functions"].add(f"{file}:{code.co_qualname}")
        return None if thrown else sys.monitoring.DISABLE      # a throw cannot be disabled

    def touched(self, name, fromlist=()):
        """After an import or `find_spec` of ``name``, also one that raised: a repository module of such a name, added
        later, would be found; one under a name that is not loaded (`missed`), too."""
        top = name.partition(".")[0]
        names = [name, *(f"{name}.{item}" for item in fromlist or ())] if top in self.tops else [top]
        self.found["imports"].update(names)
        self.found["missed"].update(name for name in names if name not in sys.modules)

    def import_statements(self, original):
        resolve = sys.modules["importlib._bootstrap"]._resolve_name

        def wrapper(name, globals=None, locals=None, fromlist=(), level=0):
            try:
                return original(name, globals, locals, fromlist, level)
            finally:
                self.touched(resolve(name, (globals or {}).get("__package__") or "", level) if level else name,
                             fromlist)
        return wrapper

    def importlib_imports(self, original):
        resolve = sys.modules["importlib._bootstrap"]._resolve_name

        def wrapper(name, package=None, level=0):
            try:
                return original(name, package, level)
            finally:
                self.touched(resolve(name, package, level) if level else name)
        return wrapper

    def finding(self, original):
        def find_spec(name, package=None):
            try:
                return original(name, package)
            finally:
                if not name.startswith(".") or package:
                    self.touched(importlib.util.resolve_name(name, package))
        return find_spec

    def probing(self, original):
        def stat(path, *args, **kwargs):
            if self.recording and (file := self.path(path)) is not None and not self.machinery():
                self.found["probed" if self.kind_query() or self.directory(file) else "opened"].add(file)
            return original(path, *args, **kwargs)
        return stat

    def directory(self, file: str) -> bool:
        """A directory's stat tells its kind and times only (its names are a listing's)."""
        try:
            return S_ISDIR(STAT(ROOT / file).st_mode)
        except OSError:
            return False

    @staticmethod
    def kind_query() -> bool:
        """Whether a standard library function answering only a path's kind (`KIND_QUERIES`) made the stat."""
        frame = sys._getframe(2)
        while frame is not None and frame.f_code.co_filename.startswith(("<frozen ", STANDARD)):
            if frame.f_code.co_name in KIND_QUERIES:
                return True
            frame = frame.f_back
        return False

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
            name = frame.f_code.co_filename     # a real file's: not `exec`'d code
            if file is None and frame.f_code.co_name == "<module>" and os.path.isabs(name) and os.path.isfile(name):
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
        elif event in CHANGES:
            for path in map(args.__getitem__, CHANGES[event]):
                if (file := self.path(path)) is not None and not self.machinery():
                    self.found["written"].add(file)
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
        static = dep_map_names.reads(sorted(self.found["functions"]), index(ROOT))
        for kind, values in static.items():
            self.found[kind].update(values)
        found = {kind: sorted(values) for kind, values in self.found.items()
                 if kind in ("functions", "imports", "missed", "written", "trees", "everything", "globals", "attrs",
                             "wholesale")}
        for kind in ("opened", "probed", "listed"):
            found[kind] = {file: digest(ROOT / file, kind) for file in sorted(self.found[kind])}
        return {"status": status, **found}


def index(root: Path, read=None) -> dep_map_names.Index:
    """The repository's modules in ``root``'s tree (read from ``read``, else the files)."""
    files = [path.relative_to(root).as_posix() for package in test_select.PACKAGES  # test-select: parsed, not run
             for path in (root / package).rglob("*.py")]
    return dep_map_names.Index(files, read or (lambda rel: (root / rel).read_text(encoding="utf-8")))


def test_files(root: Path = ROOT) -> list[str]:
    found = (root / "tests").glob("test_*.py")  # test-select: names only
    return sorted(path.relative_to(root).as_posix() for path in found)


def code_changes(old: str, new: str) -> set[str]:
    """The qualified names (CPython's) of the functions whose bodies (docstrings left out) differ between two versions
    of a module; what differs outside them is `dep_map_names`'."""
    old_bodies, new_bodies = _split(ast.parse(old)), _split(ast.parse(new))
    return {name for name in old_bodies.keys() | new_bodies.keys() if old_bodies.get(name) != new_bodies.get(name)}


def _split(tree: ast.Module) -> dict[str, list[str]]:
    """Each function's body dump (docstring left out) by qualified name (a function's dump holds the functions it
    defines)."""
    bodies = collections.defaultdict(list)

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = child.body
                bodies[prefix + child.name].append(ast.dump(ast.Module(body[dep_map_names.docstring(body[0]):], [])))
                visit(child, f"{prefix}{child.name}.<locals>.")
            else:
                visit(child, f"{prefix}{child.name}." if isinstance(child, ast.ClassDef) else prefix)
    visit(tree, "")
    return bodies


class Change:
    """The change from a commit to the working tree, as the map rule reads it: functions whose bodies changed
    (`code_changes`), removed or unparsable modules (`whole`), added modules (`added`), and what the changes of
    top-level code change (`dep_map_names.Delta`, flowed through ``modules``: the files whose top-level code the
    records ran)."""

    def __init__(self, commit: str, root: Path, modules: set[str]):
        self.root, self.paths = root, test_select.changed_since(commit, root)
        self.whole, self.bodies, self.added = set(), {}, set()
        existed = set(git(root, "ls-tree", "-r", "--name-only", commit).split("\n"))
        self.moved = {path for path in self.paths if path not in existed or not (root / path).exists()}
        old_sources = {}
        for path in sorted(p for p in self.paths if p.endswith(".py")):
            old = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=root, capture_output=True, text=True,
                                 encoding="utf-8")
            now = root / path
            if old.returncode and now.exists():
                self.added.add(test_select.module_name(path))
                continue
            try:
                self.bodies[path] = code_changes(old.stdout, now.read_text(encoding="utf-8"))
                old_sources[path] = old.stdout
            except (OSError, SyntaxError):
                self.whole.add(path)
        self.delta = dep_map_names.Delta()
        if old_sources:
            new = index(root)
            old = index(root, lambda rel: old_sources.get(rel) or new.read(rel))
            for path in old_sources:
                dep_map_names.changes(old, new, path, self.delta)
            dep_map_names.flow(new, sorted(modules | old_sources.keys()), self.delta)
        self.names = {name.partition(":")[2] for name in self.delta.names} | self.delta.attrs
        self.touched = {name.partition(":")[0] for name in self.delta.names}    # modules with a changed name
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
        missed = set(record.get("missed", ()))
        for name in record.get("imports", ()):
            if any(name == module or name.startswith(module + ".") or (name in missed and module.startswith(name + "."))
                   for module in self.added):
                return f"imports {name}, now a repository module"
        delta = self.delta
        for entry in record.get("functions", ()):
            file, _, name = entry.partition(":")
            if file in self.whole:
                return f"runs code of {file}, removed or unparsable"
            if name == "<module>" and file in delta.effects:
                return f"runs {file}, whose top-level code with effects changed"
            if any(name == changed or name.startswith(changed + ".") for changed in self.bodies.get(file, ())):
                return f"runs {entry}"
            if file in self.bodies and any(name == d or name.startswith(d + ".") for d in delta.defs):
                return f"runs {entry}, whose definition changed"
        for name in record.get("globals", ()):
            file, _, short = name.partition(":")
            if name in delta.names or short == "*" and file in self.touched:
                return f"reads {name}, changed"
        if found := sorted(self.names.intersection(record.get("attrs", ()))):
            return f"reads the attribute {found[0]}, changed"
        wholesale = record.get("wholesale", ())
        if "*" in wholesale and delta.names or "attrs" in wholesale and (delta.attrs or delta.names):
            return "reads names dynamically (`__globals__` / `__dict__`), and names changed"
        return None


def map_select(dep_map: dict, workers: int, root: Path = ROOT, sample: bool = False) -> dict[str, str]:
    """The test files a run with ``workers`` xdist workers runs on the working tree, each with its reason, by a
    dependency map measured at its commit: a file that is new, changed or did not pass at the commit; every file when
    the map's commit is not an ancestor of HEAD within `MAX_BEHIND` first-parent commits, or the environment, an
    `EVERYTHING` file, the set of conftest / package files on the test files' path, or the collection's import side
    effects (rerun on the working tree) changed; else a file whose record `Change.hit` meets. Refuses a part or a
    sample map, or one missing a test file of its commit, unless ``sample`` (a mutation check), whose missing files are
    selected."""
    commit, files = dep_map["commit"], dep_map["files"]
    measured = {path for path in git(root, "ls-tree", "--name-only", commit, "tests/").split()
                if TEST_FILE.fullmatch(path)}
    if not sample and (dep_map.get("part") or dep_map.get("sample") or measured - files.keys()):
        raise ValueError(f"not a whole map (part {dep_map.get('part')}, sample {dep_map.get('sample', False)}, "
                         f"{len(measured - files.keys())} test files of its commit missing)")
    tests = test_files(root)
    if subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=root).returncode or int(
            git(root, "rev-list", "--first-parent", "--count", f"{commit}..HEAD")) > MAX_BEHIND:
        return dict.fromkeys(tests, f"the map's commit is not among HEAD's last {MAX_BEHIND} first-parent commits")
    if dep_map["environment"] != environment(workers):
        return dict.fromkeys(tests, "the environment differs from the map's")
    change = Change(commit, root, {entry.partition(":")[0] for record in files.values()
                                   for entry in record.get("functions", ()) if entry.endswith(":<module>")})
    on_path = {parent for test in tests for parent in PurePosixPath(test).parents}     # pytest looks for these there
    if hit := sorted(change.paths & EVERYTHING) or sorted(
            path for path in change.moved
            if PurePosixPath(path).name in ("conftest.py", "__init__.py") and PurePosixPath(path).parent in on_path):
        return dict.fromkeys(tests, f"{hit[0]} changed")
    flagged = dep_map["collection"]["flagged"]
    if change.paths and (now := collection_pass(root, thread_env(workers))["flagged"]) != flagged:
        return dict.fromkeys(tests, f"the test modules' import side effects changed: {now}")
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


def deep(value, seen: dict, defined) -> int:
    """A digest of what a value holds: atoms by value, containers by their items, the repository's classes and
    instances by their attributes, anything else (functions, modules, third-party objects) by identity."""
    key = id(value)
    if key in seen:
        return seen[key]
    cls = type(value)
    if cls in ATOMS:
        return hash((cls.__name__, value))
    seen[key] = key     # a cycle reads the identity
    if isinstance(value, dict):
        found = hash(pairs(value.items(), seen, defined))
    elif isinstance(value, (list, tuple)):
        found = hash((cls.__name__, tuple(deep(item, seen, defined) for item in value)))
    elif isinstance(value, (set, frozenset)):
        found = hash((cls.__name__, frozenset(deep(item, seen, defined) for item in value)))
    elif defined(value if isinstance(value, type) else cls) and hasattr(value, "__dict__"):
        found = hash((key, pairs(vars(value).items(), seen, defined)))    # (no temporary: `seen` keys on ids)
    else:
        found = key
    seen[key] = found
    return found


def pairs(items, seen: dict, defined) -> frozenset:
    return frozenset((deep(key, seen, defined), deep(value, seen, defined)) for key, value in items)


def fingerprint() -> tuple[dict[str, object], dict[str, tuple[str, dict[str, int]]]]:
    """Process-global state a test module's import may change for the files collected with it: torch's threads, RNG,
    default dtype and determinism, numpy's and `random`'s RNG, the environment, `sys.path` (as imports resolve it), the
    warning filters; and a `deep` digest of each repository module's globals (file -> name, global -> digest)."""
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
    repository = {name: file for name, module in list(sys.modules.items())     # the recorder is not the state
                  if (file := repository_file(getattr(module, "__file__", None))) not in (None, OWN)}

    def defined(cls) -> bool:
        return getattr(cls, "__module__", None) in repository
    seen = {}
    modules = {file: (name, {key: deep(value, seen, defined) for key, value in vars(sys.modules[name]).items()
                             if type(value) is not types.ModuleType and (file, key) not in REGISTRIES})
               for name, file in repository.items()}
    return found, modules


def side_effects(before, after) -> list[str]:
    """What an import changed in ``before``'s state (modules it loaded are new, not changed). A global it added to a
    lazy package is no change when its `_EXPORTS` table names it and it is the object the lazy import returns."""
    (state, modules), (state_after, modules_after) = before, after
    changed = [key for key, value in state.items() if state_after.get(key) != value]
    for file, (name, globals_) in modules.items():
        now = modules_after[file][1]
        if any(now.get(key) != value for key, value in globals_.items()) or not all(
                lazily_exported(sys.modules[name], key) for key in now.keys() - globals_.keys()):
            changed.append(f"globals of {file}")
    return changed


def lazily_exported(package, name: str) -> bool:
    exports = vars(package).get("_EXPORTS")
    if not isinstance(exports, dict) or "__getattr__" not in vars(package):
        return False
    module = next((module for module, names in exports.items() if name in names), None)
    source = sys.modules.get(f"{package.__name__}.{module}")
    return source is not None and getattr(source, name, None) is vars(package)[name]


class Collection:
    """Around each test module's collection in a full collection: what it changed (`side_effects`), if anything. A
    module's "before" is the previous one's "after": what runs between two modules is counted to the second."""

    def __init__(self):
        self.flagged, self.last = {}, None

    @pytest.hookimpl(wrapper=True)
    def pytest_make_collect_report(self, collector):
        if not isinstance(collector, pytest.Module):
            return (yield)
        before = self.last or fingerprint()
        try:
            return (yield)
        finally:    # an import that raises or skips after a side effect counts too
            self.last = fingerprint()
            if changed := side_effects(before, self.last):
                self.flagged[repository_file(str(collector.path))] = changed


def collection(out: str):
    """Collect every test file as a full run's worker does and name those whose collection changes `fingerprint`:
    each file's recording imports them, in collection order around its own, so it starts from that worker's state."""
    start, plugin = time.monotonic(), Collection()
    pytest.main(["--collect-only", "-q", "-p", "no:xdist", "-p", "no:cacheprovider",  # test-select: test modules
                 "tests"], plugins=[plugin])
    Path(out).write_text(json.dumps({"seconds": round(time.monotonic() - start, 1), "flagged": plugin.flagged}))


def collection_pass(root: Path, env: dict | None = None) -> dict:
    with tempfile.TemporaryDirectory(prefix="dep-map-") as scratch:
        out = Path(scratch, "collection.json")
        command = [sys.executable, str(root / "tools/dep_map.py"), "collection", str(out)]  # test-select: this script
        subprocess.run(command, cwd=root, check=True, capture_output=True, env=env)
        return json.loads(out.read_text())


class Preimport:
    """A recording's file sees the flagged imports of a full collection: those before it first, the others after."""

    def __init__(self, file: str, flagged: list[str]):
        self.before = [f for f in flagged if f < file]
        self.after = [f for f in flagged if f > file]

    @staticmethod
    def load(files):
        for file in files:
            importlib.import_module(file.removesuffix(".py").replace("/", "."))  # test-select: test modules

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection(self, session):
        self.load(self.before)

    @pytest.hookimpl(trylast=True)
    def pytest_collection_finish(self, session):
        self.load(self.after)


def child(out: str, file: str, basetemp: str):
    recorder = Recorder()
    flagged = list(filter(None, os.environ.get(PREIMPORT, "").split(",")))
    status = pytest.main([file, "-p", "no:xdist", "-p", "no:cacheprovider",  # test-select: this child's file
                          f"--basetemp={basetemp}"], plugins=[recorder, Preimport(file, flagged)])
    Path(out).write_text(json.dumps(recorder.part(int(status))))


def written_or_seen(records: dict) -> list[str]:
    """The files that wrote a repository path, and those that saw one or listed or stat'd a directory above one (a
    concurrent writer may have changed what they saw)."""
    written = {path for record in records.values() for path in record.get("written", ())}
    above = {str(parent) if parent.parts else "" for path in written for parent in PurePosixPath(path).parents}
    return sorted(file for file, record in records.items() if record.get("written")
                  or any(path in written for kind in ("opened", "probed", "listed") for path in record.get(kind, {}))
                  or any(path in above for kind in ("opened", "listed") for path in record.get(kind, {})))


def weighted_parts(files: list[str], count: int) -> list[list[str]]:
    """``files`` in ``count`` parts of about equal `tests/file_times.json` seconds (longest first, to the lightest)."""
    table = ROOT / "tests/file_times.json"
    times = json.loads(table.read_text()) if table.exists() else {}
    def seconds(file):    # a split file's class holds per-test rows
        rows = times.get(file, {}).values()
        return sum(sum(row.values()) if isinstance(row, dict) else row for row in rows) or 1.0
    parts = [[] for _ in range(count)]
    loads = [0.0] * count
    for file in sorted(files, key=lambda f: -seconds(f)):
        lightest = loads.index(min(loads))
        parts[lightest].append(file)
        loads[lightest] += seconds(file)
    return parts


def record(out: str, jobs: int, workers: int, part: str | None, files: list[str] | None):
    if git(ROOT, "status", "--porcelain", "--untracked-files=no"):
        sys.exit("dep_map record: needs a clean tree (the map is keyed by HEAD)")
    status = git(ROOT, "status", "--porcelain")
    if part is not None:
        index, count = map(int, part.split("/"))
        files = weighted_parts(test_files(), count)[index - 1]
    sample = files is not None and part is None
    files = files or test_files()
    env = thread_env(workers)
    found = collection_pass(ROOT, env)
    with tempfile.TemporaryDirectory(prefix="dep-map-") as scratch:
        def run(file):
            work = Path(tempfile.mkdtemp(prefix=file.replace("/", "_"), dir=scratch))
            (work / "cache").mkdir()
            out_part = work / "part.json"
            command = [  # test-select: this script
                sys.executable, __file__, "child", str(out_part), file, str(work / "tmp")]
            done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                  env={**env, "DISK_CACHE_ROOT": str(work / "cache"),
                                       PREIMPORT: ",".join(sorted(found["flagged"]))})
            if not out_part.exists():
                raise RuntimeError(f"recording {file} failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
            return file, json.loads(out_part.read_text())
        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            recorded = dict(pool.map(run, files))
        again = written_or_seen(recorded)
        recorded |= dict(map(run, again))
    if git(ROOT, "status", "--porcelain") != status:
        sys.exit(f"dep_map record: the tests changed the tree, no map written:\n{git(ROOT, 'status', '--porcelain')}")
    head = {"commit": git(ROOT, "rev-parse", "HEAD").strip(), "environment": environment(workers), "collection": found,
            "files": recorded}
    write_map(out, head | ({"part": part} if part else {}) | ({"sample": True} if sample else {}))
    failing = sorted(file for file, found_ in recorded.items() if found_["status"])
    print(f"collection pass {found['seconds']} s, import side effects: {found['flagged']}")
    print(f"recorded {len(recorded)} test files; not passing (always selected): {failing}; again alone: {again}")


def merge(maps: list[dict], root: Path = ROOT) -> dict:
    """The parts `record --part I/K` wrote, at one commit, into the whole map; refuses missing or mixed parts."""
    heads = {(m["commit"], m["environment"], json.dumps(m["collection"]["flagged"], sort_keys=True)) for m in maps}
    if len(heads) != 1:
        raise ValueError("the parts differ in commit, environment or the collection's import side effects")
    if sorted(m.get("part", "") for m in maps) != sorted(f"{i}/{len(maps)}" for i in range(1, len(maps) + 1)):
        raise ValueError(f"not the parts 1/K ... K/K of one recording: {[m.get('part') for m in maps]}")
    merged = {key: maps[0][key] for key in ("commit", "environment", "collection")}
    merged["files"] = {file: found for m in maps for file, found in sorted(m["files"].items())}
    return merged


def newest(stored: set[str], root: Path = ROOT) -> str | None:
    """The newest of the ``stored`` commits among HEAD's last `MAX_BEHIND` first-parent commits (HEAD's included)."""
    recent = git(root, "rev-list", "--first-parent", f"--max-count={MAX_BEHIND + 1}", "HEAD").split()
    return next((commit for commit in recent if commit in stored), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    recording = commands.add_parser("record", help="measure a map at HEAD")
    recording.add_argument("--out", required=True)
    recording.add_argument("-j", type=int, default=1, help="test files measured at once")
    recording.add_argument("--workers", type=int, default=4, help="a full run's xdist workers (their thread share)")
    recording.add_argument("--part", metavar="I/K", help="the I-th of K parts, by tests/file_times.json (merge them)")
    recording.add_argument("--files", nargs="+", help="a sample of test files (mutation checks only)")
    selecting = commands.add_parser("select", help="the test files a change since the map's commit reaches")
    selecting.add_argument("map")
    selecting.add_argument("--workers", type=int, default=4, help="the run's xdist workers (0: serial)")
    merging = commands.add_parser("merge", help="the whole map from the parts of one recording")
    merging.add_argument("parts", nargs="+")
    merging.add_argument("--out", required=True)
    commands.add_parser("collection").add_argument("out")     # the collection pass, started by `record` and `select`
    one = commands.add_parser("child")      # one file's process, started by `record`
    for name in ("out", "file", "basetemp"):
        one.add_argument(name)
    options = parser.parse_args()
    if options.command == "record":
        record(options.out, options.j, options.workers, options.part, options.files)
    elif options.command == "select":
        selected = map_select(read_map(options.map), options.workers)
        for test, reason in selected.items():
            print(f"{test}  {reason}")
        print(f"{len(selected)} of {len(test_files())} test files")
    elif options.command == "merge":
        write_map(options.out, merge([read_map(path) for path in options.parts]))
    elif options.command == "collection":
        collection(options.out)
    else:
        child(options.out, options.file, options.basetemp)


if __name__ == "__main__":
    main()
