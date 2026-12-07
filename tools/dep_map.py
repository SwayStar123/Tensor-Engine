"""The dependency map: what each test file depends on, measured with every test file in its own fresh interpreter.

    python tools/dep_map.py record --out MAP.json.gz [-j N] [--part I/K]     # then: merge PART ... --out MAP
    python tools/dep_map.py select MAP [--workers N]

`record` (clean tree; the map is keyed by HEAD; the full suite under the tracked pytest
configuration only: refused under PYTEST_ADDOPTS or a narrowing option, or when a file's recorded items differ from its
plain `--collect-only`) first collects every test file as a full run's worker does (`collection`) and flags the modules
whose collection changes shared state (`fingerprint`). Then it runs each file as `pytest FILE -p no:xdist` in a child,
with a worker's thread share, its own temp dir and `DISK_CACHE_ROOT`, importing the flagged modules in collection order
around its own (then the files that wrote a repository path, and those that saw one, again one at a time). The child
records from its start, so everything that process does belongs to that file: the functions it ran (file and qualified
name, `sys.monitoring`; a module's import runs its `<module>`), the module names it imported or tried to (`missed`: not
loaded; for one added later), where its
`importlib.util.find_spec` probes of repository names pointed (`specs`, answered again by `select`), the repository
paths it opened to read, or stat'd or `os.access`ed as files (content digests), asked only whether and what they are or
stat'd as directories (`probed`) or listed (name digests), and the processes it started: a `lake` / `lean` one depends
on `formal/`, a `tests.disk_cache` build on its entry's key sources (the cache's contract), a package's at its own
import is the environment's, any other on everything. A change to a module outside the engine selects every file that
imported it (its syntax tree). An engine module is read in code units (`tools/code_units.py`): a file is selected when
it imported a module whose skeleton changed, ran a function whose definition changed, read from engine code a name whose
binding changed (`Watched`), or read a changed module's namespace. The engine code a derivation (`tools/dep_map_derive.py`)
runs is its call's, not the file's: the file is selected when a changed unit's call replays to another outcome digest,
or when it ran a changed unit in a call that is not replayable. The map also holds each file's exit status (a pass
without a call phase is refused); `map_select` reads it; a MAP named *.gz is compressed. A map whose commit is not an ancestor of HEAD
within `MAX_BEHIND` first-parent commits selects everything: a test failing at a map's commit is always selected, so a
miss lasts until the next recording. `tools/dep_map_store.py` keeps maps in the R2 bucket and fetches the newest
(`newest`).

Assumed: test files are order-independent at run time (a file's outcome in a full run equals its outcome alone after
the flagged imports; e.g. a session fixture's value one file fills and another reads is not seen); a collection's side
effects outside `fingerprint` (inside third-party objects, a module registering into `tests.cached`) do not reach other
files; outside the repository, only what `environment` digests (interpreter, platform, distributions, `lake`, the
thread share, PYTHONHASHSEED, TE_*) matters, GPU / CUDA availability included; repository files read without an `open`
audit event (C readers such as mmap or safetensors) and the stats of `os.scandir` entries are unchanged; an outcome does
not depend on line numbers of code it does not read as text, nor on a path's times, owner or permissions but the
executable bit; the checkout is reached by its own path; outside a derivation, engine code reads no other engine
function's code or docstring without running it (test code is seen doing so, through the names it reads); a
derivation's outcome is a function of its pickled arguments, the engine's bindings and the steering variables
(checked at recording by replaying every call). Known limit: a module's source read without importing it
(`find_spec(...).loader.get_source(...)`, through the import system's reader) is not seen.
"""
import argparse
import ast
import base64
import builtins
import collections
import concurrent.futures
import contextlib
import functools
import gzip
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import pickle
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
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
sys.path.insert(0, str(ROOT))   # this checkout, as `python -m pytest` from it sees it, not the editable install

# pytest's own config reader (its version is in `environment`)
from _pytest.config.findpaths import load_config_dict_from_file  # noqa: E402
from tests.child_process import cores  # noqa: E402
from tools import code_units, dep_map_derive, test_select  # noqa: E402

# pytest's configuration files, in the order it looks for them (`locate_config`)
CONFIGS = ("pytest.toml", ".pytest.toml", "pytest.ini", ".pytest.ini", "pyproject.toml", "tox.ini", "setup.cfg")
# a change to these selects every test file: the map's recorder and reader, the pins, pytest's configuration, and the
# suite's configuration with what it reaches only in a train (xdist, `--shard`, `--select-from-map`), not in a recording
EVERYTHING = frozenset({  # test-select: paths compared, not run
    "tools/dep_map.py", "tools/dep_map_derive.py", "tools/code_units.py", "tools/test_select.py",
    "tests/requirements-corpus.txt", *CONFIGS, "tests/conftest.py", "tests/prebuild.py", "tests/prebuild_watchdog.py", "tests/child_process.py", "tests/disk_cache.py"})
MAX_BEHIND = 20     # first-parent commits from a map's commit to HEAD beyond which `map_select` selects everything
STAT = os.stat     # unrecorded
MACHINERY = tuple(str(Path(module.__file__).parent) + os.sep for module in (pytest, pluggy, _pytest))
OWN = "tools/dep_map.py"
OWN_FILES = (OWN, "tools/dep_map_derive.py")
ENGINE = "tensor_engine/"
RECORDER = None     # the process's `Recorder`, which `Watched` reports to
RECORDING = "DEP_MAP_RECORDING"     # set in a recording's process (conftest then shares no derivation)
TEST_FILE = re.compile(r"tests/test_\w+\.py")
LEAN = frozenset({"lake", "lean"})
SPAWNS = frozenset({"os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "pty.spawn"})
IMPORTER = "<frozen importlib._bootstrap_external>"     # the import system (also a loader's `get_data`)
STANDARD = str(Path(os.__file__).parent) + os.sep      # the standard library ("<frozen ...>" too), not site-packages
PREIMPORT = "DEP_MAP_PREIMPORT"     # the test modules a file's process imports first (`collection`)
ATOMS = frozenset({int, float, complex, str, bytes, bool, type(None), Fraction})
# a global a test module's import may change without changing a result: `tests.cached`'s list of its caches (a file
# boundary clears each; clearing one only makes it recompute), `tests.derive_cache`'s snapshot of the engine as imported
REGISTRIES = frozenset({("tests/cached.py", "_caches"), ("tests/derive_cache.py", "pristine")})
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
# audit events changing a path (`os.replace` and `os.unlink` raise "os.rename" and "os.remove"): the positions of the
# paths they change (a link's source is unchanged)
CHANGES = {"os.rename": (0, 1), "os.remove": (0,), "os.rmdir": (0,), "os.mkdir": (0,), "shutil.rmtree": (0,),
           "os.truncate": (0,), "os.chmod": (0,), "os.symlink": (1,), "os.link": (1,)}
# options narrowing or reconfiguring a run (pytest's; the suite's, where its conftest adds them): `record` refuses them
NARROWING = ("keyword", "markexpr", "deselect", "maxfail", "lf", "failedfirst", "newfirst", "stepwise", "stepwise_skip",
             "override_ini", "shard", "changed_since", "select_from_map")
# the standard library's callers of `os.stat` that answer only whether and what a path is (`probed`)
KIND_QUERIES = frozenset({"exists", "lexists", "_lexists", "isfile", "isdir", "islink", "ismount", "isjunction",
                          "is_file", "is_dir", "is_symlink", "is_mount", "is_junction", "realpath"})


def suite_config(arg: str, root: Path = ROOT) -> list[str]:
    """pytest options reading only the tracked configuration a fresh checkout's `pytest ARG` reads (`locate_config`
    over tracked files: from ARG up to ``root``, the first file in `CONFIGS` holding a pytest section, else the first
    pyproject.toml, which only roots the run); an untracked or ignored one is not read."""
    tracked = set(git(root, "ls-files", *(f"*{name}" for name in CONFIGS)).split())  # test-select: config names only
    rooting = None
    for base in (PurePosixPath(arg), *PurePosixPath(arg).parents):
        for name in CONFIGS:
            if (path := (base / name).as_posix()) in tracked:
                if load_config_dict_from_file(root / path) is not None:
                    return ["-c", str(root / path), "--rootdir", str(root / base)]
                if name == "pyproject.toml" and rooting is None:
                    rooting = base
    return ["-c", os.devnull, "--rootdir", str(root / (rooting or ""))]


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
    facts = [sys.version, sys.platform, platform.machine(), platform.processor(), shutil.which("lake") is not None,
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
    return f"{hashlib.sha256(path.read_bytes()).hexdigest()}:{'x' if os.access(path, os.X_OK) else '-'}"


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


class Watched(types.ModuleType):
    """An engine module whose reads from code outside the engine the recorder sees (outside a boundary call): a name
    read (its binding is the file's), a missing name or the namespace (`__dict__`, `dir`: the whole module is)."""

    def __getattribute__(self, name):
        recorder = RECORDER
        if (name.startswith("__") and name != "__dict__") or recorder is None or recorder.inside is not None:
            return types.ModuleType.__getattribute__(self, name)
        reader = recorder.reader()
        try:
            value = types.ModuleType.__getattribute__(self, name)
        except AttributeError:
            if reader:
                recorder.found["namespaces"].add(recorder.file(types.ModuleType.__getattribute__(self, "__file__")))
            raise
        if reader:
            file = recorder.file(types.ModuleType.__getattribute__(self, "__file__"))
            recorder.found["namespaces" if name == "__dict__" else "names"].add(
                file if name == "__dict__" else f"{file}:{name}")
        return value

    def __dir__(self):
        recorder = RECORDER
        if recorder is not None and recorder.inside is None and recorder.reader():
            recorder.found["namespaces"].add(recorder.file(self.__file__))
        return types.ModuleType.__dir__(self)


class Recorder:
    """Records what this process does in the repository, from its start until `part`."""

    def __init__(self):
        global RECORDER
        RECORDER = self
        self.files: dict[str, str | None] = {}
        self.found = collections.defaultdict(set)
        self.specs: dict[str, str] = {}     # a repository name's first `find_spec` answer (`located`)
        self.building = False
        self.recording = True
        self.running = False    # pytest's own reads, probes and listings before its test loop decide collection
        self.inside = None      # in a boundary call: the engine code it runs (`dep_map_derive`)
        self.derives: dict[str, dict] = {}
        self.blobs: dict[str, bytes] = {}
        self.pristine = dep_map_derive.Pristine()
        self.module_count = 0
        self.tops = {PurePosixPath(path).parts[0].removesuffix(".py")  # tracked top-level names (namespace ones too)
                     for path in git(ROOT, "ls-files").splitlines()}  # test-select: names only, before recording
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
        self.imported()

    def imported(self):
        """After an import: each engine module finished since is snapshot (`Pristine`) and watched (`Watched`), and a
        boundary function's module gets its boundary."""
        if len(sys.modules) == self.module_count and not self.pristine.pending:
            return
        self.module_count = len(sys.modules)
        with self.unrecorded():     # reading a module's source to snapshot it is the recorder's, not the test's
            new = self.pristine.note()
        for name in new:
            module = sys.modules[name]
            bounded = [function for owner, function in dep_map_derive.BOUNDARIES if owner == name]
            for function in bounded:
                self.patch(module, function, self.boundary)
            if bounded:     # the boundaries are the bindings as imported
                self.pristine.seen[name] = self.pristine.bindings(module)
            if type(module) is types.ModuleType:
                module.__class__ = Watched

    def boundary(self, original):
        """A boundary function, recorded per call (`dep_map_derive`): its code is the call's, not the file's."""
        module, name = original.__module__, original.__name__

        @functools.wraps(original)
        def call(*args, **kwargs):
            if self.inside is not None or not self.recording:
                return original(*args, **kwargs)
            self.imported()
            intact = self.pristine.intact()
            blob = dep_map_derive.encode((module, name, args, kwargs))
            key = hashlib.sha256(blob).hexdigest() if blob is not None else f"{module}:{name} unpicklable"
            functions = self.inside = set()
            sys.monitoring.restart_events()     # each code object reports again, now as the call's
            start = time.perf_counter()
            try:
                value, raised = original(*args, **kwargs), False
            except Exception as error:
                value, raised = error, True
            except BaseException:   # (a test's end) unrecorded: its code is the file's
                self.found["functions"].update(functions)
                raise
            finally:
                self.inside = None
                sys.monitoring.restart_events()
            seconds = time.perf_counter() - start
            outcome = dep_map_derive.outcome_digest(raised, value, args, kwargs)
            if os.environ.get("DEP_MAP_DUMP") and blob is not None:
                dumped = dep_map_derive.encode((raised, value, args, kwargs))
                Path(f"/tmp/dbg/out_{key[:10]}.pkl").write_bytes(dumped)
                again = dep_map_derive.outcome_digest(*pickle.loads(dumped))
                if again != outcome:
                    sys.path.insert(0, "/home/user/ts")
                    import dump_diff
                    out = []
                    dump_diff.diff((raised, value, args, kwargs), pickle.loads(dumped), "live", out)
                    with open("/tmp/dbg/live.txt", "a") as log:
                        log.write(key[:10] + chr(10) + chr(10).join(out) + chr(10))
            record = self.derives.setdefault(key, {"call": f"{module}:{name}", "outcome": outcome, "functions": set(),
                                                   "seconds": round(seconds, 3), "replayable": True})
            record["functions"] |= functions
            record["replayable"] &= intact and blob is not None and outcome is not None and record["outcome"] == outcome
            if blob is not None:
                self.blobs[key] = blob
            if raised:
                raise value
            return value
        return call

    def reader(self) -> bool:
        """Whether the repository code nearest on the stack (past the standard library, third-party packages and a
        package's lazy `__getattr__` reading for its caller) is outside the engine: a test's or tool's read, not the
        engine's own (its imports, its code) nor this recorder's."""
        if not self.recording:
            return False
        frame = sys._getframe(2)
        while frame is not None:
            file = self.file(frame.f_code.co_filename)
            if file in OWN_FILES:
                return False
            if file is not None and frame.f_code.co_qualname != "__getattr__":
                return not file.startswith(ENGINE)
            frame = frame.f_back
        return False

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
        if (file := self.file(code.co_filename)) not in (None, *OWN_FILES) and self.recording:
            inside = self.inside is not None and file.startswith(ENGINE)
            (self.inside if inside else self.found["functions"]).add(f"{file}:{code.co_qualname}")
        return None if thrown else sys.monitoring.DISABLE      # a throw cannot be disabled

    def touched(self, name, fromlist=()):
        """After an import or `find_spec` of ``name``, also one that raised: a repository module of such a name, added
        later, would be found; one under a name that is not loaded (`missed`), too."""
        self.imported()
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
            answer = "raises"
            try:
                spec = original(name, package)
                answer = located(spec)
                return spec
            finally:
                if not name.startswith(".") or package:
                    full = importlib.util.resolve_name(name, package)
                    self.touched(full)
                    if self.recording and full.partition(".")[0] in self.tops:
                        self.specs.setdefault(full, answer)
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
            if any(c in mode for c in "wax+") if mode else flags & WRITE_FLAGS:
                self.found["written"].add(file)
            if ("r" in mode or "+" in mode) if mode else not flags & os.O_WRONLY:     # `r+`, `w+`, O_RDWR read too
                self.found["opened"].add(file)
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
        found = {kind: sorted(values) for kind, values in self.found.items()
                 if kind in ("functions", "imports", "missed", "written", "trees", "everything", "names", "namespaces")}
        for kind in ("opened", "probed", "listed"):
            found[kind] = {file: digest(ROOT / file, kind) for file in sorted(self.found[kind])}
        derives = {key: {**record, "functions": sorted(record["functions"])} for key, record in self.derives.items()}
        return {"status": status, **found, "specs": dict(sorted(self.specs.items())), "derives": derives}


def located(spec) -> str:
    """Where a `find_spec` answer points: the repository file, or a namespace package's directories, else "outside";
    "absent" for none."""
    if spec is None:
        return "absent"
    places = [spec.origin] if spec.has_location else list(spec.submodule_search_locations or ())
    return ",".join(sorted({repository_file(os.path.abspath(place)) or "outside" for place in places})) or "outside"


def resolutions(out: str):
    """`located` for each name on stdin (a JSON list) in a fresh process, as a recording's `find_spec` answered
    ("raises" too)."""
    found = {}
    for name in json.load(sys.stdin):
        try:
            found[name] = located(importlib.util.find_spec(name))
        except Exception:
            found[name] = "raises"
    Path(out).write_text(json.dumps(found))


def test_files(root: Path = ROOT) -> list[str]:
    found = (root / "tests").glob("test_*.py")  # test-select: names only
    return sorted(path.relative_to(root).as_posix() for path in found)


def code_differs(old: str, new: str) -> bool:
    """Whether two versions of a module differ in more than comments and layout (their syntax trees)."""
    try:
        return ast.dump(ast.parse(old)) != ast.dump(ast.parse(new))
    except SyntaxError:
        return True


def starred(root: Path) -> set[str]:
    """The repository modules some repository file star-imports (`code_units.units`)."""
    found = set()
    for path in (root / package for package in test_select.PACKAGES):
        for file in path.rglob("*.py"):  # test-select: parsed, not run
            text = file.read_text(encoding="utf-8")
            if "import *" not in text:
                continue
            rel = file.relative_to(root).as_posix()
            package = test_select.module_name(rel).split(".")[:None if file.stem == "__init__" else -1]
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
                    base = package[:len(package) - node.level + 1] if node.level else []
                    found.add(".".join([*base, *([node.module] if node.module else [])]))
    return found


class Change:
    """The change from a commit to the working tree, as the map rule reads it: an engine module by its units
    (`code_units`), any other by its syntax tree."""

    def __init__(self, commit: str, root: Path, probed: list[str]):
        self.root, self.paths = root, test_select.changed_since(commit, root)
        self.specs = subcommand(root, "resolve", json.dumps(probed)) if probed else {}    # the probed names' answers
        self.modules, self.added = set(), set()     # see `hit`
        self.engine, self.skeletons, self.units, self.sources = set(), set(), set(), {}
        existed = set(git(root, "ls-tree", "-r", "--name-only", commit).split("\n"))
        self.moved = {path for path in self.paths if path not in existed or not (root / path).exists()}
        star = starred(root) if any(path.startswith(ENGINE) for path in self.paths) else set()
        for path in sorted(p for p in self.paths if p.endswith(".py")):
            old = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=root, capture_output=True, text=True,
                                 encoding="utf-8")
            now = root / path
            if old.returncode and now.exists():
                self.added.add(test_select.module_name(path))
                continue
            new = now.read_text(encoding="utf-8") if now.exists() else None
            if new is not None and not code_differs(old.stdout, new):
                continue
            if not path.startswith(ENGINE):
                self.modules.add(path)
                continue
            self.engine.add(path)
            self.sources[path] = (old.stdout, new)
            starred_ = test_select.module_name(path) in star
            try:
                before = code_units.units(old.stdout, starred_)
                after = code_units.units(new, starred_) if new is not None else (None, {})
            except SyntaxError:
                self.skeletons.add(path)
                continue
            if before[0] != after[0]:
                self.skeletons.add(path)
            self.units |= {f"{path}:{unit}" for unit in before[1].keys() | after[1].keys()
                           if before[1].get(unit) != after[1].get(unit)}
        self.seen = {}

    def digest(self, path: str, kind: str) -> str:
        if (path, kind) not in self.seen:
            self.seen[path, kind] = digest(self.root / path, kind)
        return self.seen[path, kind]

    def ran(self, entries) -> str | None:
        """The first recorded code (``file:qualname``) the change touched: its unit changed, or for a module's body
        its skeleton."""
        for entry in entries:
            file, _, qualname = entry.partition(":")
            if file in self.engine and (f"{file}:{code_units.unit_of(qualname)}" in self.units
                                        or (code_units.unit_of(qualname) is None and file in self.skeletons)):
                return entry
        return None

    def rebound(self, entry: str) -> bool:
        """Whether the change moved the binding of a name read (``file:name``)."""
        file, _, name = entry.partition(":")
        if file not in self.engine:
            return False
        old, new = self.sources[file]
        try:
            return new is None or code_units.binding(old, name) != code_units.binding(new, name)
        except SyntaxError:
            return True

    def hit(self, record: dict) -> str | None:
        """Why a test file's record meets the change, or None; its replayable boundary calls are `replays`'."""
        if record.get("everything"):
            return record["everything"][0]
        for tree in record.get("trees", ()):
            if any(path.startswith(tree) for path in self.paths):
                return f"depends on {tree}"
        for kind, verb in (("opened", "reads"), ("probed", "checks"), ("listed", "lists")):
            for path, seen in record.get(kind, {}).items():
                if self.digest(path, kind) != seen:
                    return f"{verb} {path or '.'}"
        for name, seen in record.get("specs", {}).items():
            if self.specs[name] != seen:
                return f"finds {name} {self.specs[name]}, not {seen}"
        missed = set(record.get("missed", ()))
        for name in record.get("imports", ()):
            if any(name == module or name.startswith(module + ".") or (name in missed and module.startswith(name + "."))
                   for module in self.added):
                return f"imports {name}, now a repository module"
        imported = {entry.removesuffix(":<module>") for entry in record.get("functions", ())
                    if entry.endswith(":<module>")}
        if hit := sorted(self.modules & imported):     # a definition reaches a test unrun too (`inspect`, `__code__`)
            return f"imports {hit[0]}, changed or removed"
        if entry := self.ran(record.get("functions", ())):
            return f"runs {entry}, changed"
        if hit := next(filter(self.rebound, record.get("names", ())), None):
            return f"reads {hit}, changed"
        if hit := sorted(self.engine & set(record.get("namespaces", ()))):
            return f"reads the namespace of {hit[0]}"
        for derive in record.get("derives", {}).values():
            if not derive["replayable"] and (entry := self.ran(derive["functions"])):
                return f"{derive['call']} (not replayable) runs {entry}, changed"
        return None

    def replays(self, record: dict) -> list[str]:
        """The replayable boundary calls of a file whose code the change touched."""
        return [key for key, derive in record.get("derives", {}).items()
                if derive["replayable"] and self.ran(derive["functions"])]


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
    change = Change(commit, root, sorted({name for record in files.values() for name in record.get("specs", ())}))
    on_path = {parent for test in tests for parent in PurePosixPath(test).parents}     # pytest looks for these there
    if hit := sorted(change.paths & EVERYTHING) or sorted(
            path for path in change.moved
            if PurePosixPath(path).name in ("conftest.py", "__init__.py") and PurePosixPath(path).parent in on_path):
        return dict.fromkeys(tests, f"{hit[0]} changed")
    flagged = dep_map["collection"]["flagged"]
    if change.paths and (now := subcommand(root, "collection", env=thread_env(workers))["flagged"]) != flagged:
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
    pending: dict[str, list[str]] = {}
    for test in tests:
        if test not in selected and test in files:
            for key in change.replays(files[test]):
                pending.setdefault(key, []).append(test)
    calls = dep_map.get("calls", {})
    replayed = dep_map_derive.replay({key: (base64.b64decode(calls[key]["blob"]), calls[key]["seconds"],
                                            calls[key]["peak"]) for key in pending if key in calls},
                                     cores(), memory_budget(), {"PYTHONHASHSEED": dep_map["hash_seed"]})
    for key, readers in pending.items():
        for test in readers:
            derive = files[test]["derives"][key]
            if replayed.get(key, (dep_map_derive.UNKNOWN,))[0] != derive["outcome"]:
                selected.setdefault(test, f"{derive['call']}'s outcome moved (call {key[:12]})")
    return selected


def memory_budget() -> float:
    """GiB the replays may hold at once: Linux MemTotal less 1.5 GiB (8 elsewhere)."""
    if sys.platform != "linux":
        return 8.0
    with open("/proc/meminfo") as lines:
        return next(int(line.split()[1]) / 2**20 for line in lines if line.startswith("MemTotal:")) - 1.5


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


def unsteered(variables: tuple[str, ...]):
    """Exits when a run would be steered outside the tracked suite: by one of ``variables``, or by an untracked or
    ignored conftest where pytest reads them (under `tests/`, at the root)."""
    if steering := [name for name in variables if name in os.environ]:
        sys.exit(f"dep_map: {steering} set (the map is the unrestricted suite's)")
    read = (":(glob)tests/**/conftest.py", "conftest.py")
    if untracked := git(ROOT, "ls-files", "--others", *read):  # test-select: conftest names only
        sys.exit(f"dep_map: an untracked or ignored conftest would steer it: {untracked.split()}")


def collection(out: str):
    """Collect every test file as a full run's worker does and name those whose collection changes `fingerprint`:
    each file's recording imports them, in collection order around its own, so it starts from that worker's state.
    Refuses what `record` refuses (it also runs at `select`)."""
    unsteered(("PYTEST_PLUGINS",))
    start, plugin = time.monotonic(), Collection()
    status = pytest.main(["--collect-only", "-q", "-p", "no:xdist", "-p", "no:cacheprovider",  # test-select: modules
                          *suite_config("tests"), "tests"], plugins=[plugin, Inventory()])
    if status in (pytest.ExitCode.INTERNAL_ERROR, pytest.ExitCode.USAGE_ERROR):    # a narrowing too (`Inventory`)
        sys.exit(f"dep_map: the collection exited {status!r}")
    Path(out).write_text(json.dumps({"seconds": round(time.monotonic() - start, 1), "flagged": plugin.flagged}))


def subcommand(root: Path, name: str, stdin: str = "", env: dict | None = None) -> dict:
    """What this script's ``name`` subcommand (`collection`, `resolve`) writes, run in ``root``; its error, raised."""
    with tempfile.TemporaryDirectory(prefix="dep-map-") as scratch:
        out = Path(scratch, "out.json")
        command = [sys.executable, str(root / "tools/dep_map.py"), name, str(out)]  # test-select: this script
        done = subprocess.run(command, cwd=root, capture_output=True, text=True, input=stdin, env=env)
        if done.returncode:
            raise RuntimeError(f"dep_map {name} exited {done.returncode}: {done.stderr.strip()[-3000:]}")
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


class Inventory:
    """A child's narrowing options, if any (its run then stops), its collected node ids, and those whose outcome its run
    reported (a call phase, or a setup that skipped or failed: not `--setup-only`'s or `--collect-only`'s)."""

    def __init__(self):
        self.narrowed, self.items, self.decided = [], [], set()

    @pytest.hookimpl(trylast=True)
    def pytest_configure(self, config):
        self.narrowed = [name for name in NARROWING if getattr(config.option, name, None)]
        if self.narrowed:
            raise pytest.UsageError(f"dep_map: narrowed by {self.narrowed}")

    def pytest_collection_finish(self, session):
        self.items = sorted(item.nodeid for item in session.items)

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or (report.when == "setup" and not report.passed):
            self.decided.add(report.nodeid)


def child(out: str, file: str, basetemp: str):
    config = suite_config(file)     # before recording: its `git` is no test's
    os.environ[RECORDING] = "1"
    recorder, inventory = Recorder(), Inventory()
    flagged = list(filter(None, os.environ.get(PREIMPORT, "").split(",")))
    status = pytest.main([file, "-p", "no:xdist", "-p", "no:cacheprovider",  # test-select: this child's file
                          *config, f"--basetemp={basetemp}"],
                         plugins=[recorder, Preimport(file, flagged), inventory])
    if inventory.narrowed:
        sys.exit(f"dep_map record: {file}'s run is narrowed by {inventory.narrowed}")
    if not status and (undecided := sorted(set(inventory.items) - inventory.decided)):
        sys.exit(f"dep_map record: {file} passed without running {undecided[:3]} (no call phase)")
    Path(out).write_text(json.dumps(recorder.part(int(status)) | {"items": inventory.items}))
    Path(f"{out}.calls").write_bytes(pickle.dumps(recorder.blobs))


def plain_items(file: str, env: dict) -> list[str]:
    """The node ids a plain `--collect-only -q` of ``file`` under the tracked configuration lists (all markers)."""
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:xdist",  # test-select: this file
               "-p", "no:cacheprovider", *suite_config(file), file]
    listed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env).stdout
    return sorted(line for line in listed.splitlines() if re.match(r"[^\s:]+\.py::", line))


def written_or_seen(records: dict) -> list[str]:
    """The files that wrote a repository path, and those that saw one or listed or stat'd a directory above one (a
    concurrent writer may have changed what they saw)."""
    written = {path for record in records.values() for path in record.get("written", ())}
    above = {str(parent) if parent.parts else "" for path in written for parent in PurePosixPath(path).parents}
    return sorted(file for file, record in records.items() if record.get("written")
                  or any(path in written for kind in ("opened", "probed", "listed") for path in record.get(kind, {}))
                  or any(path in above for kind in ("opened", "listed") for path in record.get(kind, {})))


def file_seconds() -> dict[str, float]:
    """Seconds per test file in `tests/file_times.json` (a split file's class holds per-test rows)."""
    table = ROOT / "tests/file_times.json"
    times = json.loads(table.read_text()) if table.exists() else {}
    return {file: sum(sum(row.values()) if isinstance(row, dict) else row for row in rows.values()) or 1.0
            for file, rows in times.items()}


def weighted_parts(files: list[str], count: int) -> list[list[str]]:
    """``files`` in ``count`` parts of about equal `tests/file_times.json` seconds (longest first, to the lightest)."""
    seconds = file_seconds()
    parts = [[] for _ in range(count)]
    loads = [0.0] * count
    for file in sorted(files, key=lambda f: -seconds.get(f, 1.0)):
        lightest = loads.index(min(loads))
        parts[lightest].append(file)
        loads[lightest] += seconds.get(file, 1.0)
    return parts


def scheduled(run, files: list[str], jobs: int) -> dict:
    """``run(file)`` (a (file, record) pair) of each file, longest first (`file_seconds`), at most ``jobs`` at once
    and their peaks (`tests/file_memory.json`, a median for an unmeasured file) within `memory_budget` (one alone
    may exceed it)."""
    peaks = json.loads((ROOT / "tests/file_memory.json").read_text())
    default = statistics.median(peaks.values()) if peaks else 2.0
    budget, seconds = memory_budget(), file_seconds()
    condition, held = threading.Condition(), [0.0]

    def one(file):
        peak = peaks.get(file, default)
        with condition:
            condition.wait_for(lambda: held[0] == 0 or held[0] + peak <= budget)
            held[0] += peak
        try:
            return run(file)
        finally:
            with condition:
                held[0] -= peak
                condition.notify_all()
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        return dict(pool.map(one, sorted(files, key=lambda f: -seconds.get(f, 1.0))))


def record(out: str, jobs: int, workers: int, part: str | None, files: list[str] | None):
    if git(ROOT, "status", "--porcelain", "--untracked-files=no"):
        sys.exit("dep_map record: needs a clean tree (the map is keyed by HEAD)")
    unsteered(("PYTEST_ADDOPTS", "PYTEST_PLUGINS"))
    status = git(ROOT, "status", "--porcelain")
    if part is not None:
        index, count = map(int, part.split("/"))
        files = weighted_parts(test_files(), count)[index - 1]
    sample = files is not None and part is None
    files = files or test_files()
    seed = os.environ.get("PYTHONHASHSEED", "")
    if not seed.isdigit():
        sys.exit("dep_map record: needs a fixed PYTHONHASHSEED (a boundary call's outcome digest pickles sets)")
    env = thread_env(workers)
    found = subcommand(ROOT, "collection", env=env)
    blobs: dict[str, bytes] = {}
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
            recorded_ = json.loads(out_part.read_text())
            blobs.update(pickle.loads(Path(f"{out_part}.calls").read_bytes()))
            items, plain = recorded_.pop("items"), plain_items(file, {**env, "DISK_CACHE_ROOT": str(work / "plain")})
            if items != plain:
                raise RuntimeError(f"recording {file}: its items {items} are not its plain collection's {plain}")
            return file, recorded_
        recorded = scheduled(run, files, jobs)
        again = written_or_seen(recorded)
        recorded |= dict(map(run, again))
    calls = verified_calls(recorded, blobs, seed)
    if git(ROOT, "status", "--porcelain") != status:
        sys.exit(f"dep_map record: the tests changed the tree, no map written:\n{git(ROOT, 'status', '--porcelain')}")
    head = {"commit": git(ROOT, "rev-parse", "HEAD").strip(), "environment": environment(workers), "collection": found,
            "hash_seed": seed, "files": recorded, "calls": calls}
    write_map(out, head | ({"part": part} if part else {}) | ({"sample": True} if sample else {}))
    failing = sorted(file for file, found_ in recorded.items() if found_["status"])
    print(f"collection pass {found['seconds']} s, import side effects: {found['flagged']}")
    print(f"recorded {len(recorded)} test files; not passing (always selected): {failing}; again alone: {again}")


def verified_calls(recorded: dict, blobs: dict[str, bytes], seed: str) -> dict:
    """Replay every replayable boundary call of the files' records in a fresh fork at this commit: one whose digest it
    does not reproduce becomes unreplayable in every record; key -> (base64 blob, seconds, peak GiB) of the others."""
    keys = {key for record in recorded.values() for key, derive in record.get("derives", {}).items()
            if derive["replayable"]}
    replayed = dep_map_derive.replay({key: (blobs[key], 0.0, 0.0) for key in keys}, cores(), memory_budget(),
                                     {"PYTHONHASHSEED": seed})
    for record in recorded.values():
        for key, derive in record.get("derives", {}).items():
            derive["replayable"] &= replayed.get(key, (dep_map_derive.UNKNOWN,))[0] == derive["outcome"]
    kept = {key for record in recorded.values() for key, derive in record.get("derives", {}).items()
            if derive["replayable"]}
    return {key: {"blob": base64.b64encode(blobs[key]).decode(), "seconds": replayed[key][1],
                  "peak": replayed[key][2]} for key in sorted(kept)}


def merge(maps: list[dict], root: Path = ROOT) -> dict:
    """The parts `record --part I/K` wrote, at one commit, into the whole map; refuses missing or mixed parts."""
    heads = {(m["commit"], m["environment"], m["hash_seed"], json.dumps(m["collection"]["flagged"], sort_keys=True))
             for m in maps}
    if len(heads) != 1:
        raise ValueError("the parts differ in commit, environment or the collection's import side effects")
    if sorted(m.get("part", "") for m in maps) != sorted(f"{i}/{len(maps)}" for i in range(1, len(maps) + 1)):
        raise ValueError(f"not the parts 1/K ... K/K of one recording: {[m.get('part') for m in maps]}")
    merged = {key: maps[0][key] for key in ("commit", "environment", "collection", "hash_seed")}
    merged["files"] = {file: found for m in maps for file, found in sorted(m["files"].items())}
    merged["calls"] = {key: call for m in maps for key, call in sorted(m["calls"].items())}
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
    commands.add_parser("resolve").add_argument("out")      # the probed names' `find_spec` answers, by `select`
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
    elif options.command == "resolve":
        resolutions(options.out)
    else:
        child(options.out, options.file, options.basetemp)


if __name__ == "__main__":
    main()
