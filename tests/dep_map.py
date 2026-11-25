"""`--dep-map OUT`: what each test file depends on, for `tools/test_select.py`'s map rule (`map_select`).

A context is a test file (its collection and its tests), a session- or package-scoped fixture (its setup and
teardown), or the session (the rest of the process; every test file uses it). Per context: the functions run (file and
qualified name, `sys.monitoring`, each code object once per context), the modules imported (statements and
`importlib`), the repository paths opened, written and `os.stat`-ed, the directories listed, the processes started
(`everything`, except `lake` / `lean`: `formal/`, and a `tests.disk_cache` build: its key's sources) and the broad
fixtures its tests use. The same per repository module import (`windows`: what its module-level state depends on).

Cross-file state: at each test file's end every repository `functools` cache and `cached_property` value is cleared,
and the repository modules' state (their globals; the containers, the classes they define and the instances with
attributes those hold) is reset to what imports, broad fixtures and the session left (each file sees import-time
state). What a module import or a broad fixture changes in another module's state, and a test file's change one level
deeper (not reset), is recorded in `taint` against the modules holding it. Spawns outside any test context (xdist
workers, the background prebuild) are not recorded: they reach tests only through `tests.disk_cache` entries, keyed on
their sources. Each process writes a part; the controller merges the parts into OUT.
"""
import builtins
import collections
import functools
import json
import os
import shutil
import subprocess
import sys
import types
import weakref
from pathlib import Path

import pytest

from tools import test_select

ROOT = Path(__file__).resolve().parent.parent
SESSION = "session"
LEAN = frozenset({"lake", "lean"})
SCHEDULING = frozenset({"tests/file_times.json", "tests/file_memory.json"})    # read by the session only to place files
SPAWNS = frozenset({"os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "pty.spawn"})
IMPORTER = "<frozen importlib._bootstrap_external>"     # the import system reading a module or writing its bytecode
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
RESET = 2     # parts this many levels below a module's globals are reset between files; one level further, compared
IMPORT_SYSTEM = frozenset({"__builtins__", "__loader__", "__spec__", "__path__"})     # module globals it maintains
SETS = (set, weakref.WeakSet)
SEQUENCES = (list, collections.deque)
STATELESS = (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, types.MethodType, type)
FIELDS = ("functions", "imports", "opened", "written", "probed", "listed", "trees", "everything", "uses")


def addoption(parser):
    parser.addoption("--dep-map", metavar="OUT", help="record each test file's dependencies into OUT (tests/dep_map.py)")


def configure(config, root=ROOT):
    """Start recording when ``--dep-map`` is given (first in `pytest_configure`, before it imports or reads more)."""
    out = config.getoption("dep_map")
    if out is not None:
        config.pluginmanager.register(Recorder(config, Path(out).resolve(), root), "dep map")


class Record:
    """What one context (or one module import) did."""

    def __init__(self):
        for field in FIELDS:
            setattr(self, field, set())

    def json(self) -> dict:
        found = {field: sorted(getattr(self, field)) for field in FIELDS if field != "functions"}
        found["functions"] = sorted(f"{file}:{name}" for file, name in self.functions)
        return {field: values for field, values in found.items() if values}


class Segment:
    """A stretch of execution on the stack: a context (``record``), or a module import (``window``)."""

    def __init__(self, name, record, role, writer=None, pending=()):
        self.name, self.record, self.kind, self.writer, self.pending = name, record, role, writer, dict(pending)
        self.nested = set()     # an outermost import's: the modules imported inside it


class Recorder:
    def __init__(self, config, out: Path, root: Path):
        self.config, self.out, self.root = config, out, root
        self.prefix = str(root) + os.sep
        self.files: dict[str, str | None] = {}
        self.own = self.file(__file__)
        self.tops = {path.stem if path.suffix == ".py" else path.name for path in root.iterdir()
                     if path.suffix == ".py" or (path / "__init__.py").exists()}
        self.records = collections.defaultdict(Record)
        self.windows = collections.defaultdict(Record)
        self.taint = collections.defaultdict(set)
        self.stack = [Segment(SESSION, self.records[SESSION], "session")]
        self.sinks = [self.stack[0].record]
        self.preloaded = sorted({file for module in list(sys.modules.values())
                                 if (file := self.file(getattr(module, "__file__", None)))})
        self.collected, self.executed, self.deselected = collections.Counter(), collections.Counter(), set()
        self.caches, self.properties = weakref.WeakSet(), []
        self.building = False
        self.state = State(self)
        self.controller = not hasattr(config, "workerinput")
        self.parts = out.with_name(out.name + ".parts")
        if self.controller:
            self.head = self.git("rev-parse", "HEAD").strip()
            if self.git("status", "--porcelain", "--untracked-files=no"):
                raise pytest.UsageError("--dep-map needs a clean tree: the map is keyed by the commit it measures")
            shutil.rmtree(self.parts, ignore_errors=True)
            self.parts.mkdir(parents=True)
        self.install()

    def git(self, *args) -> str:
        return subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True, text=True).stdout

    # -- where events go -------------------------------------------------------------------------------------------

    def file(self, path) -> str | None:
        """The repository-relative path of a code object's or module's file, or None."""
        if path is None:
            return None
        found = self.files.get(path, self)
        if found is self:
            found = self.files[path] = (path[len(self.prefix):].replace(os.sep, "/")
                                        if path.startswith(self.prefix) and "__pycache__" not in path else None)
        return found

    def path(self, path) -> str | None:
        """The repository-relative form of a path a test touches (relative to the working directory), or None."""
        if isinstance(path, int):
            return None
        full = os.path.abspath(os.fsdecode(os.fspath(path)))
        if full == str(self.root):
            return ""
        return self.file(full)

    def add(self, field, value):
        for record in self.sinks:
            getattr(record, field).add(value)

    def context(self) -> Segment:
        return next(segment for segment in reversed(self.stack) if segment.kind != "window")

    def reroute(self):
        """Events go to the innermost context and the module imports running inside it."""
        inner = self.context()
        self.sinks = [segment.record for segment in self.stack[self.stack.index(inner):]]

    # -- hooks into the interpreter -------------------------------------------------------------------------------

    def install(self):
        monitoring = sys.monitoring
        self.tool = next(tool for tool in (4, 3, 5) if monitoring.get_tool(tool) is None)
        monitoring.use_tool_id(self.tool, "dep map")
        events = monitoring.events
        for event in (events.PY_START, events.PY_RESUME, events.PY_THROW):
            monitoring.register_callback(self.tool, event, self.started)
        monitoring.set_events(self.tool, events.PY_START | events.PY_RESUME | events.PY_THROW)
        sys.addaudithook(self.audit)        # audit hooks stay; `uninstall` turns this one off
        self.active = True
        bootstrap = sys.modules["importlib._bootstrap"]
        self.patches = [(builtins, "__import__", self.import_statement(builtins.__import__)),
                        (bootstrap, "_gcd_import", self.import_module(bootstrap._gcd_import)),
                        (bootstrap, "_find_and_load", self.loading(bootstrap._find_and_load)),
                        (os, "stat", self.probing(os.stat)), (os, "lstat", self.probing(os.lstat)),
                        (functools, "lru_cache", self.caching(functools.lru_cache)),
                        (functools.cached_property, "__get__", self.property_get(functools.cached_property.__get__))]
        import multiprocessing.util
        self.patches.append((multiprocessing.util, "spawnv_passfds", self.spawning(multiprocessing.util.spawnv_passfds)))
        if "tests.disk_cache" in sys.modules:
            disk_cache = sys.modules["tests.disk_cache"]
            self.patches += [(disk_cache, "payload", self.reading_build(disk_cache.payload, disk_cache.default_sources)),
                             (disk_cache, "build_key", self.keying(disk_cache.build_key)),
                             (disk_cache, "default_sources", self.keying(disk_cache.default_sources))]
        self.originals = [(owner, name, getattr(owner, name)) for owner, name, _ in self.patches]
        for owner, name, patched in self.patches:
            setattr(owner, name, patched)

    def uninstall(self):
        self.active = False
        sys.monitoring.set_events(self.tool, 0)
        sys.monitoring.free_tool_id(self.tool)
        for owner, name, original in self.originals:
            setattr(owner, name, original)

    def started(self, code, offset, *thrown):
        file = self.file(code.co_filename)
        if file is not None and file != self.own:
            self.add("functions", (file, code.co_qualname))
        return None if thrown else sys.monitoring.DISABLE      # a throw cannot be disabled

    def touched(self, name, fromlist=()):
        top = name.partition(".")[0]
        if top in self.tops:
            self.add("imports", name)
            for item in fromlist or ():
                self.add("imports", f"{name}.{item}")
        else:
            self.add("imports", top)    # a repository module of that name would shadow it

    def import_statement(self, original):
        """`builtins.__import__`: every import statement, the modules it finds already loaded included."""
        resolve = sys.modules["importlib._bootstrap"]._resolve_name

        def wrapper(name, globals=None, locals=None, fromlist=(), level=0):
            module = original(name, globals, locals, fromlist, level)
            if self.active:
                self.touched(resolve(name, (globals or {}).get("__package__") or "", level) if level else name,
                             fromlist)
            return module
        return wrapper

    def import_module(self, original):
        """`importlib.import_module`'s import."""
        resolve = sys.modules["importlib._bootstrap"]._resolve_name

        def wrapper(name, package=None, level=0):
            module = original(name, package, level)
            if self.active:
                self.touched(resolve(name, package, level) if level else name)
            return module
        return wrapper

    def loading(self, original):
        """`importlib._bootstrap._find_and_load`: a repository module's first import is a window."""
        def find_and_load(name, import_):
            if not self.active or name.partition(".")[0] not in self.tops:
                return original(name, import_)
            self.push(Segment(name, Record(), "window", writer=f"import {name}"))
            try:
                return original(name, import_)
            finally:
                window = self.pop()
                if (file := self.file(getattr(sys.modules.get(name), "__file__", None))) is not None:
                    merge_record(self.windows[file], window.record)
        return find_and_load

    def probing(self, original):
        def stat(path, *args, **kwargs):
            if self.active and self.context().kind != "session" and (file := self.path(path)) is not None:
                self.add("probed", file)
            return original(path, *args, **kwargs)
        return stat

    def caching(self, original):
        """`functools.lru_cache` (and so `functools.cache`) registering the repository's caches, cleared between files."""
        def lru_cache(maxsize=128, typed=False):
            if callable(maxsize) and isinstance(typed, bool):      # used bare, as `@lru_cache`
                return self.registered(original(maxsize, typed))
            decorate = original(maxsize, typed)
            return lambda function: self.registered(decorate(function))
        return lru_cache

    def registered(self, wrapper):
        if self.code_file(wrapper.__wrapped__) is not None:
            self.caches.add(wrapper)
        return wrapper

    def code_file(self, function) -> str | None:
        return self.file(getattr(getattr(function, "__code__", None), "co_filename", None))

    def property_get(self, original):
        def get(prop, instance, owner=None):
            value = original(prop, instance, owner)
            if instance is not None and self.code_file(prop.func) is not None:
                self.properties.append((instance, prop.attrname))
            return value
        return get

    def spawning(self, original):
        def spawn(*args, **kwargs):
            self.spawned("multiprocessing spawn")
            return original(*args, **kwargs)
        return spawn

    def reading_build(self, original, sources_of):
        """`tests.disk_cache.payload`: its reader depends on the entry's key sources (the cache's own contract)."""
        def payload(name, builder, args=(), sources=None):
            sources = None if sources is None else list(sources)
            for source in sources_of() if sources is None else sources:
                if (file := self.path(source)) is not None:
                    self.add("opened", file)
            self.building = sys.modules["tests.disk_cache"].ROOT is not None    # else it builds in this process
            try:
                return original(name, builder, args, sources)
            finally:
                self.building = False
        return payload

    def keying(self, original):
        """A disk-cache key computed by the session reads sources without depending on them."""
        def key(*args, **kwargs):
            outer, self.active = self.active, self.active and self.context().kind != "session"
            try:
                return original(*args, **kwargs)
            finally:
                self.active = outer
        return key

    def audit(self, event, args):
        if not self.active:
            return
        if event == "open":
            path, mode, flags = args
            if path is None or sys._getframe(1).f_code.co_filename == IMPORTER:
                return
            if (file := self.path(path)) is None or (file in SCHEDULING and self.context().kind == "session"):
                return
            if file == ".git" or file.startswith(".git/"):
                self.add("everything", "reads git metadata")
            write = any(c in mode for c in "wax+") if mode else bool(flags & WRITE_FLAGS)
            self.add("written" if write else "opened", file)
        elif event in ("os.listdir", "os.scandir"):
            if self.context().kind != "session" and (file := self.path("." if args[0] is None else args[0])) is not None:
                self.add("listed", file)
        elif event == "subprocess.Popen":
            executable, command = args[0], args[1]
            program = executable or (command if isinstance(command, (str, bytes, os.PathLike)) else command[0])
            name = Path(os.fsdecode(program)).name.removesuffix(".exe")
            if name in LEAN and not self.building and self.context().kind != "session":
                self.add("trees", "formal/")
            else:
                self.spawned(f"starts {name}")
        elif event in SPAWNS and sys._getframe(1).f_code.co_filename != subprocess.__file__:
            self.spawned(event)

    def spawned(self, what):
        """A process whose execution is not recorded: the context depends on everything."""
        if not self.building and self.context().kind != "session":
            self.add("everything", what)

    # -- contexts and state --------------------------------------------------------------------------------------------

    def push(self, segment):
        outer = [s for s in self.stack if s.kind == "window"]
        if segment.kind == "window" and outer:
            pass                                        # its changes settle with the outermost import's
        elif segment.kind != "file" and any(s.kind == "file" for s in self.stack):
            segment.pending = {key: self.state.now(key) for key in self.state.changed()}   # the enclosing file's
        elif segment.kind == "file" and self.stack[-1].kind == "session":
            self.state.accept()                         # the session's writes: every file uses the session
        self.stack.append(segment)
        self.reroute()
        sys.monitoring.restart_events()

    def pop(self) -> Segment:
        segment = self.stack.pop()
        outer = next((s for s in self.stack if s.kind == "window"), None)
        if segment.kind == "file":
            self.clear_caches()
            self.taint_holders(self.state.restore(), segment.name)
        elif outer is not None and segment.kind == "window":
            outer.nested.add(segment.writer)
        else:
            writers = {s.writer for s in [*self.stack, segment] if s.writer} | segment.nested
            file = next((s.name for s in reversed(self.stack) if s.kind == "file"), None)
            references = {}     # the file's pending writes stay to reset where they can be told apart
            for key, holders in self.state.changed().items():
                then = segment.pending.get(key)
                if then is not None and self.state.same(key, then):
                    references[key] = self.state.parts[key][4]
                    continue
                if then is not None and (merged := self.state.merged(key, then)) is not None:
                    references[key] = merged
                for writer in writers | ({file} if then is not None and key not in references else set()):
                    self.taint_holders(holders, writer)
            self.state.accept(references)
        self.reroute()
        if self.stack[-1].kind == "window":
            sys.monitoring.restart_events()     # what the inner import ran, the outer one ran too
        return segment

    def taint_holders(self, holders, writer):
        for holder in holders:
            self.taint[holder].add(writer)

    def clear_caches(self):
        for cache in list(self.caches):
            cache.cache_clear()
        for instance, name in self.properties:
            vars(instance).pop(name, None)
        self.properties.clear()
        if "tests.cached" in sys.modules:
            sys.modules["tests.cached"].clear()

    def enter_file(self, file):
        if self.stack[-1].name != file:
            self.push(Segment(file, self.records[file], "file"))

    def leave_file(self):
        if self.stack[-1].kind == "file":
            self.pop()

    # -- pytest ------------------------------------------------------------------------------------------------------

    @pytest.hookimpl(wrapper=True)
    def pytest_make_collect_report(self, collector):
        file = self.file(str(getattr(collector, "path", "")))
        if not isinstance(collector, (pytest.Module, pytest.Class)) or file is None:
            return (yield)
        self.enter_file(file)
        try:
            return (yield)
        finally:
            self.leave_file()

    def pytest_deselected(self, items):
        self.deselected.update(item.nodeid.split("::", 1)[0] for item in items)

    @pytest.hookimpl(trylast=True)
    def pytest_collection_finish(self, session):
        self.collected.update(item.nodeid.split("::", 1)[0] for item in session.items)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item, nextitem):
        file = item.nodeid.split("::", 1)[0]
        self.enter_file(file)
        record = self.records[file]
        record.uses.add(SESSION)
        for name in item.fixturenames:
            definitions = item._fixtureinfo.name2fixturedefs.get(name)
            if definitions and definitions[-1].scope in ("session", "package"):
                record.uses.add(fixture_context(definitions[-1]))
        if item.get_closest_marker("lean"):
            record.trees.add("formal/")
        try:
            return (yield)
        finally:
            self.executed[file] += 1
            if nextitem is None or nextitem.nodeid.split("::", 1)[0] != file:
                self.leave_file()

    @pytest.hookimpl(wrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        if fixturedef.scope not in ("session", "package"):
            return (yield)
        name = fixture_context(fixturedef)
        self.push(Segment(name, self.records[name], "fixture", writer=name))
        try:
            return (yield)
        finally:
            self.pop()
            fixturedef.addfinalizer(lambda: self.push(Segment(name, self.records[name], "fixture", writer=name)))

    def pytest_fixture_post_finalizer(self, fixturedef, request):
        if self.stack[-1].name == fixture_context(fixturedef) and fixturedef.scope in ("session", "package"):
            self.pop()

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session):
        self.uninstall()
        complete = sorted(file for file, count in self.executed.items()
                          if count == self.collected[file] and file not in self.deselected)
        part = {"contexts": {name: record.json() for name, record in self.records.items()},
                "windows": {file: record.json() for file, record in self.windows.items()},
                "taint": {holder: sorted(writers) for holder, writers in self.taint.items()},
                "preloaded": self.preloaded, "complete": complete}
        name = self.config.workerinput["workerid"] if not self.controller else "controller"
        (self.parts / f"{name}.json").write_text(json.dumps(part))
        if self.controller:
            parts = [json.loads(path.read_text()) for path in sorted(self.parts.glob("*.json"))]
            head = {"commit": self.head, "environment": test_select.environment(),
                    "replicas": self.config.getoption("replicas", "full")}
            self.out.write_text(json.dumps(test_select.merge([head | part for part in parts])))
            shutil.rmtree(self.parts)


def fixture_context(fixturedef) -> str:
    return f"fixture {fixturedef.baseid}::{fixturedef.argname}"


def merge_record(into: Record, other: Record):
    for field in FIELDS:
        getattr(into, field).update(getattr(other, field))


class State:
    """The repository modules' state: their globals and what those hold (containers, the classes a module defines,
    instances with attributes), compared by contents and reset between files; one level further by signature only."""

    def __init__(self, recorder):
        self.recorder = recorder
        self.accept()

    def walk(self) -> dict[int, list]:
        """id -> [object, kind, holder files, depth] of every part of the state, to one level past `RESET`."""
        found, level = {}, []
        for module in list(sys.modules.values()):
            file = self.recorder.file(getattr(module, "__file__", None))
            if file is not None:
                found[id(module)] = entry = [module, "attrs", {file}, 0]
                level.append(entry)
        for depth in range(1, RESET + 2):
            below, level = level, []
            for value, part, holders, _ in below:
                module = value.__name__ if depth == 1 else None
                items = (item for name, item in vars(value).items() if name not in IMPORT_SYSTEM) if depth == 1 \
                    else values_of(value, part)
                for item in items:
                    inner = kind(item)
                    if inner is not None and (inner != "class" or module is not None and item.__module__ == module):
                        entry = found.get(id(item))
                        if entry is None:
                            found[id(item)] = entry = [item, inner, set(), depth]
                            level.append(entry)
                        entry[2].update(holders)
        return found

    def accept(self, references=None):
        """Take the current state as the reference, except the parts ``references`` gives one for."""
        references = references or {}
        self.parts = {key: (*entry, references[key] if key in references else now(*entry))
                      for key, entry in self.walk().items()}

    def merged(self, key, then) -> dict | None:
        """The reference with the changes since ``then`` applied (entries or attributes), or None for a part whose
        changes cannot be told apart (a sequence, a set, a part compared by signature)."""
        value, part, _, depth, kept = self.parts[key]
        if depth > RESET or part not in ("map", "attrs", "class"):
            return None
        current, found = copy(value, part), dict(kept)
        for name in then.keys() - current.keys():
            found.pop(name, None)
        for name, item in current.items():
            if then.get(name, found) is not item:
                found[name] = item
        return found

    def now(self, key):
        return now(*self.parts[key][:4])

    def same(self, key, kept) -> bool:
        value, part, _, depth, _ = self.parts[key]
        return same(kept, value, part) if depth <= RESET else kept == signature(value, part)

    def changed(self) -> dict[int, set]:
        """The holders of each part that differs from the reference (a new part is its holder's change)."""
        return {key: entry[2] for key, entry in self.parts.items() if not self.same(key, entry[4])}

    def restore(self) -> set[str]:
        """Reset the changed parts of every module whose change can be reset whole (none one level deep, none
        refusing); the modules whose change stays."""
        changed = self.changed()
        kept = set().union(*(holders for key, holders in changed.items() if self.parts[key][3] > RESET))
        for key, holders in changed.items():
            value, part, _, depth, contents = self.parts[key]
            if not holders & kept and not reset(value, part, contents):
                kept |= holders
        self.accept()
        return kept


@functools.cache
def kind_of(cls) -> str | None:
    """How a type's instances hold state: "map", "seq", "set", "attrs" (an instance's attributes), "class", or None."""
    if issubclass(cls, (dict, weakref.WeakValueDictionary)):
        return "map"
    if issubclass(cls, SEQUENCES):
        return "seq"
    if issubclass(cls, SETS):
        return "set"
    if issubclass(cls, type):
        return "class"
    return "attrs" if not issubclass(cls, STATELESS) and cls.__dictoffset__ != 0 else None


def kind(value) -> str | None:
    return kind_of(type(value))


def now(value, part, holders, depth):
    """What a part holds: its contents (to compare and reset), or one level deep its signature (to compare)."""
    return copy(value, part) if depth <= RESET else signature(value, part)


def values_of(value, part):
    if part == "map":
        return list(value.values())
    if part in ("seq", "set"):
        return list(value)
    return list(vars(value).values())


def copy(value, part):
    if part == "map":
        return dict(value.items())
    if part == "seq":
        return list(value)
    if part == "set":
        return set(value)
    return attributes(value)


def attributes(value) -> dict:
    """An object's attributes without the modules bound in them (a submodule's binding is the import system's)."""
    return {key: item for key, item in vars(value).items() if type(item) is not types.ModuleType}


def same(kept, value, part) -> bool:
    if part == "seq":
        return len(kept) == len(value) and all(a is b for a, b in zip(kept, value))
    if part == "set":
        return kept == set(value)
    now = value if part == "map" else attributes(value)
    return len(kept) == len(now) and all(now.get(key, same) is item for key, item in kept.items())


def signature(value, part) -> tuple:
    items = values_of(value, part)
    return len(items), hash(tuple(map(id, items))), hash(tuple(value)) if part == "map" else 0


def reset(value, part, kept) -> bool:
    """Put ``kept`` back into ``value``, keeping the modules bound since (the import system's); False when it refuses."""
    try:
        if part in ("map", "seq", "set"):
            value.clear()
            if part == "seq":
                value.extend(kept)
            else:
                value.update(kept)
        elif isinstance(value, (type, types.ModuleType)):
            for key, item in list(vars(value).items()):
                if key not in kept and not isinstance(item, types.ModuleType):
                    delattr(value, key)
            for key, item in kept.items():
                if vars(value).get(key, kept) is not item:
                    setattr(value, key, item)
        else:
            attrs = vars(value)
            for key in [key for key, item in attrs.items() if key not in kept and not isinstance(item, types.ModuleType)]:
                del attrs[key]
            attrs.update(kept)
    except (TypeError, AttributeError):
        return False
    return True
