"""Map mode (`-p tests.map_mode`, with ``TE_COVERAGE_MAP=<dir>``): each scheduling unit's dependencies for the coverage
map (`tools/premerge.py`), written per worker to ``<dir>/<worker>.json`` at the session's end.

Invariant: a unit records a superset of what it would with every cache off. A derive entry carries its own
lines and stamped reads, including earlier cache fills it hit. A hit contributes that union just like a miss.

- Executed files: a fresh sysmon session per unit, non-function fixture setup (its users get its files), derive
  miss and one for everything else (imports, collection). A sysmon session records a line on its first hit
  only, so one session per unit records every line the unit runs (a context switch inside one session would not:
  coverage warns ``no-sysmon-context``).
- Reads: every repository file or directory the unit's process and its Python children read (`tests.read_stamp`'s
  record, including the stamps of the `tests.disk_cache` entries it used); reads outside any unit go to the innermost
  repository module on the stack, the module doing them.
- Import lines: the lines run outside any unit, and the module-level lines a unit ran (a lazy import).
- Forks: a unit or fixture whose process forked is marked ``*`` (coverage loses a forked child's lines and reads).
- Imports: every module of `tensor_engine` is imported first, so its module-level code runs outside every unit.
- Reset mutable globals: before each unit every engine and test module's namespace (the run's machinery aside)
  is put back as it was after collection (names bound or
  rebound since, e.g. a lazy ``global``, and the members of its top-level dicts, lists, sets and weak dictionaries,
  e.g. a memo). `functools` caches are kept (they intern: code compares their results by
  identity), so a unit or fixture that hit a cache also records what every unit or fixture filling it on that worker
  executed (a cache filled at import: its lines are import lines). Not reset (assumed not to carry results between
  units): state nested inside those containers or held in attributes of other objects (a class attribute, an
  instance)."""
import ast
import functools
import gc
import importlib
import json
import os
import pkgutil
import sys
import tempfile
import weakref
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import coverage
import pytest

from tests import derive_cache, disk_cache, read_stamp, schedule

DIR = Path(os.environ["TE_COVERAGE_MAP"]) if "TE_COVERAGE_MAP" in os.environ else None
OWN = ("tensor_engine", "tests", "tools", "experiments")
ROOT = str(read_stamp.REPO) + os.sep
SELF = ("tests/map_mode.py", "tests/read_stamp.py")     # the recorders: never a reader
FORKED = "*"


@dataclass
class _Record:
    lines: dict[str, int] = field(default_factory=dict)    # bit n = line n; compact unions across many caches
    reads: dict[str, str] = field(default_factory=dict)    # path -> digest at read; "" if inconsistent

    def executed(self, name, bits):
        self.lines[name] = self.lines.get(name, 0) | bits

    def read(self, name, digest):
        self.reads[name] = digest if self.reads.get(name, digest) == digest else ""

    def stamp(self):
        return {"files": self.reads, "versions": {}}     # one run: interpreter and packages fixed

    def merge(self, other):
        for name, lines in other.lines.items():
            self.executed(name, lines)
        for name, digest in other.reads.items():
            self.read(name, digest)


@dataclass
class _Bucket:
    name: str
    session: coverage.Coverage
    before: dict
    record: _Record = field(default_factory=_Record)
    trace: object = None

    def start(self):
        before = sys.gettrace()
        self.session.start()
        self.trace = sys.gettrace() if sys.gettrace() is not before else None


_stack: list[_Bucket] = []
_files: dict[str, set[str]] = {}        # "unit:<unit>" / "fixture:<id>": executed and read paths
_users: dict[str, set[str]] = {}        # fixture id: the units using it
_import_lines: dict[str, set[int]] = {}
_import_reads: dict[str, set[str]] = {}     # reader module: what it read outside any unit
_fillers = weakref.WeakKeyDictionary()     # functools wrapper -> union of earlier filling buckets
_owner = None
_namespaces: dict[str, tuple[dict, dict]] = {}  # engine module: (its namespace, copies of its containers) after import
CONTAINERS = (dict, list, set, weakref.WeakKeyDictionary, weakref.WeakValueDictionary)
# the run's own machinery among the test helpers: never reset
MACHINERY = {f"tests.{name}" for name in ("map_mode", "read_stamp", "disk_cache", "derive_cache", "cached", "conftest",
                                           "schedule", "verdicts", "child_process")}


def _relative(path: str) -> str | None:
    return path[len(ROOT):].replace(os.sep, "/") if path.startswith(ROOT) else None


def _reader() -> str | None:
    """The innermost repository module on the stack (the reads' attribution outside a unit); None for the import
    system's or pytest's assertion rewriter's own reads of a module (the import graph covers those)."""
    frame = sys._getframe(1)
    while frame is not None:
        code = frame.f_code.co_filename
        if code.startswith("<frozen importlib") or "_pytest/assertion/rewrite" in code.replace(os.sep, "/"):
            return None
        name = _relative(os.path.abspath(code))
        if name and name.split("/", 1)[0] in OWN and name not in SELF:
            return name
        frame = frame.f_back
    return "<none>"


def _note(paths) -> None:
    names = {name for path in paths if (name := _relative(str(path)))}
    if not names:
        return
    if _stack and _stack[-1].name != "import":
        for name in names:
            try:
                digest = read_stamp._digest(read_stamp.REPO / name)
            except OSError:
                digest = ""
            _stack[-1].record.read(name, digest)
    elif (reader := _reader()) is not None:
        _import_reads.setdefault(reader, set()).update(names)


class _Tee(set):
    """`read_stamp`'s record, also attributed to what runs now."""

    def add(self, path):
        _note([path])
        super().add(path)

    def update(self, *paths):
        for part in paths:
            part = list(part)
            _note(part)
            super().update(part)


def _forks(event, args) -> None:
    if event == "os.fork" and _stack and _stack[-1].name != "import":
        _stack[-1].record.read(FORKED, "")


def _bits(lines):
    bits = 0
    for line in lines:
        bits |= 1 << line
    return bits


@functools.cache
def _module_level(name: str) -> int:
    """The lines of a repository file outside every function body (they run only at import)."""
    try:
        tree = ast.parse(Path(ROOT, name).read_bytes())
    except (OSError, SyntaxError, ValueError):
        return 0
    lines = set(range(1, max((getattr(n, "end_lineno", 0) or 0 for n in ast.walk(tree)), default=0) + 1))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            body = node.body if isinstance(node.body, list) else [node.body]
            lines -= set(range(body[0].lineno, node.end_lineno + 1))
    return _bits(lines)


def _session() -> coverage.Coverage:
    return coverage.Coverage(data_file=None, config_file=False, include=[f"{ROOT}{top}{os.sep}*" for top in OWN])


def _watch(wrapper):
    """Keep sight of caches across gc.freeze, and count hits and misses even across cache_clear."""
    module = getattr(wrapper, "__module__", "")
    if module.split(".", 1)[0] not in OWN or module in MACHINERY and module != "tests.cached":
        return
    if wrapper in _fillers:
        return
    totals = [0, 0]
    _fillers[wrapper] = totals, _Record()
    ref = weakref.ref(wrapper)

    def clear():
        cache = ref()
        info = cache.cache_info()
        totals[0] += info.hits
        totals[1] += info.misses
        type(cache).cache_clear(cache)
    wrapper.cache_clear = clear


def _watch_caches():
    frozen = gc.get_freeze_count()
    if frozen:
        gc.unfreeze()
    try:
        for item in gc.get_objects():
            if type(item) is functools._lru_cache_wrapper:
                _watch(item)
    finally:
        if frozen:
            gc.freeze()
    # Both cache and lru_cache finish each new wrapper here, even through already imported aliases.
    original = functools.update_wrapper

    @functools.wraps(original)
    def updated(*args, **kwargs):
        wrapper = original(*args, **kwargs)
        if type(wrapper) is functools._lru_cache_wrapper:
            _watch(wrapper)
        return wrapper
    functools.update_wrapper = updated


def _tally():
    # Keep pre-existing wrappers alive until we have counted hits (even if their last owner lets go).
    return {cache: (hits + info.hits, misses + info.misses)
            for cache, ((hits, misses), _) in _fillers.items() for info in [cache.cache_info()]}


def _pause(bucket, final=False):
    """Close over previous fills before publishing this bucket (also its prefix before a nested capture)."""
    bucket.session.stop()
    if bucket.name == "import" and not final:
        return
    data = bucket.session.get_data()
    record = bucket.record
    for path in data.measured_files():
        if (name := _relative(path)) is not None:
            record.executed(name, _bits(data.lines(path) or ()))
    if bucket.name == "import":
        return
    if journal := os.environ.get(read_stamp.JOURNAL):
        path = Path(journal)
        if path.stat().st_size:
            _note(read_stamp.journal(path)["files"])
    filled = []
    for cache, (hits, misses) in _tally().items():
        old_hits, old_misses = bucket.before.get(cache, (0, 0))
        _, history = _fillers[cache]
        if hits > old_hits:
            record.merge(history)
        if misses > old_misses:
            filled.append(history)
    for history in filled:
        history.merge(record)


def _push(name: str) -> None:
    if _stack:
        _pause(_stack[-1])
    _stack.append(_Bucket(name, _session(), {} if name == "import" else _tally()))
    _stack[-1].start()


def _pop() -> None:
    _pause(_stack[-1], final=True)
    bucket = _stack.pop()
    record = bucket.record
    if bucket.name == "derive":
        _stack[-1].record.merge(record)
    else:
        importing = bucket.name == "import"
        if not importing:
            files = _files.setdefault(bucket.name, set())
            files.update(record.lines)
            files.update(record.reads)
        for name, lines in record.lines.items():
            ran = lines if importing else lines & _module_level(name)
            while ran:
                line = ran.bit_length() - 1
                _import_lines.setdefault(name, set()).add(line)
                ran ^= 1 << line
    if _stack:
        _stack[-1].start()


def observing(tool):
    return _stack and tool == sys.monitoring.COVERAGE_ID and sys.monitoring.get_tool(tool) == "coverage.py"


def tracing():
    """Coverage's trace function on Python without sysmon."""
    return _stack and _stack[-1].trace is not None and sys.gettrace() is _stack[-1].trace


def active():
    return (_owner == os.getpid() and _stack and _stack[-1].name != "import" and isinstance(read_stamp._files, _Tee)
            and coverage.Coverage.current() is _stack[-1].session)


@contextmanager
def capture():
    _push("derive")
    try:
        yield _stack[-1].record
    finally:
        _pop()


def valid(record):
    if not active() or not isinstance(record, _Record) or not record.lines or "" in record.reads.values():
        return False
    try:
        return read_stamp.holds(read_stamp.REPO, record.stamp())
    except OSError:
        return False


def replay(record):
    _stack[-1].record.merge(record)
    read_stamp.merge(read_stamp.REPO, record.stamp())


def _snapshot() -> None:
    for name, module in list(sys.modules.items()):
        if name.split(".", 1)[0] in ("tensor_engine", "tests") and name not in MACHINERY:
            space = vars(module)
            _namespaces[name] = (dict(space), {key: type(value)(value) for key, value in space.items()
                                               if type(value) in CONTAINERS})


def _same(container, copy) -> bool:
    """Whether a container still holds its copy's members (by identity)."""
    if isinstance(copy, Mapping):
        return len(container) == len(copy) and all(key in container and container[key] is value
                                                   for key, value in copy.items())
    return len(container) == len(copy) and all(a is b for a, b in zip(container, copy)) if isinstance(copy, list) \
        else {id(member) for member in container} == {id(member) for member in copy}


def _reset() -> None:
    """Each module's namespace as `_snapshot` took it."""
    for name, (space, contents) in _namespaces.items():
        if (module := sys.modules.get(name)) is None:
            continue
        current = vars(module)
        for key in current.keys() - space.keys():
            del current[key]
        for key, value in space.items():
            if current.get(key) is not value:
                current[key] = value
        for key, copy in contents.items():
            if not _same(space[key], copy):
                space[key].clear()
                if isinstance(copy, list):
                    space[key].extend(copy)
                else:
                    space[key].update(copy)


def pytest_configure(config):
    if DIR is None:
        raise pytest.UsageError("tests.map_mode needs TE_COVERAGE_MAP (the directory its records go to)")
    if config.pluginmanager.hasplugin("_cov"):
        raise pytest.UsageError("tests.map_mode runs its own coverage sessions: drop the --cov options")
    os.environ["COVERAGE_CORE"] = "sysmon"
    sys.addaudithook(_forks)
    read_stamp.install()        # (the suite's conftest installs it first; a run without it records reads from here)
    read_stamp._files = _Tee(read_stamp._files)
    global _owner
    _owner = os.getpid()
    _watch_caches()
    derive_cache.recorder = sys.modules[__name__]
    site = Path(tempfile.mkdtemp())     # Python children journal their reads (`disk_cache.SITECUSTOMIZE`)
    (site / "sitecustomize.py").write_text(disk_cache.SITECUSTOMIZE)
    os.environ["PYTHONPATH"] = os.pathsep.join([str(site), str(read_stamp.REPO),
                                                *filter(None, [os.environ.get("PYTHONPATH")])])
    _push("import")
    import tensor_engine
    for module in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine."):
        importlib.import_module(module.name)


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(fixturedef, request):
    if fixturedef.scope == "function":
        return (yield)
    _push(f"fixture:{fixturedef.argname}@{fixturedef.baseid}")
    try:
        return (yield)
    finally:
        _pop()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    unit = schedule.unit_of(item.nodeid)
    if not _namespaces:
        _snapshot()     # after collection: what the test modules set up at import is kept
    if _stack[-1].name != f"unit:{unit}":
        _push(f"unit:{unit}")
    journal = Path(tempfile.mkstemp(suffix=".reads")[1])
    os.environ[read_stamp.JOURNAL] = str(journal)
    try:
        return (yield)
    finally:
        del os.environ[read_stamp.JOURNAL]
        if journal.stat().st_size:
            _note(read_stamp.journal(journal)["files"])
        journal.unlink()
        if nextitem is None or schedule.unit_of(nextitem.nodeid) != unit:
            _pop()
            _reset()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown(item):
    """The wider fixtures the test used, those `getfixturevalue` asked for included (before teardown drops them)."""
    request = getattr(item, "_request", None)
    for fixture in request._fixture_defs.values() if request else ():
        if fixture.scope != "function":
            _users.setdefault(f"{fixture.argname}@{fixture.baseid}", set()).add(schedule.unit_of(item.nodeid))


def pytest_sessionfinish(session):
    while _stack:
        _pop()
    derive_cache.recorder = None
    worker = os.environ.get("PYTEST_XDIST_WORKER", "controller")
    DIR.mkdir(parents=True, exist_ok=True)

    def listed(kind):
        return {key.split(":", 1)[1]: sorted(files) for key, files in _files.items() if key.startswith(kind)}
    data = {"units": listed("unit:"), "fixtures": listed("fixture:"),
            "users": {fixture: sorted(units) for fixture, units in _users.items()},
            "import_lines": {name: sorted(lines) for name, lines in _import_lines.items()},
            "import_reads": {module: sorted(reads) for module, reads in _import_reads.items()}}
    (DIR / f"{worker}.json").write_text(json.dumps(data), encoding="utf-8")
