"""Map mode (`-p tests.map_mode`, with ``TE_COVERAGE_MAP=<dir>``): each scheduling unit's dependencies for the coverage
map (`tools/premerge.py`), appended per worker process to ``<dir>/<worker>-<pid>.jsonl`` as each unit or wider fixture
finishes: one line each with its dependencies, the caches it hit and filled, its place in the run's order and its
fixtures (the sharing below is `premerge.shared`'s), before it what the record lacks of the code and reads outside
every unit. A crashed worker keeps the units it finished; a replacement or resumed worker adds its own file. Recording
starts when the plugin is imported (`-p` plugins load before the conftests), so the conftests' imports are
recorded too.

- Executed code: the repository code objects that start, resume or are thrown into (`sys.monitoring`) per unit, per
  setup of a non-function-scoped fixture (its users get its code) and outside both (imports, collection), each keyed
  ``file::co_qualname`` when the file at the run's commit has that scope around its first line (`premerge.scopes`),
  else by its whole file. An event is disabled after its first hit and every bucket switch re-enables them all, so
  each bucket records every code object it runs. Code run by an import inside a unit or fixture (a repository
  module's top-level code on the stack; its start re-enables the events) is import code too: it may compute a
  module value later units read without running it.
- Reads: every repository file or directory the unit's process and its Python children read (`tests.read_stamp`'s
  record, including the stamps of the `tests.disk_cache` entries it used; a child's imported modules count as whole
  files); a fixture's setup journals its children into its own record; `linecache` is emptied per bucket, so each
  source read is recorded by its reader. Reads outside any unit go to the innermost repository module on the stack
  that is not the run's machinery (`premerge.FULL`: it relays for its caller), the module doing them; a child started
  outside any unit, to the module starting it; the machinery's own (the scheduler's tables) are not recorded.
- Forks: a unit or fixture whose process forked is marked ``*`` (its child's code and reads are lost). Own rows
  are read serially (`validate._forks_fitting` is 1: the same rows), so no conformance run forks.
- Fixtures: a wider fixture's setup is its users' too; the users of one whose value can hold state (not an atom, nor an
  object bound at a module's top level, which the reset below covers) share their dependencies: one may compute lazily
  what another reads.
  Installed packages' fixtures (pytest's config, its temporary-path factory) are assumed to carry no unit's results.
- Imports: every module of `tensor_engine` is imported first, so its module-level code runs outside every unit.
- No sharing between units, so each unit runs, and records, what it computes: before each unit every `tensor_engine`
  and test module's namespace (the run's machinery aside) is put back as it was after collection (names bound or
  rebound since, e.g. a lazy ``global``, and the members of its top-level dicts, lists, sets and weak dictionaries,
  e.g. a memo), and every `functools.cached_property` filled since is emptied; `tests.derive_cache` is off.
  `functools` caches are kept (they intern: code compares their results by identity): each miss of a repository one
  (`functools.lru_cache` is `_making`: `tests.cached`'s and `tests.disk_cache`'s in-process entries among them) in a
  unit or fixture is a fill, recorded as a bucket of its own (and its enclosing bucket's), and a unit or fixture that
  hit a cache depends on that worker's fills of it that opened before it closed, and, when a fill's value can hold
  state (a memo on it), on every earlier unit or fixture that touched it (a miss at import: import code). A
  count that fell since the last tally (a ``cache_clear``; counts are taken around `cached.clear` too) is a hit.
  Assumed: an entry's value is its function's computation on the key as the cache compares it (no argument state the
  comparison ignores is read), so it depends on no other code of its filler. Assumed to carry no result between units
  (each unit executes what it would run first on a worker): hand-written memos in attributes of objects
  (``self._memo``), state nested deeper than those containers, and the later state of modules a unit imports lazily;
  a unit that hits a cache and then clears it does not end with the cache's hit count where it found it (that hides
  the hit). A repository cache made before recording started (its fills unseen) is refused (`_untracked`)."""
import ast
import functools
import gc
import importlib
import json
import linecache
import numbers
import os
import pkgutil
import sys
import sysconfig
import tempfile
import threading
import weakref
from collections.abc import Mapping
from pathlib import Path, PurePath
from types import CodeType

import pytest

from tests import cached, derive_cache, disk_cache, read_stamp, schedule
from tools import premerge

DIR = Path(os.environ["TE_COVERAGE_MAP"]) if "TE_COVERAGE_MAP" in os.environ else None
OWN = ("tensor_engine", "tests", "tools", "experiments")
ROOT = str(read_stamp.REPO) + os.sep
FORKED = "*"
TOOL = sys.monitoring.COVERAGE_ID
LIBRARY = tuple({os.path.realpath(sysconfig.get_paths()[k]) for k in ("stdlib", "platstdlib", "purelib", "platlib")})
SPAWNS = frozenset({"subprocess.Popen", "os.posix_spawn", "os.exec"})
Code = tuple[str, str, int]     # a code object's file, ``co_qualname`` and first line (never ``id``: an audit event)
_stack: list[tuple[str, set[Code]]] = []        # (bucket, the code it ran): the innermost records
_codes: set[Code] = set()               # the innermost bucket's code
_watching = False                       # whether the innermost bucket is a unit's or a fixture's
_lazy: set[Code] = set()                # code run by an import inside a unit or fixture: import code too
_files: dict[str, set[str]] = {}        # "unit:<unit>" / "fixture:<id>": dependencies (`premerge.dependency`)
_used: set[str] = set()                 # the wider fixtures the running unit used
_import_code: set[str] = set()
_import_reads: dict[str, set[str]] = {}     # reader module: what it read outside any unit
_sent: dict[str, set] = {"import_code": set(), "import_reads": set(), "caches": set()}    # what the record holds
_spawners: set[str] = set()             # the modules starting a child during collection ("<none>": no module)
_journals: list[tuple[str | None, Path]] = []      # (the variable before, the journal) per open journal
_collecting = False                     # whether the collection's journal is open
_counts: list[dict[int, tuple[int, int]]] = []    # per open bucket: the caches' counts when it opened (or last checked)
_opened: list[int] = []                 # per open bucket: its place in the run's order (`_clock`)
_clock = [0]                            # bucket openings and closings so far
_caches: dict[int, weakref.ref] = {}    # the repository `functools` caches (`_tracked`)
_hits: dict[str, set[int]] = {}         # a bucket: the caches it hit
_fills: list[dict] = []                 # the fills finished since the last record line (`_filled`)
_labels: dict[int, str] = {}            # a cache: its function's qualified name, for reading a record
LRU = functools._lru_cache_wrapper
MAIN = threading.get_ident()
_lru_cache = functools.lru_cache
_namespaces: dict[str, tuple[dict, dict]] = {}  # engine module: (its namespace, copies of its containers) after import
_properties: list[tuple[object, str]] = []  # (instance, attribute) of each `cached_property` filled since the snapshot
_cached_get = functools.cached_property.__get__
CONTAINERS = (dict, list, set, weakref.WeakKeyDictionary, weakref.WeakValueDictionary)
# the run's own machinery among the test helpers: never reset
MACHINERY = {f"tests.{name}" for name in ("map_mode", "read_stamp", "disk_cache", "derive_cache", "cached", "conftest",
                                           "schedule", "verdicts", "child_process")}


def _relative(path: str) -> str | None:
    path = os.path.realpath(path)
    return path[len(ROOT):].replace(os.sep, "/") if path.startswith(ROOT) else None


def _reader() -> str | None:
    """The innermost repository module on the stack that is not the run's machinery (`premerge.FULL`, which relays
    reads for its caller): the reads' attribution outside a unit. None for the import system's or pytest's assertion
    rewriter's own reads of a module (the import graph covers those) and for the machinery's own reads (the scheduler's
    tables: they decide where and when a unit runs, not its verdict)."""
    frame, machinery = sys._getframe(1), False
    while frame is not None:
        code = frame.f_code.co_filename
        if code.startswith("<frozen importlib") or "_pytest/assertion/rewrite" in code.replace(os.sep, "/"):
            return None
        name = _relative(code)
        if name and name.split("/", 1)[0] in OWN:
            if not premerge.FULL.search(name):
                return name
            machinery = True
        frame = frame.f_back
    return None if machinery else "<none>"


def _outside_units() -> bool:
    return not _stack or _stack[-1][0] == "import"


def _note(paths) -> None:
    names = {name for path in paths if (name := _relative(str(path)))}
    if not names:
        return
    if not _outside_units():
        _files[_stack[-1][0]].update(names)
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


def _audit(event, args) -> None:
    """A fork marks its unit or fixture; a child started during collection journals for the module starting it."""
    if event == "os.fork" and not _outside_units():
        _files[_stack[-1][0]].add(FORKED)
    elif event in SPAWNS and _collecting and _outside_units() and (spawner := _reader()) is not None:
        _spawners.add(spawner)


def _journal() -> None:
    """Journal the Python children started from now on (until `_journaled`)."""
    handle, name = tempfile.mkstemp(suffix=".reads")
    os.close(handle)    # one open descriptor per test exhausted a worker's limit (EMFILE) in a full map run
    journal = Path(name)
    _journals.append((os.environ.get(read_stamp.JOURNAL), journal))
    os.environ[read_stamp.JOURNAL] = str(journal)


def _journaled() -> set[str]:
    """End the newest journal: the repository files its children read."""
    before, journal = _journals.pop()
    if before is None:
        del os.environ[read_stamp.JOURNAL]
    else:
        os.environ[read_stamp.JOURNAL] = before
    found = {name for path in read_stamp.journal(journal)["files"] if (name := _relative(path))} \
        if journal.stat().st_size else set()
    journal.unlink()
    return found


def _collected() -> None:
    """End the collection's journal (once): its children's reads are their starting modules'."""
    global _collecting
    if _collecting:
        _collecting = False
        reads = _journaled()
        for spawner in _spawners:
            _import_reads.setdefault(spawner, set()).update(reads)


@functools.cache
def _spans(name: str) -> dict[str, list[tuple[int, float]]]:
    """Per ``co_qualname``, the lines its scopes span in a repository file (not a read of the run)."""
    read_stamp._own[0] += 1
    try:
        tree = ast.parse(Path(ROOT, name).read_bytes())
    except (OSError, SyntaxError, ValueError):
        return {}
    finally:
        read_stamp._own[0] -= 1
    found: dict[str, list[tuple[int, float]]] = {}
    for qualname, node in premerge.scopes(tree):
        found.setdefault(qualname, []).append(premerge.span(node))
    return found


@functools.cache
def _dependency(filename: str, qualname: str, first: int) -> str | None:
    """A code object's key: ``file::co_qualname``, its whole file when the file has no such scope around its first
    line, None outside the repository."""
    name = _relative(filename)
    if name is None or name.split("/", 1)[0] not in OWN:
        return None
    return f"{name}::{qualname}" if any(a <= first <= b for a, b in _spans(name).get(qualname, ())) else name


def _importing(frame) -> bool:
    """Whether a repository module's top-level code is on the stack from ``frame``."""
    while frame is not None:
        code = frame.f_code
        if code.co_name == "<module>" and _dependency(code.co_filename, code.co_qualname, code.co_firstlineno):
            return True
        frame = frame.f_back
    return False


def _ran(code: CodeType) -> None:
    key = (code.co_filename, code.co_qualname, code.co_firstlineno)
    _codes.add(key)
    if _watching and _importing(sys._getframe(2)):
        _lazy.add(key)
        if code.co_name == "<module>":
            sys.monitoring.restart_events()     # what it runs records again, as import code


def _started(code: CodeType, offset: int):
    _ran(code)
    return sys.monitoring.DISABLE


def _thrown(code: CodeType, offset: int, exception: BaseException) -> None:
    _ran(code)


def _filling(self, instance, owner=None):
    """`functools.cached_property.__get__`, which runs only on a fill (the value then shadows it), noting the fill."""
    value = _cached_get(self, instance, owner)
    if instance is not None and _namespaces:
        _properties.append((instance, self.attrname))
    return value


def _start() -> None:
    """Record from now on: reads, forks and children, executed code (as import code until the first unit)."""
    global _collecting
    events = sys.monitoring.events
    sys.addaudithook(_audit)
    read_stamp.install(journaled=False)     # (the conftest's install records only in a journaled process)
    read_stamp._files = _Tee(read_stamp._files)
    derive_cache.disable()
    functools.lru_cache = _making
    _untracked()
    cached.clear = _clearing(cached.clear)
    functools.cached_property.__get__ = _filling
    site = Path(tempfile.mkdtemp())     # Python children journal their reads (`disk_cache.SITECUSTOMIZE`)
    (site / "sitecustomize.py").write_text(disk_cache.SITECUSTOMIZE)
    os.environ["PYTHONPATH"] = os.pathsep.join([str(site), str(read_stamp.REPO),
                                                *filter(None, [os.environ.get("PYTHONPATH")])])
    _journal()      # the children started during collection
    _collecting = True
    sys.monitoring.use_tool_id(TOOL, "tests.map_mode")
    for event in (events.PY_START, events.PY_RESUME):
        sys.monitoring.register_callback(TOOL, event, _started)
    sys.monitoring.register_callback(TOOL, events.PY_THROW, _thrown)
    sys.monitoring.set_events(TOOL, events.PY_START | events.PY_RESUME | events.PY_THROW)
    _push("import")


def _push(bucket: str) -> None:
    global _codes, _watching
    if bucket != "import":
        _files.setdefault(bucket, set())
        linecache.clearcache()
    _counts.append(_tally())
    _clock[0] += 1
    _opened.append(_clock[0])
    _stack.append((bucket, set()))
    _codes = _stack[-1][1]
    _watching = bucket != "import"
    sys.monitoring.restart_events()


def _pop() -> dict | None:
    global _codes, _watching
    bucket, codes = _stack.pop()
    _codes = _stack[-1][1] if _stack else set()
    _watching = bool(_stack) and _stack[-1][0] != "import"
    sys.monitoring.restart_events()
    _record(bucket, _counts.pop(), _tally())
    _clock[0] += 1
    opened = _opened.pop()
    (_import_code if bucket == "import" else _files[bucket]).update(_keys(codes))
    _import_code.update(_keys(_lazy))
    _lazy.clear()
    if bucket == "import":
        return None
    return {"deps": _files.pop(bucket), "hits": _hits.pop(bucket, set()), "span": [opened, _clock[0]]}


def _keys(codes: set[Code]) -> set[str]:
    return {key for code in codes if (key := _dependency(*code))}


def _record(bucket: str, before: dict[int, tuple[int, int]], now: dict[int, tuple[int, int]]) -> None:
    """The caches a bucket hit between two tallies; a count that fell (a clear) is a hit too (it may hide one)."""
    if bucket == "import":
        return
    for cache, (hits, misses) in now.items():
        old_hits, old_misses = before.get(cache, (0, 0))
        if hits != old_hits or misses < old_misses:
            _hits.setdefault(bucket, set()).add(cache)


def _making(maxsize=128, typed=False):
    """`functools.lru_cache` (which `functools.cache` calls), each cache it makes `_tracked`."""
    if callable(maxsize) and isinstance(typed, bool):
        return _tracked(_lru_cache(typed=typed), maxsize)
    return functools.partial(_tracked, _lru_cache(maxsize, typed))


def _tracked(decorate, function):
    """``decorate(function)``, a cache; one over a repository function (or one of unknown module) is known to `_tally`
    and each of its misses in a unit or fixture is a fill (a miss at import is import code). A miss on another thread
    is a fill whose code went unseen (``*``)."""
    module = getattr(function, "__module__", None) or ""
    if module and module.split(".", 1)[0] not in OWN:
        return decorate(function)
    box = []

    @functools.wraps(function)
    def miss(*args, **kwargs):
        if not _watching:
            return function(*args, **kwargs)
        if threading.get_ident() != MAIN:
            _fills.append({"fill": box[0], "deps": {FORKED}, "hits": set(), "span": [_clock[0], _clock[0]],
                           "inert": False})
            return function(*args, **kwargs)
        _push(f"fill:{box[0]}@{_clock[0]}")      # (a fill within a fill of the same cache is a bucket of its own)
        _journal()
        value = None
        try:
            value = function(*args, **kwargs)
            return value
        finally:
            _filled(box[0], _inert(value))
    cache = decorate(miss)
    cache.__wrapped__ = function
    box.append(id(cache))
    _caches[id(cache)] = weakref.ref(cache)
    return cache


def _filled(cache: int, inert: bool) -> None:
    """End a fill of ``cache``: a line of its own (`premerge.shared`; ``inert``: its value holds no state), and what it
    ran, read and hit its enclosing bucket's (which touched ``cache``)."""
    _files[_stack[-1][0]] |= _journaled()
    record = _pop()
    enclosing = _stack[-1][0]
    _files[enclosing] |= record["deps"]
    _hits.setdefault(enclosing, set()).update(record["hits"] | {cache})
    _fills.append({"fill": cache, **record, "inert": inert})


def _untracked() -> None:
    """Refuse a repository cache made before `_making` replaced `functools.lru_cache` (its fills would go unseen).
    Matched by exact type, never `isinstance`: that looks up ``__class__`` on every heap object (a dead `weakref.proxy`
    raises)."""
    found = sorted(f"{item.__module__}.{item.__qualname__}" for item in gc.get_objects() if type(item) is LRU
                   and (getattr(item, "__module__", None) or "").split(".", 1)[0] in OWN
                   and item.__module__ not in MACHINERY)
    if found:
        raise pytest.UsageError(f"tests.map_mode: caches made before it loaded, their fills unseen: {found}")


def _tally() -> dict[int, tuple[int, int]]:
    """Each repository cache's hits and misses."""
    found = [cache for ref in _caches.values() if (cache := ref()) is not None]
    for cache in found:
        _labels.setdefault(id(cache), f"{getattr(cache, '__module__', '?')}.{getattr(cache, '__qualname__', '?')}")
    return {id(cache): (info.hits, info.misses) for cache in found for info in [cache.cache_info()]}


def _clearing(clear):
    """`cached.clear` with the open buckets' counts recorded before it and restarted after (its reset is no hit)."""
    def counted():
        now = _tally()
        for (bucket, _), before in zip(_stack, _counts):
            _record(bucket, before, now)
        clear()
        _counts[:] = [_tally()] * len(_counts)
    return counted


def _inert(value) -> bool:
    """Whether a fixture's or cached value holds no state of its own: a number or other atom, a tuple or frozenset of
    them, or an object bound at its module's top level (which a unit reaches without it)."""
    if value is None or isinstance(value, (numbers.Number, str, bytes, range, PurePath)):
        return True
    if type(value) in (tuple, frozenset):
        return all(map(_inert, value))
    module = sys.modules.get(getattr(value, "__module__", None) or "")
    return module is not None and getattr(module, getattr(value, "__qualname__", None) or "", None) is value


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
    """Each module's namespace as `_snapshot` took it, and each `cached_property` filled since empty."""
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
    for instance, attribute in _properties:
        vars(instance).pop(attribute, None)
    _properties.clear()


def pytest_configure(config):
    if DIR is None:
        raise pytest.UsageError("tests.map_mode needs TE_COVERAGE_MAP (the directory its records go to)")
    if config.pluginmanager.hasplugin("_cov"):
        raise pytest.UsageError("tests.map_mode runs its own coverage sessions: drop the --cov options")
    import tensor_engine
    for module in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine."):
        importlib.import_module(module.name)
    sys.modules["tensor_engine.validate"]._forks_fitting = lambda: 1    # own rows read serially (the same rows)


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(fixturedef, request):
    if fixturedef.scope == "function":
        return (yield)
    fixture = f"{fixturedef.argname}@{fixturedef.baseid}"
    _push(f"fixture:{fixture}")
    _journal()
    value = None
    try:
        value = yield
        return value
    finally:
        _files[f"fixture:{fixture}"] |= _journaled()
        record = _pop()
        code = getattr(fixturedef.func, "__code__", None)      # (pytest's or a plugin's own: assumed to hold none)
        library = code is not None and os.path.realpath(code.co_filename).startswith(LIBRARY)
        _write({"fixture": fixture, **record, "carrier": not _inert(value) and not library})


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    unit = schedule.unit_of(item.nodeid)
    last = nextitem is None or schedule.unit_of(nextitem.nodeid) != unit
    if not _namespaces:
        _snapshot()     # after collection: what the test modules set up at import is kept
        _collected()
    if _stack[-1][0] != f"unit:{unit}":
        _push(f"unit:{unit}")
    _journal()
    try:
        return (yield)
    finally:
        _files[f"unit:{unit}"] |= _journaled()
        if last:
            record = _pop()
            _reset()
            _write({"unit": unit, **record, "fixtures": sorted(_used)})
            _used.clear()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown(item):
    """The wider fixtures the test used, those `getfixturevalue` asked for included (before teardown drops them)."""
    request = getattr(item, "_request", None)
    for fixture in request._fixture_defs.values() if request else ():
        if fixture.scope != "function":
            _used.add(f"{fixture.argname}@{fixture.baseid}")


@pytest.hookimpl(tryfirst=True)
def pytest_sessionstart(session):
    if session.config.pluginmanager.hasplugin("dsession"):
        _collected()        # an xdist controller: its workers, started next, record their own children


def _write(record: dict | None = None) -> None:
    """Append to this worker process's record what it lacks of the code and reads outside every unit (the open import
    bucket's included) and of the caches' labels, the fills since the last call, then ``record`` (a finished unit or
    fixture)."""
    lines = [*_fills, *filter(None, [record])]
    _fills.clear()
    found = {"import_code": _import_code | (_keys(_stack[0][1]) if _stack else set()),     # (the bottom: import)
             "import_reads": {(module, path) for module, paths in _import_reads.items() for path in paths},
             "caches": {(cache, _labels[cache]) for line in lines for cache in [*line["hits"], line.get("fill")]
                        if cache in _labels}}
    known = [{kind: sorted(new)} for kind, items in found.items() if (new := items - _sent[kind])]
    for kind, items in found.items():
        _sent[kind] |= items
    DIR.mkdir(parents=True, exist_ok=True)
    with open(DIR / f"{os.environ.get('PYTEST_XDIST_WORKER', 'controller')}-{os.getpid()}.jsonl", "a",
              encoding="utf-8") as out:
        out.write("".join(json.dumps(line, default=sorted) + "\n" for line in [*known, *lines]))


def pytest_sessionfinish(session):
    sys.monitoring.set_events(TOOL, 0)
    _collected()
    while _stack:
        _pop()
    _write()


if DIR is not None:
    _start()
