"""Map mode (`-p tests.map_mode`, with ``TE_COVERAGE_MAP=<dir>``): each scheduling unit's dependencies for the coverage
map (`tools/premerge.py`), written per worker process to ``<dir>/<worker>-<pid>.json`` after each unit it finishes
(replaced atomically: a crashed worker keeps the units it finished, a replacement or resumed worker adds its own file).

- Executed files: a fresh sysmon coverage session per unit, per setup of a non-function-scoped fixture (its users get
  its files) and one for everything else (imports, collection). A sysmon session records a line on its first hit
  only, so one session per unit records every line the unit runs (a context switch inside one session would not:
  coverage warns ``no-sysmon-context``).
- Reads: every repository file or directory the unit's process and its Python children read (`tests.read_stamp`'s
  record, including the stamps of the `tests.disk_cache` entries it used); reads outside any unit go to the innermost
  repository module on the stack, the module doing them.
- Import lines: the lines run outside any unit, and the module-level lines a unit ran (a lazy import).
- Forks: a unit or fixture whose process forked is marked ``*`` (coverage loses a forked child's lines and reads).
  Own rows are read serially (`validate._forks_fitting` is 1: the same rows), so no conformance run forks.
- Imports: every module of `tensor_engine` is imported first, so its module-level code runs outside every unit.
- No sharing between units, so each unit runs, and records, what it computes: before each unit every `tensor_engine`
  and test module's namespace (the run's machinery aside) is put back as it was after collection (names bound or
  rebound since, e.g. a lazy ``global``, and the members of its top-level dicts, lists, sets and weak dictionaries,
  e.g. a memo); `tests.derive_cache` is off. `functools` caches are kept (they intern: code compares their results by
  identity), so a unit or fixture that hit a cache also records what every unit or fixture filling it on that worker
  executed (a cache filled at import: its lines are import lines). The caches: `tests.cached`'s (`tests.disk_cache`'s
  in-process entries among them) and every repository one on the heap at a unit's or fixture's end, frozen objects
  included (`conftest.module_boundary` freezes survivors). Their counts are taken around `cached.clear` too; a count
  that fell since (a test's ``cache_clear``) makes the unit both a hitter and a filler. Not reset (assumed not to carry
  results between units): state nested inside those containers or held in attributes of other objects (a class
  attribute, an instance). Assumed: a unit that hits a cache and then clears it does not end with the cache's hit count
  where it found it (its misses not fallen): that hides the hit."""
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
from pathlib import Path

import coverage
import pytest

from tests import cached, derive_cache, disk_cache, read_stamp, schedule

DIR = Path(os.environ["TE_COVERAGE_MAP"]) if "TE_COVERAGE_MAP" in os.environ else None
OWN = ("tensor_engine", "tests", "tools", "experiments")
ROOT = str(read_stamp.REPO) + os.sep
SELF = ("tests/map_mode.py", "tests/read_stamp.py")     # the recorders: never a reader
FORKED = "*"
_stack: list[tuple[str, coverage.Coverage]] = []    # (bucket, its session): the innermost runs, the others paused
_files: dict[str, set[str]] = {}        # "unit:<unit>" / "fixture:<id>": executed and read paths
_users: dict[str, set[str]] = {}        # fixture id: the units using it
_import_lines: dict[str, set[int]] = {}
_import_reads: dict[str, set[str]] = {}     # reader module: what it read outside any unit
_counts: list[dict[int, tuple[int, int]]] = []    # per open bucket: the caches' counts when it opened (or last checked)
_caches: dict[int, weakref.ref] = {}    # the repository `functools` caches found on the heap (`_discover`)
_fillers: dict[int, set[str]] = {}      # a cache: the buckets that added an entry
_hitters: dict[str, set[int]] = {}      # a bucket: the caches it hit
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
    if _stack and _stack[-1][0] != "import":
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


def _forks(event, args) -> None:
    if event == "os.fork" and _stack and _stack[-1][0] != "import":
        _files[_stack[-1][0]].add(FORKED)


@functools.cache
def _module_level(name: str) -> frozenset[int]:
    """The lines of a repository file outside every function body (they run only at import)."""
    read_stamp._own[0] += 1     # the recorder's read: no unit's or module's (else every executed file reads as FULL)
    try:
        tree = ast.parse(Path(ROOT, name).read_bytes())
    except (OSError, SyntaxError, ValueError):
        return frozenset()
    finally:
        read_stamp._own[0] -= 1
    lines = set(range(1, max((getattr(n, "end_lineno", 0) or 0 for n in ast.walk(tree)), default=0) + 1))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            body = node.body if isinstance(node.body, list) else [node.body]
            lines -= set(range(body[0].lineno, node.end_lineno + 1))
    return frozenset(lines)


def _session() -> coverage.Coverage:
    return coverage.Coverage(data_file=None, config_file=False, include=[f"{ROOT}{top}{os.sep}*" for top in OWN])


def _push(bucket: str) -> None:
    if _stack:
        _stack[-1][1].stop()
    if bucket != "import":
        _files.setdefault(bucket, set())
    _counts.append(_tally())
    _stack.append((bucket, _session()))
    _stack[-1][1].start()


def _pop() -> None:
    bucket, session = _stack.pop()
    session.stop()
    if bucket != "import":
        _discover()
    _record(bucket, _counts.pop(), _tally())
    data = session.get_data()
    for path in data.measured_files():
        if (name := _relative(path)) is None:
            continue
        lines = set(data.lines(path) or ())
        if bucket == "import":
            _import_lines.setdefault(name, set()).update(lines)
        else:
            _files[bucket].add(name)
            if ran := lines & _module_level(name):
                _import_lines.setdefault(name, set()).update(ran)
    if _stack:
        _stack[-1][1].start()


def _record(bucket: str, before: dict[int, tuple[int, int]], now: dict[int, tuple[int, int]]) -> None:
    """The caches a bucket filled and hit between two tallies; a count that fell (a clear) counts as both."""
    if bucket == "import":
        return
    for cache, (hits, misses) in now.items():
        old_hits, old_misses = before.get(cache, (0, 0))
        reset = hits < old_hits or misses < old_misses
        if reset or misses > old_misses:
            _fillers.setdefault(cache, set()).add(bucket)
        if reset or hits > old_hits:
            _hitters.setdefault(bucket, set()).add(cache)


def _discover() -> None:
    """Add each repository `functools` cache on the heap to `_caches` (`tests.cached`'s are read from its list; the
    machinery's own are not the units'). Matched by exact type, never `isinstance`: that looks up ``__class__`` on
    every heap object (a dead `weakref.proxy` raises)."""
    frozen = gc.get_freeze_count()
    gc.unfreeze()       # `gc.get_objects` skips frozen objects
    try:
        objects = gc.get_objects()
    finally:
        if frozen:
            gc.freeze()
    for item in objects:
        if (type(item) is functools._lru_cache_wrapper
                and (getattr(item, "__module__", None) or "").split(".", 1)[0] in OWN
                and item.__module__ not in MACHINERY and ((ref := _caches.get(id(item))) is None or ref() is not item)):
            _caches[id(item)] = weakref.ref(item)


def _tally() -> dict[int, tuple[int, int]]:
    """Each known cache's hits and misses."""
    found = [cache for ref in _caches.values() if (cache := ref()) is not None] + cached._caches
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


def _shared() -> None:
    """Each bucket that hit a cache depends on what the buckets filling that cache executed, transitively."""
    grown = True
    while grown:
        grown = False
        for bucket, caches in _hitters.items():
            reached = set().union(*(_files[filler] for cache in caches for filler in _fillers.get(cache, ())))
            if reached - _files[bucket]:
                _files[bucket] |= reached
                grown = True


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



def _audit() -> None:
    """In-process reads recorded from the plugin's import on (`-p` loads it before the conftests import anything):
    `read_stamp.install` audits only with a journal to flush to, so it gets one of its own."""
    handle, journal = tempfile.mkstemp(suffix=".reads")
    os.close(handle)
    os.environ[read_stamp.JOURNAL] = journal
    read_stamp.install()
    del os.environ[read_stamp.JOURNAL]
    read_stamp._files = _Tee(read_stamp._files)


if DIR is not None:
    _audit()

def pytest_configure(config):
    if DIR is None:
        raise pytest.UsageError("tests.map_mode needs TE_COVERAGE_MAP (the directory its records go to)")
    if config.pluginmanager.hasplugin("_cov"):
        raise pytest.UsageError("tests.map_mode runs its own coverage sessions: drop the --cov options")
    os.environ["COVERAGE_CORE"] = "sysmon"
    sys.addaudithook(_forks)
    derive_cache.disable()
    cached.clear = _clearing(cached.clear)
    site = Path(tempfile.mkdtemp())     # Python children journal their reads (`disk_cache.SITECUSTOMIZE`)
    (site / "sitecustomize.py").write_text(disk_cache.SITECUSTOMIZE)
    os.environ["PYTHONPATH"] = os.pathsep.join([str(site), str(read_stamp.REPO),
                                                *filter(None, [os.environ.get("PYTHONPATH")])])
    _push("import")
    import tensor_engine
    for module in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine."):
        importlib.import_module(module.name)
    sys.modules["tensor_engine.validate"]._forks_fitting = lambda: 1    # own rows read serially (the same rows)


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
        _discover()     # (the caches imports made: their counts so far are no unit's)
    if _stack[-1][0] != f"unit:{unit}":
        _push(f"unit:{unit}")
    handle, name = tempfile.mkstemp(suffix=".reads")
    os.close(handle)    # one open descriptor per test exhausted a worker's limit (EMFILE) in a full map run
    journal = Path(name)
    os.environ[read_stamp.JOURNAL] = str(journal)
    try:
        return (yield)
    finally:
        del os.environ[read_stamp.JOURNAL]
        if journal.stat().st_size:
            _files[f"unit:{unit}"].update(name for path in read_stamp.journal(journal)["files"]
                                          if (name := _relative(path)))
        journal.unlink()
        if nextitem is None or schedule.unit_of(nextitem.nodeid) != unit:
            _pop()
            _reset()
            _write()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown(item):
    """The wider fixtures the test used, those `getfixturevalue` asked for included (before teardown drops them)."""
    request = getattr(item, "_request", None)
    for fixture in request._fixture_defs.values() if request else ():
        if fixture.scope != "function":
            _users.setdefault(f"{fixture.argname}@{fixture.baseid}", set()).add(schedule.unit_of(item.nodeid))


def _write() -> None:
    """This worker's records so far, the open import session's lines included."""
    _shared()
    lines = {name: set(found) for name, found in _import_lines.items()}
    for bucket, session in _stack:      # between units only the import session is open
        session.stop()
        data = session.get_data()
        for path in data.measured_files():
            if (name := _relative(path)) is not None:
                lines.setdefault(name, set()).update(data.lines(path) or ())
        session.start()

    def listed(kind):
        return {key.split(":", 1)[1]: sorted(files) for key, files in _files.items() if key.startswith(kind)}
    record = {"units": listed("unit:"), "fixtures": listed("fixture:"),
              "users": {fixture: sorted(units) for fixture, units in _users.items()},
              "import_lines": {name: sorted(found) for name, found in lines.items()},
              "import_reads": {module: sorted(reads) for module, reads in _import_reads.items()}}
    DIR.mkdir(parents=True, exist_ok=True)
    path = DIR / f"{os.environ.get('PYTEST_XDIST_WORKER', 'controller')}-{os.getpid()}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record), encoding="utf-8")
    os.replace(temp, path)


def pytest_sessionfinish(session):
    while _stack:
        _pop()
    _write()
