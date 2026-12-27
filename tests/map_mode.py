"""Map mode (`-p tests.map_mode`, with ``TE_COVERAGE_MAP=<dir>``): each scheduling unit's dependencies for the coverage
map (`tools/premerge.py`), written per worker to ``<dir>/<worker>.json`` at the session's end.

- Executed files: a fresh sysmon coverage session per unit, per setup of a non-function-scoped fixture (its users get
  its files) and one for everything else (imports, collection). A sysmon session records a line on its first hit
  only, so one session per unit records every line the unit runs (a context switch inside one session would not:
  coverage warns ``no-sysmon-context``).
- Reads: every repository file or directory the unit's process and its Python children read (`tests.read_stamp`'s
  record, including the stamps of the `tests.disk_cache` entries it used); reads outside any unit go to the innermost
  repository module on the stack, the module doing them.
- Import lines: the lines run outside any unit, and the module-level lines a unit ran (a lazy import).
- Forks: a unit or fixture whose process forked is marked ``*`` (coverage loses a forked child's lines and reads).
- Imports: every module of `tensor_engine` and the test helpers is imported first, so their module-level code runs
  outside every unit.
- No sharing between units: engine memos (`functools` caches in repository modules) and `tests.cached` are cleared at
  every unit boundary, and `tests.derive_cache` is off, so each unit computes what it reads."""
import ast
import functools
import gc
import importlib
import json
import os
import pkgutil
import sys
import tempfile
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
    try:
        tree = ast.parse(Path(ROOT, name).read_bytes())
    except (OSError, SyntaxError, ValueError):
        return frozenset()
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
    _stack.append((bucket, _session()))
    _stack[-1][1].start()


def _pop() -> None:
    bucket, session = _stack.pop()
    session.stop()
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


def _clear_memos() -> None:
    cached.clear()
    for item in gc.get_objects():
        if isinstance(item, functools._lru_cache_wrapper) and \
                getattr(item, "__module__", "").split(".", 1)[0] in OWN:
            item.cache_clear()


def pytest_configure(config):
    if DIR is None:
        raise pytest.UsageError("tests.map_mode needs TE_COVERAGE_MAP (the directory its records go to)")
    if config.pluginmanager.hasplugin("_cov"):
        raise pytest.UsageError("tests.map_mode runs its own coverage sessions: drop the --cov options")
    os.environ["COVERAGE_CORE"] = "sysmon"
    sys.addaudithook(_forks)
    read_stamp.install()        # (the suite's conftest installs it first; a run without it records reads from here)
    read_stamp._files = _Tee(read_stamp._files)
    derive_cache.disable()
    site = Path(tempfile.mkdtemp())     # Python children journal their reads (`disk_cache.SITECUSTOMIZE`)
    (site / "sitecustomize.py").write_text(disk_cache.SITECUSTOMIZE)
    os.environ["PYTHONPATH"] = os.pathsep.join([str(site), *filter(None, [os.environ.get("PYTHONPATH")])])
    _push("import")
    import tensor_engine
    import tests
    for package in (tensor_engine, tests):
        for module in pkgutil.walk_packages(package.__path__, f"{package.__name__}."):
            if not module.name.rsplit(".", 1)[-1].startswith(("test_", "conftest")):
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
    if _stack[-1][0] != f"unit:{unit}":
        _push(f"unit:{unit}")
    for name, defs in item._fixtureinfo.name2fixturedefs.items():
        if defs and defs[-1].scope != "function":
            _users.setdefault(f"{name}@{defs[-1].baseid}", set()).add(unit)
    journal = Path(tempfile.mkstemp(suffix=".reads")[1])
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
            _clear_memos()


def pytest_sessionfinish(session):
    while _stack:
        _pop()
    worker = os.environ.get("PYTEST_XDIST_WORKER", "controller")
    DIR.mkdir(parents=True, exist_ok=True)

    def listed(kind):
        return {key.split(":", 1)[1]: sorted(files) for key, files in _files.items() if key.startswith(kind)}
    data = {"units": listed("unit:"), "fixtures": listed("fixture:"),
            "users": {fixture: sorted(units) for fixture, units in _users.items()},
            "import_lines": {name: sorted(lines) for name, lines in _import_lines.items()},
            "import_reads": {module: sorted(reads) for module, reads in _import_reads.items()}}
    (DIR / f"{worker}.json").write_text(json.dumps(data), encoding="utf-8")
