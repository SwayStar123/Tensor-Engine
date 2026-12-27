"""Map mode (`-p tests.map_mode`, with ``TE_COVERAGE_MAP=<dir>``): what the coverage map (`tools/premerge.py`) needs
beside the per-test coverage contexts, so a unit's recorded dependencies are all it depends on.

- Reads: every repository file or directory a test's process and its Python children read (`tests.read_stamp`'s
  record, including the stamps of the `tests.disk_cache` entries it used), per node and phase; reads outside a test
  (imports, collection) per innermost repository frame, the module doing them.
- Fixtures: the non-function-scoped fixtures each node uses (their setup runs in one user's context).
- Forks: the nodes whose process forked (coverage records no context in a forked child: the map widens them).
- Imports: every `tensor_engine` module is imported before any test, so module-level code runs outside every test's
  context (a lazy import inside a test would record it as that test's alone).
- No sharing between units: engine memos (`functools` caches in repository modules) and `tests.cached` are cleared
  at every unit boundary, and `tests.derive_cache` is off, so each unit computes what it reads.

Written per worker to ``<dir>/<worker>.json`` at the session's end."""
import functools
import gc
import importlib
import json
import os
import pkgutil
import sys
import tempfile
from pathlib import Path

import pytest

from tests import cached, derive_cache, disk_cache, read_stamp, schedule

DIR = Path(os.environ["TE_COVERAGE_MAP"]) if "TE_COVERAGE_MAP" in os.environ else None
OWN = ("tensor_engine", "tests", "tools", "experiments")
ROOT = str(read_stamp.REPO) + os.sep
SELF = ("tests/map_mode.py", "tests/read_stamp.py")     # the recorders: never a reader
_nodes: dict[str, dict] = {}        # node: {"run": reads, "setup": reads (all phases but the call), "fixtures": ids}
_imports: dict[str, set[str]] = {}  # reader module: reads outside any test


def _relative(path: str) -> str | None:
    return path[len(ROOT):].replace(os.sep, "/") if path.startswith(ROOT) else None


def _reader() -> str | None:
    """The innermost repository module on the stack (the reads' attribution outside a test); None for the import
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
    current = os.environ.get("PYTEST_CURRENT_TEST")
    names = {name for path in paths if (name := _relative(str(path)))}
    if not names:
        return
    if current is None:
        if (reader := _reader()) is not None:
            _imports.setdefault(reader, set()).update(names)
        return
    node, phase = current.rsplit(" ", 1)
    _record(node)["run" if phase == "(call)" else "setup"].update(names)


def _record(node: str) -> dict:
    return _nodes.setdefault(node, {"run": set(), "setup": set(), "fixtures": [], "forked": False})


def _forks(event, args) -> None:
    if event == "os.fork" and (current := os.environ.get("PYTEST_CURRENT_TEST")):
        _record(current.rsplit(" ", 1)[0])["forked"] = True


class _Tee(set):
    """`read_stamp`'s record, also attributed to the running test."""

    def add(self, path):
        _note([path])
        super().add(path)

    def update(self, *paths):
        for part in paths:
            part = list(part)
            _note(part)
            super().update(part)


def _clear_memos() -> None:
    cached.clear()
    for item in gc.get_objects():
        if isinstance(item, functools._lru_cache_wrapper) and \
                getattr(item, "__module__", "").split(".", 1)[0] in OWN:
            item.cache_clear()


def pytest_configure(config):
    if DIR is None:
        raise pytest.UsageError("tests.map_mode needs TE_COVERAGE_MAP (the directory its records go to)")
    if os.environ.get("COVERAGE_CORE") != "ctrace":     # sysmon records a line under its first context only
        raise pytest.UsageError("tests.map_mode needs COVERAGE_CORE=ctrace (per-test contexts)")
    sys.addaudithook(_forks)
    read_stamp._files = _Tee(read_stamp._files)
    derive_cache.disable()
    site = Path(tempfile.mkdtemp())     # Python children journal their reads (`disk_cache.SITECUSTOMIZE`)
    (site / "sitecustomize.py").write_text(disk_cache.SITECUSTOMIZE)
    os.environ["PYTHONPATH"] = os.pathsep.join([str(site), *filter(None, [os.environ.get("PYTHONPATH")])])
    import tensor_engine
    for module in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine."):
        importlib.import_module(module.name)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    journal = Path(tempfile.mkstemp(suffix=".reads")[1])
    os.environ[read_stamp.JOURNAL] = str(journal)
    fixtures = sorted({f"{name}@{defs[-1].baseid}" for name, defs in item._fixtureinfo.name2fixturedefs.items()
                       if defs and defs[-1].scope != "function"})
    try:
        return (yield)
    finally:
        del os.environ[read_stamp.JOURNAL]
        record = _record(item.nodeid)
        record["fixtures"] = fixtures
        if journal.stat().st_size:
            record["run"].update(name for path in read_stamp.journal(journal)["files"]
                                 if (name := _relative(path)))
        journal.unlink()
        if nextitem is None or schedule.unit_of(nextitem.nodeid) != schedule.unit_of(item.nodeid):
            _clear_memos()


def pytest_sessionfinish(session):
    worker = os.environ.get("PYTEST_XDIST_WORKER", "controller")
    DIR.mkdir(parents=True, exist_ok=True)
    data = {"nodes": {node: {key: sorted(value) if isinstance(value, (set, list)) else value
                             for key, value in record.items()} for node, record in _nodes.items()},
            "imports": {module: sorted(reads) for module, reads in _imports.items()}}
    (DIR / f"{worker}.json").write_text(json.dumps(data), encoding="utf-8")
