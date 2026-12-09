"""Which module attributes pytest's own collection reads (`code_check.pytest_reads`), from the items of a collection
that holds the files: the running session's (`SESSION`, its items taken before any deselection) where it collected
them, else a collection of them alone with this module as its plugin (it collects only ``PYTEST_READS_FILES``, JSON, a
conftest admitting its whole folder, and writes ``PYTEST_READS_OUT``)."""
from __future__ import annotations

import functools
import inspect
import json
import os
import types
from collections import defaultdict
from pathlib import Path

import pytest
from _pytest.fixtures import FixtureFunctionDefinition
from _pytest.python import path_matches_patterns

FAILED: list[str] = []


def admitted(path: Path, files: set[Path]) -> bool:
    """Whether a collection of ``files`` collects ``path``: one of them, or under a conftest's folder among them."""
    path = path.resolve()
    return path in files or any(f.name == "conftest.py" and path.is_relative_to(f.parent) for f in files)


def reads(items, config, files: set[Path]) -> dict:
    """What the items of ``files`` read: the module attribute of each collected node (``held``), and per fixture
    request the attributes pytest resolves it to (``requests``)."""
    items = [item for item in items if admitted(item.path, files)]
    root = config.rootpath

    @functools.cache
    def rel(path) -> str | None:
        """``path`` relative to the rootdir; None outside it (pytest's own fixtures, installed plugins)."""
        path = Path(path).resolve()
        return path.relative_to(root).as_posix() if path.is_relative_to(root) else None

    def at(function) -> tuple[str | None, int, str] | None:
        """A requester's (file, first line, name): no two defs share a first line, so a def's key is its own."""
        code = getattr(inspect.unwrap(getattr(function, "__func__", function)), "__code__", None)
        return None if code is None else (rel(code.co_filename), code.co_firstlineno, code.co_name)

    modules = {*(p for p in config.pluginmanager.get_plugins() if isinstance(p, types.ModuleType)),
               *(item.module for item in items if getattr(item, "module", None) is not None)}
    registered = defaultdict(list)      # (base id, fixture function) -> the attributes holding it
    for module in modules:
        file = getattr(module, "__file__", None)
        if file and rel(file) is not None:
            base = (rel(Path(file).parent) if Path(file).name == "conftest.py" else rel(file)).strip(".")
            for name, value in vars(module).items():
                if isinstance(value, FixtureFunctionDefinition):
                    registered[base, value._get_wrapped_function()].append((rel(file), name))

    def holders(fixturedef) -> list[tuple[str, str]]:
        """The attributes pytest registered ``fixturedef`` from (each name of a fixture imported twice)."""
        return sorted(registered.get((fixturedef.baseid, fixturedef.func), ()))

    held, requests = set(), set()
    for node in {*items, *(p for item in items for p in item.listchain())}:
        if isinstance(node.parent, pytest.Module):
            held.add((rel(node.parent.path), getattr(node, "originalname", node.name)))
    for item in (i for i in items if isinstance(i, pytest.Function)):
        info = item._fixtureinfo
        for defs in info.name2fixturedefs.values():     # every fixture the item uses: requested, autouse, usefixtures
            held.update(holders(defs[-1]))
        asked = [(at(item.function), name) for name in info.argnames]
        for name, defs in info.name2fixturedefs.items():
            # an override taking its own name reads the fixture it overrides: left uncertified
            asked += [(at(defs[-1].func), a) for a in defs[-1].argnames if a != name]
        for where, name in asked:
            if where is not None and where[0] is not None and name in info.name2fixturedefs:
                requests.add((*where, name, tuple(holders(info.name2fixturedefs[name][-1]))))
    return {"held": sorted(held), "requests": sorted(requests)}


class Session:
    """The running session's collection: the modules it collected and its items before any deselection."""

    def __init__(self):
        self.config, self.items, self.modules = None, None, set()

    @pytest.hookimpl(wrapper=True)
    def pytest_make_collect_report(self, collector):
        report = yield
        if isinstance(collector, pytest.Module) and report.passed:     # its own collection, not its package's
            self.modules.add(collector.path.resolve())
        return report

    @pytest.hookimpl(wrapper=True)
    def pytest_collection_modifyitems(self, config, items):
        self.config, self.items = config, list(items)       # before `-k`, `-m`, `--deselect` and shards drop any
        return (yield)

    def covers(self, root: Path, path: Path) -> bool:
        """Whether this session (under rootdir ``root``) collected all a collection of ``path`` would: its module, or
        each module under a conftest's folder; a file pytest does not collect as a module yields nothing either way."""
        if self.items is None or self.config.rootpath.resolve() != root.resolve():
            return False
        if path.name != "conftest.py":
            return path.resolve() in self.modules or not self._collectable(path)
        return all(p.resolve() in self.modules for p in path.parent.rglob("*.py")
                   if "__pycache__" not in p.parts and self._collectable(p))

    def read(self, root: Path, paths: set[str]) -> dict:
        """`reads` of ``paths`` (relative to ``root``, each one it `covers`) from this session's items."""
        return reads(self.items, self.config, {(root / p).resolve() for p in paths})

    def _collectable(self, path: Path) -> bool:
        return path.name != "conftest.py" and path_matches_patterns(path, self.config.getini("python_files"))


SESSION = Session()


# ---------------------------------------------------------------------------------------------------------------------
# the plugin of a collection of the files alone
# ---------------------------------------------------------------------------------------------------------------------

def _files() -> set[Path]:
    return {Path(p) for p in json.loads(os.environ["PYTEST_READS_FILES"])}


def pytest_ignore_collect(collection_path: Path, config):
    if collection_path.suffix == ".py" and collection_path.name != "conftest.py":
        return not admitted(collection_path, _files())
    return None


def pytest_collectreport(report):
    if not report.passed:
        FAILED.append(f"{report.nodeid}: {report.outcome}: {str(report.longrepr)[-2000:]}")


def pytest_collection_finish(session):
    Path(os.environ["PYTEST_READS_OUT"]).write_text(json.dumps(
        {"failed": FAILED} | reads(session.items, session.config, _files())))
