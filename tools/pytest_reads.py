"""A pytest plugin writing which module attributes pytest's own collection reads (`code_check.pytest_reads`).

Collects only ``PYTEST_READS_FILES`` (JSON; a conftest admits its whole folder) and writes ``PYTEST_READS_OUT``."""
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

FILES = {Path(p) for p in json.loads(os.environ["PYTEST_READS_FILES"])}
WHOLE = [p.parent for p in FILES if p.name == "conftest.py"]
FAILED: list[str] = []


def pytest_ignore_collect(collection_path: Path, config):
    if collection_path.suffix == ".py" and collection_path.name != "conftest.py":
        path = collection_path.resolve()
        return path not in FILES and not any(path.is_relative_to(folder) for folder in WHOLE)
    return None


def pytest_collectreport(report):
    if not report.passed:
        FAILED.append(f"{report.nodeid}: {report.outcome}: {str(report.longrepr)[-2000:]}")


def pytest_collection_finish(session):
    root = session.config.rootpath

    @functools.cache
    def rel(path) -> str | None:
        """``path`` relative to the rootdir; None outside it (pytest's own fixtures, installed plugins)."""
        path = Path(path).resolve()
        return path.relative_to(root).as_posix() if path.is_relative_to(root) else None

    def at(function) -> tuple[str | None, int, str] | None:
        """A requester's (file, first line, name): no two defs share a first line, so a def's key is its own."""
        code = getattr(inspect.unwrap(getattr(function, "__func__", function)), "__code__", None)
        return None if code is None else (rel(code.co_filename), code.co_firstlineno, code.co_name)

    modules = {*(p for p in session.config.pluginmanager.get_plugins() if isinstance(p, types.ModuleType)),
               *(item.module for item in session.items if getattr(item, "module", None) is not None)}
    registered = defaultdict(list)      # (base id, fixture function) -> the attributes holding it, indexed once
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
    for node in {*session.items, *(p for item in session.items for p in item.listchain())}:
        if isinstance(node.parent, pytest.Module):
            held.add((rel(node.parent.path), getattr(node, "originalname", node.name)))
    for item in (i for i in session.items if isinstance(i, pytest.Function)):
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
    Path(os.environ["PYTEST_READS_OUT"]).write_text(json.dumps(
        {"failed": FAILED, "held": sorted(held), "requests": sorted(requests)}))
