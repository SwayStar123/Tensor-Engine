"""A pytest plugin writing which module names pytest's own collection reads (`code_check.ruff`'s certificate).

Collection is restricted to the files in ``PYTEST_READS_FILES`` (JSON); pytest alone decides what in them it collects.
``PYTEST_READS_OUT`` gets ``{"held": [[module, name], ...], "requests": [[file, first line, parameter, [[module, name],
...]], ...]}``: ``held`` the module attributes pytest collected or resolved a requested fixture from; ``requests``
each parameter a collected test or active fixture takes by name, with the attributes holding the fixture it resolves
to. Paths are relative to the rootdir; a requester is located by its code's first line (its first decorator's)."""
from __future__ import annotations

import inspect
import json
import os
import types
from pathlib import Path

import pytest
from _pytest.fixtures import FixtureFunctionDefinition


def pytest_ignore_collect(collection_path: Path, config):
    if collection_path.suffix == ".py" and collection_path.name != "conftest.py":
        return str(collection_path.resolve()) not in set(json.loads(os.environ["PYTEST_READS_FILES"]))
    return None


def pytest_collection_finish(session):
    root = session.config.rootpath

    def rel(path) -> str | None:
        """``path`` relative to the rootdir; None outside it (pytest's own fixtures, installed plugins)."""
        path = Path(path).resolve()
        return path.relative_to(root).as_posix() if path.is_relative_to(root) else None

    def at(function) -> tuple[str, int]:
        code = inspect.unwrap(getattr(function, "__func__", function)).__code__
        return rel(code.co_filename), code.co_firstlineno

    modules = {*(p for p in session.config.pluginmanager.get_plugins() if isinstance(p, types.ModuleType)),
               *(item.module for item in session.items if getattr(item, "module", None) is not None)}

    def holders(fixturedef) -> list[list[str]]:
        """The module attributes pytest registered ``fixturedef`` from: a conftest's under its folder, a module's
        under its own node id."""
        out = []
        for module in (m for m in modules if rel(getattr(m, "__file__", None) or "/") is not None):
            path = Path(module.__file__)
            base = rel(path.parent) if path.name == "conftest.py" else rel(path)
            if fixturedef.baseid != ("" if base == "." else base):
                continue
            out += [[rel(path), name] for name, value in vars(module).items() if isinstance(
                value, FixtureFunctionDefinition) and value._get_wrapped_function() is fixturedef.func]
        return out

    held, requests = set(), set()
    for node in {*session.items, *(p for item in session.items for p in item.listchain())}:
        if isinstance(node.parent, pytest.Module):
            held.add((rel(node.parent.path), getattr(node, "originalname", node.name)))
    for item in (i for i in session.items if isinstance(i, pytest.Function)):
        info = item._fixtureinfo
        asked = [(at(item.function), name) for name in info.argnames]
        for name, defs in info.name2fixturedefs.items():
            # an override taking its own name reads the fixture it overrides: left uncertified
            asked += [(at(defs[-1].func), a) for a in defs[-1].argnames if a != name]
        for (path, line), name in asked:
            if path is not None and name in info.name2fixturedefs:
                found = holders(info.name2fixturedefs[name][-1])
                held.update(map(tuple, found))
                requests.add((path, line, name, tuple(map(tuple, found))))
    Path(os.environ["PYTEST_READS_OUT"]).write_text(json.dumps({"held": sorted(held), "requests": sorted(requests)}))
