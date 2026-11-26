"""Every `SLOW_TESTS` entry of a test file names one of its tests (a `test_*` callable or a `Test*` class; with
parameters, a collected case), and every `file_memory.json` entry a test file, so a rename cannot silently unmark it."""
import importlib
import inspect
import json
import re
from pathlib import Path

import pytest

from tests.merge_train import FILE_MEMORY

ROOT = Path(__file__).parent.parent


def slow_entries():
    """Every test file's `SLOW_TESTS` entries as node ids (the files assigning it at the start of a line)."""
    paths = [path for path in sorted((ROOT / "tests").glob("test_*.py"))
             if re.search(r"^SLOW_TESTS\b", path.read_text(encoding="utf-8"), re.MULTILINE)]
    return {f"tests/{path.name}::{name}" for path in paths
            for name in importlib.import_module(f"tests.{path.stem}").SLOW_TESTS}


def names_a_test(module, name):
    obj = getattr(module, name, None)
    return (inspect.isclass(obj) and name.startswith("Test")) or (callable(obj) and name.startswith("test_"))


class Collector:
    def __init__(self):
        self.nodeids = set()

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_collection_modifyitems(self, items):
        self.nodeids = {item.nodeid for item in items}
        return (yield)


def pytest_generate_tests(metafunc):
    # Register during collection so the plugin can record node ids before deselection.
    plugins = metafunc.config.pluginmanager
    if plugins.get_plugin(__name__) is None:
        plugins.register(Collector(), __name__)


def test_every_slow_entry_names_an_existing_test(monkeypatch, pytestconfig):
    slow = slow_entries()
    cased = {entry for entry in slow if "[" in entry}
    collector = pytestconfig.pluginmanager.get_plugin(__name__)
    nodeids = collector.nodeids if collector is not None else set()
    unchecked = cased - nodeids
    if unchecked:
        # Targeted runs can miss files, so collect the files for the unresolved ids.
        files = sorted({str(ROOT / entry.split("::")[0]) for entry in unchecked})
        collector = Collector()
        monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)     # do not start a nested xdist run
        assert pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "-p", "no:xdist", *files],
                           plugins=[collector]) == 0
        nodeids = nodeids | collector.nodeids
    missing = []
    for entry in sorted(slow):
        path, name = entry.split("::")
        module = importlib.import_module("tests." + path.removeprefix("tests/").removesuffix(".py"))
        if not names_a_test(module, name.split("[")[0]) or ("[" in name and entry not in nodeids):
            missing.append(entry)
    assert missing == []


def test_every_file_memory_entry_names_an_existing_test_file():
    assert [entry for entry in json.loads(FILE_MEMORY.read_text()) if not (ROOT / entry).is_file()
            or Path(entry).parent.name != "tests" or not Path(entry).name.startswith("test_")] == []
