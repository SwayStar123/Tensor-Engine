"""Every `SLOW` entry of `tests/conftest.py` names a test (a `test_*` callable or a `Test*` class; with parameters, a
collected case), and every `file_memory.json` entry a test file, so a rename cannot silently unmark it."""
import importlib
import inspect
import json
from pathlib import Path

import pytest

from tests.conftest import FILE_MEMORY, SLOW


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
    cased = {entry for entry in SLOW if "[" in entry}
    collector = pytestconfig.pluginmanager.get_plugin(__name__)
    nodeids = collector.nodeids if collector is not None else set()
    unchecked = cased - nodeids
    if unchecked:
        # Targeted runs can miss files, so collect the files for the unresolved ids.
        root = Path(__file__).parent.parent
        files = sorted({str(root / entry.split("::")[0]) for entry in unchecked})
        collector = Collector()
        monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)     # do not start a nested xdist run
        assert pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "-p", "no:xdist", *files],
                           plugins=[collector]) == 0
        nodeids = nodeids | collector.nodeids
    missing = []
    for entry in sorted(SLOW):
        path, name = entry.split("::")
        module = importlib.import_module("tests." + path.removeprefix("tests/").removesuffix(".py"))
        if not names_a_test(module, name.split("[")[0]) or ("[" in name and entry not in nodeids):
            missing.append(entry)
    assert missing == []


def test_every_file_memory_entry_names_an_existing_test_file():
    root = Path(__file__).parent.parent
    assert [entry for entry in json.loads(FILE_MEMORY.read_text()) if not (root / entry).is_file()
            or Path(entry).parent.name != "tests" or not Path(entry).name.startswith("test_")] == []
