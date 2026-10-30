"""Every `SLOW` entry of `tests/conftest.py` names a test that exists (and, with parameters, a collected case), so a
rename cannot silently unmark it."""
import importlib

import pytest

from tests.conftest import SLOW


class Collector:
    def __init__(self):
        self.nodeids = set()

    def pytest_collection_modifyitems(self, items):
        self.nodeids = {item.nodeid for item in items}


def test_every_slow_entry_names_an_existing_test():
    cased = sorted(entry for entry in SLOW if "[" in entry)
    collector = Collector()
    files = sorted({entry.split("::")[0] for entry in cased})
    assert pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", *files], plugins=[collector]) == 0
    missing = []
    for entry in sorted(SLOW):
        path, name = entry.split("::")
        module = importlib.import_module("tests." + path.removeprefix("tests/").removesuffix(".py"))
        if not hasattr(module, name.split("[")[0]) or ("[" in name and entry not in collector.nodeids):
            missing.append(entry)
    assert missing == []
