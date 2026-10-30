"""Every `SLOW` entry of `tests/conftest.py` names a test that exists, so a rename cannot silently unmark it."""
import importlib

from tests.conftest import SLOW


def test_every_slow_entry_names_an_existing_test():
    missing = []
    for entry in sorted(SLOW):
        path, name = entry.split("::")
        if not hasattr(importlib.import_module("tests." + path.removeprefix("tests/").removesuffix(".py")), name):
            missing.append(entry)
    assert missing == []
