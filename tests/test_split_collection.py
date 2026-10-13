"""Keep manually split test modules in sync with their definition modules."""

from importlib import import_module

import pytest


def _tests(module_name):
    module = import_module(module_name)
    return sorted(
        (name, value)
        for name, value in vars(module).items()
        if name.startswith("test_") and callable(value)
    )


@pytest.mark.parametrize(
    ("definitions", "parts"),
    [
        ("tests.frontend_cases", [f"tests.test_frontend_{i}" for i in range(1, 5)]),
        ("tests.step_constants_cases", [f"tests.test_step_constants_{i}" for i in range(1, 4)]),
    ],
)
def test_split_modules_export_every_defined_test_once(definitions, parts):
    expected = _tests(definitions)
    exported = sorted(test for part in parts for test in _tests(part))
    assert exported == expected
