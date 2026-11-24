"""Planted faults: every check registers a fault it must fire on and a clean case it must stay silent on.
`tests/test_plants.py` finds the checks by introspection and runs both; one module per area, keyed by the check's
``"module:qualname"``."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Plant:
    """``fault`` and ``clean`` call the check and return its verdict; ``fired`` reads a verdict (None: by its type,
    `tests.test_plants.reading`); a guard names what it ``raises`` on the fault and returns on the clean case."""
    fault: Callable[[], Any]
    clean: Callable[[], Any]
    fired: Callable[[Any], bool] | None = None
    raises: type[BaseException] | None = None
    slow: bool = False


def merged(*areas: dict[str, Plant]) -> dict[str, Plant]:
    plants = {}
    for area in areas:
        if twice := plants.keys() & area.keys():
            raise ValueError(f"planted twice: {sorted(twice)}")
        plants |= area
    return plants
