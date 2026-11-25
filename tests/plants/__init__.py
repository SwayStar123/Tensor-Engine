"""Planted faults (`tests/test_plants.py`): one module per area, each a `PLANTS` dict keyed ``"module:qualname"``."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Plant:
    """``fault`` and ``clean`` reach the check and return what it returned; ``fired`` reads a fault's verdict and
    ``silent`` a clean one (None: by its type, `tests.test_plants.reading`); a guard names what it ``raises`` on the
    fault and returns on the clean case."""
    fault: Callable[[], Any]
    clean: Callable[[], Any]
    fired: Callable[[Any], bool] | None = None
    silent: Callable[[Any], bool] | None = None
    raises: type[BaseException] | None = None
    slow: bool = False


def merged(*areas: dict[str, Plant | tuple[Plant, ...]]) -> dict[str, tuple[Plant, ...]]:
    plants = {}
    for area in areas:
        if twice := plants.keys() & area.keys():
            raise ValueError(f"planted twice: {sorted(twice)}")
        plants |= {key: found if isinstance(found, tuple) else (found,) for key, found in area.items()}
    return plants
