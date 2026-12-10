"""Planted faults (`tests/test_plants.py`): one module per area, each a `PLANTS` dict keyed ``"module:qualname"``."""
from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from unittest import mock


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
    corpus: bool = False      # needs `tests/requirements-corpus.txt` (the `corpus` mark)
    core: bool = False        # needs the built verified core (`tools/build_core.py`; `test_core` requires it with Lean)


def merged(*areas: dict[str, Plant | tuple[Plant, ...]]) -> dict[str, tuple[Plant, ...]]:
    plants = {}
    for area in areas:
        if twice := plants.keys() & area.keys():
            raise ValueError(f"planted twice: {sorted(twice)}")
        plants |= {key: found if isinstance(found, tuple) else (found,) for key, found in area.items()}
    return plants


def guards(check, clean: tuple, faults, raises=ValueError, slow: bool = False) -> tuple[Plant, ...]:
    """One plant per argument tuple of ``faults`` against ``check(*clean)``; ``raises``: every fault's refusal or a
    tuple of each one's (a dict ``faults`` maps each to its own)."""
    if isinstance(faults, dict):
        faults, raises = tuple(faults), tuple(faults.values())
    faults = tuple(faults)
    each = raises if isinstance(raises, tuple) else (raises,) * len(faults)
    return tuple(Plant(lambda a=a: check(*a), lambda: check(*clean), raises=e, slow=slow)
                 for a, e in zip(faults, each, strict=True))


def calls(owner, name: str, run) -> list[tuple[tuple, dict]]:
    """The (args, kwargs) of every call of ``owner.name`` while ``run()`` runs (a method's with its instance)."""
    seen, real = [], getattr(owner, name)

    def spy(*args, **kwargs):
        seen.append((args, kwargs))
        return real(*args, **kwargs)
    static = isinstance(inspect.getattr_static(owner, name), staticmethod)
    with mock.patch.object(owner, name, staticmethod(spy) if static else spy):
        run()
    return seen


def raiser(error: BaseException) -> Callable[..., Any]:
    """A function raising ``error`` whatever its arguments."""
    def raising(*args, **kwargs):
        raise error
    return raising
