"""Planted faults of the soundness guards and tests of the other refusals (`tests/test_plants.py`): one module per area,
each a `CASES` dict keyed ``"module:qualname"``: a guard's `Plant`s, or a refusal's `Refusal`s."""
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
    core: bool = False        # needs the built verified core (`tools/build_core.py`; `test_core` requires it with Lean)


@dataclass(frozen=True)
class Refusal:
    """``drive`` reaches the refusal and returns what it returned; it ``raises`` that refusal (None: returns a verdict,
    read by ``fired``, else by its type)."""
    drive: Callable[[], Any]
    raises: type[BaseException] | None = None
    fired: Callable[[Any], bool] | None = None
    core: bool = False


def merged(*areas: dict) -> dict[str, tuple]:
    cases = {}
    for area in areas:
        if twice := cases.keys() & area.keys():
            raise ValueError(f"registered twice: {sorted(twice)}")
        cases |= {key: found if isinstance(found, tuple) else (found,) for key, found in area.items()}
    return cases


def _each(faults, raises) -> list[tuple[tuple, type[BaseException]]]:
    """Each argument tuple of ``faults`` with its refusal: ``raises`` is every one's or a tuple of each one's (a dict
    ``faults`` maps each to its own)."""
    if isinstance(faults, dict):
        faults, raises = tuple(faults), tuple(faults.values())
    faults = tuple(faults)
    return list(zip(faults, raises if isinstance(raises, tuple) else (raises,) * len(faults), strict=True))


def guards(check, clean: tuple, faults, raises=ValueError) -> tuple[Plant, ...]:
    """One plant per argument tuple of ``faults`` against ``check(*clean)``; ``raises`` as `_each`'s."""
    return tuple(Plant(lambda a=a: check(*a), lambda: check(*clean), raises=e) for a, e in _each(faults, raises))


def refusals(check, faults, raises=ValueError) -> tuple[Refusal, ...]:
    """One refusal test per argument tuple of ``faults``; ``raises`` as `_each`'s."""
    return tuple(Refusal(lambda a=a: check(*a), e) for a, e in _each(faults, raises))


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
