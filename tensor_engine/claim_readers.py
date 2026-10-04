"""Which engine code reads each claim, generated from the registries: the primitives (`primitives.PRIMITIVES`, with
their declared ``claims``), the shared rule helpers (`rules`) and the optimizer transforms (`calculus`, and the modules
defining transforms of their own, e.g. `update_norms`).

The claims' generated Lean files print it under each claim (`claims.core.Claim.lean`), so the link from a proved claim
to the code that reads it cannot drift: a reader is a function whose code names the claim (found by parsing it, not by
matching text, so comments and docstrings do not count). A claim a primitive declares but reads only indirectly (e.g.
the act primitive's per-activation forward claims, looked up from `activations`) is read by the primitive's class.
"""
from __future__ import annotations

import ast
import inspect
import textwrap
from functools import cache
from types import FunctionType, ModuleType


def _names(fn) -> set[str]:
    """The identifiers a function's code uses (names and attribute names)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
           {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}


def _functions(owner) -> list[tuple[str, FunctionType]]:
    """(name, function) of the methods (incl. properties, static / class methods) a class defines itself, or of the
    functions a module defines itself, in definition order. Generated methods (a dataclass's __init__, __eq__, ...)
    have no source of their own and are skipped."""
    module = owner if isinstance(owner, ModuleType) else inspect.getmodule(owner)
    out = []
    for name, value in vars(owner).items():
        if isinstance(value, (staticmethod, classmethod)):
            value = value.__func__
        elif isinstance(value, property):
            value = value.fget
        own = isinstance(value, FunctionType) and value.__code__.co_filename == module.__file__
        if own:
            out.append((name, value))
    return out


def _module_label(module: ModuleType) -> str:
    return module.__name__.removeprefix("tensor_engine.")


@cache
def readers() -> dict[str, tuple[str, ...]]:
    """Claim (its `Claim.name`) -> the engine functions that read it (labels such as
    ``primitives.linear.Linear.forward``)."""
    from . import calculus, claims, rules, step_constants
    from .claims.core import Claim
    from .primitives import PRIMITIVES
    names = {name for name, value in vars(claims).items() if isinstance(value, Claim)}
    found: dict[str, list[str]] = {}

    def scan(label: str, fn) -> set[str]:
        used = _names(fn) & names
        for claim in used:
            found.setdefault(claim, []).append(label)
        return used

    for primitive in PRIMITIVES.values():
        cls = type(primitive)
        module = inspect.getmodule(cls)
        prefix = _module_label(module)
        read = set()
        for name, fn in _functions(cls):
            read |= scan(f"{prefix}.{cls.__name__}.{name}", fn)
        for name, fn in _functions(module):
            read |= scan(f"{prefix}.{name}", fn)
        for claim in set(cls.claims) - read:          # declared, read indirectly
            found.setdefault(claim, []).append(f"{prefix}.{cls.__name__}")
    for name, fn in _functions(rules):
        scan(f"rules.{name}", fn)
    for name, fn in _functions(step_constants):
        scan(f"step_constants.{name}", fn)
    transform_modules = {}           # the transforms' modules (calculus, and those defining transforms of their own)
    for cls in calculus._TRANSFORMS:
        module = inspect.getmodule(cls)
        transform_modules.setdefault(module.__name__, module)
        for name, fn in _functions(cls):
            scan(f"{_module_label(module)}.{cls.__name__}.{name}", fn)
    for module in transform_modules.values():
        for name, fn in _functions(module):
            scan(f"{_module_label(module)}.{name}", fn)
    by_claim: dict[str, list[str]] = {}       # keyed by the claim's own (Lean) name
    for attr, labels in sorted(found.items()):
        by_claim.setdefault(getattr(claims, attr).name, []).extend(labels)
    return {claim: tuple(dict.fromkeys(labels)) for claim, labels in by_claim.items()}
