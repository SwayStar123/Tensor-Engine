"""Which engine code reads each claim, generated from the registries: the primitives (`primitives.PRIMITIVES`, with
their declared ``claims``), the shared rule helpers (`rules`), the optimizer transforms (`calculus`, and the modules
defining transforms of their own, e.g. `update_norms`), and every function and class of the `rule_modules` (the batch /
duration rules `sde`; `calculus`, whose optimizer descriptors read claims too, e.g. the weight decay rule;
`newton_schulz`, the orthogonalisers' declarations; `max_norm`, the comparison of a parameter's use norms; `tangent`,
the executed tangent step; `lipschitz_growth`, the growth exponents of a Lipschitz certificate; `min_width`, the proved
minimal widths).

The claims' generated Lean files print it under each claim (`claims.core.Claim.lean`), so the link from a proved claim
to the code that reads it cannot drift: a reader is a function whose code names the claim (found by parsing it, not by
matching text, so comments and docstrings do not count). A claim a primitive's rule set names (`rulelang`) is read by
that rule (``<Class>.rule_set.<direction>``); one a primitive declares but reads only indirectly, by its class.
"""
from __future__ import annotations

import ast
import inspect
import textwrap
from functools import cache
from types import FunctionType, ModuleType


def function_names(fn) -> set[str]:
    """The identifiers a function's code uses (names and attribute names)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
           {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}


def functions(owner) -> list[tuple[str, FunctionType]]:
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


def rule_modules() -> tuple[ModuleType, ...]:
    """Engine modules outside the primitive / transform registries whose rules read claims (scanned whole: their
    functions and the methods of the classes they define)."""
    from . import calculus, capture, lipschitz_growth, max_norm, min_width, newton_schulz, sde, tangent
    from .precision import accumulation, rounding, stagnation
    from .tp import claim_bridge
    return (sde, calculus, newton_schulz, claim_bridge, capture, max_norm, tangent, lipschitz_growth, min_width,
            stagnation, rounding, accumulation)


def module_functions(module: ModuleType) -> list[tuple[str, FunctionType]]:
    """(label, function) for a module's own functions and the methods of the classes it defines."""
    prefix = _module_label(module)
    out = [(f"{prefix}.{name}", fn) for name, fn in functions(module)]
    for cls_name, cls in vars(module).items():
        if isinstance(cls, type) and cls.__module__ == module.__name__:
            out += [(f"{prefix}.{cls_name}.{name}", fn) for name, fn in functions(cls)]
    return out


def claim_names() -> set[str]:
    """The Python names of every claim (attributes of `tensor_engine.claims`)."""
    from . import claims
    from .claims.core import Claim
    return {name for name, value in vars(claims).items() if isinstance(value, Claim)}


@cache
def readers() -> dict[str, tuple[str, ...]]:
    """Claim (its `Claim.name`) -> the engine functions that read it (labels such as
    ``primitives.linear.Linear.rule_set.forward``)."""
    from . import calculus, claims, rulelang, rules, step_constants
    from .primitives import PRIMITIVES
    names = claim_names()
    found: dict[str, list[str]] = {}
    scanned: set[str] = set()      # labels already read (the transforms are in `calculus`, a rule module, too)

    def scan(label: str, fn) -> set[str]:
        if label in scanned:
            return set()
        scanned.add(label)
        used = function_names(fn) & names
        for claim in used:
            found.setdefault(claim, []).append(label)
        return used

    for primitive in PRIMITIVES.values():
        cls = type(primitive)
        module = inspect.getmodule(cls)
        prefix = _module_label(module)
        read = set()
        for name, fn in functions(cls):
            read |= scan(f"{prefix}.{cls.__name__}.{name}", fn)
        for name, fn in functions(module):
            read |= scan(f"{prefix}.{name}", fn)
        if "rule_set" in vars(cls):                   # its rules in the rule language (`rulelang`) name claims as data
            for direction in rulelang.DIRECTIONS:
                for claim in primitive.rule_set.claims(direction):
                    found.setdefault(claim, []).append(f"{prefix}.{cls.__name__}.rule_set.{direction}")
                    read.add(claim)
        for claim in set(cls.claims) - read:          # declared, read indirectly
            found.setdefault(claim, []).append(f"{prefix}.{cls.__name__}")
    for name, fn in functions(rules):
        scan(f"rules.{name}", fn)
    for name, fn in functions(step_constants):
        scan(f"step_constants.{name}", fn)
    transform_modules = {}           # the transforms' modules (calculus, and those defining transforms of their own)
    for cls in calculus._TRANSFORMS:
        module = inspect.getmodule(cls)
        transform_modules.setdefault(module.__name__, module)
        for name, fn in functions(cls):
            scan(f"{_module_label(module)}.{cls.__name__}.{name}", fn)
    for module in transform_modules.values():
        for name, fn in functions(module):
            scan(f"{_module_label(module)}.{name}", fn)
    for module in rule_modules():
        for label, fn in module_functions(module):
            scan(label, fn)
    by_claim: dict[str, list[str]] = {}       # keyed by the claim's own (Lean) name
    for attr, labels in sorted(found.items()):
        by_claim.setdefault(getattr(claims, attr).name, []).extend(labels)
    return {claim: tuple(dict.fromkeys(labels)) for claim, labels in by_claim.items()}
