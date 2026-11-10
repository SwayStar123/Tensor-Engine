"""Which engine code reads each claim: one parse (no import, so no torch) of every `tensor_engine` module outside
`claims/` (the claims state each other, which is not engine reading). A reader is a function or method whose code
names the claim or reads a dataclass field a call fills with its name (``Activation.second_moment_claim``); module-level
code is not scanned and a nested function counts with its enclosing one. The attainment table's forward lower-bound
claims (`positivity.ATTAINS`) are read where the solver consults them. Printed under each claim and used by the
formalization map; `used_by_references` / `resolves` check the `used_by` links."""
from __future__ import annotations

import ast
import importlib
import re
from functools import cache
from pathlib import Path

PACKAGE = Path(__file__).parent
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _label(path: Path) -> str:
    return ".".join(path.relative_to(PACKAGE).with_suffix("").parts)


def _names(node: ast.AST) -> set[str]:
    """The identifiers a function's code uses (names and attribute names)."""
    return {n.id if isinstance(n, ast.Name) else n.attr
            for n in ast.walk(node) if isinstance(n, (ast.Name, ast.Attribute))}


def _all_sources() -> list[Path]:
    return [path for path in sorted(PACKAGE.rglob("*.py")) if path != Path(__file__)]  # test-select: tensor_engine


def engine_sources() -> list[Path]:
    """The modules whose functions read claims."""
    return [path for path in _all_sources() if path.relative_to(PACKAGE).parts[0] != "claims"]


def _members(body: list[ast.stmt], prefix: str) -> list[tuple[str, set[str]]]:
    out = []
    for node in body:
        if isinstance(node, _FUNCTIONS):
            out.append((f"{prefix}.{node.name}", _names(node)))
        elif isinstance(node, ast.ClassDef):
            out += _members(node.body, f"{prefix}.{node.name}")
    return out


def claim_names() -> set[str]:
    """The Python names of every claim (attributes of `tensor_engine.claims`)."""
    from . import claims
    from .claims.core import Claim
    return {name for name, value in vars(claims).items() if isinstance(value, Claim)}


def _scan(tree: ast.Module, names: set[str]) -> tuple[dict[str, set[str]], list]:
    """A module's dataclasses' field names, and the calls passing claim names (callee, keyword, claims) in keywords."""
    dataclasses_: dict[str, set[str]] = {}
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and any("dataclass" in ast.unparse(d) for d in node.decorator_list):
            dataclasses_[node.name] = {m.target.id for m in node.body
                                       if isinstance(m, ast.AnnAssign) and isinstance(m.target, ast.Name)}
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                values = kw.value.elts if isinstance(kw.value, ast.Tuple) else [kw.value]
                if held := {v.value for v in values if isinstance(v, ast.Constant)} & names:
                    calls.append((ast.unparse(node.func).rpartition(".")[2], kw.arg, held))
    return dataclasses_, calls


def _facts(path: Path, names: set[str]) -> tuple[list[tuple[str, set[str]]], dict[str, set[str]], list]:
    """One parse of an engine module: its functions and the methods of its classes (nested ones too) as (label,
    identifiers its code uses), then `_scan`."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return (_members(tree.body, _label(path)), *_scan(tree, names))


def module_functions(path: Path) -> list[tuple[str, set[str]]]:
    return _facts(path, claim_names())[0]


def _claim_fields(scans) -> dict[str, set[str]]:
    dataclasses_ = {name: fields for classes, _ in scans for name, fields in classes.items()}
    fields: dict[str, set[str]] = {}
    for _, calls in scans:
        for callee, arg, held in calls:
            if arg in dataclasses_.get(callee, ()):
                fields.setdefault(arg, set()).update(held)
    return fields


def claim_fields(paths: list[Path]) -> dict[str, set[str]]:
    """Dataclass field -> the claims (Python names) some call of that dataclass passes in it as a string (or tuple of
    strings), e.g. ``second_moment_claim`` of `Activation`."""
    names = claim_names()
    return _claim_fields([_scan(ast.parse(path.read_text(encoding="utf-8")), names) for path in paths])


def claims_read(used: set[str], names: set[str], fields: dict[str, set[str]]) -> set[str]:
    """The claims code using the identifiers ``used`` reads: by name, or through a dataclass field."""
    return (used & names).union(*(fields.get(name, set()) for name in used))


@cache
def _modules() -> list[str]:
    """The dotted names (relative to tensor_engine) of every engine module, subpackages included."""
    return [_label(path).removesuffix(".__init__") for path in _all_sources()]


@cache
def _classes() -> dict[str, list[tuple[str, set[str]]]]:
    """Class name -> (defining module, the members the source gives it: methods, class variables, annotated fields and
    ``self.x`` assignments) for every engine class, nested ones included."""
    out: dict[str, list[tuple[str, set[str]]]] = {}
    for path in _all_sources():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef):
                members = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
                members |= {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)
                            and isinstance(n.ctx, ast.Store)}
                members |= {n.name for n in ast.walk(node) if isinstance(n, _FUNCTIONS)}
                out.setdefault(node.name, []).append((_label(path).removesuffix(".__init__"), members))
    return out


@cache
def _lean_words() -> set[str]:
    from .claims import LEAN_DIR
    return {w for path in LEAN_DIR.rglob("*.lean")
            for w in re.findall(r"[A-Za-z_][\w']*", path.read_text(encoding="utf-8"))}


def is_lean_name(dotted: str) -> bool:
    """Whether ``dotted`` is a Lean name (``Ops.linear``, ``Pre.scale``): every component an identifier of the Lean
    sources, and its first no engine module or class (a Python-looking reference must resolve in Python)."""
    root = dotted.partition(".")[0]
    python = root in _classes() or any(module.rpartition(".")[2] == root for module in _modules())
    return not python and all(part in _lean_words() for part in dotted.split("."))


def _attributes(obj, attrs: list[str]) -> bool:
    for attr in attrs:
        if not hasattr(obj, attr) and attr not in getattr(obj, "__annotations__", {}):
            return False
        obj = getattr(obj, attr, None)
    return True


def _engine_module(name: str):
    return importlib.import_module("tensor_engine." + name)  # test-select: tensor_engine


def resolves(dotted: str) -> bool:
    """Whether ``dotted`` names an existing object: ``module.attr...`` (``module`` any engine module, by its full dotted
    name or its basename: ``route`` is ``primitives.route``; `tensor_engine.` is optional) or ``Class.attr...`` (any
    engine class; only ``attr``, a member the class's source or an import of it gives, is checked, not what follows)."""
    parts = dotted.removeprefix("tensor_engine.").split(".")
    homes = [(module, parts[1:]) for module in _modules() if module.rpartition(".")[2] == parts[0]]
    homes += [(module, parts[len(module.split(".")):]) for module in _modules()
              if parts[:len(module.split("."))] == module.split(".")]
    found = any(_attributes(_engine_module(module), rest) for module, rest in homes)
    # a nested class (defined in a function or class body) is no module attribute: only its source members count
    return found or any(parts[1] in members or _attributes(getattr(_engine_module(module), parts[0], None), parts[1:2])
                        for module, members in _classes().get(parts[0], []) if len(parts) > 1)


_DOTTED = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)")
_FILE_SUFFIXES = {"py", "md", "lean", "json", "txt", "toml", "yaml", "csv"}


def used_by_references(used_by: str) -> list[str]:
    """The dotted tokens of a claim's ``used_by`` that may name engine code, in order: not prose, which is a single
    letter first (``e.g``, ``w.r.t``, ``p.grown``) or a file name (``x.py``)."""
    return [ref for ref in _DOTTED.findall(used_by)
            if len(ref.partition(".")[0]) > 1 and ref.rpartition(".")[2] not in _FILE_SUFFIXES]


@cache
def readers() -> dict[str, tuple[str, ...]]:
    """Claim (its `Claim.name`) -> the engine functions that read it (labels such as
    ``primitives.linear.Linear.rule_set.forward``)."""
    from . import claims, rulelang
    from .claims.attainment import attains_table
    from .primitives import PRIMITIVES
    names = claim_names()
    facts = [_facts(path, names) for path in engine_sources()]
    fields = _claim_fields([fact[1:] for fact in facts])
    found: dict[str, list[str]] = {}
    read_by: dict[str, set[str]] = {}
    for functions, _, _ in facts:
        for label, used in functions:
            read_by[label] = claims_read(used, names, fields)
            for claim in sorted(read_by[label]):
                found.setdefault(claim, []).append(label)
    for primitive in PRIMITIVES.values():
        cls = type(primitive)
        prefix = cls.__module__.removeprefix("tensor_engine.")
        read = set().union(*(claims_read for label, claims_read in read_by.items()
                             if label.startswith(f"{prefix}.{cls.__name__}.") or label.rpartition(".")[0] == prefix))
        if "rule_set" in vars(cls):                   # its rules in the rule language (`rulelang`) name claims as data
            for direction in rulelang.DIRECTIONS:
                for claim in primitive.rule_set.claims(direction):
                    found.setdefault(claim, []).append(f"{prefix}.{cls.__name__}.rule_set.{direction}")
                    read.add(claim)
        for claim in set(cls.claims) - read:          # declared, read indirectly
            found.setdefault(claim, []).append(f"{prefix}.{cls.__name__}")
    by_claim: dict[str, list[str]] = {}       # keyed by the claim's own (Lean) name
    for attr, labels in sorted(found.items()):
        by_claim.setdefault(getattr(claims, attr).name, []).extend(labels)
    # the attainment table (`positivity.ATTAINS`) names lower-bound claims as data; the solver consults its forward
    # entries only (`claims.attainment.forward_attained`), so those claims are read where that is called
    tabled = sorted({detail for key, (how, detail) in attains_table().items()
                     if how == "lower" and key[1] == "forward"})
    consulted = [label for functions, _, _ in facts for label, used in functions
                 if {"attains_table", "forward_attained"} <= used]
    for claim in tabled:
        by_claim.setdefault(claim, []).extend(consulted)
    return {claim: tuple(dict.fromkeys(labels)) for claim, labels in by_claim.items()}
