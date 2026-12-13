"""Registered kinds' rules come only from their `Primitive.defn`, their required declarations and the allowlisted
entries of `primitive_hooks.json`, which only shrink, by hand (todo O38). The allowlist has two keys: "hooks", name ->
registered kinds whose resolution of it is not `Primitive`'s own, and "dispatch", file -> kind -> count of comparisons
of an `.kind` with that kind's name outside `primitives/`.

A hook is every non-dunder name of `Primitive` or of a mixin of a registered kind (a class in its MRO that is no
`Primitive` subclass) except: its annotation-only declarations (assumes, sums, rule_set, ...), which every new kind sets;
`defn` (the target); `claims` (the registry tying rules to Lean claims); `conformance_case` (every primitive has one).
A new kind declares those plus its `defn`; everything else comes from the Defn or refuses.
Test-side audit: its planted and clean cases are in this file (`tests/plants` finds checks by name in shipped sources
and in a fixed list of audits)."""
import ast
import inspect
import json
from pathlib import Path

from tensor_engine.primitives import KINDS, PRIMITIVES
from tensor_engine.primitives.base import Primitive

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = json.loads(Path(__file__).with_name("primitive_hooks.json").read_text())
PUT_IN_DEFN = "put this in the kind's Defn (`Primitive.defn`), not in a hand-written rule"
NOT_RULES = {"defn", "claims", "conformance_case"}


def hook_names(base: type, primitives: dict) -> set[str]:
    kinds = {type(p) for p in primitives.values()}
    mixins = {c for kind in kinds for c in kind.__mro__ if c not in base.__mro__ and not issubclass(c, base)}
    names = {name for c in (*base.__mro__, *mixins) for name in (*vars(c), *inspect.get_annotations(c))}
    declared = {name for name in inspect.get_annotations(base) if name not in vars(base)}
    return {name for name in names if not name.startswith("__")} - declared - NOT_RULES


def owner(cls: type, name: str) -> type | None:
    return next((c for c in cls.__mro__ if name in vars(c)), None)


def overrides(base: type, primitives: dict) -> dict[str, list[str]]:
    found = {hook: sorted(kind for kind, p in primitives.items() if owner(type(p), hook) not in (None, base))
             for hook in sorted(hook_names(base, primitives))}
    return {hook: kinds for hook, kinds in found.items() if kinds}


def instance_attributes(base: type, primitives: dict) -> list[str]:
    hooks = hook_names(base, primitives)
    return [f"{kind}.{hook}: an instance attribute, {PUT_IN_DEFN}"
            for kind, p in primitives.items() for hook in sorted(hooks & vars(p).keys())]


def problems(found: dict[str, list[str]], allowed: dict[str, list[str]]) -> list[str]:
    new = [f"{kind}.{hook}: {PUT_IN_DEFN}" for hook, kinds in found.items()
           for kind in kinds if kind not in allowed.get(hook, ())]
    stale = [f"{kind}.{hook}: no longer overrides it, delete it from primitive_hooks.json"
             for hook, kinds in allowed.items() for kind in kinds if kind not in found.get(hook, ())]
    return new + stale


def dispatch_sites(source: str, kinds) -> dict[str, int]:
    """The kind names ``source`` compares an expression ending in `.kind` with (`==`, `in (...)`), and how often."""
    def names(node):
        if isinstance(node, ast.Constant):
            return [node.value]
        return [name for e in node.elts for name in names(e)] if isinstance(node, (ast.Tuple, ast.List, ast.Set)) else []
    found: dict[str, int] = {}
    for node in ast.walk(ast.parse(source)):
        operands = [node.left, *node.comparators] if isinstance(node, ast.Compare) else []
        if any(isinstance(o, ast.Attribute) and o.attr == "kind" for o in operands):
            for name in (n for o in operands for n in names(o) if n in kinds):
                found[name] = found.get(name, 0) + 1
    return found


def dispatch_problems(found: dict[str, dict[str, int]], allowed: dict[str, dict[str, int]]) -> list[str]:
    pairs = {(file, kind) for table in (found, allowed) for file, counts in table.items() for kind in counts}
    return [f"{file}: {kind} compared {n} times (allowed {m}): "
            + (PUT_IN_DEFN if n > m else "delete the shrunk entry from primitive_hooks.json")
            for file, kind in sorted(pairs)
            if (n := found.get(file, {}).get(kind, 0)) != (m := allowed.get(file, {}).get(kind, 0))]


def dispatch(root: Path = ROOT / "tensor_engine") -> dict[str, dict[str, int]]:
    sites = {path.relative_to(ROOT).as_posix(): dispatch_sites(path.read_text(encoding="utf8"), KINDS)
             for path in sorted(root.rglob("*.py")) if "primitives" not in path.relative_to(root).parts}
    return {file: counts for file, counts in sites.items() if counts}


def test_registered_kinds_get_their_rules_from_their_defn_beyond_the_allowlist():
    assert not problems(overrides(Primitive, PRIMITIVES), ALLOWED["hooks"])
    assert not instance_attributes(Primitive, PRIMITIVES)


def test_no_kind_name_is_compared_outside_primitives_beyond_the_allowlist():
    assert not dispatch_problems(dispatch(), ALLOWED["dispatch"])


class Base:
    kind: str
    claims = ()
    flag: bool = False

    def hook(self): ...

    def defn(self): ...

    def conformance_case(self): ...


class Extra:
    def extra_rule(self): ...


class Mid(Base):
    def hook(self): ...


class Declaring(Base):
    kind = "declaring"
    claims = ("claim",)

    def defn(self): ...

    def conformance_case(self): ...


def planted(**classes) -> dict:
    return {kind: cls() for kind, cls in classes.items()}


def test_the_audit_fires_on_a_new_override_a_new_mixin_and_an_instance_attribute_and_is_silent_on_clean_kinds():
    class Setting(Base):
        flag = True

    class Mixed(Extra, Base):
        pass

    class Inheriting(Mid):
        pass

    clean = planted(declaring=Declaring, clean=Base)
    assert problems(overrides(Base, clean), {}) == []
    assert problems(overrides(Base, planted(setting=Setting)), {}) == [f"setting.flag: {PUT_IN_DEFN}"]
    assert problems(overrides(Base, planted(mixed=Mixed)), {}) == [f"mixed.extra_rule: {PUT_IN_DEFN}"]
    assert problems(overrides(Base, planted(mid=Mid)), {"hook": ["mid"]}) == []
    assert problems(overrides(Base, planted(mid=Mid, inheriting=Inheriting)), {"hook": ["mid"]}) == [
        f"inheriting.hook: {PUT_IN_DEFN}"]
    [stale] = problems(overrides(Base, clean), {"hook": ["mid"]})
    assert "no longer overrides" in stale
    assert instance_attributes(Base, clean) == []
    with_instance = planted(clean=Base)
    with_instance["clean"].hook = lambda: None
    assert instance_attributes(Base, with_instance) == [f"clean.hook: an instance attribute, {PUT_IN_DEFN}"]


def test_the_dispatch_scan_fires_on_a_new_comparison_and_is_silent_on_clean_sources():
    kinds = {"linear", "act"}
    source = 'def f(op, x):\n    return op.kind == "linear" or op.kind in ("act", "other") or x == "linear" or {"act": 1}\n'
    found = {"f.py": dispatch_sites(source, kinds)}
    assert found == {"f.py": {"linear": 1, "act": 1}}
    assert dispatch_problems(found, {"f.py": {"linear": 1, "act": 1}}) == []
    assert "act compared 1 times (allowed 0)" in dispatch_problems(found, {"f.py": {"linear": 1}})[0]
    assert "delete the shrunk entry" in dispatch_problems(found, {"f.py": {"linear": 2, "act": 1}})[0]
