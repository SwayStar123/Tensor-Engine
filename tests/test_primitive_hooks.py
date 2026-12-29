"""Registered kinds' rules come only from their `Primitive.defn`, their required declarations and the allowlisted
entries of `primitive_hooks.json`, which only shrink, by hand: no new per-kind hooks
(per-kind logic goes in the Defn). The allowlist has two keys: "hooks", name ->
registered kinds whose resolution of it is not `Primitive`'s own, and "dispatch", file -> kind -> count of places
outside `primitives/` that name a kind (comparing an `.kind`, an alias of one or `PRIMITIVES[...]` with its name, naming
`Class.kind`, or keying a dict by kind names only).

A hook is every public, non-dunder name of `Primitive` or of any class in a registered kind's MRO (the kind classes,
their bases and their mixins) except: the annotation-only declarations of `Primitive` (assumes, sums, rule_set, ...),
which every new kind sets; a kind's own builders (a static method it lists in `builders`, taking the graph first, which
`Graph` installs); `defn` (the target); `claims` (the registry tying rules to Lean claims); `conformance_case` (every
primitive has one); `surface` (an optional declaration `trace` checks against the term, like `claims`). A new kind declares those plus its `defn`; everything else comes from the Defn or refuses.
No registered primitive has an instance attribute (`tests/primitive_leaks.py` resets them before each test)."""
import ast
import inspect
import json
from pathlib import Path

from tensor_engine.primitives import KINDS, PRIMITIVES
from tensor_engine.primitives.base import Primitive

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = json.loads(Path(__file__).with_name("primitive_hooks.json").read_text())
PUT_IN_DEFN = "put this in the kind's Defn (`Primitive.defn`), not in a hand-written rule"
NOT_RULES = {"defn", "claims", "conformance_case", "surface"}


def hook_names(base: type, primitives: dict) -> set[str]:
    classes = {c for p in primitives.values() for c in type(p).__mro__ if c not in base.__mro__}
    names = {name for c in (*base.__mro__, *classes) for name in (*vars(c), *inspect.get_annotations(c))}
    declared = {name for name in inspect.get_annotations(base) if name not in vars(base)}
    return {name for name in names if not name.startswith("_")} - declared - NOT_RULES


def owner(cls: type, name: str) -> type | None:
    return next((c for c in cls.__mro__ if name in vars(c)), None)


def builds(p, name: str) -> bool:
    raw = inspect.getattr_static(type(p), name, None)
    return (name in getattr(p, "builders", ()) and isinstance(raw, staticmethod)
            and next(iter(inspect.signature(raw.__func__).parameters), None) == "graph")


def overrides(base: type, primitives: dict) -> dict[str, list[str]]:
    found = {hook: sorted(kind for kind, p in primitives.items()
                          if owner(type(p), hook) not in (None, base) and not builds(p, hook))
             for hook in sorted(hook_names(base, primitives))}
    return {hook: kinds for hook, kinds in found.items() if kinds}


def instance_attributes(primitives: dict) -> list[str]:
    return [f"{kind}.{name}: an instance attribute, {PUT_IN_DEFN}" for kind, p in primitives.items() for name in vars(p)]


def problems(found: dict[str, list[str]], allowed: dict[str, list[str]]) -> list[str]:
    new = [f"{kind}.{hook}: {PUT_IN_DEFN}" for hook, kinds in found.items()
           for kind in kinds if kind not in allowed.get(hook, ())]
    stale = [f"{kind}.{hook}: no longer overrides it, delete it from primitive_hooks.json"
             for hook, kinds in allowed.items() for kind in kinds if kind not in found.get(hook, ())]
    return new + stale


class Sites(ast.NodeVisitor):
    """Where a source names a kind: ``found`` counts per kind. ``aliases`` are the names bound from an `.kind` in the
    enclosing functions; ``classes`` map a kind class's name to its kind."""

    def __init__(self, kinds, classes: dict[str, str]):
        self.kinds, self.classes, self.found, self.aliases = kinds, classes, {}, [set()]

    def hit(self, name):
        if name in self.kinds:
            self.found[name] = self.found.get(name, 0) + 1

    def is_class_constant(self, node) -> bool:
        return isinstance(node, ast.Attribute) and node.attr == "kind" and getattr(node.value, "id", None) in self.classes

    def is_kind(self, node) -> bool:
        return (isinstance(node, ast.Attribute) and node.attr == "kind" and not self.is_class_constant(node)
                or isinstance(node, ast.Name) and node.id in self.aliases[-1])

    def visit_FunctionDef(self, node):
        self.aliases.append(set(self.aliases[-1]))
        self.generic_visit(node)
        self.aliases.pop()

    def visit_Assign(self, node):
        for target in node.targets:
            pairs = (zip(target.elts, node.value.elts) if isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple)
                     and len(target.elts) == len(node.value.elts) else [(target, node.value)])
            self.aliases[-1].update(t.id for t, v in pairs if isinstance(t, ast.Name) and self.is_kind(v))
        self.generic_visit(node)

    def visit_Compare(self, node):
        operands = [node.left, *node.comparators]
        if any(map(self.is_kind, operands)):
            for operand in operands:
                for constant in operand.elts if isinstance(operand, (ast.Tuple, ast.List, ast.Set)) else [operand]:
                    if isinstance(constant, ast.Constant):
                        self.hit(constant.value)
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if self.is_class_constant(node):
            self.hit(self.classes[node.value.id])
        self.generic_visit(node)

    def visit_Subscript(self, node):
        if getattr(node.value, "id", getattr(node.value, "attr", None)) == "PRIMITIVES" and isinstance(node.slice, ast.Constant):
            self.hit(node.slice.value)
        self.generic_visit(node)

    def visit_Dict(self, node):
        keys = node.keys
        if keys and all(isinstance(k, ast.Constant) and k.value in self.kinds for k in keys):
            for key in keys:
                self.hit(key.value)
        self.generic_visit(node)


def dispatch_sites(source: str, kinds, classes: dict[str, str]) -> dict[str, int]:
    sites = Sites(kinds, classes)
    sites.visit(ast.parse(source))
    return sites.found


def dispatch_problems(found: dict[str, dict[str, int]], allowed: dict[str, dict[str, int]]) -> list[str]:
    pairs = {(file, kind) for table in (found, allowed) for file, counts in table.items() for kind in counts}
    return [f"{file}: {kind} named {n} times (allowed {m}): "
            + (PUT_IN_DEFN if n > m else "delete the shrunk entry from primitive_hooks.json")
            for file, kind in sorted(pairs)
            if (n := found.get(file, {}).get(kind, 0)) != (m := allowed.get(file, {}).get(kind, 0))]


def dispatch(root: Path = ROOT / "tensor_engine") -> dict[str, dict[str, int]]:
    classes = {type(p).__name__: kind for kind, p in PRIMITIVES.items()}
    sites = {path.relative_to(ROOT).as_posix(): dispatch_sites(path.read_text(encoding="utf8"), KINDS, classes)
             for path in sorted(root.rglob("*.py")) if path.relative_to(root).parts[0] != "primitives"}
    return {file: counts for file, counts in sites.items() if counts}


def test_registered_kinds_get_their_rules_from_their_defn_beyond_the_allowlist():
    assert not problems(overrides(Primitive, PRIMITIVES), ALLOWED["hooks"])
    assert not instance_attributes(PRIMITIVES)


def test_no_kind_name_is_compared_outside_primitives_beyond_the_allowlist():
    assert not dispatch_problems(dispatch(), ALLOWED["dispatch"])


class Base:
    kind: str
    builders: tuple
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
    builders = ("build",)

    @staticmethod
    def build(graph): ...

    claims = ("claim",)

    def defn(self): ...

    def conformance_case(self): ...


def planted(**classes) -> dict:
    return {kind: cls() for kind, cls in classes.items()}


def test_the_audit_fires_on_a_new_override_a_new_method_a_new_mixin_and_an_instance_attribute():
    class Setting(Base):
        flag = True

    class Adds(Base):
        def extra(self): ...

    class Private(Base):
        def _helper(self): ...

    class Mixed(Extra, Base):
        pass

    class Inheriting(Mid):
        pass

    class Borrowing(Base):
        def build(self): ...

    class Disguised(Base):
        builders = ("rule",)

        def rule(self): ...

    clean = planted(declaring=Declaring, clean=Base, private=Private)
    assert problems(overrides(Base, clean), {}) == []
    assert problems(overrides(Base, planted(setting=Setting)), {}) == [f"setting.flag: {PUT_IN_DEFN}"]
    assert problems(overrides(Base, planted(adds=Adds)), {}) == [f"adds.extra: {PUT_IN_DEFN}"]
    assert problems(overrides(Base, planted(mixed=Mixed)), {}) == [f"mixed.extra_rule: {PUT_IN_DEFN}"]
    assert problems(overrides(Base, planted(declaring=Declaring, borrowing=Borrowing)), {}) == [
        f"borrowing.build: {PUT_IN_DEFN}"]
    assert problems(overrides(Base, planted(disguised=Disguised)), {}) == [f"disguised.rule: {PUT_IN_DEFN}"]
    assert problems(overrides(Base, planted(mid=Mid)), {"hook": ["mid"]}) == []
    assert problems(overrides(Base, planted(mid=Mid, inheriting=Inheriting)), {"hook": ["mid"]}) == [
        f"inheriting.hook: {PUT_IN_DEFN}"]
    [stale] = problems(overrides(Base, clean), {"hook": ["mid"]})
    assert "no longer overrides" in stale
    assert instance_attributes(clean) == []
    with_instance = planted(clean=Base)
    with_instance["clean"].anything = 1
    assert instance_attributes(with_instance) == [f"clean.anything: an instance attribute, {PUT_IN_DEFN}"]


SITES = {   # source -> the kinds it names and how often; the scan reads each form below
    'op.kind == "linear"': {"linear": 1},
    'op.kind in ("act", "other")': {"act": 1},
    'x == "linear"': {},
    'def f(op):\n    k, p = op.kind, 1\n    return k == "linear"': {"linear": 1},
    'def f(op):\n    a = op.kind\n    return a == "act"': {"act": 1},
    'def f(op):\n    k = op.kind\ndef g(k):\n    return k == "linear"': {},
    'op.kind == Linear.kind': {"linear": 1},
    'PRIMITIVES["act"]': {"act": 1},
    'primitives.PRIMITIVES["linear"]': {"linear": 1},
    'OTHER["act"]': {},
    '{"linear": 1, "act": 2}': {"linear": 1, "act": 1},
    '{"linear": 1, "other": 2}': {},
    '{"linear": 1, **rest}': {},
}


def test_the_dispatch_scan_fires_on_every_form_and_is_silent_on_clean_sources():
    for source, expected in SITES.items():
        assert dispatch_sites(source, {"linear", "act"}, {"Linear": "linear"}) == expected, source
    found = {"f.py": {"linear": 1, "act": 1}}
    assert dispatch_problems(found, {"f.py": {"linear": 1, "act": 1}}) == []
    assert "act named 1 times (allowed 0)" in dispatch_problems(found, {"f.py": {"linear": 1}})[0]
    assert "delete the shrunk entry" in dispatch_problems(found, {"f.py": {"linear": 2, "act": 1}})[0]
