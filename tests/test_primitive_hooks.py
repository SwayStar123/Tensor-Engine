"""No new per-kind rule on `Primitive` (todo O38): a registered kind's rule is its `Primitive.defn` term, so a new
override of a method, property or class-level attribute, or a new such name, fails here; `primitive_hooks.json` (name ->
classes defining it) only shrinks, by hand.

A hook is every non-dunder name in `vars(Primitive)` or its annotations except `defn` (the target), `kind` and
`builders` (registration, not rules) and `claims` (the registry tying rules to Lean claims, not a rule). A class
overrides it by naming it in its own body, the kinds' classes and the mixins and bases in their MRO alike.
Test-side audit: its planted and clean cases are in this file (`tests/plants` finds checks by name in shipped sources
and in a fixed list of audits)."""
import inspect
import json
from pathlib import Path

from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.base import Primitive

ALLOWED = json.loads(Path(__file__).with_name("primitive_hooks.json").read_text())
PUT_IN_DEFN = "put this in the kind's Defn (`Primitive.defn`), not in a hook override"


NOT_RULES = {"defn", "kind", "builders", "claims"}


def overrides(base: type, kinds: set[type]) -> dict[str, list[str]]:
    hooks = {name for name in (*vars(base), *inspect.get_annotations(base)) if not name.startswith("__")}
    hooks -= NOT_RULES
    classes = {c for kind in kinds for c in kind.__mro__ if c not in (base, object)}
    found = {hook: sorted(c.__name__ for c in classes if hook in vars(c)) for hook in sorted(hooks)}
    return {hook: names for hook, names in found.items() if names}


def problems(found: dict[str, list[str]], allowed: dict[str, list[str]]) -> list[str]:
    new = [f"{name}.{hook}: {PUT_IN_DEFN}" for hook, names in found.items()
           for name in names if name not in allowed.get(hook, ())]
    stale = [f"{name}.{hook}: no longer overrides it, delete it from primitive_hooks.json"
             for hook, names in allowed.items() for name in names if name not in found.get(hook, ())]
    return new + stale


def test_registered_kinds_override_no_hook_beyond_the_allowlist():
    assert not problems(overrides(Primitive, {type(p) for p in PRIMITIVES.values()}), ALLOWED)


class Base:
    kind: str
    declared: str
    flag: bool = False

    def hook(self): ...

    def defn(self): ...


class Clean(Base):
    pass


class Overriding(Base):
    def hook(self): ...


class DefiningTheTarget(Base):
    def defn(self): ...


class Mixin:
    def hook(self): ...


class SettingFlag(Base):
    flag = True


class Declaring(Base):
    declared = "x"


class Registered(Base):
    kind = "registered"


class ThroughMixin(Mixin, Base):
    pass


class Grown(Base):
    def new_hook(self): ...


class OverridingNew(Grown):
    def new_hook(self): ...


def test_the_audit_fires_on_a_new_override_and_a_stale_entry_and_is_silent_on_clean_kinds():
    assert problems(overrides(Base, {Clean, DefiningTheTarget, Registered}), {}) == []
    assert problems(overrides(Base, {SettingFlag, Declaring}), {}) == [
        f"Declaring.declared: {PUT_IN_DEFN}", f"SettingFlag.flag: {PUT_IN_DEFN}"]
    assert problems(overrides(Base, {Overriding}), {"hook": ["Overriding"]}) == []
    assert problems(overrides(Base, {Overriding}), {}) == [f"Overriding.hook: {PUT_IN_DEFN}"]
    assert problems(overrides(Base, {ThroughMixin}), {}) == [f"Mixin.hook: {PUT_IN_DEFN}"]
    [stale] = problems(overrides(Base, {Clean}), {"hook": ["Overriding"]})
    assert "no longer overrides" in stale


def test_a_new_hook_name_on_the_base_fires():
    assert problems(overrides(Grown, {OverridingNew}), {}) == [f"OverridingNew.new_hook: {PUT_IN_DEFN}"]
