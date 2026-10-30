"""Emit the registry's rule sets as Lean data (`formal/TensorEngine/Rules/Gen.lean`), run by `Rules/Lang.lean`."""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

from . import (DIRECTIONS, Absent, Acting, And, Attr, Case, Cat, Change, Claim, Coef, Do, Each, EffectiveCount, Else,
               Emit, Expr, Fail, Flag, If, Input, Item, Le, Let, MaxOf, Need, Not, Or, PropagationGain, Prune, Ref,
               Regime, Require, RuleSet, Saturate, Scale, Str, StrIn, Sub, Sum, SumGains, Term, Unit, UpdateGains, Var,
               walk)

LEAVES = (Input, Change, Var, Item, Attr, Unit)       # not worth a name of their own
TARGET = Path(__file__).resolve().parents[2] / "formal" / "TensorEngine" / "Rules" / "Gen.lean"


def camel(name: str) -> str:
    """`param_fan_in` -> `paramFanIn`: a vocabulary name's Lean constructor."""
    head, *rest = name.split("_")
    return head + "".join(w.capitalize() for w in rest)


def _string(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def str_(s) -> str:
    return f"(.var .{camel(s.name)})" if isinstance(s, Str) else f"(.lit {_string(s)})"


def _fold(op: str, parts: tuple, names: dict, empty: str | None = None) -> str:
    if not parts:
        if empty is None:
            raise ValueError(f"{op} of no parts")
        return empty
    out = expr(parts[0], names)
    for part in parts[1:]:
        out = f"(.{op} {out} {expr(part, names)})"
    return out


# the change channels the Lean model has (`Rules/Delta.lean`, `Rules/Sweep.lean`): one propagated channel, decision B
# (docs/formalization.md "Depth coherence gap"); a condition is read on these only
LEAN_CHANNELS = ("shared", "local", "prop", "noise", "example_noise", "deviation")


def lean_holds(c) -> bool | None:
    """Whether ``c`` holds on every channel of the Lean model (True), on none (False), or depends (None)."""
    if isinstance(c, StrIn) and isinstance(c.s, Str) and c.s.name == "channel":
        modelled = set(c.values) & set(LEAN_CHANNELS)
        return False if not modelled else True if modelled == set(LEAN_CHANNELS) else None
    if isinstance(c, Not):
        inner = lean_holds(c.c)
        return None if inner is None else not inner
    if isinstance(c, (And, Or)):
        a, b = lean_holds(c.a), lean_holds(c.b)
        absorbing = isinstance(c, Or)          # True absorbs an Or, False an And
        if absorbing in (a, b):
            return absorbing
        return None if None in (a, b) else not absorbing
    return None


def lean_view(node):
    """What the Lean model reads at ``node`` (`expr`, `cond`, `walk`): an `If` whose condition is decided on its
    channels is the arm taken, an `And` / `Or` with a side neutral there is its other side."""
    while True:
        if isinstance(node, If) and (holds := lean_holds(node.cond)) is not None:
            node = node.then if holds else node.orelse
        elif isinstance(node, (And, Or)) and lean_holds(node.a) is isinstance(node, And):
            node = node.b
        elif isinstance(node, (And, Or)) and lean_holds(node.b) is isinstance(node, And):
            node = node.a
        else:
            return node


def expr(n, names: dict | None = None) -> str:
    """The Lean `Expr` of a rule expression; ``names``: id of a node -> the Lean definition that stands for it."""
    names = names or {}
    n = lean_view(n)
    if id(n) in names:
        return names[id(n)]
    if isinstance(n, Input):
        return f"(.input {n.index})"
    if isinstance(n, Change):
        return f"(.change {n.index})"
    if isinstance(n, Var):
        return f"(.var .{camel(n.name)})"
    if isinstance(n, Item):
        return f"(.item .{n.what})"
    if isinstance(n, Each):
        return f"(.each {n.first} {expr(n.body, names)})"
    if isinstance(n, Attr):
        return f"(.attr .{camel(n.name)})"
    if isinstance(n, Unit):
        return ".unit"
    if isinstance(n, Sum):
        return _fold("sum", n.parts, names)
    if isinstance(n, Cat):
        return _fold("cat", n.parts, names, ".none")
    if isinstance(n, Sub):
        return f"(.sub {expr(n.a, names)} {expr(n.b, names)})"
    if isinstance(n, Scale):
        return f"(.scale Claims.{n.claim} {_string(n.constant)} {expr(n.e, names)})"
    if isinstance(n, Coef):
        return f"(.coef Claims.{n.claim} {n.term} {_string(n.input)} {expr(n.e, names)})"
    if isinstance(n, MaxOf):
        return f"(.maxOf {expr(n.e, names)})"
    if isinstance(n, Prune):
        return f"(.prune {expr(n.e, names)})"
    if isinstance(n, EffectiveCount):
        return f"(.effectiveCount {expr(n.size, names)} {str_(n.how)})"
    if isinstance(n, Saturate):
        return f"(.saturate {expr(n.a, names)} {expr(n.b, names)})"
    if isinstance(n, Else):
        return f"(.orElse {expr(n.a, names)} {expr(n.b, names)})"
    if isinstance(n, Claim):
        args = ".nil"
        for name, e in reversed(n.args):
            args = f"(.cons {_string(name)} {expr(e, names)} {args})"
        return f"(.claim Claims.{n.name} {args} {'true' if n.present else 'false'})"
    if isinstance(n, Term):
        count = "none" if n.count is None else f"(some {n.count})"
        return f"(.term {expr(n.e, names)} {n.index} {count})"
    if isinstance(n, If):
        return f"(.ite {cond(n.cond, names)} {expr(n.then, names)} {expr(n.orelse, names)})"
    if isinstance(n, Case):
        cases = ".nil"
        for values, e in reversed(n.cases):
            cases = f"(.cons [{', '.join(map(_string, values))}] {expr(e, names)} {cases})"
        return f"(.case {str_(n.s)} {cases})"
    if isinstance(n, Need):
        return f"(.need {expr(n.e, names)} {_string(n.what)})"
    if isinstance(n, Let):
        return f"(.letE {_string(n.name)} {expr(n.value, names)} {expr(n.body, names)})"
    if isinstance(n, Ref):
        return f"(.ref {_string(n.name)})"
    if isinstance(n, Require):
        return f"(.require {expr(n.e if isinstance(n.bound, Unit) else Sub(n.e, n.bound), names)})"
    if isinstance(n, Fail):
        return f"(.fail {_string(n.what)})"
    if isinstance(n, Regime):
        operand = "(.orElse (.var .sigma) (.var .grown))" if n.input_index is None else f"(.input {n.input_index})"
        return f"(.regime {operand} {expr(n.gain, names)} {'true' if n.saturates else 'false'})"
    if isinstance(n, Emit):
        return f"(.emit {_string(n.channel)} {expr(n.e, names)})"
    if isinstance(n, Acting):        # decision B: Lean's one propagated channel reads both parts
        return expr(n.e, names)
    if isinstance(n, Do):
        return f"(.seq {expr(n.effect, names)} {expr(n.then, names)})"
    if isinstance(n, UpdateGains):
        return (f"(.updateGains {expr(n.fan_in, names)} {expr(n.fan_out, names)} {str_(n.how)} "
                f"{expr(n.positions, names)} {expr(n.rank, names)})")
    if isinstance(n, SumGains):
        return f"(.sumGains {expr(n.size, names)} {str_(n.how)})"
    if isinstance(n, PropagationGain):
        return f"(.propagationGain {expr(n.fan_in, names)} {expr(n.fan_out, names)} {expr(n.share, names)})"
    raise TypeError(n)


def cond(c, names: dict | None = None) -> str:
    c = lean_view(c)
    if isinstance(c, Absent):
        return f"(.absent {expr(c.e, names)})"
    if isinstance(c, Flag):
        return f"(.flag .{camel(c.name)})"
    if isinstance(c, StrIn):          # a channel read on the model's channels only
        values = [v for v in c.values if not (isinstance(c.s, Str) and c.s.name == "channel") or v in LEAN_CHANNELS]
        return f"(.strIn {str_(c.s)} [{', '.join(map(_string, values))}])"
    if isinstance(c, Le):
        return f"(.le {expr(c.a, names)} {expr(c.b, names)})"
    if isinstance(c, Not):
        return f"(.not {cond(c.c, names)})"
    if isinstance(c, And):
        return f"(.and {cond(c.a, names)} {cond(c.b, names)})"
    if isinstance(c, Or):
        return f"(.or {cond(c.a, names)} {cond(c.b, names)})"
    raise TypeError(c)


def dispatch() -> dict[str, dict[str, RuleSet]]:
    """Direction -> kind -> the rule set that kind's primitive runs for it (one it does not override)."""
    from ..primitives import PRIMITIVES
    return {d: {kind: p.rule_set for kind, p in sorted(PRIMITIVES.items()) if p.runs_rule_set(d)} for d in DIRECTIONS}


def rule_sets() -> list[RuleSet]:
    """The registry's rule sets, by name."""
    found = {id(rs): rs for kinds in dispatch().values() for rs in kinds.values()}
    sets = sorted(found.values(), key=lambda rs: rs.name)
    names = [rs.name for rs in sets]
    if len(set(names)) != len(names):
        raise ValueError(f"two rule sets share a name: {names}")
    return sets


def arms(rs: RuleSet, view=lean_view) -> dict[tuple, tuple]:
    """Every branch arm of ``rs`` the Lean model reads (through ``view``), per direction: (rule set, direction, id of
    the `If` or `Case`, arm) as `semantics.record_branches` records it -> (rule set, direction, label, arm), the label
    being the Lean text of the condition (numbered when it repeats within the direction)."""
    out = {}
    for direction, roots in rs.roots():
        seen: dict = {}
        for root in roots:
            for node in walk(root, view):
                if isinstance(node, (If, Case)) and (rs.name, direction, id(node)) not in seen:
                    text = cond(node.cond) if isinstance(node, If) else f"case {str_(node.s)}"
                    count = sum(t == text for t in seen.values()) + 1
                    seen[rs.name, direction, id(node)] = text
                    label = text if count == 1 else f"{text} #{count}"
                    for arm in (("true", "false") if isinstance(node, If) else node.arms()):
                        out[rs.name, direction, id(node), arm] = (rs.name, direction, label, arm)
    return out


def named_parts(rs: RuleSet) -> list[tuple[str, str, Expr]]:
    """The composite expressions of ``rs`` its primitive's module names (e.g. `primitives.linear.FAN_IN`), as Lean
    definitions (``linearFanIn``, with the Python name); a part of another module's is that module's."""
    from ..primitives import PRIMITIVES
    module = next(sys.modules[type(p).__module__] for p in PRIMITIVES.values()
                  if p.rule_set is rs and "rule_set" in vars(type(p)))       # the primitive defining it
    used = {id(n) for _, roots in rs.roots() for r in roots for n in walk(r, lean_view)}
    language = {id(v) for v in vars(sys.modules[__package__]).values()}       # e.g. NOTHING: the language's own
    label = module.__name__.removeprefix("tensor_engine.")
    return [(rs.name + "".join(w.capitalize() for w in name.strip("_").lower().split("_")), f"{label}.{name}", v)
            for name, v in vars(module).items()
            if isinstance(v, Expr) and not isinstance(v, LEAVES) and id(v) in used and id(v) not in language]


def parts() -> list[tuple[str, str, Expr]]:
    """Every rule set's named parts, each after the ones it uses."""
    found: dict = {}
    for rs in rule_sets():
        for lean_name, python_name, e in named_parts(rs):
            if id(e) in found and found[id(e)][1] != python_name:
                raise ValueError(f"{python_name} is {found[id(e)][1]}: import the module, not the name")
            found[id(e)] = (lean_name, python_name, e)
    ordered: dict = {}

    def visit(key):
        if key not in ordered:
            for node in list(walk(found[key][2], lean_view))[1:]:
                if id(node) in found:
                    visit(id(node))
            ordered[key] = found[key]
    for key in found:
        visit(key)
    return list(ordered.values())


def _imported(module: str, seen: set | None = None) -> set[str]:
    """The project modules ``module`` imports, transitively (read from the sources)."""
    seen = set() if seen is None else seen
    path = TARGET.parents[2].joinpath(*module.split(".")).with_suffix(".lean")
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("import TensorEngine.") and (name := line.split()[1]) not in seen:
            seen.add(name)
            _imported(name, seen)
    return seen


def imports() -> list[str]:
    """`Rules/Lang.lean` and the coefficient modules (`Rules/Claims/`) of the claims the rule sets read that it does
    not already import."""
    names = {name for rs in rule_sets() for name in rs.claims(view=lean_view)}
    claims = {"TensorEngine.Rules.Claims." + "".join(w.capitalize() for w in name.split("_")) for name in names}
    return ["TensorEngine.Rules.Lang", *sorted(claims - _imported("TensorEngine.Rules.Lang"))]


def render() -> str:
    lines = ["/- GENERATED by `python -m tensor_engine.rulelang --write` from the primitives' rule sets",
             "   (`Primitive.rule_set`, `tensor_engine/rulelang`). Do not edit: change the rule and regenerate.",
             "   `tests/test_rulelang.py` checks this file is fresh. -/",
             *(f"import {m}" for m in imports()), "", "namespace TensorEngine.Rules.Gen", "",
             "open TensorEngine.Rules", ""]
    names: dict = {}
    for lean_name, python_name, e in parts():
        lines += [f"/-- `{python_name}` -/", f"def {lean_name} : Expr :=", f"  {expr(e, names)}", ""]
        names[id(e)] = lean_name
    for rs in rule_sets():
        if isinstance(rs.backward, Each):
            backward = f".each {expr(rs.backward.body, names)}"
        else:
            backward = f".inputs [{', '.join(expr(e, names) for e in rs.backward)}]"
        param = "none" if rs.param_activation is None else f"some {expr(rs.param_activation, names)}"
        lines += [f"/-- `{rs.name}` -/", f"@[simp] def {rs.name} : RuleSet where",
                  f"  forward := {expr(rs.forward, names)}", f"  delta := {expr(rs.delta, names)}",
                  f"  backward := {backward}", f"  paramActivation := {param}", ""]
    for direction, kinds in dispatch().items():
        table = textwrap.wrap(", ".join(f"({_string(kind)}, {rs.name})" for kind, rs in kinds.items()), 112,
                              break_long_words=False, break_on_hyphens=False)
        lines += [f"/-- The rule set the primitive of each kind runs for `{direction}` (a kind not listed: a hand-written "
                  "rule). -/", f"@[simp] def {camel(direction)}Table : List (String × RuleSet) :=",
                  "\n".join(("  [" if i == 0 else "   ") + row for i, row in enumerate(table)) + "]", "",
                  f"@[simp] def {camel(direction)}Rules (kind : String) : Option RuleSet := "
                  f"{camel(direction)}Table.lookup kind", ""]
    lines.append("end TensorEngine.Rules.Gen")
    return "\n".join(lines) + "\n"


def write() -> Path:
    TARGET.write_text(render(), encoding="utf-8", newline="\n")
    return TARGET
