"""Emit the registry's rule sets as Lean data (`formal/TensorEngine/Rules/Gen.lean`), run by `Rules/Lang.lean`."""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

from ..activations import ACTIVATIONS
from . import (DIRECTIONS, Absent, Acting, And, Attr, Case, Cat, Change, Claim, DeviatingAlong, Deviation, Do, Each,
               EffectiveCount, Else, Emit, Expr, Fail, FixedSums, Flag, If, Input, Item, Le, Let, MaxOf, Need, Not,
               OnCopies, OnTestedInput, Or, PropagationGain, Prune, Ref, Regime, Require, RuleSet, Saturate, Scale, Str,
               StrIn, Sub, Sum, SumGains, Term, Times, Under, Unit, UpdateGains, Var, walk)

LEAVES = (Input, Change, Var, Item, Attr, Unit)       # not worth a name of their own
TARGET = Path(__file__).resolve().parents[2] / "formal" / "TensorEngine" / "Rules" / "Gen.lean"


def camel(name: str) -> str:
    """`param_fan_in` -> `paramFanIn`: a vocabulary name's Lean constructor."""
    head, *rest = name.split("_")
    return head + "".join(w.capitalize() for w in rest)


def _string(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _modelled_axis(axis: str) -> None:
    """The protocol carries each input's copy deviation and fixed sums along the op's `copy_axis` only
    (`Rules/Query.lean`): a read along another attribute cannot be run by the Lean model."""
    if axis != "copy_axis":
        raise ValueError(f"the Lean model reads copies along attrs[copy_axis], not along attrs[{axis}]")


def _rank_argument(rank) -> None:
    """Lean's `updateGains` takes the exact branch only on the literal `Var("rank")` (`Expr.readsRank`), Python on the
    value: a rank read through anything else would split them."""
    if isinstance(rank, Var) and rank.name == "rank":
        return
    if any(isinstance(m, Ref) or (isinstance(m, Var) and m.name == "rank") for m in walk(rank, lean=True)):
        raise ValueError("UpdateGains reads the rank only as the literal Var('rank')")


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


def expr(n, names: dict | None = None) -> str:
    """The Lean `Expr` of a rule expression; ``names``: id of a node -> the Lean definition that stands for it."""
    names = names or {}
    if id(n) in names:
        return names[id(n)]
    if isinstance(n, Input):
        return f"(.input {n.index})"
    if isinstance(n, Change):
        return f"(.change {n.index})"
    if isinstance(n, Var):
        if n.name == "rank":     # `Proofs/Core/Rank.lean`'s `rank_unread` covers only `updateGains`' read of it
            raise ValueError("Var('rank') outside UpdateGains' rank argument")
        return f"(.var .{camel(n.name)})"
    if isinstance(n, Item):
        slot = "none" if n.slot is None else f"(some {_string(n.slot)})"
        return f"(.item .{camel(n.what)} {slot})"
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
        term = "Option.none" if n.term is None else f"(some {n.term})"
        return f"(.scale Claims.{n.claim} {_string(n.name)} {term} {expr(n.e, names)})"
    if isinstance(n, Times):
        return f"(.times {expr(n.e, names)} {str_(n.by)})"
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
        return f"(.claim Claims.{n.name} {_args(n, names)} {'true' if n.present else 'false'})"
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
        return f"(.require {expr(n.e, names)} {expr(n.bound, names)})"
    if isinstance(n, Fail):
        return f"(.fail {_string(n.what)})"
    if isinstance(n, Deviation):
        _modelled_axis(n.axis)
        return f"(.deviation {n.input} {_string(n.axis)} {expr(n.otherwise, names)})"
    if isinstance(n, Regime):
        operand = ("(.orElse (.var .sigma) (.var .grown))" if n.input_index is None
                   else expr(Item("input", n.input_index)) if isinstance(n.input_index, str)
                   else f"(.input {n.input_index})")
        return f"(.regime {operand} {expr(n.gain, names)} {'true' if n.saturates else 'false'} {_string(n.what)})"
    if isinstance(n, Emit):
        return f"(.emit {_string(n.channel)} {expr(n.e, names)})"
    if isinstance(n, Acting):
        routed = f"{_nats(n.init)} {_nats(n.grown)} {'true' if n.decorrelates else 'false'}"
        if isinstance(n.e, Cat):
            parts = ".nil"
            for part in reversed(n.e.parts):
                parts = f"(.cons {expr(part, names)} {parts})"
            return f"(.acting {parts} {routed})"
        return f"(.actingClaim Claims.{n.e.name} {_args(n.e, names)} {routed})"
    if isinstance(n, Do):
        return f"(.seq {expr(n.effect, names)} {expr(n.then, names)})"
    if isinstance(n, (Under, OnTestedInput)):        # the Lean model states no assumptions
        return expr(n.e, names)
    if isinstance(n, UpdateGains):
        _rank_argument(n.rank)
        rank = "(.var .rank)" if isinstance(n.rank, Var) and n.rank.name == "rank" else expr(n.rank, names)
        return (f"(.updateGains {expr(n.fan_in, names)} {expr(n.fan_out, names)} {str_(n.how)} "
                f"{expr(n.positions, names)} {rank} {_string(n.part)})")
    if isinstance(n, SumGains):
        return f"(.sumGains {expr(n.size, names)} {str_(n.how)})"
    if isinstance(n, PropagationGain):
        return (f"(.propagationGain {expr(n.fan_in, names)} {expr(n.fan_out, names)} {expr(n.share, names)} "
                f"{_string(n.part)})")
    raise TypeError(n)


def _args(n: Claim, names: dict) -> str:
    args = ".nil"
    for name, e in reversed(n.args):
        args = f"(.cons {_string(name)} {expr(e, names)} {args})"
    return args


def _nats(indices: tuple[int, ...]) -> str:
    return f"[{', '.join(map(str, indices))}]"


def cond(c, names: dict | None = None) -> str:
    if isinstance(c, Absent):
        return f"(.absent {expr(c.e, names)})"
    if isinstance(c, Flag):
        return f"(.flag .{camel(c.name)})"
    if isinstance(c, DeviatingAlong):
        _modelled_axis(c.axis)
        return f"(.deviatingAlong {_string(c.axis)})"
    if isinstance(c, (OnCopies, FixedSums)):
        _modelled_axis(c.axis)
        return f"(.{'onCopies' if isinstance(c, OnCopies) else 'fixedSums'} {c.input} {_string(c.axis)})"
    if isinstance(c, StrIn):
        return f"(.strIn {str_(c.s)} [{', '.join(map(_string, c.values))}])"
    if isinstance(c, Le):
        return f"(.le {expr(c.a, names)} {expr(c.b, names)})"
    if isinstance(c, Not):
        return f"(.not {cond(c.c, names)})"
    if isinstance(c, And):
        return f"(.and {cond(c.a, names)} {cond(c.b, names)})"
    if isinstance(c, Or):
        return f"(.or {cond(c.a, names)} {cond(c.b, names)})"
    raise TypeError(c)


SELECTED = ("act", "bias", "dropout", "gain", "lerp", "mul", "offset", "scale", "stop_gradient", "stream", "zero")
"""The kinds whose summary `Core/Select.lean` reads from a program (a `#guard` there checks them against its `Summary`):
the checker takes their rules from `Gen.summaryTable`, so the kind tables omit them."""


def _rows(items) -> str:
    table = textwrap.wrap(", ".join(items), 112, break_long_words=False, break_on_hyphens=False)
    return "\n".join(("  [" if i == 0 else "   ") + row for i, row in enumerate(table)) + "]"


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


def arms(rs: RuleSet) -> dict[tuple, tuple]:
    """Every branch arm of ``rs``, per direction: (rule set, direction, id of the `If` or `Case`, arm) as
    `semantics.record_branches` records it -> (rule set, direction, label, arm), the label being the Lean text of the
    condition (numbered when it repeats within the direction)."""
    out = {}
    for direction, roots in rs.roots():
        seen: dict = {}
        for root in roots:
            for node in walk(root, lean=True):
                if isinstance(node, (If, Case)) and (rs.name, direction, id(node)) not in seen:
                    text = cond(node.cond) if isinstance(node, If) else f"case {str_(node.s)}"
                    count = sum(t == text for t in seen.values()) + 1
                    seen[rs.name, direction, id(node)] = text
                    label = text if count == 1 else f"{text} #{count}"
                    for arm in (("true", "false") if isinstance(node, If) else node.arms()):
                        out[rs.name, direction, id(node), arm] = (rs.name, direction, label, arm)
    return out


def named_parts(rs: RuleSet) -> list[tuple[str, str, Expr]]:
    """The composite expressions of ``rs`` its primitive or term compiler names (e.g. `defn.matrix.FAN_IN`), as Lean
    definitions (``linearFanIn``, with the Python name); a part of another module's is that module's."""
    from ..primitives import PRIMITIVES
    module = next(sys.modules[type(p).__module__] for p in PRIMITIVES.values()
                  if p.rule_set is rs and "rule_set" in vars(type(p)))       # the primitive defining it
    used = {id(n) for _, roots in rs.roots() for r in roots for n in walk(r, lean=True)}
    language = {id(v) for v in vars(sys.modules[__package__]).values()}       # e.g. NOTHING: the language's own
    sources = (module,) if rs.source is None else (module, sys.modules[rs.source])
    return [(camel(rs.name) + "".join(w.capitalize() for w in name.strip("_").lower().split("_")),
             f"{source.__name__.removeprefix('tensor_engine.')}.{name}", v)
            for source in sources
            for name, v in vars(source).items()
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
            for node in list(walk(found[key][2], lean=True))[1:]:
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
    names = {name for rs in rule_sets() for name in rs.claims(lean=True)}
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
    names = sorted(ACTIVATIONS)
    if not all(n.isidentifier() for n in names):
        raise ValueError("an activation name is not a wire token")
    for doc, head, items in (
            ("The rule set of each instruction summary (`RuleSet.source`), by the kind that declares it.",
             "@[simp] def summaryTable : List (String × RuleSet)",
             [f"({_string(rs.name)}, {rs.name})" for rs in rule_sets() if rs.source is not None]),
            ("The summary of each kind `Core/Select` reads from its program: the rule model's kind lookup, and a "
             "checked op's rule set once its program selects it.",
             "@[simp] def kindSummary : List (String × String)",
             [f"({_string(k)}, {_string(k)})" for k in SELECTED]),
            ("The activation functions (`ACTIVATIONS`): the programs `Core/Select` reads as the `act` summary.",
             "def activations : List String", list(map(_string, names)))):
        lines += [f"/-- {doc} -/", f"{head} :=", _rows(items), ""]
    by_name = {rs.name: rs for rs in rule_sets()}
    for kind in SELECTED:
        rs = by_name[kind]
        if rs.source is None or any(dispatch()[d].get(kind) is not rs for d in DIRECTIONS if d != "param_activation"):
            raise ValueError(f"{kind} is not a summary that runs its rule set in every direction")
    for direction, kinds in dispatch().items():
        own = {k: rs for k, rs in kinds.items() if k not in SELECTED}
        lines += [f"/-- The rule set the primitive of each kind runs for `{direction}`, but the kinds `Core/Select` reads (a "
                  "kind not listed: a hand-written rule). -/", f"@[simp] def {camel(direction)}Table : List (String × RuleSet) :=",
                  _rows(f"({_string(kind)}, {rs.name})" for kind, rs in own.items()), "",
                  f"/-- The selected kinds that run a rule set for `{direction}`. -/",
                  f"@[simp] def {camel(direction)}Summaries : List (String × String) :=",
                  _rows(f"({_string(k)}, {_string(k)})" for k in SELECTED if k in kinds), "",
                  f"/-- The rule model's lookup: by kind, a selected kind's by its summary. -/",
                  f"@[simp] def {camel(direction)}Rules (kind : String) : Option RuleSet :=",
                  f"  match {camel(direction)}Table.lookup kind with",
                  "  | some rs => some rs",
                  f"  | none => ({camel(direction)}Summaries.lookup kind).bind fun s => summaryTable.lookup s", ""]
    lines.append("end TensorEngine.Rules.Gen")
    return "\n".join(lines) + "\n"


def desiderata_lean() -> str:
    """Each non-saturating regime read a forward rule marks a nondegeneracy desideratum (`Regime.desideratum`, which
    the rule model drops), as (kind, operand: the input's index or name, `param` the parameter)."""
    reads = [(kind, "param" if n.input_index is None else str(n.input_index))
             for kind, rs in dispatch()["forward"].items() for n in walk(rs.forward)
             if isinstance(n, Regime) and n.desideratum and not n.saturates]
    table = ", ".join(f"({_string(k)}, {_string(o)})" for k, o in dict.fromkeys(reads))
    return ("/- GENERATED by `python -m tensor_engine.claims --write` from the rule sets' `Regime.desideratum`\n"
            "   (`tensor_engine/rulelang/lean.py`). Read by `Core/Cert.lean`. -/\n\n"
            "namespace TensorEngine.Generated\n\n"
            "/-- (kind, operand) of each non-saturating regime read marked a nondegeneracy desideratum. -/\n"
            f"def desideratumReads : List (String × String) := [{table}]\n\n"
            "end TensorEngine.Generated\n")


def write() -> Path:
    TARGET.write_text(render(), encoding="utf-8", newline="\n")
    return TARGET
