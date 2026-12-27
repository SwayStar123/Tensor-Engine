"""Emit the registry's rule sets as Lean data (`formal/TensorEngine/Rules/Gen.lean`), run by `Rules/Lang.lean`."""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

from . import (DIRECTIONS, Absent, Acting, And, Attr, Case, Cat, Change, Claim, DeviatingAlong, Deviation, Do, Each,
               EffectiveCount, Else, Emit, Expr, Fail, FixedSums, Flag, If, Input, Item, Le, Let, MaxOf, Need, Not,
               OnCopies, OnTestedInput, Or, PropagationGain, Prune, Ref, Regime, Require, RuleSet, Saturate, Scale, Str,
               StrIn, Sub, Sum, SumGains, Term, Times, Under, Unit, UpdateGains, Var, walk)

LEAVES = (Input, Change, Var, Item, Attr, Unit)       # not worth a name of their own
TARGET = Path(__file__).resolve().parents[2] / "formal" / "TensorEngine" / "Rules" / "Gen.lean"
SOURCE = TARGET.parents[1] / "Proofs" / "RuleCheck" / "GenSource.lean"     # the rules as written, lowered by Lean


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


def _source(n, names: dict, e, c) -> str | None:
    """The text both printers share (`Rules/Source.lean`'s `Src` and the `Expr` it lowers to: one constructor per
    class), printed through ``e`` and ``c``; None where they differ."""
    if isinstance(n, Input):
        return f"(.input {n.index})"
    if isinstance(n, Change):
        return f"(.change {n.index})"
    if isinstance(n, Item):
        slot = "none" if n.slot is None else f"(some {_string(n.slot)})"
        return f"(.item .{camel(n.what)} {slot})"
    if isinstance(n, Each):
        return f"(.each {n.first} {e(n.body, names)})"
    if isinstance(n, Attr):
        return f"(.attr .{camel(n.name)})"
    if isinstance(n, Unit):
        return ".unit"
    if isinstance(n, Sub):
        return f"(.sub {e(n.a, names)} {e(n.b, names)})"
    if isinstance(n, Scale):
        term = "Option.none" if n.term is None else f"(some {n.term})"
        return f"(.scale Claims.{n.claim} {_string(n.name)} {term} {e(n.e, names)})"
    if isinstance(n, Times):
        return f"(.times {e(n.e, names)} {str_(n.by)})"
    if isinstance(n, MaxOf):
        return f"(.maxOf {e(n.e, names)})"
    if isinstance(n, Prune):
        return f"(.prune {e(n.e, names)})"
    if isinstance(n, EffectiveCount):
        return f"(.effectiveCount {e(n.size, names)} {str_(n.how)})"
    if isinstance(n, Saturate):
        return f"(.saturate {e(n.a, names)} {e(n.b, names)})"
    if isinstance(n, Else):
        return f"(.orElse {e(n.a, names)} {e(n.b, names)})"
    if isinstance(n, Claim):
        return f"(.claim Claims.{n.name} {_args(n, names, e)} {'true' if n.present else 'false'})"
    if isinstance(n, Term):
        count = "none" if n.count is None else f"(some {n.count})"
        return f"(.term {e(n.e, names)} {n.index} {count})"
    if isinstance(n, If):
        return f"(.ite {c(n.cond, names)} {e(n.then, names)} {e(n.orelse, names)})"
    if isinstance(n, Case):
        cases = ".nil"
        for values, part in reversed(n.cases):
            cases = f"(.cons [{', '.join(map(_string, values))}] {e(part, names)} {cases})"
        return f"(.case {str_(n.s)} {cases})"
    if isinstance(n, Need):
        return f"(.need {e(n.e, names)} {_string(n.what)})"
    if isinstance(n, Let):
        return f"(.letE {_string(n.name)} {e(n.value, names)} {e(n.body, names)})"
    if isinstance(n, Ref):
        return f"(.ref {_string(n.name)})"
    if isinstance(n, Require):
        return f"(.require {e(n.e, names)} {e(n.bound, names)})"
    if isinstance(n, Fail):
        return f"(.fail {_string(n.what)})"
    if isinstance(n, Deviation):
        _modelled_axis(n.axis)
        return f"(.deviation {n.input} {_string(n.axis)} {e(n.otherwise, names)})"
    if isinstance(n, Emit):
        return f"(.emit {_string(n.channel)} {e(n.e, names)})"
    if isinstance(n, Do):
        return f"(.seq {e(n.effect, names)} {e(n.then, names)})"
    if isinstance(n, SumGains):
        return f"(.sumGains {e(n.size, names)} {str_(n.how)})"
    if isinstance(n, PropagationGain):
        return (f"(.propagationGain {e(n.fan_in, names)} {e(n.fan_out, names)} {e(n.share, names)} "
                f"{_string(n.part)})")
    return None


def src(n, names: dict | None = None) -> str:
    """The Lean `Src` of a rule expression (`Rules/Source.lean`): one constructor per class, n-ary as written."""
    names = names or {}
    if id(n) in names:
        return names[id(n)]
    if source := _source(n, names, src, src_cond):
        return source
    if isinstance(n, Var):
        return f"(.var .{camel(n.name)})"
    if isinstance(n, (Sum, Cat)):
        parts = ".nil"
        for part in reversed(n.parts):
            parts = f"(.cons {src(part, names)} {parts})"
        return f"(.{'sum' if isinstance(n, Sum) else 'cat'} {parts})"
    if isinstance(n, Regime):
        operand = (".param" if n.input_index is None else f"(.slot {_string(n.input_index)})"
                   if isinstance(n.input_index, str) else f"(.input {n.input_index})")
        return (f"(.regime {operand} {_string(n.what)} {'true' if n.saturates else 'false'} "
                f"{src(n.gain, names)})")
    if isinstance(n, Acting):
        return (f"(.acting {src(n.e, names)} {_nats(n.init)} {_nats(n.grown)} "
                f"{'true' if n.decorrelates else 'false'})")
    if isinstance(n, Under):
        return f"(.under {src(n.e, names)})"
    if isinstance(n, OnTestedInput):
        return f"(.onTestedInput {src(n.e, names)})"
    if isinstance(n, UpdateGains):
        return (f"(.updateGains {src(n.fan_in, names)} {src(n.fan_out, names)} {str_(n.how)} "
                f"{src(n.positions, names)} {src(n.rank, names)} {_string(n.part)})")
    raise TypeError(n)


def expr(n, names: dict | None = None) -> str:
    """The Lean `Expr` of a rule expression; ``names``: id of a node -> the Lean definition that stands for it."""
    names = names or {}
    if id(n) in names:
        return names[id(n)]
    if source := _source(n, names, expr, cond):
        return source
    if isinstance(n, Var):
        if n.name == "rank":     # `Proofs/Core/Rank.lean`'s `rank_unread` covers only `updateGains`' read of it
            raise ValueError("Var('rank') outside UpdateGains' rank argument")
        return f"(.var .{camel(n.name)})"
    if isinstance(n, Sum):
        return _fold("sum", n.parts, names)
    if isinstance(n, Cat):
        return _fold("cat", n.parts, names, ".none")
    if isinstance(n, Regime):
        operand = ("(.orElse (.var .sigma) (.var .grown))" if n.input_index is None
                   else expr(Item("input", n.input_index)) if isinstance(n.input_index, str)
                   else f"(.input {n.input_index})")
        return f"(.regime {operand} {expr(n.gain, names)} {'true' if n.saturates else 'false'} {_string(n.what)})"
    if isinstance(n, Acting):
        routed = f"{_nats(n.init)} {_nats(n.grown)} {'true' if n.decorrelates else 'false'}"
        if isinstance(n.e, Cat):
            parts = ".nil"
            for part in reversed(n.e.parts):
                parts = f"(.cons {expr(part, names)} {parts})"
            return f"(.acting {parts} {routed})"
        return f"(.actingClaim Claims.{n.e.name} {_args(n.e, names, expr)} {routed})"
    if isinstance(n, (Under, OnTestedInput)):        # the Lean model states no assumptions
        return expr(n.e, names)
    if isinstance(n, UpdateGains):
        _rank_argument(n.rank)
        rank = "(.var .rank)" if isinstance(n.rank, Var) and n.rank.name == "rank" else expr(n.rank, names)
        return (f"(.updateGains {expr(n.fan_in, names)} {expr(n.fan_out, names)} {str_(n.how)} "
                f"{expr(n.positions, names)} {rank} {_string(n.part)})")
    raise TypeError(n)


def _args(n: Claim, names: dict, e) -> str:
    args = ".nil"
    for name, arg in reversed(n.args):
        args = f"(.cons {_string(name)} {e(arg, names)} {args})"
    return args


def _nats(indices: tuple[int, ...]) -> str:
    return f"[{', '.join(map(str, indices))}]"


def cond(c, names: dict | None = None, e=expr) -> str:
    """The Lean `Cond` of a condition (`SrcCond` with ``e`` = `src`)."""
    if isinstance(c, Absent):
        return f"(.absent {e(c.e, names)})"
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
        return f"(.le {e(c.a, names)} {e(c.b, names)})"
    if isinstance(c, Not):
        return f"(.not {cond(c.c, names, e)})"
    if isinstance(c, And):
        return f"(.and {cond(c.a, names, e)} {cond(c.b, names, e)})"
    if isinstance(c, Or):
        return f"(.or {cond(c.a, names, e)} {cond(c.b, names, e)})"
    raise TypeError(c)


def src_cond(c, names: dict | None = None) -> str:
    return cond(c, names, src)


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


def render_source() -> str:
    """The rule sets as written (`Src`), each tied by `rfl` to its generated `Rules/Gen.lean` rule set: that rule set is
    the source's lowering, whose evaluation is the source's denotation (`Proofs/RuleCheck/Lowering.lean`)."""
    lines = ["/- GENERATED by `python -m tensor_engine.rulelang --write` from the primitives' rule sets, as written",
             "   (`Rules/Source.lean`). Do not edit. `tests/test_rulelang.py` checks this file is fresh. -/",
             "import TensorEngine.Rules.Gen", "import TensorEngine.Rules.Source", "",
             "namespace TensorEngine.Rules.GenSource", "", "open TensorEngine.Rules", ""]
    names: dict = {}
    for lean_name, python_name, e in parts():
        lines += [f"/-- `{python_name}` -/", f"def {lean_name} : Src :=", f"  {src(e, names)}", ""]
        names[id(e)] = lean_name
    for rs in rule_sets():
        if isinstance(rs.backward, Each):
            backward = f".each {src(rs.backward.body, names)}"
        else:
            backward = f".inputs [{', '.join(src(e, names) for e in rs.backward)}]"
        param = "none" if rs.param_activation is None else f"some {src(rs.param_activation, names)}"
        lines += [f"/-- `{rs.name}` -/", f"def {rs.name} : SrcRuleSet where",
                  f"  forward := {src(rs.forward, names)}", f"  delta := {src(rs.delta, names)}",
                  f"  backward := {backward}", f"  paramActivation := {param}", "",
                  f"theorem {rs.name}_lowered : {rs.name}.lower = Gen.{rs.name} := rfl", ""]
    lines.append("end TensorEngine.Rules.GenSource")
    return "\n".join(lines) + "\n"


def write() -> list[Path]:
    TARGET.write_text(render(), encoding="utf-8", newline="\n")
    SOURCE.write_text(render_source(), encoding="utf-8", newline="\n")
    return [TARGET, SOURCE]
