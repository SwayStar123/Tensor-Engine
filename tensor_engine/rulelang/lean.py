"""Emit the Lean rule model's generated files (`formal/TensorEngine/Rules/`): the registry's rule sets as data
(`Gen.lean`, run by `Lang.lean`), the shared helpers (`GenHelpers.lean`) and the coefficients of the claims they read
(`Claims/`, one module per claim, so a coefficient change rebuilds only what reads that claim)."""
from __future__ import annotations

import sys
import textwrap
from fractions import Fraction
from pathlib import Path

from .. import claims
from ..rules import Channel
from . import (DIRECTIONS, Absent, Acting, And, Attr, Case, Cat, Change, Claim, DeviatingAlong, Deviation, Do, Each,
               EffectiveCount, Else, Emit, Expr, Fail, FixedSums, Flag, If, Input, Item, Le, Let, MaxOf, Need, Not,
               OnCopies, OnTestedInput, Or, Param, PropagationGain, Prune, PULLBACK, Ref, Regime, Require, RuleSet, Saturate,
               Scale, Str, StrIn, Sub, Sum, SumGains, Term, Times, Under, Unit, UpdateGains, Var, claim_names, helpers, walk)

PARAM_OPERAND = "(.orElse (.var .sigma) (.var .grown))"      # `Rules/Lang.lean`'s `Expr.readsParam`
LEAVES = (Input, Change, Var, Item, Attr, Unit)       # not worth a name of their own
TARGET = Path(__file__).resolve().parents[2] / "formal" / "TensorEngine" / "Rules" / "Gen.lean"
HELPERS_TARGET = TARGET.with_name("GenHelpers.lean")
CLAIMS_TARGET = TARGET.with_name("Claims")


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
    if isinstance(s, Param):          # the Lean definition's string parameter
        return f"(.lit {s.name})"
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
        count = len(getattr(claims, n.claim).terms)
        if n.term is not None and not 0 <= n.term < count:      # Lean's `Claim.coef` would read 0
            raise ValueError(f"Scale: claim {n.claim} has {count} terms, no term {n.term}")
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
        operand = (PARAM_OPERAND if n.input_index is None
                   else expr(Item("input", n.input_index)) if isinstance(n.input_index, str)
                   else f"(.input {n.input_index})")
        return f"(.regime {operand} {expr(n.gain, names)} {'true' if n.saturates else 'false'} {_string(n.what)})"
    if isinstance(n, Emit):
        if n.channel not in {c.value for c in Channel}:
            raise ValueError(f"Emit to an unknown channel {n.channel!r}")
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
    if isinstance(n, Under):
        premises = f"[{', '.join(_string(s.name) for s in n.stated)}]"
        over = ".none" if n.over is None else expr(n.over, names)
        return f"(.under {premises} {over} {'true' if n.init_only else 'false'} {expr(n.e, names)})"
    if isinstance(n, OnTestedInput):
        fan_in, positions, how = ((n.fan_in, n.positions or Unit(), Str("structure")) if n.fan_in is not None
                                  else (n.e.fan_in, n.e.positions, n.e.how))
        routed = NEVER if n.routed is None else cond(n.routed, names)
        return (f"(.testedUse {str_(how)} {expr(fan_in, names)} {expr(positions, names)} {routed} "
                f"{expr(n.e, names)})")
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


NEVER = "(.strIn (.lit \"\") [])"      # a condition that never holds (an `OnTestedInput` without ``routed``)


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


def branch_rule_sets() -> list[RuleSet]:
    """The registry's rule sets and `PULLBACK`: every rule whose branches Lean evaluates."""
    return [*rule_sets(), PULLBACK]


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


def claim_module(name: str) -> str:
    return "".join(w.capitalize() for w in name.split("_"))


def rule_roots() -> list:
    return [r for rs in branch_rule_sets() for _, roots in rs.roots() for r in roots]


def imports() -> list[str]:
    """`Rules/Lang.lean` and the coefficient modules (`Rules/Claims/`) of the claims the rule sets and `PULLBACK` read,
    in any field (the checker evaluates an `Under`'s count), that it does not already import."""
    modules = {f"TensorEngine.Rules.Claims.{claim_module(name)}" for name in claim_names(rule_roots())}
    return ["TensorEngine.Rules.Lang", *sorted(modules - _imported("TensorEngine.Rules.Lang"))]


def _reads_context(n) -> bool:
    return (isinstance(n, (Saturate, Require, Emit, Deviation, Regime, Acting, OnCopies, DeviatingAlong))
            or isinstance(n, Str) and n.name in ("channel", "depth_how"))


def check(rs: RuleSet) -> None:
    """Refuse what a direction cannot run: `backward` and `param_activation` have no context (Python crashes, Lean would
    read a default one), and only `forward`'s regime marks are read (`semantics.regime_reads`, `desiderata_lean`)."""
    for direction, roots in rs.roots():
        for n in (n for root in roots for n in walk(root)):
            if direction in ("backward", "param_activation") and _reads_context(n):
                raise ValueError(f"{rs.name}: {direction} has no context for {n}")
            if direction != "forward" and isinstance(n, Regime) and (n.desideratum or n.divisor):
                raise ValueError(f"{rs.name}: a Regime mark in {direction} would be dropped: forward only")


def hand_read_claims() -> set[str]:
    """The claims the hand-written rule modules import (`Rules/Step.lean`'s optimizer step rules)."""
    from .. import claims
    modules = {line.split()[1].rsplit(".", 1)[1] for path in TARGET.parent.glob("*.lean")
               if not path.read_text(encoding="utf-8").startswith("/- GENERATED")
               for line in path.read_text(encoding="utf-8").splitlines()
               if line.startswith("import TensorEngine.Rules.Claims.")}
    return {name for name, c in vars(claims).items()
            if isinstance(c, claims.Claim) and name.isupper() and claim_module(c.name) in modules}


def claim_modules() -> dict[Path, str]:
    """`Claims/`: the coefficients of every claim the rule sets, the shared helpers and the hand-written rule modules
    read."""
    from .. import claims, rules
    files = {}
    for name in sorted(claim_names(rule_roots()) | set(rules.HELPER_CLAIMS) | hand_read_claims()):
        c = getattr(claims, name)
        terms = "[" + ", ".join(_pairs(t) for t in c.terms) + "]"
        lines = [f"/- GENERATED by `python -m tensor_engine.rulelang --write` from claims.{name}; the rule model reads it.",
                 "   Do not edit: change the source and regenerate (`tests/test_rulelang.py` checks freshness). -/",
                 "import TensorEngine.Rules.Claim", "", "namespace TensorEngine.Rules.Claims", "",
                 "open TensorEngine.Rules", "", f"/-- `{c.name}` -/", f"def {name} : Claim :=",
                 f'  {{ name := "{c.name}", terms := {terms}, constants := {_pairs(c.constants)} }}', "",
                 "end TensorEngine.Rules.Claims"]
        files[CLAIMS_TARGET / f"{claim_module(c.name)}.lean"] = "\n".join(lines) + "\n"
    return files


def _rat(q: Fraction) -> str:
    q = Fraction(q)
    return f"({q.numerator} : Rat)" if q.denominator == 1 else f"({q.numerator} / {q.denominator} : Rat)"


def _pairs(items) -> str:
    return "[" + ", ".join(f'("{name}", {_rat(v)})' for name, v in items) + "]"


def _option(s: str | None) -> str:
    return "none" if s is None else f"some {_string(s)}"


def _bool(b: bool) -> str:
    return "true" if b else "false"


def depth_coherence_table() -> list[tuple[str, bool, str | None]]:
    """`rules.depth_coherence` over every channel and tie (None: the stated `depth_coherence`)."""
    from types import SimpleNamespace
    from .. import rules
    from ..assumptions import Assumptions, Beta
    own, op = Beta("1/7"), SimpleNamespace(output=SimpleNamespace(name="o"))     # a value no rule returns by itself
    rows = []
    for channel in rules.Channel:
        for tied in (False, True):
            how = rules.depth_coherence(channel, op, Assumptions(depth_coherence=own,
                                                                 depth_tied=("o",) if tied else ()))
            rows.append((channel.value, tied, None if how == own else how.value))
    return rows


def acting_routes_table() -> list[tuple[str, bool, str | None, str | None]]:
    """`rules.acting_routes` over every channel and map."""
    from .. import rules
    return [(channel.value, decorrelates, *(None if to is None else to.value
                                            for to in rules.acting_routes(channel, decorrelates)))
            for channel in rules.Channel for decorrelates in (False, True)]


def render_helpers() -> str:
    lines = ["/- GENERATED by `python -m tensor_engine.rulelang --write` from `tensor_engine/rulelang/helpers.py` and",
             "   `rules.depth_coherence` / `acting_routes`. Do not edit: change the source and regenerate. The hand-written",
             "   gains and readers named here are proved equal to these (`Proofs/RuleCheck/Helpers.lean`). -/",
             "import TensorEngine.Rules.Lang", "", "namespace TensorEngine.Rules.GenHelpers", "",
             "open TensorEngine.Rules", ""]
    for name, (params, e) in helpers.LEAN.items():
        lines += [f"def {name} ({' '.join(params)} : String) : Expr :=", f"  {expr(e)}", ""]
    depth = ",\n   ".join(f"({_string(c)}, {_bool(t)}, {_option(how)})" for c, t, how in depth_coherence_table())
    acting = ",\n   ".join(f"({_string(c)}, {_bool(d)}, {_option(i)}, {_option(g)})"
                           for c, d, i, g in acting_routes_table())
    lines += ["/-- (channel, tied, coherence; `none`: the stated one) -/",
              "def depthCoherence : List (String × Bool × Option String) :=", f"  [{depth}]", "",
              "/-- (channel, decorrelates, init route, grown route) -/",
              "def actingRoutes : List (String × Bool × Option String × Option String) :=", f"  [{acting}]", "",
              "end TensorEngine.Rules.GenHelpers"]
    return "\n".join(lines) + "\n"


def files() -> dict[Path, str]:
    """Every generated file and its content."""
    return {TARGET: render(), HELPERS_TARGET: render_helpers(), **claim_modules()}


def stale() -> list[Path]:
    """Files under `Claims/` that the generator no longer produces."""
    return sorted(set(CLAIMS_TARGET.glob("*.lean")) - set(claim_modules()))


def render() -> str:
    lines = ["/- GENERATED by `python -m tensor_engine.rulelang --write` from the primitives' rule sets",
             "   (`Primitive.rule_set`, `tensor_engine/rulelang`). Do not edit: change the rule and regenerate.",
             "   `tests/test_rulelang.py` checks this file is fresh. -/",
             *(f"import {m}" for m in imports()), "", "namespace TensorEngine.Rules.Gen", "",
             "open TensorEngine.Rules", ""]
    for rs in branch_rule_sets():
        check(rs)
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
    lines += ["/-- `rulelang.PULLBACK`: an input's gradient summed over its broadcast copies (`Rules.pullback`). -/",
              "def pullback : Expr :=", f"  {expr(PULLBACK.backward[0], names)}", ""]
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


def write() -> list[Path]:
    """Write the files that changed and remove stale ones; the paths touched."""
    touched = [path for path, text in files().items()
               if not path.exists() or path.read_text(encoding="utf-8") != text]
    for path in touched:
        path.write_text(files()[path], encoding="utf-8", newline="\n")
    for path in stale():
        path.unlink()
        touched.append(path)
    return touched
