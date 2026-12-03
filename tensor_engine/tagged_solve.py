"""The final coupled solve (`solve.Traced`) as `narrowing.TaggedLP`s, and the premises test B releases from a
coefficient's value (`released`).

A shadow build reads every forward and change reading of a tagged quantity (`premise_tags`) shifted by formal axes of
its own, under `solve.formal` (a branch, prune or proof not alike at every shift refuses). Stripped of those axes, its
rows and requests must be the solve's; each row's shift is its tag's coefficient (``expr <= 0`` is
``form . x <= -const``: the constant's ``c θ`` is ``-c`` on the bound), on a tag of the row's own (one reading reaches
several terms, which fail apart). Only a term its rule marks as acting on its use's tested input
(`rulelang.OnTestedInput`) gets the reading's contract, and only where its op states the contract's prerequisites. A
release frees what every reading's failure names. Rows and pins read off another solve (`Frozen`
rows, an attained stream pin, a pretrained multiplier) carry `TRANSITIVE`, which has no contract; every premise but the
tagged group is kept (it holds in every world). The rows must not read a built share (`Assumptions.propagation`,
another solve's): equal at the whole change built and at nothing built, they read none, since every reader takes a max
with it or a term present with it. The value-dependent pipeline decisions refuse: rows no rule emitted, a depth whose
order could decide the rules (`solve._order_choices`), residual streams (`_same_scales`, grown starts), pretrained
parameters, a rejected desiderata solve, rules sampled on rays or moved off the solve. A failure world may solve with or
without the desiderata (`solve._solve_rows`' modes), so both LPs are certified and must render the value alike (no
derivation reaching an enforced solve passes the refusals yet: that path is exercised on a synthetic pair only).
Before test B's LPs, a world at one contract end moving the value or a stage before the shortest prefix refuses (test B
keeps that tag); every result is cached on `solve.Traced` by form and the derivation's statements.
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import prod

from . import primitives, rule_memo, solve
from .assumptions import Propagation
from .claims import core
from .claims.core import captured_regimes, claim_reads, claims_used
from .errors import DerivationError
from .exponents import ONE, Affine, Mono, NotUniform, Var, is_mono, keyed, without_axes
from .narrowing import (Interval, TaggedLP, TaggedRow, component, end_stages, nominal, nominal_start, refuting,
                        release)
from .premise_tags import TESTED, axis_pair, tagging
from .rules import SIGN_PREMISES
from .rulelang.semantics import unrecorded

FORMAL = "§"                        # the prefix of a shadow build's formal axes
TRANSITIVE = f"{FORMAL}another solve"  # the tag of a row or pin read off another solve: no contract
SPLIT = " @"                        # between a reading's tag and the place (row, request) its own copy shifts
BUDGET = 256                        # union worlds times box vertices one component's test B may enumerate
CLAIMS = frozenset({"sign_update_coherence"})   # the claims whose every reading must be tagged (`premise_tags.observe`)


@dataclass(frozen=True)
class AxisLPs:
    """One axis's LPs (the order's, then the desiderata's where the build has desiderata), its solve, and by tag the
    quantity it shifts (`premise_tags.read`'s key)."""
    traced: solve.TracedAxis
    lps: tuple[TaggedLP, ...]
    index: dict[Var, int]
    quantities: dict[str, tuple]
    # what every reading its tags shift names (`premise_tags.Failure.premises`); None: no reading reaches its rows
    premises: frozenset[str] | None
    ends: dict = field(default_factory=dict, compare=False)     # by (LP, component's variables): nominal, `end_stages`


def released(d, renderer: tuple[tuple[Var, Fraction], ...]) -> tuple[frozenset[str], str]:
    """The premises test B releases from the value (given the derivation exists: `narrowing.release`) of the
    coefficient ``renderer`` renders, a form over LP variables on every axis, and why (or why none); cached on
    ``d.traced`` by form."""
    found = tagged_lps(d)
    if isinstance(found, str):
        return frozenset(), f"whole solve: {found}"
    # by form and the statements the release is checked against: copies of ``d`` (`solve.eps_sized_for`) share the
    # traced solve but may state otherwise
    key = renderer, _statements(d)
    if key not in d.traced.released:
        d.traced.released[key] = _released(d, found, renderer)
    return d.traced.released[key]


def _statements(d) -> frozenset[str]:
    return frozenset(s.name for s in d.stated) | {s.name for found in d.param_stated.values() for s in found}


def _released(d, found: list[AxisLPs], renderer) -> tuple[frozenset[str], str]:
    kept = set()
    for axis in found:
        name = axis.traced.axis
        # test B keeps a tag without a contract, in the component or out of it (`narrowing.release`): every value
        if free := sorted({t for lp in axis.lps for t in lp.tags if t.startswith(FORMAL) and t not in lp.contracts}):
            return frozenset(), f"whole solve: {name}: test B keeps {', '.join(free[:3])}, which has no contract"
        if missing := sorted(str(v) for v, _ in renderer if v not in axis.index):
            return frozenset(), f"whole solve: {name}'s LP has no variable {', '.join(missing)}"
        form = ({axis.index[v]: c for v, c in renderer}, Fraction(0))
        values = set()
        for k, lp in enumerate(axis.lps):
            local = component(lp, form)
            if (count := _count(local)) > BUDGET:
                return frozenset(), (f"whole solve: {name}: {count} union worlds times box vertices in its component, "
                                     f"over the budget {BUDGET}")
            # one component's nominal and single-end worlds, shared by its forms: keyed by its variables (components
            # partition them, and the renderer's own are in it, so the set names one)
            key = (k, frozenset({*form[0], *local.order, *local.pins}).union(
                *(row.form for row in (*local.rows, *local.branch_rows))))
            if key not in axis.ends:
                axis.ends[key] = nominal(local), end_stages(local, {t for t in local.tags if t.startswith(FORMAL)})
            stages, ends = axis.ends[key]
            if isinstance(stages, str):
                return frozenset(), f"whole solve: {name}: {stages}"
            stage = dict(zip(local.order, stages))
            solved = lp is axis.lps[-1] if axis.traced.mode == "enforced" else lp is axis.lps[0]
            if solved and any(stage[i] != axis.traced.solution[v] for v, i in axis.index.items() if i in stage):
                return frozenset(), f"whole solve: {name}: the tagged LP's optimum is not the solve's"
            values.add(sum(c * stage[i] for i, c in form[0].items()))
            # a world moving the value, or a stage before the shortest prefix: test B keeps its tag
            if not (tag := refuting(local, form, stages, 0, ends)):
                start = nominal_start(local, form)
                if isinstance(start, str):
                    return frozenset(), f"whole solve: {name}: {start}"
                tag = refuting(local, form, stages, start[1], ends)
            if tag:
                return frozenset(), f"whole solve: test B keeps {tag} (its contract's end moves the value or a prefix stage)"
            try:
                kept |= release(lp, form, start, ends).kept
            except DerivationError as error:
                return frozenset(), f"whole solve: {name}: {error}"
        if len(values) > 1:
            return frozenset(), (f"whole solve: {name}: the order's and the desiderata's optima render it differently "
                                 f"({', '.join(map(str, sorted(values)))}), and a failure world may take either")
    if tags := sorted(tag for tag in kept if tag.startswith(FORMAL)):
        return frozenset(), f"whole solve: test B keeps {', '.join(tags[:3])}{' ...' * (len(tags) > 3)}"
    # what is kept now is the released tags' contracts' given premises (`narrowing._release`): each must be stated
    if unstated := sorted(kept - _statements(d)):
        return frozenset(), f"whole solve: the release rests on {', '.join(unstated)}, which the derivation does not state"
    if not (named := [axis.premises for axis in found if axis.premises is not None]):
        return frozenset(), "whole solve: no tagged reading reaches the LP's rows"
    released = frozenset.intersection(*named)
    return released, f"released by test B on {', '.join(a.traced.axis for a in found)}"


def tagged_lps(d) -> list[AxisLPs] | str:
    """Each axis's LPs of ``d``'s final coupled solve (cached on it), else why there are none."""
    traced = d.traced
    if traced is None:
        return "no traced final solve"
    if traced.tagged is None:
        traced.tagged = _tagged(d, traced)
    return traced.tagged


def _tagged(d, traced: solve.Traced) -> list[AxisLPs] | str:
    graph, a = traced.inputs[:2]
    if not d.settled:
        return "the derivation did not settle"
    if not traced.axes:
        return "the solve has no scaling axis"
    if not {s.name for s in d.stated} & set(SIGN_PREMISES):
        return f"no premise of {', '.join(SIGN_PREMISES)} is stated"
    if why := _decided_on_values(d, traced):
        return why
    if a.propagation is None:
        return "the solve's assumptions hold no built shares (`Assumptions.propagation` is None)"
    solved = _signature(traced.rows, traced.stability, traced.imposed, traced.enforced)
    keys = _shadow(traced, a, None)     # the nominal key pass: the readings, and the solve's own rows and requests
    if isinstance(keys, str):
        return keys
    if _signature(*keys[1:]) != solved:
        return "the shadow build's rows or requests are not the solve's"
    # a derived share lies between nothing built and the whole change built (the default): the rows must read neither
    default = all(share == ONE for _, share in a.propagation.shares) and a.propagation.default == ONE
    for share in (None,) if default else (None, ONE):
        moved = _shadow(traced, replace(a, propagation=Propagation(
            tuple((op.output.name, share) for op in graph.ops), share)), None)
        if isinstance(moved, str):
            return moved
        if _signature(*moved[1:]) != solved:
            return ("the rows with " + ("nothing" if share is None else "the whole change") + " built through a "
                    "weight's transpose are not the solve's: they read a built share (`Assumptions.propagation`), which "
                    "another solve derived")
    stated = {op.output.name: frozenset(s.name for s in primitives.of(op).stated(op, a)) for op in graph.ops}
    tags = {key: f"{FORMAL}sign gain {i}" for i, key in enumerate(keys[0].keys)}
    if not tags:
        return "no tagged reading reaches the LP"
    shadow = _shadow(traced, a, tags)
    if isinstance(shadow, str):
        return shadow
    if _signature(*shadow[1:]) != solved:
        return "the shadow build's rows or requests, stripped of their tags, are not the solve's"
    found, (rows, stability, imposed, enforced) = shadow[0], shadow[1:]
    index = {v: i for i, v in enumerate(traced.variables)}
    out = []
    for axis in traced.axes:
        mandatory = tuple(item for axes, item in imposed if axis.axis in axes)
        lps = _axis_lps(traced, rows, (stability + mandatory, enforced), axis, found.readings, stated)
        if isinstance(lps, str):
            return f"{axis.axis}: {lps}"
        read = {name: name.partition(SPLIT)[0].removesuffix(TESTED) for lp in lps for name in lp.tags if SPLIT in name}
        keys = {tag: key for key, tag in tags.items()}
        named = [frozenset(found.readings[tag].failure.premises) for tag in read.values()]
        out.append(AxisLPs(axis, lps, index, {name: keys[tag] for name, tag in read.items()},
                           frozenset.intersection(*named) if named else None))
    return out


def _decided_on_values(d, traced: solve.Traced) -> str:
    """Why the pipeline's value-dependent decisions may differ in a failure world, else ""."""
    graph = traced.inputs[0]
    if traced.built != len(traced.rows):
        return "the final solve has rows no rule emitted (an exchange's or a symmetric point's)"
    if d.pretraining:
        return "pretrained parameters: their pins and grown parts are another derivation's"
    if starts := [op.output.name for op in graph.ops if primitives.of(op).stream_role == "start"]:
        return f"residual streams ({', '.join(starts[:3])}): the stream order and grown starts are decided on values"
    if rejected := [axis.axis for axis in traced.axes if axis.mode == "rejected"]:
        return f"the desiderata solve was rejected on {', '.join(rejected)}"
    if d.coupled:
        return f"rules sampled on joint rays ({', '.join(sorted(d.coupled)[:3])})"
    if moved := [f"{kind}[{name}]" for name, r in d.params.items() for kind in ("sigma", "mu")
                 if getattr(r, kind) is not None and any(
                     getattr(r, kind).get(axis.axis) != axis.solution[Var(kind, name)] for axis in traced.axes)]:
        return f"the rules are not the final solve's ({', '.join(moved[:3])})"
    segments = solve._objective_segments(graph, traced.inputs[3], frozenset())
    for _, ops in solve.ordered_levels(graph, segments, traced.order)[1]:
        if len(ops) > 1:
            return (f"the depth of {', '.join(op.output.name for op in ops[:3])} could be ordered otherwise "
                    "(`solve._order_choices` decides on values)")
    return ""


def _count(lp: TaggedLP) -> int:
    worlds = prod(len(group) for group in lp.disjunctions)
    return worlds * 2 ** sum(isinstance(lp.contracts.get(tag), Interval) for tag in lp.tags)


def _signature(rows: list, stability: tuple, imposed: tuple, enforced: tuple) -> tuple:
    """Rows (as a multiset) and requests, stripped of the formal axes."""
    return (Counter(map(_stripped, rows)), tuple(map(_bare, stability)),
            tuple((axes, _bare(item)) for axes, item in imposed), tuple(map(_bare, enforced)))


def _shadow(traced: solve.Traced, a, tags):
    """The shadow builds at ``tags`` (None: the key pass, untagged): their `premise_tags.Tagging`, rows, case splits and
    imposed scales (the rows' build's) and desiderata requests (the desiderata build's), else why not."""
    graph, _, known, zero, grown, structure = traced.inputs
    axes = frozenset() if tags is None else frozenset(
        x for tag in tags.values() for variant in (tag, tag + TESTED) for x in axis_pair(variant))
    with ExitStack() as stack:
        for context in (claims_used(), claim_reads(), captured_regimes(), unrecorded(), rule_memo.suspended(),
                        tagging(CLAIMS, tags)):
            found = stack.enter_context(context)
        tokens = [(var, var.set(None)) for var in (solve._row_log, solve._solve_memo, core._COMPUTED)]
        try:
            with solve.formal(axes), keyed(axes):     # no desiderata asked: the desiderata build requests none
                built = [solve.build(graph, a, known, zero, grown, desired, structure)
                         for desired in (False, True)[:1 + bool(a.desiderata)]]
        except NotUniform as error:
            return f"a shadow branch is not alike at every shift ({error})"
        finally:
            for var, token in reversed(tokens):
                var.reset(token)
    if found.stray:
        return f"untraced readings: {'; '.join(found.stray[:3])}"
    # counts, not identities: `rules.update_gains` is the claim's one reader and passes each reading once
    if found.observed != found.passed:
        return f"{found.observed} readings of {sorted(CLAIMS)} but {found.passed} through `premise_tags.read`"
    rows, desired = built[0], built[-1]
    return found, rows.rows, rows.stability, rows.imposed, desired.desiderata + desired.splits


def _bare(expr):
    """An `Affine`, or a `Desideratum`'s alternatives and frozen mark, stripped of the formal axes."""
    if isinstance(expr, Affine):
        return Affine(without_axes(expr.const, FORMAL), expr.coeffs)
    return tuple(map(_bare, expr.alternatives)), expr.frozen


def _stripped(row) -> tuple:
    expr, why = row
    return _bare(expr), isinstance(why, solve.Frozen)


def _axis_lps(traced: solve.Traced, built_rows: list, requests: tuple, axis, readings: dict,
              stated: dict[str, frozenset[str]]) -> tuple[TaggedLP, ...] | str:
    """The axis's order LP (its case splits and imposed scales, ``requests[0]``) and, where there are desiderata
    (``requests[1]``), the desiderata's LP. A reading's contract covers its copies on its tested input only, and only
    where its op states the contract's ``given`` premises (``stated``: by op, its own statements' names)."""
    index = {v: i for i, v in enumerate(traced.variables)}
    weights = {axis.axis: Fraction(1)}
    interval = {}
    for tag, reading in readings.items():
        failure = reading.failure
        if failure.low is not None and set(failure.given) <= stated[reading.op]:
            at = max(term.at(weights) for term in reading.terms)
            interval[tag + TESTED] = Interval(failure.low.at(weights) - at, failure.high.at(weights) - at,
                                              failure.given)
    contracts = {}

    def tagged(expr: Affine, place: str, transitive: bool = False) -> TaggedRow | str:
        """``expr <= 0`` as a row, each reading's shift on a tag of its own at ``place``: one reading's value may
        reach several terms (an update's action on x and its grown part's on dx), each failing on its own."""
        const = expr.const
        if not is_mono(const):
            if any(x.startswith(FORMAL) for x in const.axes):
                return f"an envelope bound {const} carries a tag"
            return TaggedRow({index[v]: c for v, c in expr.coeffs}, -const.at(weights), _transitive(transitive))
        powers = dict(const.powers)
        shifts = {}
        for tag in (variant for tag in readings for variant in (tag, tag + TESTED)):
            up, down = axis_pair(tag)
            if powers.get(up, 0) != -powers.get(down, 0):
                return f"{tag}'s axes move apart in {const}"
            if powers.get(up, 0):
                shifts[f"{tag}{SPLIT}{place}"] = -powers[up]
                if tag in interval:
                    contracts[f"{tag}{SPLIT}{place}"] = interval[tag]
        return TaggedRow({index[v]: c for v, c in expr.coeffs}, -without_axes(const, FORMAL).at(weights),
                         {**shifts, **_transitive(transitive)})

    rows = [tagged(expr, f"row {i}", isinstance(why, solve.Frozen)) for i, (expr, why) in enumerate(built_rows)]
    for v, value in axis.pins.items():
        if v in axis.derived:
            at = Affine(Mono.of(**{axis.axis: value}))
            rows += [tagged(Affine.var(v) - at, f"pin {v}", True), tagged(at - Affine.var(v), f"pin {v}", True)]
    pins = {index[v]: value for v, value in axis.pins.items() if v not in axis.derived}
    lps = []
    for asked in (requests[0], requests[0] + requests[1])[:1 + bool(requests[1])]:
        groups = [tuple((tagged(alternative, f"request {g}.{b}", item.frozen),) for b, alternative in
                        enumerate(item.alternatives)) for g, item in enumerate(asked)]
        flat = [row for group in groups for branch in group for row in branch]
        if wrong := next((row for row in (*rows, *flat) if isinstance(row, str)), None):
            return wrong
        lps.append(TaggedLP(tuple(map(str, traced.variables)), tuple(rows), tuple(index[v] for v in traced.order),
                            dict(contracts), pins, tuple(groups)))
    return tuple(lps)


def _transitive(on: bool) -> dict[str, Fraction]:
    return {TRANSITIVE: Fraction(1)} if on else {}
