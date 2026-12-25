"""Versioned, JSON-safe interchange for parameter scaling rules."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from fractions import Fraction
import math
from types import SimpleNamespace
import typing

from .assumptions import (DESIDERATA, INPUT_TYPES, Assumptions, Beta, Decided, Deduplicated, NotMaximal, Propagation,
                          Stated, supplied)
from .capture import Capture, Law, Obligation, Outcome
from .claims import CLAIMS
from .exponents import Envelope, Mono, is_mono, mono_max, mono_min
from .graph import AVERAGED, Tensor
from .calculus import STOCK_CLASSES, STOCK_UPDATES, DecayRadius
from .contract import Contract
from .decay_reading import DecayReading, DecayRun, Reading
from .parameterization import (PRODUCT_COEFFICIENTS, FactorBranch, Gauge, MultiplierFree, PastCrossover, Rule, Status,
                               coefficient_premises, factor_branches, parameterize, refusal, unit_rules)
from .roles import ParamRole
from .sde import BaseHyperparameters, CertificateStatus, CorrectorStatus, Exposure, TrainingScale, Undetermined
from .errors import CoherentCopySum, CertificateValidationError, DerivationError
from .provenance import across_overlaps, averages, coherent_at_init, memoized, scoped, zero_set
from .crossover import BaseCount, Crossover
from .param_geometry import param_geometry
from .primitives import of
from .primitives.route import SelectionTail
from .solve import (EXCLUDED_RULE_DIRECTIONS, QUALIFYING_KINDS, Derivation, RayLimit, Violation, eps_sized_for,
                    gradient_coefficients, rederive, resolve_assumptions, steps_grow_with_gradient)
from .verification import Level, Outcome as Conformance, Verification, cell_miss, charged, follows, verified

SCHEMA_VERSION = 39
COEFFICIENTS = ("init_std", "multiplier", "lr", "eps", "weight_decay",
                "one_minus_beta1", "one_minus_beta2")
STEP_COEFFICIENTS = ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")    # a step's: none without one


@dataclass(frozen=True)
class LoadedRules:
    """Rules, reference sizes, and the assumptions supporting them."""

    rules: dict[str, Rule]
    base_sizes: dict[str, int | float]
    derivation_rests_on: tuple[Stated, ...]
    derivation_conventions: tuple[Stated, ...]     # `Derivation.conventions`
    derivation_decided: tuple[Decided, ...]     # `Derivation.decided`
    derivation_assumed: tuple[str, ...]
    diagnostics: tuple[str, ...]          # the derivation's violated checks and unmet desiderata
    unsound: dict[tuple[str, str], tuple[Violation, ...]]    # `Derivation.unsound`
    crossovers: dict[tuple[str, str], tuple[Crossover, ...]]    # `Derivation.crossovers`
    provenance: dict[str, dict[str, tuple[str, ...]]]
    provenance_computed: bool
    provenance_requires: dict[str, tuple[str, ...]]
    # by parameter, the coefficients whose provenance was measured: an empty one elsewhere says nothing (`_provenance`)
    provenance_measured: dict[str, frozenset[str]]
    provenance_unablated: tuple[str, ...]     # the `Assumptions` fields no ablation toggled (`_unablated`)
    # the knobs with an alternative not compared (`provenance_requires`): no entry is shown not to depend on them
    provenance_unmeasured: tuple[str, ...]
    numeric_scales: dict[tuple[str, str], tuple[Mono, str]]
    factors: dict[str, Mono | Envelope | Undetermined]     # `Derivation.factors`
    premises: dict[str, tuple[Stated, ...]]     # by parameter and factor (`coefficient_premises`)
    factor_verification: dict[str, Verification]    # `verification.verified`, by factor
    base_gains: dict[str, float]            # a unit gauge's: each parameter use's base gain, by op (`base_gains`)
    ray_limits: tuple[RayLimit, ...]
    factor_branches: dict[str, FactorBranch | Undetermined]


def _mono_data(value: Mono) -> dict:
    return {"kind": "mono", "exponents": {
        axis: str(power) for axis, power in value.powers
    }}


def _tail(tail: SelectionTail) -> dict:
    return {"tensor": tail.tensor, "why": tail.why, "blind": list(tail.blind), **{
        what: {"base": None if base is None else str(base), "orders": {axis: str(order) for axis, order in orders}}
        for what, (base, orders) in (("selected", tail.selected), ("positions", tail.positions),
                                     ("members", tail.members))}}


def _load_tail(data: dict) -> SelectionTail:
    def count(item: dict):
        return (None if item["base"] is None else Fraction(item["base"]),
                tuple((axis, Fraction(order)) for axis, order in item["orders"].items()))
    return SelectionTail(data["tensor"], *(count(data[what]) for what in ("selected", "positions", "members")),
                         data["why"], tuple(data["blind"]))


def _expression(value: Mono | Envelope) -> dict:
    """A monomial, or a min / max of expressions (an envelope: a max of mins of monomials)."""
    if is_mono(value):
        return _mono_data(value)
    if len(value.groups) == 1:
        return {"kind": "min", "terms": [_mono_data(term) for term in value.groups[0]]}
    return {"kind": "max", "terms": [_mono_data(g[0]) if len(g) == 1 else
                                     {"kind": "min", "terms": [_mono_data(term) for term in g]} for g in value.groups]}


def _stated(item: Stated) -> dict:
    irreducible = item.irreducible and {"owner": item.irreducible.owner.__qualname__,
                                        "values": {name: value for name, value in item.irreducible.values}}
    return {"name": item.name, "statement": item.statement, "special_cases": list(item.special_cases),
            "references": list(item.references), "check": item.check, "irreducible": irreducible,
            "at": list(item.at), "kinds": list(item.kinds), "reasons": list(item.reasons), "family": item.family,
            "convention": item.convention}


def _tuples(value):
    return tuple(map(_tuples, value)) if isinstance(value, list) else value


def _load_stated(item, where: str) -> Stated:
    """The one place a `Stated` is built with a computed name: a serialised assumption (`_stated`)."""
    if (not isinstance(item, Mapping)
            or any(not isinstance(item.get(key), str) for key in ("name", "statement", "check"))
            or any(not isinstance(item.get(key), list) or not all(isinstance(n, str) for n in item[key])
                   for key in ("special_cases", "references", "at", "kinds", "reasons"))
            or "family" not in item or not isinstance(item["family"], str | None)
            or type(item.get("convention")) is not bool
            or "irreducible" not in item):
        raise ValueError(f"{where}: each stated premise must contain string name, statement and check, the claim-name "
                         "lists special_cases and references, the lists at, kinds and reasons, family (a string or "
                         "null), the bool convention, and irreducible")
    stated = Stated(item["name"], item["statement"], special_cases=tuple(item["special_cases"]),
                    references=tuple(item["references"]), check=item["check"], at=tuple(item["at"]),
                    kinds=tuple(item["kinds"]), reasons=tuple(item["reasons"]), family=item["family"],
                    convention=item["convention"])
    record = item["irreducible"]
    if record is None:
        return stated
    owners = [t for t in INPUT_TYPES if isinstance(record, Mapping) and t.__qualname__ == record.get("owner")]
    if (not owners or set(record) != {"owner", "values"} or not isinstance(record["values"], Mapping)
            or set(record["values"]) != set(owners[0].declares.get(stated.name, ()))):
        raise ValueError(f"{where}.irreducible: expected null or {{owner, values}}: an `INPUT_TYPES` name declaring "
                         f"{stated.name!r} and the values of the fields deciding it")
    # re-decided from the recorded input: it must supply every field deciding this assumption (`assumptions.supplied`)
    decided = supplied(owners[0](**{name: _tuples(v) for name, v in record["values"].items()}), stated)
    if decided.irreducible is None:
        raise ValueError(f"{where}.irreducible: the recorded {record['owner']} does not supply {stated.name!r}")
    return decided


def _load_deduplicated(data, assumes: tuple[Stated, ...], name: str) -> tuple[Deduplicated, ...]:
    """The parameter's deduplicated records, each with its parent among ``assumes`` and a claim declaring the pair
    (`Stated.deduplicates`)."""
    if not isinstance(data, list):
        raise ValueError(f"{name}.deduplicated: expected a list")
    records = []
    for i, item in enumerate(data):
        where = f"{name}.deduplicated[{i}]"
        if not isinstance(item, Mapping) or not isinstance(item.get("claim"), str):
            raise ValueError(f"{where}: expected child, parent and a claim name")
        child, parent = (_load_stated(item.get(key), f"{where}.{key}") for key in ("child", "parent"))
        if parent not in assumes:
            raise ValueError(f"{where}: parent {parent.name!r} is not in the parameter's rests_on")
        if child.name in {s.name for s in assumes}:
            raise ValueError(f"{where}: child {child.name!r} is dropped yet in the parameter's rests_on")
        claim = CLAIMS.get(item["claim"])
        if claim is None or (parent.name, child.name) not in claim.entails:
            raise ValueError(f"{where}: claim {item['claim']!r} does not declare that {parent.name!r} implies "
                             f"{child.name!r}")
        if not parent.reports(child):
            raise ValueError(f"{where}: parent {parent.name!r} carries evidence that does not discharge "
                             f"{child.name!r}, so the child would be reported nowhere")
        records.append(Deduplicated(child, parent, item["claim"]))
    return tuple(records)


def _decided(item: Decided) -> dict:
    return {"name": item.name, "outcome": item.outcome.value, "reason": item.reason,
            **({"ray": item.ray} if item.ray is not None else {})}


def _load_decided(item, where: str) -> Decided:
    if not isinstance(item, Mapping) or set(item) - {"ray"} != {"name", "outcome", "reason"}:
        raise ValueError(f"{where}: each decided obligation is {{name, outcome, reason}} with an optional ray")
    return Decided(item["name"], item["outcome"], item["reason"], item.get("ray"))


def _rational(value, field: str) -> Fraction:
    try:
        return Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f"{field}: malformed rational {value!r}") from error


def _infinite(value):
    return "inf" if value == math.inf else value    # JSON has no infinity


def _count_data(value):
    return _rational_data(value) if isinstance(value, Fraction) else _infinite(value)


def _load_count(value, field: str) -> float | Fraction | None:
    return _load_rational_data(value, field) if isinstance(value, Mapping) else _load_infinite(value, field)


def _rational_data(q: Fraction) -> dict:
    return {"numerator": q.numerator, "denominator": q.denominator}


def _load_rational_data(data, field: str) -> Fraction:
    parts = (data.get("numerator"), data.get("denominator")) if isinstance(data, Mapping) else (None, None)
    if any(type(part) is not int for part in parts) or parts[1] == 0:
        raise ValueError(f"{field}: malformed rational {data!r} (integer numerator, nonzero integer denominator)")
    return Fraction(*parts)


def _load_infinite(value, field: str) -> float | None:
    if value is None:
        return None
    if value == "inf":
        return math.inf
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field}: malformed value {value!r} (a number or \"inf\")")
    return value


def _decode_mono(value, field: str) -> Mono:
    exponents = value.get("exponents")
    if not isinstance(exponents, Mapping):
        raise ValueError(f"{field}: expected an exponents mapping")
    return Mono.from_dict({axis: _rational(power, f"{field}.{axis}") for axis, power in exponents.items()})


def _decode_monomial_expression(value, field: str) -> Mono:
    if not isinstance(value, Mapping) or value.get("kind") != "mono":
        raise ValueError(f"{field}: expected monomial")
    return _decode_mono(value, field)


def _decode_expression(value, field: str) -> Mono | Envelope:
    kind = value.get("kind") if isinstance(value, Mapping) else None
    if kind == "mono":
        return _decode_mono(value, field)
    if kind in ("min", "max"):
        terms = value.get("terms")
        if not isinstance(terms, list) or not terms:
            raise ValueError(f"{field}: envelope must contain a nonempty list of terms")
        decoded = [_decode_expression(term, f"{field}.terms[{i}]") for i, term in enumerate(terms)]
        return (mono_min if kind == "min" else mono_max)(decoded)
    raise ValueError(f"{field}: unknown expression kind {kind!r}")


def _axes(value: Mono | Envelope | None) -> set[str]:
    return set() if value is None or isinstance(value, Undetermined) else value.axes


def _validate_base_sizes(sizes: Mapping, used: set[str]) -> dict[str, int | float]:
    missing = used - sizes.keys()
    if missing:
        raise ValueError(f"base_sizes: missing axes {sorted(missing)}")
    result = dict(sizes)
    for axis, value in result.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"base_sizes.{axis}: expected a finite positive number, got {value!r}")
    return result


def _vocabulary(name: str) -> tuple:
    """Every value the `Assumptions` field's annotation names, with coherence betas probed at 0 and 1."""
    hint = typing.get_type_hints(Assumptions, localns={"Tensor": Tensor})[name]
    values = []
    for kind in typing.get_args(hint) or (hint,):
        if kind is Beta:
            values += [Beta(0), Beta(1)]
        elif kind is type(None):
            values.append(None)
        else:
            values += list(kind)
    return tuple(values)


def _alternatives(assumptions: Assumptions, name: str):
    """`assumptions` with ``name`` set to each other value of its vocabulary that `Assumptions` accepts, each distinct
    result once (a value it normalises to another, e.g. a coherence beta of 0 or 1, is that one)."""
    seen = {assumptions}
    for value in _vocabulary(name):
        try:
            changed = replace(assumptions, **{name: value})
        except ValueError:
            continue
        if changed not in seen:
            seen.add(changed)
            yield value, changed


def _set_entry(entries, key, value):
    changed = dict(entries)
    changed[key] = value
    return tuple(changed.items())


# `Assumptions` fields no ablation toggles: held selections and per-op activation alignments are a measurement's
# readings (the latter a first step's, `bounds`); the margin law's beta has no vocabulary; rescaled steps, weight reads
# and descriptors are the optimizer's executed ones, the steps the run's, the earliest layer an evaluation point
UNABLATED = ("held_selection", "activation_alignments", "route_margin_exponent", "fraction_steps", "weight_reads",
             "transforms", "steps", "earliest", "mean_collisions", "hidden_diagonals")


def _unablated(derivation: Derivation, optimizer) -> tuple[str, ...]:
    """The fields ``derivation``'s provenance does not toggle: `UNABLATED`, the grown starts where a step grows with
    the gradient (`parameterization.refusal` renders no stream read at its start's change then), and the structure
    fallback where every parameter has its own."""
    grown = ("grown_starts",) if steps_grow_with_gradient(derivation.graph, optimizer) else ()
    # the fallback no parameter reads (`derive_for` gives each its own structure)
    used = {op.param.name for op in derivation.graph.ops if op.param is not None}
    unread = ("update_alignment",) if used <= set(dict(derivation.assumptions.structures)) else ()
    return UNABLATED + grown + unread


def _ablations(derivation: Derivation, optimizer):
    """Single-knob alternatives to the resolved assumptions, in stable schema order: each the knob (the field and its
    member), the alternative's label and the assumptions."""
    assumptions = derivation.assumptions
    skipped = _unablated(derivation, optimizer)
    graph = derivation.graph
    parameters = tuple(dict.fromkeys(op.param.name for op in graph.ops if op.param is not None))
    parameter_uses = tuple(op.output.name for op in graph.ops if op.param is not None)
    with scoped(zero_set(derivation)):       # the graph read at the derivation's zero set
        overlaps, coherent = across_overlaps(graph), coherent_at_init(graph, every=True)
    structural_items = {
        "across_overlaps": overlaps,
        "depth_tied": tuple(op.output.name for op in graph.ops if op.stream_role == "update"),
        "copy_common": tuple(op.output.name for op in graph.ops),
        "grown_starts": tuple(op.output.name for op in graph.ops if op.stream_role == "start"),
    }
    # a member's label key: across_overlaps holds (op, Mono) pairs, the rest names
    member_key = {"across_overlaps": lambda pair: pair[0]}
    # init_coherent's members: a sum's summed dims (all of them, `coherent_at_init`), an average's averaged count
    # (`graph.AVERAGED`)
    coherent_parts = list(coherent.items()) + [(name, (AVERAGED,)) for name in averages(graph)]
    for item in fields(assumptions):
        name = item.name
        if name == "desiderata" or name in skipped:      # desiderata below
            continue
        value = getattr(assumptions, name)
        if name == "structures":
            selected = dict(value)
            for parameter in parameters:
                current = selected.get(parameter, assumptions.update_alignment)
                for alternative in (item for item in _vocabulary("update_alignment") if item != current):
                    knob = f"assumption:structures:{parameter}"
                    yield knob, f"{knob}:{alternative}", replace(   # its descriptor dropped
                        assumptions, structures=_set_entry(value, parameter, alternative),
                        transforms=tuple(entry for entry in assumptions.transforms if entry[0] != parameter))
            continue
        if name == "sinkhorn_defect_decay":
            if value.powers:
                yield f"assumption:{name}", f"assumption:{name}:remove", replace(assumptions, **{name: Mono()})
            continue
        if name == "update_ranks":
            selected = dict(value)
            for parameter in parameters:
                # its descriptor dropped: the structure and rank are then the engine's `st` / `ur` entries
                kept = tuple(entry for entry in assumptions.transforms if entry[0] != parameter)
                ablated = {}
                if parameter in selected:
                    ablated["remove"] = tuple(entry for entry in value if entry[0] != parameter)
                if selected.get(parameter) != Mono():
                    ablated[str(Mono())] = _set_entry(value, parameter, Mono())
                knob = f"assumption:update_ranks:{parameter}"
                for label, ranks in ablated.items():
                    yield knob, f"{knob}:{label}", replace(assumptions, update_ranks=ranks, transforms=kept)
            continue
        elif name == "propagation":
            selected = dict(value.shares)
            for use in parameter_uses:
                current, knob = selected.get(use, value.default), f"assumption:propagation:{use}"
                if use in selected:
                    yield knob, f"{knob}:remove", replace(assumptions, propagation=Propagation(
                        tuple(entry for entry in value.shares if entry[0] != use), value.default))
                for share in (None, Mono()):
                    if share != current:
                        yield knob, f"{knob}:{share}", replace(
                            assumptions, propagation=Propagation(_set_entry(value.shares, use, share), value.default))
            for default in (None, Mono()):
                if default != value.default:
                    yield "assumption:propagation:default", f"assumption:propagation:default:{default}", replace(
                        assumptions, propagation=Propagation(value.shares, default))
            continue
        elif name == "init_coherent":
            # toggle one part of an op's entry (its summed dims, or its averaged count), keeping the other
            entries = {t.name: dims for t, dims in value}
            for op, part in coherent_parts:
                current = entries.get(op, ())
                kept = tuple(d for d in current if (d == AVERAGED) != (part == (AVERAGED,)))
                toggled = kept if len(kept) < len(current) else kept + part
                changed = {**entries, op: toggled}
                knob = f"assumption:init_coherent:{op}" + (f":{AVERAGED}" if part == (AVERAGED,) else "")
                yield knob, knob, replace(assumptions, init_coherent=tuple(
                    (graph.tensors[n], dims) for n, dims in changed.items() if dims))
            continue
        elif name in structural_items:
            # These have already been structurally resolved by derive. Toggle one selected
            # item at a time, including applicable items absent from an empty override.
            # one member per key, a selected entry replacing the structure's (an overlap override): a selected member's
            # alternative drops it (an average's coherent end), an unselected one's adds it
            selected, key = value or (), member_key.get(name, str)
            chosen = {key(item) for item in selected}
            members = {key(item): item for item in structural_items[name]} | {key(item): item for item in selected}
            for label, member in members.items():
                alternative = (tuple(item for item in selected if key(item) != label)
                               if label in chosen else selected + (member,))
                knob = f"assumption:{name}:{label}"
                yield knob, knob, replace(assumptions, **{name: alternative})
            continue
        for alternative, ablated in _alternatives(assumptions, name):
            yield f"assumption:{name}", f"assumption:{name}:{alternative}", ablated
    for desideratum in assumptions.desiderata:
        remaining = tuple(item for item in assumptions.desiderata if item != desideratum)
        yield f"desideratum:{desideratum}", f"desideratum:{desideratum}", replace(assumptions, desiderata=remaining)
    for desideratum in DESIDERATA:
        if desideratum not in assumptions.desiderata:
            yield f"desideratum:{desideratum}", f"desideratum:{desideratum}", replace(
                assumptions, desiderata=assumptions.desiderata + (desideratum,))


def _unsound(derivation: Derivation) -> list[dict]:
    return [{"quantity": quantity, "name": name,
             "violations": [{"tensor": v.tensor, "quantity": v.quantity, "issue": v.issue,
                             "excess": _mono_data(v.excess)} for v in violations]}
            for (quantity, name), violations in derivation.unsound.items()]


def _load_unsound(data) -> dict[tuple[str, str], tuple[Violation, ...]]:
    return {(entry["quantity"], entry["name"]): tuple(
        Violation(v["tensor"], v["quantity"], v["issue"], _decode_monomial_expression(v["excess"], "unsound.excess"))
        for v in entry["violations"]) for entry in data}


def _counts(counts) -> list[dict]:
    return [{"input": b.input, "what": b.what, "size": _mono_data(b.size), "base": _count_data(b.base),
             "bound": b.bound} for b in counts]


def _load_counts(data, field: str) -> tuple[BaseCount, ...]:
    return tuple(BaseCount(b["input"], b["what"], _decode_monomial_expression(b["size"], f"crossovers.{field}.size"),
                           _load_count(b["base"], f"crossovers.{field}.base"), b["bound"]) for b in data)


def _crossover(c: Crossover) -> dict:
    return {"tensor": c.tensor, "quantity": c.quantity, "axis": c.axis, "claim": c.claim, "kind": c.kind,
            "leading": str(c.leading), "dropped": str(c.dropped),
            "base": _counts(c.base), "others": _counts(c.others),
            "crossover": _infinite(c.crossover),
            "power": c.power, "constant": None if c.constant is None else _rational_data(c.constant),
            "unit": list(c.unit),
            "conservative": c.conservative, "under": [_stated(a) for a in c.under], "holds": c.holds,
            "regime": c.regime, "span": None if c.span is None else [_infinite(x) for x in c.span],
            "held": [[axis, ratio] for axis, ratio in c.held]}


def _crossovers(derivation: Derivation) -> list[dict]:
    return [{"quantity": quantity, "name": name, "crossovers": [_crossover(c) for c in found]}
            for (quantity, name), found in derivation.crossovers.items()]


def _load_crossover(c) -> Crossover:
    return Crossover(
        c["tensor"], c["quantity"], c["axis"], c["claim"], c["kind"], _rational(c["leading"], "crossovers.leading"),
        _rational(c["dropped"], "crossovers.dropped"),
        _load_counts(c["base"], "base"),
        _load_infinite(c["crossover"], "crossovers.crossover"), c["power"],
        None if c["constant"] is None else _load_rational_data(c["constant"], "crossovers.constant"), tuple(c["unit"]),
        c["conservative"],
        tuple(_load_stated(a, "crossovers.under") for a in c["under"]), c["holds"], c["regime"],
        None if c["span"] is None else tuple(_load_infinite(x, "crossovers.span") for x in c["span"]),
        _load_counts(c["others"], "others"), tuple((axis, ratio) for axis, ratio in c["held"]))


def _matched(value: Undetermined) -> dict:
    """An undetermined value's matched horizon, where it has one (`Undetermined.matched_horizon`)."""
    return {} if value.matched_horizon is None else {"matched_horizon": str(value.matched_horizon)}


def _load_undetermined(data: Mapping, key: str, where: str) -> Undetermined:
    """An undetermined value: its reason under ``key``, and its matched horizon if any (`_matched`)."""
    reason, matched = data[key], data.get("matched_horizon")
    if not isinstance(reason, str) or not reason:
        raise ValueError(f"{where}: undetermined reason must be a nonempty string")
    if matched is not None and not isinstance(matched, str):
        raise ValueError(f"{where}: matched_horizon must be a rational string")
    return Undetermined(reason, None if matched is None else _rational(matched, f"{where}.matched_horizon"))


def _share_data(share) -> dict:
    """A value outside the entries (a step share, a factor, a decay reading's weight decay): undetermined with its
    reason, or its expression."""
    return {"undetermined": share.reason, **_matched(share)} if isinstance(share, Undetermined) else _expression(share)


def _load_share(data, where: str):
    if isinstance(data, Mapping) and "undetermined" in data:
        return _load_undetermined(data, "undetermined", where)
    return _decode_expression(data, where)


def _reading(item: Reading) -> dict:
    return {"reading": item.reading.value, "holds": [_crossover(c) for c in item.holds],
            "weight_decay": _share_data(item.weight_decay)}


def _load_reading(data, where: str) -> Reading:
    return Reading(DecayReading(data["reading"]), _load_share(data["weight_decay"], f"{where}.weight_decay"),
                   tuple(_load_crossover(c) for c in data["holds"]))


def _load_crossovers(data) -> dict[tuple[str, str], tuple[Crossover, ...]]:
    return {(entry["quantity"], entry["name"]): tuple(_load_crossover(c) for c in entry["crossovers"])
            for entry in data}


def _past_data(c: PastCrossover) -> dict:
    return {"fields": list(c.fields), "tensor": c.tensor, "axis": c.axis, "side": c.side,
            "at": "inf" if c.at is not None and math.isinf(c.at) else c.at, "branch": c.branch,
            "limit": None if c.limit is None else str(c.limit),
            "orders": {axis: str(order) for axis, order in c.orders}, "premise": list(c.premise),
            "tail": None if c.tail is None else _tail(c.tail), "text": str(c)}


PAST_SIDES = ("past", "below", "selection")     # `PastCrossover.side`


FACTOR_FIELDS = ("factor",)                     # a factor's crossover names it so (`factor_branches`)


def _load_past(c, where: str, vocabulary: tuple[str, ...]) -> PastCrossover:
    """A past crossover (`_past_data`), its fields of their types and of ``vocabulary``."""
    try:
        strings = [c[key] for key in ("tensor", "axis", "side", "branch")]
        lists = [c[key] for key in ("fields", "premise")]
        orders, tail, limit = c["orders"], c["tail"], c["limit"]
        at = _load_infinite(c["at"], f"{where}.at")
    except (KeyError, TypeError) as error:
        raise ValueError(f"{where}: malformed past crossover ({error!r})") from None
    if (not all(isinstance(item, str) for item in strings) or not isinstance(orders, Mapping)
            or not all(isinstance(found, list) and all(isinstance(item, str) for item in found) for found in lists)):
        raise ValueError(f"{where}: fields and premise are lists of strings, tensor, axis, side and branch strings, "
                         "orders a mapping")
    # what `PastCrossover.excludes` and `require_branch` compare by: another spelling would read as the other side,
    # or as no field of the rule
    fields, side = lists[0], strings[2]
    if (not fields or set(fields) - set(vocabulary) or side not in PAST_SIDES
            or (side == "selection") != (tail is not None)):
        raise ValueError(f"{where}: fields among {vocabulary}, side one of {PAST_SIDES} (selection: with its tail)")
    return PastCrossover(tuple(fields), *strings[:3], at, strings[3],
                         None if limit is None else _rational(limit, f"{where}.limit"),
                         tuple((axis, _rational(order, f"{where}.orders.{axis}")) for axis, order in orders.items()),
                         tuple(lists[1]), None if tail is None else _load_tail(tail))


def _load_ray_limit(entry: Mapping) -> RayLimit:
    if (not isinstance(entry, Mapping)
            or not all(isinstance(entry.get(k), str) and entry[k] for k in ("output", "reason"))):
        raise ValueError("ray_limits: expected nonempty output and reason")
    return RayLimit(entry["output"], _decode_expression(entry["growth"], "ray_limits.growth"), entry["reason"])


def _diagnostics(derivation: Derivation) -> list[str]:
    diagnostics = list(derivation.issues)
    if derivation.outside_domain is None:
        diagnostics.extend(f"unmet {family}: {bad}" for family, bad in derivation.unmet().items())
    return diagnostics


def _issue(item) -> tuple:
    """What makes a diagnostic the same one in an alternative: a gap's parameters and fix (its text quotes exponents the
    alternative may move), any other's text (an undetermined coefficient's is its reason)."""
    return (NotMaximal, item.params, item.fix) if isinstance(item, NotMaximal) else (str, str(item))


def _provenance(derivation: Derivation, rules: Mapping[str, Rule], optimizer, gauge: Gauge,
                training: TrainingScale | None, decay_radius: DecayRadius | str, run: DecayRun | None,
                base: BaseHyperparameters | None) -> tuple[dict, dict, set, list]:
    """By parameter and coefficient, the knobs (`_ablations`) one of whose alternatives changes it, each re-derived by
    the derivation's own pipeline (`solve.rederive`) and rendered as ``rules`` were; the alternatives not compared, each
    with why (a refusal, or a diagnostic the baseline does not have); the (parameter, coefficient) pairs measured
    (compared against some alternative, or named by a refused one's own reading); and the knobs with an alternative not
    compared, on which no coefficient is shown not to depend."""
    result = {name: {coefficient: [] for coefficient in COEFFICIENTS} for name in rules}
    requires, measured, unmeasured = {}, set(), []
    init = derivation.derived_with[1]
    known = set(map(_issue, _diagnostics(eps_sized_for(derivation, optimizer))))
    for knob, label, assumptions in _ablations(derivation, optimizer):
        try:
            with memoized(dict(init)):              # the derivation's zero set
                resolved = resolve_assumptions(derivation.graph, assumptions)
            if resolved == derivation.assumptions:
                continue
            ablated = rederive(derivation, assumptions)
        except CertificateValidationError:
            raise
        except CoherentCopySum as error:        # the coherent reading the gradients rest on: a dependency
            geometry = param_geometry(derivation.graph)
            for name in error.params & rules.keys():
                for coefficient in gradient_coefficients(derivation, optimizer, geometry, name):
                    measured.add((name, coefficient))
                    if knob not in result[name][coefficient]:
                        result[name][coefficient].append(knob)
            unmeasured += [knob] * (knob not in unmeasured)     # no rules to compare the other coefficients with
            continue
        except DerivationError as error:
            requires[label] = [f"solver failure: {error}"]
        else:
            if (error := refusal(ablated, optimizer, training)) is not None:
                requires[label] = [f"not rendered: {error}"]
            else:
                sized = eps_sized_for(ablated, optimizer)
                if new := [str(item) for item in _diagnostics(sized) if _issue(item) not in known]:
                    requires[label] = new
        if label in requires:
            unmeasured += [knob] * (knob not in unmeasured)
            continue
        changed = parameterize(sized, optimizer, gauge, training, decay_radius, run, base)
        for name, rule in rules.items():
            if name not in changed:
                raise ValueError(f"provenance ablation {label} omitted parameter {name!r}")
            for coefficient in COEFFICIENTS:
                measured.add((name, coefficient))
                if getattr(rule, coefficient) != getattr(changed[name], coefficient):
                    if knob not in result[name][coefficient]:
                        result[name][coefficient].append(knob)
    dependencies = {name: {coefficient: tuple(labels) for coefficient, labels in entries.items()}
                    for name, entries in result.items()}
    return dependencies, requires, measured, unmeasured


def base_gains(graph, base_dims: Mapping[str, int]) -> dict[str, float]:
    """Each parameter use's base gain (`Primitive.base_gain`, unit scaling's forward multiplier at the base) at the base
    build's dim sizes ``base_dims``, by op output."""
    if missing := sorted({d.name for d in graph.dims.values()} - set(base_dims)):
        raise ValueError(f"base_dims has no size for dims {missing}")
    ctx = SimpleNamespace(base_size=lambda d: base_dims[d.name])       # a base gain reads the base sizes only
    return {op.output.name: of(op).base_gain(op, ctx) for op in graph.ops if op.param is not None}


def export_rules(derivation: Derivation, rules: Mapping[str, Rule], *, optimizer,
                 base_sizes: Mapping[str, int | float], gauge: Gauge = MultiplierFree(),
                 training: TrainingScale | Mapping[str, TrainingScale] | None = None,
                 decay_radius: DecayRadius | str = DecayRadius.UPDATE, run: DecayRun | None = None,
                 base: BaseHyperparameters | None = None, include_provenance: bool = False,
                 base_dims: Mapping[str, int] | None = None) -> dict:
    """Rules must match the rendering options. Provenance re-derives each alternative (`_provenance`: an entry's
    ``depends_on`` is measured only where its ``measured`` says so, and never against a knob in ``unmeasured``); O(1)
    constants are omitted, but a unit gauge's base gains (`base_gains`, at the base build's dim sizes ``base_dims``, which it requires) are kept;
    its op constants, which read a sequence length, are not (`Traced.unit_factors` computes them)."""
    used = {axis for rule in rules.values() for coefficient in COEFFICIENTS
            for axis in _axes(getattr(rule, coefficient))}
    used |= {axis for rule in rules.values() for axis in rule.exposure.scale.axes}
    used |= {axis for scale, _ in derivation.numeric_scales.values() for axis in scale.axes}
    used |= {axis for factor in derivation.factors.values() for axis in _axes(factor)}
    used |= {axis for limit in derivation.ray_limits for axis in limit.growth.axes}
    sizes = _validate_base_sizes(base_sizes, used)

    rendered = parameterize(derivation, optimizer, gauge, training, decay_radius, run, base)
    if dict(rules) != rendered:
        different = sorted(set(rules) | set(rendered))
        different = [name for name in different if rules.get(name) != rendered.get(name)]
        raise ValueError(f"rules do not match the derivation and rendering options: {different}")
    if unverified := sorted(name for name, rule in rules.items()
                            if not follows(rule.verification, rendered[name].verification)):
        raise ValueError(f"rules {unverified}: their verification is not the rendered one (`verification.failed`)")
    if uncontracted := sorted(name for name, rule in rules.items()
                              if _update(rule.contract) != _update(rendered[name].contract)):
        raise ValueError(f"rules {uncontracted}: their optimizer contract is not the rendered one (`Rule.contract`'s "
                         "update, compared apart from the rule's value)")
    unit = gauge.unit and derivation.outside_domain is None
    if unit and base_dims is None:
        raise ValueError("a unit gauge's base gains need base_dims, the base build's dim sizes")
    gains = base_gains(derivation.source, base_dims) if unit else {}
    provenance = {name: {coefficient: () for coefficient in COEFFICIENTS} for name in rules}
    requires, measured, unmeasured = {}, set(), []
    computed = include_provenance and derivation.outside_domain is None     # no alternative to a refused derivation
    if computed:
        provenance, requires, measured, unmeasured = _provenance(
            derivation, rules, optimizer, gauge, training, decay_radius, run, base)
    parameters, qualified_by = {}, coefficient_premises(derivation)
    for name, rule in rules.items():
        entries = {}
        kinds = [item.name for item in rule.qualified_by]
        for coefficient in COEFFICIENTS:
            value = getattr(rule, coefficient)
            if value is None:
                zero = coefficient == "init_std" and rule.status is not Status.UNREACHED
                status = "zero_init" if zero else "not_applicable"
                entries[coefficient] = {"status": status, "depends_on": list(provenance[name][coefficient])}
            elif isinstance(value, Undetermined):
                entries[coefficient] = {"status": "undetermined", "reason": value.reason, **_matched(value),
                                        "depends_on": list(provenance[name][coefficient])}
            elif kinds and coefficient in PRODUCT_COEFFICIENTS:     # qualified (`Rule.qualified_by`)
                status = "restricted" if EXCLUDED_RULE_DIRECTIONS in kinds else "qualified"
                entries[coefficient] = {"status": status, "expression": _expression(value),
                                        "premises": kinds, "depends_on": list(provenance[name][coefficient])}
            else:
                entries[coefficient] = {"status": "exponent", "expression": _expression(value),
                                        "depends_on": list(provenance[name][coefficient])}
            entries[coefficient]["measured"] = (name, coefficient) in measured
            if value is not None:
                found = rule.verification[coefficient]
                entries[coefficient]["level"] = found.level.value
                entries[coefficient]["conformance"] = [{"axis": axis, "outcome": outcome.value, "why": why}
                                                       for axis, outcome, why in found.conformance]
        # Shape is display-only; stock names the torch.optim class that executes the update (`Rule.stock`), checked
        # at load against the update's transform and manifold (`Rule.update_identity`).
        parameters[name] = {
            "shape": rule.shape,
            "status": rule.status.value,
            "stock": rule.stock,
            "update": None if rule.update_identity is None else dict(zip(("transform", "manifold"),
                                                                          rule.update_identity)),
            "unit": rule.unit,
            "gradient_coupled_l2": rule.gradient_coupled_l2,
            # the rendered contract: the rule's update (checked above), labelled by the exported optimizer
            "contract": None if (contract := rendered[name].contract) is None else {
                "optimizer": contract.optimizer, "update": list(contract.update)},
            "exposure": {"scale": _mono_data(rule.exposure.scale), "constant": _rational_data(rule.exposure.constant)},
            "role": {"key": list(rule.role.role_key), "gates": list(rule.role.gates)},
            "rests_on": [_stated(item) for item in rule.assumes],
            "deduplicated": [{"child": _stated(r.child), "parent": _stated(r.parent), "claim": r.claim}
                             for r in rule.deduplicated],
            "decided": [_decided(item) for item in rule.decided],
            "premises": [_stated(item) for item in rule.qualified_by],
            "diagnostics": {
                "corrector_status": None if rule.corrector_status is None else rule.corrector_status.value,
                "offset_certificate_status": (None if rule.offset_certificate_status is None else
                                              rule.offset_certificate_status.value),
                "biased_drift": rule.biased_drift,
                "augmented_state": rule.augmented_state,
                "memory_class": rule.memory_class,
                "response_source": rule.response_source,
            },
            "capture": None if rule.capture is None else _capture(rule.capture),
            "past_crossover": [_past_data(c) for c in rule.past_crossover],
            "step_share": None if rule.step_share is None else _share_data(rule.step_share),
            "decay_reading": None if rule.decay_reading is None else rule.decay_reading.value,
            "decay_readings": [_reading(item) for item in rule.decay_readings],
            "lr_crossovers": list(rule.lr_crossovers),
            "verification": _links(rule.verification),
            "refused": list(rule.refused),
            "entries": entries,
        }
    sized = eps_sized_for(derivation, optimizer)        # what the rules rest on, as `parameterize` sizes it
    rests_on = [_stated(item) for item in charged(sized, rules)]
    numeric_scales = [{"op": op, "attribute": attribute, "expression": _mono_data(scale), "reason": reason}
                      for (op, attribute), (scale, reason) in sorted(derivation.numeric_scales.items())]
    # a factor rests on what every rule does (`statuses`, `failed`); without rules, on what the derivation read
    # its conformance is its parameter's own (`verification.conformed`): not the factor's
    shared = {replace(rule.verification["multiplier"], conformance=()) for rule in (rules or rendered).values()
              if not isinstance(rule.multiplier, Undetermined)} or {
        verified(sized, charged(sized, {}))}
    if len(shared) != 1:
        raise ValueError(f"the rules carry {len(shared)} verifications, not one to give the factors")
    factors = dict.fromkeys(derivation.factors, shared.pop())
    domains = {}
    if derivation.ray_limits:
        domains = {"ray_limits": [{"output": limit.output, "growth": _expression(limit.growth), "reason": limit.reason}
                                  for limit in derivation.ray_limits]}
    branches = factor_branches(derivation) if domains else {}
    return {"schema_version": SCHEMA_VERSION, "base_sizes": sizes, **domains,
            "provenance": {"computed": computed, "method": "single-toggle ablation",
                           "stated_items": "global (not toggleable)",
                           "unablated": list(_unablated(derivation, optimizer)) if computed else [],
                           "requires": requires, "unmeasured": unmeasured},
            "derivation_rests_on": rests_on,
            "derivation_conventions": [_stated(item) for item in sized.conventions],
            "derivation_decided": [_decided(item) for item in sized.decided],
            "derivation_assumed": list(sized.assumed),
            "diagnostics": _diagnostics(sized), "unsound": _unsound(sized),
            "crossovers": _crossovers(derivation),
            "numeric_scales": numeric_scales, "parameters": parameters, "base_gains": gains,
            "factors": {name: {"expression": _share_data(factor),
                               "premises": [_stated(item) for item in qualified_by[name]],
                               "level": (Level.UNDETERMINED if isinstance(factor, Undetermined)
                                         else factors[name].level).value,
                               "verification": _links({name: factors[name]}),
                               **({"past_crossover": [_past_data(c) for c in branches[name].past]}
                                  if isinstance(branches.get(name), FactorBranch) else {})}
                        for name, factor in sorted(derivation.factors.items())}}


LINKS = ("uncredited", "stated", "issues", "misses")     # an owner's `Verification`s share these, not their levels


def _links(found: Mapping[str, Verification]) -> dict:
    """The links ``found``'s coefficients share (`verification.statuses` charges every one alike)."""
    links = {tuple(getattr(v, k) for k in LINKS) for v in found.values()}
    if len(links) != 1:
        raise ValueError(f"coefficients {sorted(found)} do not share their verification links")
    return dict(zip(LINKS, map(list, links.pop())))


def _load_conformance(notes, where: str) -> tuple:
    """A coefficient's executed conformance (`verification.conformed`): (axis, `Outcome`, why) per measured axis."""
    if not isinstance(notes, list) or not all(isinstance(note, Mapping) and set(note) == {"axis", "outcome", "why"}
                                              and isinstance(note["axis"], str) and isinstance(note["why"], str)
                                              for note in notes):
        raise ValueError(f"{where}.conformance: expected a list of {{axis, outcome, why}}")
    try:
        return tuple((note["axis"], Conformance(note["outcome"]), note["why"]) for note in notes)
    except ValueError:
        raise ValueError(f"{where}.conformance: unknown outcome in {notes}") from None


def _load_update(value, name: str) -> tuple[str, bool] | None:
    """A rule's update identity (`Rule.update_identity`): null, or its transform's name and whether on a manifold."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {"transform", "manifold"} or not isinstance(
            value["transform"], str) or not isinstance(value["manifold"], bool):
        raise ValueError(f"{name}.update: expected null or {{transform: str, manifold: bool}}, got {value!r}")
    return value["transform"], value["manifold"]


def _load_stock(value, name: str, coupled_l2: bool, lr, eps, update: tuple[str, bool] | None):
    """A rule's torch.optim class (`Rule.stock`): null, or a supported class consistent with the rule: the transform
    the class executes (`calculus.STOCK_UPDATES`) on no manifold, a stepped, decoupled update, with an eps where the
    class adds one (AdamW) and none where it does not (SGD)."""
    if value is None:
        return None
    if value not in STOCK_CLASSES:
        raise ValueError(f"{name}.stock: unsupported torch.optim class {value!r} (supported: {STOCK_CLASSES})")
    if update not in [(executed, False) for executed in STOCK_UPDATES[value]]:
        raise ValueError(f"{name}.stock: torch.optim.{value} executes the {' or '.join(STOCK_UPDATES[value])} update on no "
                         f"manifold, where the rule's is {update}")
    if coupled_l2 or lr is None or (eps is None) != (value == "SGD"):
        raise ValueError(f"{name}.stock: torch.optim.{value} does not execute this rule (lr {lr}, eps {eps}, "
                         f"gradient-coupled L2 {coupled_l2})")
    return value


def _load_claims(data, where: str) -> tuple[str, ...]:
    if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
        raise ValueError(f"{where}: expected a list of claim names")
    return tuple(data)


def _load_refused(value, name: str) -> tuple[str, ...]:
    """A rule's refusals: a list of nonempty strings."""
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"{name}.refused: expected a list of nonempty strings, got {value!r}")
    return tuple(value)


def _update(contract: Contract | None) -> tuple[str, ...] | None:
    """What a contract compares by (`contract.mismatch`): its update items; its optimizer name is a label."""
    return None if contract is None else contract.update


def _load_contract(value, name: str) -> Contract | None:
    """A rule's optimizer contract (`Rule.contract`): null (`param_groups` then refuses to execute it) or its descriptor
    name and update items."""
    if value is None:
        return None
    if (not isinstance(value, Mapping) or set(value) != {"optimizer", "update"}
            or not isinstance(value["optimizer"], str) or not value["optimizer"] or not isinstance(value["update"], list)
            or not value["update"] or not all(isinstance(item, str) and item for item in value["update"])):
        raise ValueError(f"{name}.contract: expected null, or an optimizer name and a nonempty list of nonempty update "
                         f"items, got {value!r}")
    return Contract(value["optimizer"], tuple(value["update"]))


def _load_verification(level, links, where: str, *, undetermined: bool = False) -> Verification:
    if not isinstance(links, Mapping) or set(links) != set(LINKS) or not all(
            isinstance(found, list) and all(isinstance(item, str) for item in found) for found in links.values()):
        raise ValueError(f"{where}.verification: expected lists of strings {', '.join(LINKS)}")
    try:
        level = Level(level)
    except ValueError:
        raise ValueError(f"{where}.verification: unknown level {level!r}") from None
    if undetermined:
        expected = Level.UNDETERMINED
    elif links["misses"]:
        expected = Level.CONFORMANCE_FAILED
    elif links["stated"] or links["issues"]:
        expected = Level.STATED
    else:
        expected = Level.DERIVED if links["uncredited"] else Level.PROVED
    if level is not expected:
        raise ValueError(f"{where}.verification: expected level {expected.value!r}, got {level.value!r}")
    return Verification(level, **{k: tuple(links[k]) for k in LINKS})


def _capture(c: Capture) -> dict:
    def obligation(o: Obligation | None):
        return None if o is None else {
            "outcome": o.outcome.value, "reason": o.reason,
            "rests_on": [_stated(item) for item in o.stated],
            "correction": None if o.correction is None else _expression(o.correction)}
    return {"law": c.law.value,
            "law_rests_on": [_stated(item) for item in c.law_stated],
            "position_null": c.position_null, "first_update": c.first_update,
            **{part: obligation(getattr(c, part)) for part in ("own", "population", "persistence", "depth")}}


def _load_capture(data, name: str, dropped: tuple[Stated, ...]) -> Capture | None:
    """The certificate, without the premises in ``dropped`` (the parameter's deduplicated children)."""
    if data is None:
        return None
    where = f"{name}.capture"
    try:
        def obligation(o, part, optional=False):
            if o is None and optional:
                return None
            part_where = f"{where}.{part}"
            if not isinstance(o, Mapping):
                raise ValueError(f"{part_where}: obligation must be an object")
            if not isinstance(o["reason"], str):
                raise ValueError(f"{part_where}: reason must be a string")
            if not isinstance(o["rests_on"], list):
                raise ValueError(f"{part_where}: rests_on must be a list")
            stated = [_load_stated(item, part_where) for item in o["rests_on"]]
            outcome = Outcome(o["outcome"])
            correction = o["correction"]
            if outcome in (Outcome.DERIVED, Outcome.CONDITIONAL) and correction is not None:
                raise ValueError(f"{part_where}: {outcome.value} obligation forbids a correction")
            return Obligation(outcome, o["reason"], tuple(stated),
                              None if correction is None else
                              _decode_monomial_expression(correction, f"{part_where}.correction"))
        if not isinstance(data["position_null"], bool):
            raise ValueError(f"{where}: position_null must be a bool")
        if isinstance(data["first_update"], bool) or not isinstance(data["first_update"], int):
            raise ValueError(f"{where}: first_update must be a non-boolean int")
        if data["first_update"] < 1:
            raise ValueError(f"{where}: first_update must be positive")
        if not isinstance(data["law_rests_on"], list):
            raise ValueError(f"{where}: law_rests_on must be a list")
        law_stated = [_load_stated(item, f"{where}.law_rests_on") for item in data["law_rests_on"]]
        capture = Capture(Law(data["law"]), data["position_null"], data["first_update"],
                          *(obligation(data[part], part) for part in ("own", "population", "persistence")),
                          obligation(data["depth"], "depth", optional=True), tuple(law_stated))
        return replace(capture, deduplicated=tuple(s for s in capture.stated if s in dropped))
    except (KeyError, TypeError) as error:
        raise ValueError(f"{where}: malformed certificate ({error!r})") from None


def load_rules(data: Mapping) -> LoadedRules:
    """Load coefficients, reference sizes, and stated assumptions. Retain optimizer and gauge separately. Premises are
    checked against their parameters' entries and rests_on; a factor's are taken as stored."""
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported rules schema version {data.get('schema_version')!r}")
    result = {}
    provenance, measured, failed = {}, {}, set()
    metadata = data["provenance"]
    if type(metadata.get("computed")) is not bool:
        raise ValueError("provenance.computed: expected a bool")
    limits = tuple(_load_ray_limit(entry) for entry in data.get("ray_limits", ()))
    for name, parameter in data["parameters"].items():
        unit = parameter.get("unit")
        if type(unit) is not bool:
            raise ValueError(f"{name}.unit: expected a bool")
        entries = parameter["entries"]
        missing = set(COEFFICIENTS) - entries.keys()
        if missing:
            raise ValueError(f"{name}: missing coefficients {sorted(missing)}")
        assumes = tuple(_load_stated(item, f"{name}.rests_on") for item in parameter["rests_on"])
        if conventions := [s.name for s in assumes if s.convention]:
            raise ValueError(f"{name}.rests_on: {conventions} are conventions, not premises")
        deduplicated = _load_deduplicated(parameter["deduplicated"], assumes, name)
        kept = _load_premises(parameter, name)
        if not set(kept) <= set(assumes):
            raise ValueError(f"{name}.premises: not among its rests_on")
        kinds = [item.name for item in kept]
        if bool(limits) != (EXCLUDED_RULE_DIRECTIONS in kinds):
            raise ValueError(f"{name}: the restricted rule and its ray_limits must accompany each other")
        update = _load_update(parameter["update"], name)
        try:
            rule_status = Status(parameter["status"])
        except ValueError:
            raise ValueError(f"{name}.status: unknown value {parameter['status']!r}") from None
        refused = _load_refused(parameter["refused"], name)
        # the transform `param_groups` checks the executed one against: a step's (a refused rule is never applied)
        if update is not None and (rule_status is not Status.STEPPED or not update[0]) or (
                update is None and rule_status is Status.STEPPED and not refused):
            raise ValueError(f"{name}.update: a stepped parameter's rule names its transform, and only a stepped one's")
        values, verification = {}, {}
        provenance[name] = {}
        past = tuple(_load_past(c, f"{name}.past_crossover", COEFFICIENTS) for c in parameter["past_crossover"])
        for coefficient in COEFFICIENTS:
            entry = entries[coefficient]
            status = entry["status"]
            qualified = bool(kinds) and coefficient in PRODUCT_COEFFICIENTS     # `Rule.qualified_by`
            expected = ("restricted" if EXCLUDED_RULE_DIRECTIONS in kinds else "qualified") if qualified else "exponent"
            if status == expected:
                if qualified and "premises" not in entry:
                    raise ValueError(f"{name}.{coefficient}: missing premises")
                if qualified and entry["premises"] != kinds:
                    raise ValueError(f"{name}.{coefficient}: premises {entry['premises']!r} are not its parameter's "
                                     f"{kinds!r}")
                values[coefficient] = _decode_expression(entry["expression"], f"{name}.{coefficient}")
            elif status == "zero_init" and coefficient == "init_std":
                values[coefficient] = None
            elif status == "not_applicable" and (coefficient in STEP_COEFFICIENTS
                                                 or coefficient == "init_std" and rule_status is Status.UNREACHED):
                values[coefficient] = None
            elif status == "undetermined" and (coefficient in STEP_COEFFICIENTS
                                                or EXCLUDED_RULE_DIRECTIONS in kinds and parameter["refused"]):
                values[coefficient] = _load_undetermined(entry, "reason", f"{name}.{coefficient}")
            else:
                raise ValueError(f"{name}.{coefficient}: invalid status {status!r}")
            if (values[coefficient] is None) != ("level" not in entry):
                raise ValueError(f"{name}.{coefficient}: a verification level goes with a value, and only with one")
            if values[coefficient] is not None:
                verification[coefficient] = replace(_load_verification(
                    entry["level"], parameter.get("verification"), f"{name}.{coefficient}",
                    undetermined=isinstance(values[coefficient], Undetermined)),
                    conformance=_load_conformance(entry.get("conformance"), f"{name}.{coefficient}"))
                failed |= {cell_miss(name, coefficient, axis, why)
                           for axis, outcome, why in verification[coefficient].conformance
                           if outcome is Conformance.FAILED}
            provenance[name][coefficient] = tuple(entry["depends_on"])
        # an entry's provenance is measured only in a computed one, and its dependencies only where measured
        found = {c: entries[c].get("measured") for c in COEFFICIENTS}
        if unmeasured := sorted(c for c, flag in found.items() if type(flag) is not bool
                                or flag and not metadata["computed"] or entries[c]["depends_on"] and not flag):
            raise ValueError(f"{name}: entries {unmeasured}: measured is a bool, true only in a computed provenance "
                             "and wherever the entry has dependencies")
        measured[name] = frozenset(c for c, flag in found.items() if flag)
        exposure_data = parameter["exposure"]
        constant = _load_rational_data(exposure_data["constant"], f"{name}.exposure.constant")
        if constant <= 0:
            raise ValueError(f"{name}.exposure.constant: expected a positive rational")
        exposure = Exposure(_decode_monomial_expression(exposure_data["scale"], f"{name}.exposure.scale"), constant)
        role_data = parameter["role"]
        if (not isinstance(role_data, Mapping) or not isinstance(role_data.get("key"), list)
                or not role_data["key"] or not all(isinstance(item, str) for item in role_data["key"])):
            raise ValueError(f"{name}.role.key: expected a nonempty list of strings")
        if (not isinstance(role_data.get("gates"), list)
                or not all(isinstance(item, str) for item in role_data["gates"])):
            raise ValueError(f"{name}.role.gates: expected a list of parameter names")
        unknown_gates = set(role_data["gates"]) - set(data["parameters"])
        if unknown_gates:
            raise ValueError(f"{name}.role.gates: unknown parameters {sorted(unknown_gates)}")
        role = ParamRole(tuple(role_data["key"]), tuple(role_data["gates"]))
        diagnostics = parameter["diagnostics"]
        corrector = diagnostics["corrector_status"]
        offset_certificate = diagnostics["offset_certificate_status"]
        for field in ("biased_drift", "augmented_state", "memory_class", "response_source"):
            if diagnostics[field] is not None and not isinstance(diagnostics[field], str):
                raise ValueError(f"{name}.{field}: expected a string or null")
        if corrector is not None:
            try:
                corrector = CorrectorStatus(corrector)
            except ValueError:
                raise ValueError(f"{name}.corrector_status: unknown value {corrector!r}") from None
        if offset_certificate is not None:
            try:
                offset_certificate = CertificateStatus(offset_certificate)
            except ValueError:
                raise ValueError(f"{name}.offset_certificate_status: unknown value {offset_certificate!r}") from None
        result[name] = Rule(name, parameter["shape"], values["multiplier"], values["init_std"], values["lr"],
                            values["eps"], values["weight_decay"], values["one_minus_beta1"],
                            values["one_minus_beta2"], assumes=assumes,
                            decided=tuple(_load_decided(item, f"{name}.decided[{i}]")
                                          for i, item in enumerate(parameter["decided"])),
                            corrector_status=corrector,
                            offset_certificate_status=offset_certificate,
                            biased_drift=diagnostics["biased_drift"],
                            augmented_state=diagnostics["augmented_state"],
                            memory_class=diagnostics["memory_class"],
                            response_source=diagnostics["response_source"],
                            gradient_coupled_l2=parameter["gradient_coupled_l2"],
                            contract=_load_contract(parameter["contract"], name),
                            capture=_load_capture(parameter["capture"], name, tuple(r.child for r in deduplicated)),
                            deduplicated=deduplicated,
                            past_crossover=past, ray_limits=limits,
                            exposure=exposure,
                            role=role,
                            stock=_load_stock(parameter["stock"], name, parameter["gradient_coupled_l2"],
                                              values["lr"], values["eps"], update),
                            update_identity=update,
                            qualified_by=kept,
                            status=rule_status, unit=unit,
                            verification=verification,
                            refused=refused,
                            step_share=(None if parameter["step_share"] is None
                                        else _load_share(parameter["step_share"], f"{name}.step_share")),
                            decay_reading=(None if parameter["decay_reading"] is None
                                           else DecayReading(parameter["decay_reading"])),
                            decay_readings=tuple(_load_reading(item, f"{name}.decay_readings[{i}]")
                                                 for i, item in enumerate(parameter["decay_readings"])),
                            lr_crossovers=_load_claims(parameter["lr_crossovers"], f"{name}.lr_crossovers"))
    # a failed cell is a miss every rule is charged with (`verification.conformed`): none loads at a passing level
    if uncharged := sorted(f"{name}: {miss}" for name, rule in result.items() for miss in failed
                           if any(miss not in v.misses for v in rule.verification.values())):
        raise ValueError(f"failed conformance cells are not among their rules' misses: {uncharged}")
    numeric_scales = {}
    for i, entry in enumerate(data["numeric_scales"]):
        field = f"numeric_scales[{i}]"
        key = (entry["op"], entry["attribute"])
        if key in numeric_scales:
            raise ValueError(f"{field}: duplicate op attribute {key}")
        reason = entry["reason"]
        if not isinstance(reason, str) or not reason:
            raise ValueError(f"{field}.reason: expected a nonempty string")
        numeric_scales[key] = (_decode_monomial_expression(entry["expression"], field + ".expression"), reason)
    used = {axis for rule in result.values() for coefficient in COEFFICIENTS
            for axis in _axes(getattr(rule, coefficient))}
    used |= {axis for rule in result.values() for axis in rule.exposure.scale.axes}
    used |= {axis for scale, _ in numeric_scales.values() for axis in scale.axes}
    factors = {name: _load_share(entry["expression"], f"factors.{name}.expression")
               for name, entry in data["factors"].items()}
    used |= {axis for factor in factors.values() for axis in _axes(factor)}
    used |= {axis for limit in limits for axis in limit.growth.axes}
    sizes = _validate_base_sizes(data["base_sizes"], used)
    assumptions = tuple(_load_stated(item, "derivation_rests_on") for item in data["derivation_rests_on"])
    conventions = tuple(_load_stated(item, "derivation_conventions") for item in data["derivation_conventions"])
    if misplaced := [s.name for s in assumptions if s.convention] + [s.name for s in conventions if not s.convention]:
        raise ValueError(f"derivation_rests_on and derivation_conventions: {misplaced} filed under the other")
    if not isinstance(data["derivation_decided"], list):
        raise ValueError("derivation_decided: expected a list")
    decided = tuple(_load_decided(item, f"derivation_decided[{i}]")
                    for i, item in enumerate(data["derivation_decided"]))
    notes = {}
    for key in ("derivation_assumed", "diagnostics"):
        raw = data[key]
        if not isinstance(raw, list) or any(not isinstance(item, str) or not item for item in raw):
            raise ValueError(f"{key}: expected a list of nonempty strings")
        notes[key] = tuple(raw)
    requires = {label: tuple(items) for label, items in metadata["requires"].items()}
    unablated = _load_claims(metadata["unablated"], "provenance.unablated")
    unmeasured = _load_claims(metadata["unmeasured"], "provenance.unmeasured")
    if unlisted := sorted(label for label in requires if not any(
            label == knob or label.startswith(knob + ":") for knob in unmeasured)):
        raise ValueError(f"provenance.unmeasured: the knobs of the alternatives not compared {unlisted} are not listed")
    if unknown := sorted(set(unablated) - {item.name for item in fields(Assumptions)}):
        raise ValueError(f"provenance.unablated: {unknown} are not `Assumptions` fields")
    premises = {name: _load_premises(entry, f"factors.{name}") for name, entry in data["factors"].items()}
    if mismatch := [name for name, items in premises.items()
                    if bool(limits) != any(item.name == EXCLUDED_RULE_DIRECTIONS for item in items)]:
        raise ValueError(f"factors {mismatch}: a restricted factor and its ray_limits must accompany each other")
    branches = {name: factor if isinstance(factor, Undetermined) else
                FactorBranch(limits, tuple(_load_past(c, f"factors.{name}.past_crossover", FACTOR_FIELDS)
                                           for c in data["factors"][name]["past_crossover"]))
                for name, factor in factors.items() if limits}
    if differ := sorted(name for name in premises.keys() & result.keys()
                        if premises[name] != result[name].qualified_by):
        raise ValueError(f"factors {differ} are named as parameters with other premises (`coefficient_premises`)")
    premises |= {name: rule.qualified_by for name, rule in result.items()}
    factor_verification = {name: _load_verification(entry.get("level"), entry.get("verification"), f"factors.{name}",
                                                    undetermined=isinstance(factors[name], Undetermined))
                           for name, entry in data["factors"].items()}
    gains = data.get("base_gains")
    if (not isinstance(gains, Mapping) or bool(gains) != unit_rules(result)
            or any(not isinstance(op, str) or not op or type(value) is not float or not 0 < value < math.inf
                   for op, value in gains.items())):
        raise ValueError("base_gains: expected positive floats by op, present exactly for a unit gauge's rules")
    return LoadedRules(result, sizes, assumptions, conventions, decided, notes["derivation_assumed"],
                       notes["diagnostics"],
                       _load_unsound(data["unsound"]), _load_crossovers(data["crossovers"]), provenance,
                       metadata["computed"], requires, measured, unablated, unmeasured, numeric_scales, factors, premises,
                       factor_verification, dict(gains), limits, branches)


def _load_premises(data: Mapping, where: str) -> tuple[Stated, ...]:
    """A coefficient owner's premises (`coefficient_premises`), each of a `QUALIFYING_KINDS` kind."""
    if not isinstance(data["premises"], list):
        raise ValueError(f"{where}.premises: expected a list")
    premises = tuple(_load_stated(item, f"{where}.premises") for item in data["premises"])
    if wrong := [item.name for item in premises if item.name not in QUALIFYING_KINDS]:
        raise ValueError(f"{where}.premises: {wrong} are not qualifying premises")
    return premises
