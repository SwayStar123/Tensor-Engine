"""Versioned, JSON-safe interchange for parameter scaling rules."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from fractions import Fraction
import math
from types import SimpleNamespace
import typing

from .assumptions import DESIDERATA, INPUT_TYPES, Assumptions, Beta, Decided, Propagation, Stated, supplied
from .capture import Capture, Law, Obligation, Outcome
from .exponents import Envelope, Mono, is_mono, mono_max, mono_min
from .graph import AVERAGED, Tensor
from .calculus import STOCK_CLASSES, STOCK_UPDATES, DecayRadius
from .contract import Contract
from .decay_reading import DecayReading, DecayRun, Reading
from .parameterization import (PRODUCT_COEFFICIENTS, Gauge, GaugeBinding, MultiplierFree, PastCrossover, Rule,
                               Status, _parameterize, bind_gauge, coefficient_premises, unit_rules)
from .roles import ParamRole
from .sde import CertificateStatus, CorrectorStatus, Exposure, TrainingScale, Undetermined
from .errors import CertificateValidationError, DerivationError
from .provenance import across_overlaps, averages, coherent_at_init, memoized
from .crossover import BaseCount, Crossover
from .primitives import of
from .primitives.route import SelectionTail
from .solve import (QUALIFYING_KINDS, Derivation, Violation, _pretrain_of, _pretraining_runs, _rederive,
                    _shares_rederived, eps_sized_for, resolve_assumptions)
from .verification import (Level, Outcome as Conformance, Part, Verification, charged, exists, follows, open_decisions,
                           verified, weakest)

SCHEMA_VERSION = 35
COEFFICIENTS = ("init_std", "multiplier", "lr", "eps", "weight_decay",
                "one_minus_beta1", "one_minus_beta2")


@dataclass(frozen=True)
class LoadedRules:
    """Rules, reference sizes, and the assumptions supporting them."""

    rules: dict[str, Rule]
    base_sizes: dict[str, int | float]
    derivation_rests_on: tuple[Stated, ...]
    derivation_decided: tuple[Decided, ...]     # `Derivation.decided`
    derivation_assumed: tuple[str, ...]
    diagnostics: tuple[str, ...]          # the derivation's violated checks and unmet desiderata
    unsound: dict[tuple[str, str], tuple[Violation, ...]]    # `Derivation.unsound`
    crossovers: dict[tuple[str, str], tuple[Crossover, ...]]    # `Derivation.crossovers`
    provenance: dict[str, dict[str, tuple[str, ...]]]       # by rule and coefficient, its ``depends_on`` (`Charges`)
    moves: dict[str, dict[str, tuple[str, ...]]]            # by rule and coefficient, its ``moves``
    provenance_computed: bool
    provenance_requires: dict[str, tuple[str, ...]]
    numeric_scales: dict[tuple[str, str], tuple[Mono, str]]
    factors: dict[str, Mono | Envelope]     # `Derivation.factors`
    premises: dict[str, tuple[Stated, ...]]     # by parameter and factor (`coefficient_premises`)
    factor_verification: dict[str, Verification]    # `verification.verified`, by factor
    factor_provenance: dict[str, tuple[str, ...]]   # by factor, its ``depends_on``
    factor_moves: dict[str, tuple[str, ...]]        # by factor, its ``moves``
    base_gains: dict[str, float]            # a unit gauge's: each parameter use's base gain, by op (`base_gains`)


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
    return {"name": item.name, "statement": item.statement, "consequence": list(item.consequence),
            "special_cases": list(item.special_cases), "references": list(item.references), "check": item.check,
            "irreducible": irreducible}


def _tuples(value):
    return tuple(map(_tuples, value)) if isinstance(value, list) else value


def _load_stated(item, where: str) -> Stated:
    """The one place a `Stated` is built with a computed name: a serialised assumption (`_stated`)."""
    if (not isinstance(item, Mapping)
            or any(not isinstance(item.get(key), str) for key in ("name", "statement", "check"))
            or any(not isinstance(item.get(key), list) or not all(isinstance(n, str) for n in item[key])
                   for key in ("consequence", "special_cases", "references"))
            or "irreducible" not in item):
        raise ValueError(f"{where}: each stated premise must contain string name, statement and check, the claim-name "
                         "lists consequence, special_cases and references, and irreducible")
    stated = Stated(item["name"], item["statement"], tuple(item["consequence"]), tuple(item["special_cases"]),
                    references=tuple(item["references"]), check=item["check"])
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


def _decided(item: Decided) -> dict:
    return {"name": item.name, "outcome": item.outcome.value, "reason": item.reason}


def _load_decided(item, where: str) -> Decided:
    if not isinstance(item, Mapping) or set(item) != {"name", "outcome", "reason"}:
        raise ValueError(f"{where}: each decided obligation is {{name, outcome, reason}}")
    return Decided(item["name"], item["outcome"], item["reason"])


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


def _ablations(derivation: Derivation):
    """Single-knob alternatives to the resolved assumptions, in stable schema order."""
    assumptions = derivation.assumptions
    graph = derivation.graph
    parameters = tuple(dict.fromkeys(op.param.name for op in graph.ops if op.param is not None))
    parameter_uses = tuple(op.output.name for op in graph.ops if op.param is not None)
    from .primitives import of
    structural_items = {
        "across_overlaps": across_overlaps(graph),
        "depth_tied": tuple(op.output.name for op in graph.ops if of(op).stream_role == "update"),
        "copy_common": tuple(op.output.name for op in graph.ops),
        "grown_starts": tuple(op.output.name for op in graph.ops if of(op).stream_role == "start"),
    }
    # a member's label key: across_overlaps holds (op, Mono) pairs, the rest names
    member_key = {"across_overlaps": lambda pair: pair[0]}
    # init_coherent's members: a sum's summed dims (all of them, `coherent_at_init`), an average's averaged count
    # (`graph.AVERAGED`)
    coherent_parts = (list(coherent_at_init(graph, every=True).items())
                      + [(name, (AVERAGED,)) for name in averages(graph)])
    for item in fields(assumptions):
        name = item.name
        # desiderata below; held selections and per-op activation alignments are a measurement's readings (the latter
        # a first step's, `bounds`); the margin law's beta has no vocabulary; rescaled steps and weight reads are the
        # optimizer's executed ones, the steps the run's, the earliest layer an evaluation point: no choice
        if name in ("desiderata", "held_selection", "activation_alignments", "route_margin_exponent", "fraction_steps",
                    "weight_reads", "steps", "earliest"):
            continue
        value = getattr(assumptions, name)
        if name == "update_alignment" and set(parameters) <= set(dict(assumptions.structures)):
            continue        # the fallback no parameter reads (`derive_for` gives each its own)
        if name == "structures":
            selected = dict(value)
            for parameter in parameters:
                current = selected.get(parameter, assumptions.update_alignment)
                for alternative in (item for item in _vocabulary("update_alignment") if item != current):
                    yield f"assumption:structures:{parameter}:{alternative}", replace(
                        assumptions, structures=_set_entry(value, parameter, alternative))
            continue
        if name == "sinkhorn_defect_decay":
            if value.powers:
                yield f"assumption:{name}:remove", replace(assumptions, **{name: Mono()})
            continue
        if name == "update_ranks":
            selected = dict(value)
            for parameter in parameters:
                if parameter in selected:
                    yield f"assumption:update_ranks:{parameter}:remove", replace(
                        assumptions, update_ranks=tuple(entry for entry in value if entry[0] != parameter))
                if selected.get(parameter) != Mono():
                    yield f"assumption:update_ranks:{parameter}:{Mono()}", replace(
                        assumptions, update_ranks=_set_entry(value, parameter, Mono()))
            continue
        elif name == "propagation":
            selected = dict(value.shares)
            for use in parameter_uses:
                current = selected.get(use, value.default)
                if use in selected:
                    yield f"assumption:propagation:{use}:remove", replace(assumptions, propagation=Propagation(
                        tuple(entry for entry in value.shares if entry[0] != use), value.default))
                for share in (None, Mono()):
                    if share != current:
                        yield f"assumption:propagation:{use}:{share}", replace(
                            assumptions, propagation=Propagation(_set_entry(value.shares, use, share), value.default))
            for default in (None, Mono()):
                if default != value.default:
                    yield f"assumption:propagation:default:{default}", replace(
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
                label = f"{op}:{AVERAGED}" if part == (AVERAGED,) else op
                yield f"assumption:init_coherent:{label}", replace(assumptions, init_coherent=tuple(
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
                yield f"assumption:{name}:{label}", replace(assumptions, **{name: alternative})
            continue
        for alternative, ablated in _alternatives(assumptions, name):
            yield f"assumption:{name}:{alternative}", ablated
    for desideratum in assumptions.desiderata:
        remaining = tuple(item for item in assumptions.desiderata if item != desideratum)
        yield f"desideratum:{desideratum}", replace(assumptions, desiderata=remaining)
    for desideratum in DESIDERATA:
        if desideratum not in assumptions.desiderata:
            yield f"desideratum:{desideratum}", replace(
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


def _crossover(c: Crossover) -> dict:
    return {"tensor": c.tensor, "quantity": c.quantity, "axis": c.axis, "claim": c.claim, "kind": c.kind,
            "leading": str(c.leading), "dropped": str(c.dropped),
            "base": [{"input": b.input, "what": b.what, "size": _mono_data(b.size), "base": _count_data(b.base),
                      "bound": b.bound} for b in c.base],
            "crossover": _infinite(c.crossover),
            "power": c.power, "constant": None if c.constant is None else _rational_data(c.constant),
            "unit": list(c.unit),
            "conservative": c.conservative, "under": [_stated(a) for a in c.under], "holds": c.holds,
            "regime": c.regime, "span": None if c.span is None else [_infinite(x) for x in c.span]}


def _crossovers(derivation: Derivation) -> list[dict]:
    return [{"quantity": quantity, "name": name, "crossovers": [_crossover(c) for c in found]}
            for (quantity, name), found in derivation.crossovers.items()]


def _load_crossover(c) -> Crossover:
    return Crossover(
        c["tensor"], c["quantity"], c["axis"], c["claim"], c["kind"], _rational(c["leading"], "crossovers.leading"),
        _rational(c["dropped"], "crossovers.dropped"),
        tuple(BaseCount(b["input"], b["what"], _decode_monomial_expression(b["size"], "crossovers.base.size"),
                       _load_count(b["base"], "crossovers.base.base"), b["bound"]) for b in c["base"]),
        _load_infinite(c["crossover"], "crossovers.crossover"), c["power"],
        None if c["constant"] is None else _load_rational_data(c["constant"], "crossovers.constant"), tuple(c["unit"]),
        c["conservative"],
        tuple(_load_stated(a, "crossovers.under") for a in c["under"]), c["holds"], c["regime"],
        None if c["span"] is None else tuple(_load_infinite(x, "crossovers.span") for x in c["span"]))


def _reading(item: Reading) -> dict:
    wd = item.weight_decay
    return {"reading": item.reading.value, "holds": [_crossover(c) for c in item.holds],
            "weight_decay": {"undetermined": wd.reason} if isinstance(wd, Undetermined) else _expression(wd)}


def _share_data(share) -> dict | None:
    if share is None:
        return None
    return {"undetermined": share.reason} if isinstance(share, Undetermined) else _expression(share)


def _load_share(data, where: str):
    if data is None:
        return None
    return Undetermined(data["undetermined"]) if "undetermined" in data else _decode_expression(data, where)


def _load_reading(data, where: str) -> Reading:
    wd = data["weight_decay"]
    return Reading(DecayReading(data["reading"]), Undetermined(wd["undetermined"]) if "undetermined" in wd
                   else _decode_expression(wd, f"{where}.weight_decay"), tuple(_load_crossover(c) for c in data["holds"]))


def _load_crossovers(data) -> dict[tuple[str, str], tuple[Crossover, ...]]:
    return {(entry["quantity"], entry["name"]): tuple(_load_crossover(c) for c in entry["crossovers"])
            for entry in data}


def _diagnostics(derivation: Derivation) -> list[str]:
    diagnostics = list(derivation.issues)
    diagnostics.extend(f"unmet {family}: {bad}" for family, bad in derivation.unmet().items())
    return diagnostics


def _parameter(rule: Rule, contract: Contract | None, depends_on: Mapping[str, Sequence[str]],
               moves: Mapping[str, Sequence[str]]) -> dict:
    """``rule``'s exported block: its entries (each coefficient's, with its provenance ``depends_on`` and ``moves``)
    and the rest, with the rendered ``contract`` (the rule's update, labelled by the exported optimizer)."""
    entries = {}
    kinds = [item.name for item in rule.qualified_by]
    for coefficient in COEFFICIENTS:
        value = getattr(rule, coefficient)
        if value is None:
            zero = coefficient == "init_std" and rule.status is not Status.UNREACHED
            status = "zero_init" if zero else "not_applicable"
            entries[coefficient] = {"status": status}
        elif isinstance(value, Undetermined):
            entries[coefficient] = {"status": "undetermined", "reason": value.reason}
        elif kinds and coefficient in PRODUCT_COEFFICIENTS:     # qualified (`Rule.qualified_by`)
            entries[coefficient] = {"status": "qualified", "expression": _expression(value), "premises": kinds}
        else:
            entries[coefficient] = {"status": "exponent", "expression": _expression(value)}
        entries[coefficient] |= {"depends_on": list(depends_on.get(coefficient, ())),
                                 "moves": list(moves.get(coefficient, ()))}
        if value is not None:
            found = rule.verification[coefficient]
            entries[coefficient]["level"] = found.level.value
            entries[coefficient]["value"] = _part(found.value)
            entries[coefficient]["conformance"] = [{"axis": axis, "outcome": outcome.value, "why": why}
                                                   for axis, outcome, why in found.conformance]
    # Shape is display-only; stock names the torch.optim class that executes the update (`Rule.stock`), checked
    # at load against the update's transform and manifold (`Rule.update_identity`).
    return {
        "shape": rule.shape,
        "status": rule.status.value,
        "stock": rule.stock,
        "update": None if rule.update_identity is None else dict(zip(("transform", "manifold"),
                                                                      rule.update_identity)),
        "unit": rule.unit,
        "gradient_coupled_l2": rule.gradient_coupled_l2,
        # the rendered contract: the rule's update (checked above), labelled by the exported optimizer
        "contract": None if contract is None else {
            "optimizer": contract.optimizer, "update": list(contract.update)},
        "exposure": {"scale": _mono_data(rule.exposure.scale), "constant": _rational_data(rule.exposure.constant)},
        "role": {"key": list(rule.role.role_key), "gates": list(rule.role.gates)},
        "rests_on": [_stated(item) for item in rule.assumes],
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
        "past_crossover": [{"fields": list(c.fields), "tensor": c.tensor, "axis": c.axis, "side": c.side,
                            "at": "inf" if c.at is not None and math.isinf(c.at) else c.at, "branch": c.branch,
                            "limit": None if c.limit is None else str(c.limit),
                            "orders": {axis: str(order) for axis, order in c.orders}, "premise": list(c.premise),
                            "tail": None if c.tail is None else _tail(c.tail), "text": str(c)}
                           for c in rule.past_crossover],
        "step_share": _share_data(rule.step_share),
        "decay_reading": None if rule.decay_reading is None else rule.decay_reading.value,
        "decay_readings": [_reading(item) for item in rule.decay_readings],
        "lr_crossovers": list(rule.lr_crossovers),
        "verification": _links(rule.verification),
        "refused": list(rule.refused),
        "entries": entries,
    }


PROVENANCE_METHOD = ("single-toggle ablation of the whole exported document. depends_on: the knobs whose alternative "
                     "changes anything exported that reaches the entry (sound and conservative: every LP premise "
                     "sits on every coefficient, so nearly every knob is charged everywhere); moves: those whose "
                     "alternative changes the entry's value or status (its own, its rule's status and refusals, its "
                     "qualifying premises, the crossovers and decay readings it reads; exact). A knob whose "
                     "alternative is not derived is listed as the plain knob in every depends_on and as "
                     "`not computed: <knob>` in every moves")
NOT_COMPUTED = "not computed: "
# an entry's value and status: its own, its qualifying premises' kinds, and its rule's status and refusals
# (`BLOCK_STATUS`, with the rule's premises where the entry is qualified); a factor's, its expression and premises
VALUE_FIELDS = ("status", "expression", "reason", "premises")
BLOCK_STATUS = ("status", "refused")


@dataclass(frozen=True)
class Charges:
    """`_provenance`'s findings: by rule and coefficient, and by factor, the knobs it rests on (``depends_on``) and
    those that change its value or status (``moves``); by knob, what its alternative could not derive."""
    depends_on: dict[str, dict[str, tuple[str, ...]]]
    factor_depends_on: dict[str, tuple[str, ...]]
    moves: dict[str, dict[str, tuple[str, ...]]]
    factor_moves: dict[str, tuple[str, ...]]
    requires: dict[str, list[str]]


def _provenance(derivation: Derivation, rules: Mapping[str, Rule], optimizer, binding: GaugeBinding,
                training: TrainingScale | None, decay_radius: DecayRadius | str, run: DecayRun | None) -> Charges:
    """By rule (``rules``: ``derivation``'s rendered ones) and coefficient, and by derived factor, the knobs
    (`_ablations`, of the derivation and of each pretraining run) whose single-toggle ablation changes the exported
    document where it reaches that entry (`_moved`), and those that change the entry's value or status (`_changed`).
    Each knob applies wherever it is one: the derivation's and each run's own resolved assumptions, as given and with
    their derived shares derived again (`_shares_rederived`), derived as the derivation was (`derive`, or `derive_for`
    under the optimizer its solve ran under). And by knob, what its alternative could not derive: a refusal, or a
    diagnostic the derivation (or one of its pretraining runs) does not have; every entry then rests on it, and none can
    say whether it moves. One lacking a diagnostic the derivation (or one of its runs) has changed what every
    coefficient rests on: every entry depends on it. The derivation
    re-derived the same way must export as it does: where it does not, the entries that differ are not computed (with
    why), as are all where a pretraining run has runs of its own, whose baseline would not reproduce from resolved
    assumptions."""
    every = ({(name, c) for name in rules for c in COEFFICIENTS}, set(derivation.factors))

    def not_computed(key: str, why: str) -> Charges:
        why = (NOT_COMPUTED + why,)
        entries = {name: dict.fromkeys(COEFFICIENTS, why) for name in rules}
        factors = dict.fromkeys(derivation.factors, why)
        return Charges(entries, factors, entries, factors, {key: list(why)})

    if nested := [key for key, sub in _pretraining_runs(derivation) if sub.upstream]:
        return not_computed("pretraining", f"the pretraining runs of {nested} have their own, whose baseline a "
                            "re-derivation from resolved assumptions would not reproduce")
    record = _pretrain_of(derivation)
    made_for = record.optimizer is not None         # `derive_for`'s record names the optimizer its solve ran under
    # derived again as it was: by `derive_for` under its optimizer, or by `derive` sizing eps as it did (`eps_sized`)
    derived_with = record.optimizer if made_for else derivation.eps_sized

    def document(d: Derivation, rendered: Mapping[str, Rule]) -> dict:
        return _document(d, rendered, optimizer, {name: rule.contract for name, rule in rendered.items()})

    def rederived(runs, assumptions) -> Derivation:
        return _rederive(derivation, _shares_rederived(derivation, assumptions), derived_with, runs=runs,
                         for_optimizer=made_for, as_given=True)

    def render(d: Derivation) -> dict[str, Rule]:       # under the export's one decision on its gauge
        return _parameterize(d, optimizer, binding, training, decay_radius, run)
    original = document(derivation, rules)
    reference = rederived({}, derivation.assumptions)
    baseline = render(reference)
    if missing := sorted(rules.keys() - baseline.keys()):
        raise ValueError(f"the derivation re-derived renders no rules for {missing}")
    unreproduced = _moved(original, document(reference, baseline))
    why = "the derivation re-derived as the alternatives are exports otherwise"
    if unreproduced == every != (set(), set()):     # nothing an alternative could be measured against
        return not_computed("baseline", why)
    depends_on = ({name: {c: [] for c in COEFFICIENTS} for name in rules}, {name: [] for name in derivation.factors})
    moves = ({name: {c: [] for c in COEFFICIENTS} for name in rules}, {name: [] for name in derivation.factors})
    requires = {}
    init = derivation.derived_with[1]
    outer = dict(_ablations(derivation))
    subs = dict(_pretraining_runs(derivation))
    in_runs = {key: dict(_ablations(sub)) for key, sub in subs.items()}
    # the derivation's own and each pretraining run's: no alternative fails by them
    inherited = {(): set(_diagnostics(derivation)), **{key: set(_diagnostics(sub)) for key, sub in subs.items()}}

    def diagnosed(ablated: Derivation) -> tuple[list[str], bool]:
        """``ablated``'s diagnostics and each of its runs' that the derivation's, or that run's, lacks (its
        alternative is then not derived cleanly); and whether it lacks one of theirs (what every coefficient rests on
        changed, which its document need not show: a run's `NotMaximal` warning is no exported issue)."""
        now = {(): _diagnostics(ablated), **{key: _diagnostics(sub) for key, sub in _pretraining_runs(ablated)}}
        added = [f"pretraining run {list(key)}: {why}" if key else why for key, found in now.items() for why in found
                 if why not in inherited.get(key, ())]
        return added, any(why not in now.get(key, ()) for key, found in inherited.items() for why in found)

    def charge(found: tuple[dict, dict], label: str, reached: tuple[set, set]) -> None:
        entries, factors = found
        for name, coefficient in reached[0]:
            if label not in entries[name][coefficient]:
                entries[name][coefficient].append(label)
        for name in reached[1]:
            if label not in factors[name]:
                factors[name].append(label)
    for label in dict.fromkeys([*outer, *(label for found in in_runs.values() for label in found)]):
        assumptions = outer.get(label, derivation.assumptions)     # a run-only knob leaves the derivation's as it is
        runs = {key: _shares_rederived(subs[key], found[label]) for key, found in in_runs.items() if label in found}
        dependency = ":".join(label.split(":")[:2])
        stage = "solver failure"
        try:
            with memoized(dict(init)):              # the derivation's zero set
                resolved = resolve_assumptions(derivation.graph, assumptions)
            if resolved == derivation.assumptions and not runs:
                continue
            ablated = rederived(runs, assumptions)
            stage, unsettled = "rendering refused", ablated.unsettled
            changed = None if unsettled else render(ablated)        # nothing is rendered off an unsettled solve
        except CertificateValidationError:
            raise
        except DerivationError as error:
            failure = [f"{stage}: {error}"]
        else:
            failure, removed = (([f"solver failure: its fixed points did not settle ({'; '.join(unsettled)})"], False)
                                if unsettled else diagnosed(ablated))
        if failure:
            requires[label] = failure
            charge(depends_on, dependency, every)
            charge(moves, NOT_COMPUTED + dependency, every)
            continue
        alternative_document = document(ablated, changed)
        charge(depends_on, dependency, every if removed else _moved(original, alternative_document))
        charge(moves, dependency, _changed(original, alternative_document))
    if unreproduced != (set(), set()):
        requires["baseline"] = [NOT_COMPUTED + why]
    for found in (depends_on, moves):
        for name, coefficient in unreproduced[0]:
            found[0][name][coefficient] = [NOT_COMPUTED + why]
        for name in unreproduced[1]:
            found[1][name] = [NOT_COMPUTED + why]

    def entries(found: dict) -> dict:
        return {name: {c: tuple(labels) for c, labels in by.items()} for name, by in found.items()}
    return Charges(entries(depends_on[0]), {name: tuple(labels) for name, labels in depends_on[1].items()},
                   entries(moves[0]), {name: tuple(labels) for name, labels in moves[1].items()}, requires)


def _moved(old: dict, new: dict) -> tuple[set[tuple[str, str]], set[str]]:
    """The exported entries an alternative's document ``new`` changes from ``old`` (`_document`), as (the parameters'
    coefficients, the factors): an entry, that one; a rule's block, every entry of the rule; a factor, that factor;
    anything else (the shared existence part, the derivation's records, which parameters or factors there are), every
    entry and factor of ``old``."""
    entries = {(name, c) for name in old["parameters"] for c in COEFFICIENTS}
    rest = ("parameters", "factors")
    if ({k: v for k, v in old.items() if k not in rest} != {k: v for k, v in new.items() if k not in rest}
            or old["parameters"].keys() != new["parameters"].keys() or old["factors"].keys() != new["factors"].keys()):
        return entries, set(old["factors"])
    moved = set()
    for name, block in old["parameters"].items():
        other = new["parameters"][name]
        if {**block, "entries": None} != {**other, "entries": None}:
            moved |= {(name, c) for c in COEFFICIENTS}
        moved |= {(name, c) for c in COEFFICIENTS if block["entries"][c] != other["entries"][c]}
    return moved, {name for name, factor in old["factors"].items() if factor != new["factors"][name]}


def _changed(old: dict, new: dict) -> tuple[set[tuple[str, str]], set[str]]:
    """The entries of ``old`` (`_document`) whose value or status (`VALUE_FIELDS`, `BLOCK_STATUS`, the crossovers it
    reads) ``new`` exports otherwise, absent included, as (the parameters' coefficients, the factors)."""
    def value(block: Mapping | None, coefficient: str) -> tuple | None:
        if block is None:
            return None
        entry = block["entries"][coefficient]
        # the crossovers past which it is undetermined (each naming its fields; one naming none, every entry's), its
        # lr's branch crossovers, its decay's readings with where each holds
        past = [c for c in block["past_crossover"]
                if coefficient in c["fields"] or not set(c["fields"]) & set(COEFFICIENTS)]
        return (*(entry.get(key) for key in VALUE_FIELDS), *(block[key] for key in BLOCK_STATUS),
                block["premises"] if "premises" in entry else None, past,
                block["lr_crossovers"] if coefficient == "lr" else None,
                (block["decay_reading"], block["decay_readings"]) if coefficient == "weight_decay" else None)

    def factor_value(factor: Mapping | None) -> tuple | None:
        return None if factor is None else (factor["expression"], factor["premises"])
    parameters = new["parameters"]
    entries = {(name, c) for name, block in old["parameters"].items() for c in COEFFICIENTS
               if value(block, c) != value(parameters.get(name), c)}
    return entries, {name for name, factor in old["factors"].items()
                     if factor_value(factor) != factor_value(new["factors"].get(name))}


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
                 include_provenance: bool = False, base_dims: Mapping[str, int] | None = None) -> dict:
    """Rules must match the rendering options. Provenance re-derives each alternative; O(1) constants are omitted, but
    a unit gauge's base gains (`base_gains`, at the base build's dim sizes ``base_dims``, which it requires) are kept;
    its op constants, which read a sequence length, are not (`Traced.unit_factors` computes them)."""
    used = {axis for rule in rules.values() for coefficient in COEFFICIENTS
            for axis in _axes(getattr(rule, coefficient))}
    used |= {axis for rule in rules.values() for axis in rule.exposure.scale.axes}
    used |= {axis for scale, _ in derivation.numeric_scales.values() for axis in scale.axes}
    used |= {axis for factor in derivation.factors.values() for axis in factor.axes}
    sizes = _validate_base_sizes(base_sizes, used)

    binding = bind_gauge(gauge)     # one decision on the gauge: this rendering's and every provenance alternative's
    rendered = _parameterize(derivation, optimizer, binding, training, decay_radius, run)
    if dict(rules) != rendered:
        different = sorted(set(rules) | set(rendered))
        different = [name for name in different if rules.get(name) != rendered.get(name)]
        raise ValueError(f"rules do not match the derivation and rendering options: {different}")
    # exported fields the rules' equality leaves out (compare=False): the crossovers bounding each coefficient's
    # validity and the update's identity
    if unguarded := sorted(name for name, rule in rules.items()
                           if (rule.past_crossover, rule.update_identity)
                           != (rendered[name].past_crossover, rendered[name].update_identity)):
        raise ValueError(f"rules {unguarded}: their crossovers or update identity are not the rendered ones")
    if unverified := sorted(name for name, rule in rules.items()
                            if not follows(rule.verification, rendered[name].verification)):
        raise ValueError(f"rules {unverified}: their verification is not the rendered one (`verification.failed`)")
    if uncontracted := sorted(name for name, rule in rules.items()
                              if _update(rule.contract) != _update(rendered[name].contract)):
        raise ValueError(f"rules {uncontracted}: their optimizer contract is not the rendered one (`Rule.contract`'s "
                         "update, compared apart from the rule's value)")
    unit = unit_rules(rendered)
    if unit and base_dims is None:
        raise ValueError("a unit gauge's base gains need base_dims, the base build's dim sizes")
    gains = base_gains(derivation.source, base_dims) if unit else {}
    charges = (_provenance(derivation, rendered, optimizer, binding, training, decay_radius, run)
               if include_provenance else None)
    # a factor's verification is failed by the misses every rule carries (`failed`)
    shared = {v.misses for rule in rules.values() for v in rule.verification.values()} or {()}
    if len(shared) != 1:
        raise ValueError(f"the rules carry {len(shared)} lists of misses, not one to give the factors")
    return {"schema_version": SCHEMA_VERSION, "base_sizes": sizes,
            "provenance": {"computed": include_provenance, "method": PROVENANCE_METHOD,
                           "stated_items": "global (not toggleable)",
                           "requires": {} if charges is None else charges.requires},
            **_document(derivation, rules, optimizer, {name: r.contract for name, r in rendered.items()},
                        shared.pop(), charges),
            "base_gains": gains}


def _document(derivation: Derivation, rules: Mapping[str, Rule], optimizer, contracts: Mapping[str, Contract | None],
              misses: tuple[str, ...] = (), charges: Charges | None = None) -> dict:
    """`export_rules`' document of ``derivation`` and its ``rules`` but its sizes, provenance metadata and base gains
    (with each coefficient's and each factor's provenance, ``charges``, none if None, and each rule's rendered contract,
    ``contracts``), the factors' verification failed by ``misses``: what a provenance alternative is compared by
    (`_provenance`)."""
    qualified_by = coefficient_premises(derivation)
    charges = charges or Charges({}, {}, {}, {}, {})
    parameters = {name: _parameter(rule, contracts[name], charges.depends_on.get(name, {}),
                                   charges.moves.get(name, {})) for name, rule in rules.items()}
    sized = eps_sized_for(derivation, optimizer)        # what `parameterize` rendered and charged
    rests_on = [_stated(item) for item in charged(sized, rules)]
    numeric_scales = [{"op": op, "attribute": attribute, "expression": _mono_data(scale), "reason": reason}
                      for (op, attribute), (scale, reason) in sorted(derivation.numeric_scales.items())]
    # every coefficient's existence part (`follows` held each to the rendered one); a factor's value is the solve's;
    # its conformance is its parameter's own, not the factor's
    factor = verified(sized)
    if misses:
        factor = replace(factor, misses=misses, level=Level.CONFORMANCE_FAILED)
    return {"exists": _part(factor.exists), "derivation_rests_on": rests_on,
            "derivation_decided": [_decided(item) for item in sized.decided],
            "derivation_assumed": list(derivation.assumed),
            "diagnostics": _diagnostics(sized), "unsound": _unsound(derivation),
            # the issues and open decisions of the derivations its LP reads (`Derivation.upstream`)
            "upstream_issues": list(dict.fromkeys(i for sub in sized.upstream for i in exists(sub).issues)),
            "crossovers": _crossovers(derivation),
            "numeric_scales": numeric_scales, "parameters": parameters,
            "factors": {name: {"expression": _expression(value),
                               "premises": [_stated(item) for item in qualified_by[name]],
                               "level": factor.level.value, "value": _part(factor.value),
                               "verification": _links({name: factor}),
                               "depends_on": list(charges.factor_depends_on.get(name, ())),
                               "moves": list(charges.factor_moves.get(name, ()))}
                        for name, value in sorted(derivation.factors.items())}}

PART = ("uncredited", "stated", "issues", "narrowed")     # a `verification.Part`'s links and narrowing note


def _part(part: Part) -> dict:
    return {k: list(getattr(part, k)) for k in PART}


def _links(found: Mapping[str, Verification]) -> dict:
    """The misses ``found``'s coefficients share (`verification.failed`)."""
    links = {v.misses for v in found.values()}
    if len(links) != 1:
        raise ValueError(f"coefficients {sorted(found)} do not share their verification links")
    return {"misses": list(links.pop())}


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
    if update != (STOCK_UPDATES[value], False):
        raise ValueError(f"{name}.stock: torch.optim.{value} executes the {STOCK_UPDATES[value]} update on no "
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


def _load_charges(entry: Mapping, requires: Mapping[str, Sequence[str]],
                  where: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """An entry's or a factor's provenance (`Charges`), its ``depends_on`` and ``moves``: lists of nonempty strings,
    each knob that moves it one it depends on (or marked not computed for one), and each ``not computed: X`` accounted
    for by ``requires``: X a knob of one of its labels, or the item one of its reasons. Conversely each knob whose
    alternative is not derived (a label of ``requires`` whose reasons are not themselves not computed) is marked not
    computed in its ``moves``, as `_provenance` charges every entry and factor, unless the entry itself is not
    computed (its ``moves`` one of those reasons)."""
    found = []
    for key in ("depends_on", "moves"):
        value = entry.get(key)
        if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
            raise ValueError(f"{where}.{key}: expected a list of nonempty strings, got {value!r}")
        found.append(tuple(value))
    depends_on, moves = found
    if unfounded := [k for k in moves if k not in depends_on and k.removeprefix(NOT_COMPUTED) not in depends_on]:
        raise ValueError(f"{where}.moves: {unfounded} are not in its depends_on")
    knobs = {":".join(label.split(":")[:2]) for label in requires}
    reasons = {why for whys in requires.values() for why in whys}
    if unrequired := [k for k in (*depends_on, *moves) if k.startswith(NOT_COMPUTED)
                      and k.removeprefix(NOT_COMPUTED) not in knobs and k not in reasons]:
        raise ValueError(f"{where}: {unrequired} name no knob or reason of the provenance's requires")
    failed = {":".join(label.split(":")[:2]) for label, whys in requires.items()
              if not any(why.startswith(NOT_COMPUTED) for why in whys)}
    marked = {k.removeprefix(NOT_COMPUTED) for k in moves if k.startswith(NOT_COMPUTED)}
    if not reasons & set(moves) and (unmarked := sorted(failed - marked)):
        raise ValueError(f"{where}.moves: the knobs {unmarked} whose alternatives are not derived are not marked "
                         "not computed")
    return depends_on, moves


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


def _strings(found) -> bool:
    return isinstance(found, list) and all(isinstance(item, str) for item in found)


def _load_part(data, where: str) -> Part:
    if not isinstance(data, Mapping) or set(data) != set(PART) or not all(map(_strings, data.values())):
        raise ValueError(f"{where}: expected lists of strings {', '.join(PART)}")
    return Part(**{k: tuple(data[k]) for k in PART})


def _load_verification(level, links, value, exists: Part, where: str, *, undetermined: bool = False) -> Verification:
    """A coefficient's `Verification` from its level, its owner's shared ``links`` (misses), its ``value`` part and
    the derivation's ``exists`` part."""
    if not isinstance(links, Mapping) or set(links) != {"misses"} or not _strings(links["misses"]):
        raise ValueError(f"{where}.verification: expected {{misses: a list of strings}}")
    value = _load_part(value, f"{where}.value")
    try:
        level = Level(level)
    except ValueError:
        raise ValueError(f"{where}.verification: unknown level {level!r}") from None
    if undetermined:
        expected = Level.UNDETERMINED
    elif links["misses"]:
        expected = Level.CONFORMANCE_FAILED
    else:
        expected = weakest(exists.level, value.level)
    if level is not expected:
        raise ValueError(f"{where}.verification: expected level {expected.value!r}, got {level.value!r}")
    return Verification(level, value, exists, tuple(links["misses"]))


def _require_charged(owner: str, rests_on: set[str], solve: Part, found) -> None:
    """`load_rules`' check of ``owner``'s (a parameter's, or the derivation's) assumptions ``rests_on`` against the
    union of ``solve`` and its coefficients' value parts ``found``."""
    named = set(solve.stated).union(*(v.value.stated for v in found))
    if dropped := sorted(rests_on - named):
        raise ValueError(f"{owner}: no verification part names its assumptions {dropped}")
    if unknown := sorted(named - rests_on - set(solve.stated)):
        raise ValueError(f"{owner}: its verification parts name assumptions {unknown} it does not rest on")


def _require_exists(solve: Part, rests_on: set[str], decided, recorded) -> None:
    """`load_rules`' check of the existence part ``solve`` against the derivation's assumptions ``rests_on``, its
    ``decided`` obligations and its ``recorded`` diagnostics and upstream issues."""
    if unknown := sorted(set(solve.stated) - rests_on):
        raise ValueError(f"exists: assumptions {unknown} are not among derivation_rests_on")
    if dropped := sorted(set(open_decisions(decided)) - set(solve.issues)):
        raise ValueError(f"exists: the open decisions {dropped} are not among its issues")
    if unknown := sorted(set(solve.issues) - set(open_decisions(decided)) - set(recorded)):
        raise ValueError(f"exists: issues {unknown} are neither open decisions nor recorded issues")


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


def _load_capture(data, name: str) -> Capture | None:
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
        return Capture(Law(data["law"]), data["position_null"], data["first_update"],
                       *(obligation(data[part], part) for part in ("own", "population", "persistence")),
                       obligation(data["depth"], "depth", optional=True), tuple(law_stated))
    except (KeyError, TypeError) as error:
        raise ValueError(f"{where}: malformed certificate ({error!r})") from None


def load_rules(data: Mapping) -> LoadedRules:
    """Load coefficients, reference sizes, and stated assumptions. Retain optimizer and gauge separately. Premises are
    checked against their parameters' entries and rests_on; a factor's are taken as stored. Verification parts are
    checked for consistency, not re-derived: each level against its parts; no assumption an owner rests on missing
    from every part, none named beyond it and the existence part (`_require_charged`); the existence part's
    assumptions among derivation_rests_on, every open decision among its issues and each issue an open decision,
    diagnostic or upstream issue (`_require_exists`). Which coefficient a premise reaches, the claims and an issue
    other than an open decision are taken as stored."""
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported rules schema version {data.get('schema_version')!r}")
    result = {}
    provenance, moves = {}, {}
    metadata = data["provenance"]
    requires = {label: tuple(items) for label, items in metadata["requires"].items()}
    solve = _load_part(data.get("exists"), "exists")
    assumptions = tuple(_load_stated(item, "derivation_rests_on") for item in data["derivation_rests_on"])
    for name, parameter in data["parameters"].items():
        unit = parameter.get("unit")
        if type(unit) is not bool:
            raise ValueError(f"{name}.unit: expected a bool")
        entries = parameter["entries"]
        missing = set(COEFFICIENTS) - entries.keys()
        if missing:
            raise ValueError(f"{name}: missing coefficients {sorted(missing)}")
        assumes = tuple(_load_stated(item, f"{name}.rests_on") for item in parameter["rests_on"])
        kept = _load_premises(parameter, name)
        if not set(kept) <= set(assumes):
            raise ValueError(f"{name}.premises: not among its rests_on")
        kinds = [item.name for item in kept]
        update = _load_update(parameter["update"], name)
        try:
            rule_status = Status(parameter["status"])
        except ValueError:
            raise ValueError(f"{name}.status: unknown value {parameter['status']!r}") from None
        values, verification = {}, {}
        provenance[name], moves[name] = {}, {}
        for coefficient in COEFFICIENTS:
            entry = entries[coefficient]
            status = entry["status"]
            qualified = bool(kinds) and coefficient in PRODUCT_COEFFICIENTS     # `Rule.qualified_by`
            if status == ("qualified" if qualified else "exponent"):
                if qualified and "premises" not in entry:
                    raise ValueError(f"{name}.{coefficient}: missing premises")
                if qualified and entry["premises"] != kinds:
                    raise ValueError(f"{name}.{coefficient}: premises {entry['premises']!r} are not its parameter's "
                                     f"{kinds!r}")
                values[coefficient] = _decode_expression(entry["expression"], f"{name}.{coefficient}")
            elif status == "zero_init" and coefficient == "init_std":
                values[coefficient] = None
            elif status == "not_applicable" and (coefficient in ("lr", "eps", "weight_decay", "one_minus_beta1",
                                                                   "one_minus_beta2")
                                                 or coefficient == "init_std" and rule_status is Status.UNREACHED):
                values[coefficient] = None
            elif status == "undetermined" and coefficient in ("lr", "eps", "weight_decay"):
                reason = entry["reason"]
                if not isinstance(reason, str) or not reason:
                    raise ValueError(f"{name}.{coefficient}: undetermined reason must be a nonempty string")
                values[coefficient] = Undetermined(reason)
            else:
                raise ValueError(f"{name}.{coefficient}: invalid status {status!r}")
            if (values[coefficient] is None) != ("level" not in entry):
                raise ValueError(f"{name}.{coefficient}: a verification level goes with a value, and only with one")
            if values[coefficient] is not None:
                verification[coefficient] = replace(_load_verification(
                    entry["level"], parameter.get("verification"), entry.get("value"), solve, f"{name}.{coefficient}",
                    undetermined=isinstance(values[coefficient], Undetermined)),
                    conformance=_load_conformance(entry.get("conformance"), f"{name}.{coefficient}"))
            charges = _load_charges(entry, requires, f"{name}.{coefficient}")
            provenance[name][coefficient], moves[name][coefficient] = charges
        _require_charged(name, {s.name for s in assumes}, solve, verification.values())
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
                            capture=_load_capture(parameter["capture"], name),
                            past_crossover=tuple(PastCrossover(tuple(c["fields"]), c["tensor"], c["axis"], c["side"],
                                                               math.inf if c["at"] == "inf" else c["at"], c["branch"],
                                                               None if c["limit"] is None else Fraction(c["limit"]),
                                                               tuple((axis, Fraction(order))
                                                                     for axis, order in c["orders"].items()),
                                                               tuple(c["premise"]),
                                                               None if c["tail"] is None else _load_tail(c["tail"]))
                                                 for c in parameter["past_crossover"]),
                            exposure=exposure,
                            role=role,
                            stock=_load_stock(parameter["stock"], name, parameter["gradient_coupled_l2"],
                                              values["lr"], values["eps"], update),
                            update_identity=update,
                            qualified_by=kept,
                            status=rule_status, unit=unit,
                            verification=verification,
                            refused=_load_refused(parameter["refused"], name),
                            step_share=_load_share(parameter["step_share"], f"{name}.step_share"),
                            decay_reading=(None if parameter["decay_reading"] is None
                                           else DecayReading(parameter["decay_reading"])),
                            decay_readings=tuple(_load_reading(item, f"{name}.decay_readings[{i}]")
                                                 for i, item in enumerate(parameter["decay_readings"])),
                            lr_crossovers=_load_claims(parameter["lr_crossovers"], f"{name}.lr_crossovers"))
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
    factors = {name: _decode_expression(entry["expression"], f"factors.{name}.expression")
               for name, entry in data["factors"].items()}
    used |= {axis for factor in factors.values() for axis in factor.axes}
    sizes = _validate_base_sizes(data["base_sizes"], used)
    _require_charged("derivation", {s.name for s in assumptions}, solve,
                     [v for rule in result.values() for v in rule.verification.values()])
    if not isinstance(data["derivation_decided"], list):
        raise ValueError("derivation_decided: expected a list")
    decided = tuple(_load_decided(item, f"derivation_decided[{i}]")
                    for i, item in enumerate(data["derivation_decided"]))
    notes = {}
    for key in ("derivation_assumed", "diagnostics", "upstream_issues"):
        raw = data[key]
        if not isinstance(raw, list) or any(not isinstance(item, str) or not item for item in raw):
            raise ValueError(f"{key}: expected a list of nonempty strings")
        notes[key] = tuple(raw)
    _require_exists(solve, {s.name for s in assumptions}, decided, notes["diagnostics"] + notes["upstream_issues"])
    premises = {name: _load_premises(entry, f"factors.{name}") for name, entry in data["factors"].items()}
    if differ := sorted(name for name in premises.keys() & result.keys()
                        if premises[name] != result[name].qualified_by):
        raise ValueError(f"factors {differ} are named as parameters with other premises (`coefficient_premises`)")
    premises |= {name: rule.qualified_by for name, rule in result.items()}
    factor_verification = {name: _load_verification(entry.get("level"), entry.get("verification"), entry.get("value"),
                                                    solve, f"factors.{name}")
                           for name, entry in data["factors"].items()}
    if unsolved := sorted(name for name, v in factor_verification.items() if v.value != solve):
        raise ValueError(f"factors {unsolved}: a factor's value part is not the derivation's existence part (`exists`)")
    gains = data.get("base_gains")
    if (not isinstance(gains, Mapping) or bool(gains) != unit_rules(result)
            or any(not isinstance(op, str) or not op or type(value) is not float or not 0 < value < math.inf
                   for op, value in gains.items())):
        raise ValueError("base_gains: expected positive floats by op, present exactly for a unit gauge's rules")
    factor_charges = {name: _load_charges(entry, requires, f"factors.{name}")
                      for name, entry in data["factors"].items()}
    return LoadedRules(result, sizes, assumptions, decided, notes["derivation_assumed"], notes["diagnostics"],
                       _load_unsound(data["unsound"]), _load_crossovers(data["crossovers"]), provenance, moves,
                       metadata["computed"], requires, numeric_scales, factors, premises, factor_verification,
                       {name: found[0] for name, found in factor_charges.items()},
                       {name: found[1] for name, found in factor_charges.items()}, dict(gains))


def _load_premises(data: Mapping, where: str) -> tuple[Stated, ...]:
    """A coefficient owner's premises (`coefficient_premises`), each of a `QUALIFYING_KINDS` kind."""
    if not isinstance(data["premises"], list):
        raise ValueError(f"{where}.premises: expected a list")
    premises = tuple(_load_stated(item, f"{where}.premises") for item in data["premises"])
    if wrong := [item.name for item in premises if item.name not in QUALIFYING_KINDS]:
        raise ValueError(f"{where}.premises: {wrong} are not qualifying premises")
    return premises
