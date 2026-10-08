"""Versioned, JSON-safe interchange for parameter scaling rules."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from fractions import Fraction
import math

from .assumptions import (DESIDERATA, POSITIONS_RANK, Beta, Coherence, GradientScale, Propagation, Stated,
                          Structure)
from .exponents import Envelope, Mono
from .calculus import DecayRadius
from .parameterize import Gauge, MultiplierFree, Rule, parameterize
from .sde import TrainingScale
from .solve import Derivation, derive, resolve_assumptions

SCHEMA_VERSION = 3
COEFFICIENTS = ("init_std", "multiplier", "lr", "eps", "weight_decay", "one_minus_beta")


@dataclass(frozen=True)
class LoadedRules:
    """Rules, reference sizes, and the assumptions supporting them."""

    rules: dict[str, Rule]
    base_sizes: dict[str, int | float]
    derivation_rests_on: tuple[Stated, ...]
    provenance: dict[str, dict[str, tuple[str, ...]]]
    provenance_computed: bool
    provenance_requires: dict[str, tuple[str, ...]]


def _mono_data(value: Mono) -> dict:
    return {"kind": "mono", "exponents": {
        axis: str(power) for axis, power in value.powers
    }}


def _expression(value: Mono | Envelope) -> dict:
    if isinstance(value, Mono):
        return _mono_data(value)
    return {"kind": value.kind, "terms": [_mono_data(term) for term in value.terms]}


def _rational(value, field: str) -> Fraction:
    try:
        return Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f"{field}: malformed rational {value!r}") from error


def _decode_mono(value, field: str) -> Mono:
    exponents = value["exponents"]
    return Mono.from_dict({axis: _rational(power, f"{field}.{axis}") for axis, power in exponents.items()})


def _decode_expression(value, field: str) -> Mono | Envelope:
    kind = value["kind"]
    if kind == "mono":
        return _decode_mono(value, field)
    if kind in ("min", "max"):
        terms = value["terms"]
        if not terms:
            raise ValueError(f"{field}: envelope must contain at least one term")
        for i, term in enumerate(terms):
            if term.get("kind") != "mono":
                raise ValueError(f"{field}.terms[{i}]: expected monomial")
        return Envelope(kind, tuple(_decode_mono(term, f"{field}.terms[{i}]")
                                    for i, term in enumerate(terms)))
    raise ValueError(f"{field}: unknown expression kind {kind!r}")


def _axes(value: Mono | Envelope | None) -> set[str]:
    if value is None:
        return set()
    terms = value.terms if isinstance(value, Envelope) else (value,)
    return {axis for term in terms for axis, _ in term.powers}


def _validate_base_sizes(sizes: Mapping, used: set[str]) -> dict[str, int | float]:
    missing = used - sizes.keys()
    if missing:
        raise ValueError(f"base_sizes: missing axes {sorted(missing)}")
    result = dict(sizes)
    for axis, value in result.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"base_sizes.{axis}: expected a finite positive number, got {value!r}")
    return result


def _other(value):
    if isinstance(value, Structure):
        return Structure.INDEPENDENT if value == Structure.ALIGNED else Structure.ALIGNED
    if isinstance(value, Coherence):
        return Coherence.INDEPENDENT if value == Coherence.ALIGNED else Coherence.ALIGNED
    if isinstance(value, GradientScale):
        return GradientScale.INIT if value == GradientScale.TRAINING else GradientScale.TRAINING
    if isinstance(value, Beta):
        return Beta(0 if value.fraction else 1)
    if isinstance(value, Propagation):
        shares = tuple((name, Mono() if share is None else None) for name, share in value.shares)
        default = Mono() if value.default is None else None
        return Propagation(shares, default)
    raise TypeError(f"no ablation for assumption value {value!r}")


def _set_entry(entries, key, value):
    changed = dict(entries)
    changed[key] = value
    return tuple(changed.items())


def _ablations(derivation: Derivation):
    """Single-knob alternatives to the resolved assumptions, in stable schema order."""
    assumptions = derivation.assumptions
    from .primitives import of
    from .provenance import init_coherence
    matrix_ops = [op for op in derivation.graph.ops if op.param is not None and of(op).applies_matrix]
    matrix_parameters = tuple(dict.fromkeys(op.param.name for op in matrix_ops))
    residual_outputs = tuple(op.output.name for op in derivation.graph.ops if of(op).stream_role == "update")
    propagation_uses = []
    for op in matrix_ops:
        fan_in, fan_out = derivation.graph.fans(op)
        axes = set(dict(fan_in.powers)) | set(dict(fan_out.powers))
        if any(dict(fan_in.powers).get(axis, 0) > dict(fan_out.powers).get(axis, 0) for axis in axes):
            propagation_uses.append(op.output.name)
    structural_items = {
        "init_coherent": tuple(derivation.graph.tensors[item.op] for item in init_coherence(derivation.graph)),
        "depth_tied": residual_outputs,
        "copy_common": tuple(op.output.name for op in derivation.graph.ops if of(op).copy_axes(op)),
    }
    for item in fields(assumptions):
        name = item.name
        if name == "desiderata":
            continue
        value = getattr(assumptions, name)
        if name == "structures":
            selected = dict(value)
            for parameter in matrix_parameters:
                current = selected.get(parameter, assumptions.update_alignment)
                yield f"assumption:structures:{parameter}", replace(
                    assumptions, structures=_set_entry(value, parameter, _other(current)))
            continue
        if name == "update_ranks":
            selected = dict(value)
            structures = dict(assumptions.structures)
            for parameter in matrix_parameters:
                if structures.get(parameter, assumptions.update_alignment) != Structure.FLAT:
                    continue
                current = selected.get(parameter)
                alternative = Mono() if current is None else (POSITIONS_RANK if current == Mono() else Mono())
                yield f"assumption:update_ranks:{parameter}", replace(
                    assumptions, update_ranks=_set_entry(value, parameter, alternative))
            continue
        elif name == "propagation":
            selected = dict(value.shares)
            for use in propagation_uses:
                current = selected.get(use, value.default)
                shares = _set_entry(value.shares, use, Mono() if current is None else None)
                yield f"assumption:propagation:{use}", replace(
                    assumptions, propagation=Propagation(shares, value.default))
            if any(use not in selected for use in propagation_uses):
                yield "assumption:propagation:default", replace(
                    assumptions, propagation=Propagation(value.shares, Mono() if value.default is None else None))
            continue
        elif name in ("init_coherent", "depth_tied", "copy_common"):
            # These have already been structurally resolved by derive. Toggle one selected
            # item at a time, including applicable items absent from an empty override.
            selected = value or ()
            members = tuple(dict.fromkeys((*structural_items[name], *selected)))
            for member in members:
                alternative = (tuple(item for item in selected if item != member)
                               if member in selected else selected + (member,))
                key = getattr(member, "name", member)
                yield f"assumption:{name}:{key}", replace(assumptions, **{name: alternative})
            continue
        elif name == "prop_depth_alignment" and value is None:
            alternative = Coherence.ALIGNED
        else:
            alternative = _other(value)
        yield f"assumption:{name}", replace(assumptions, **{name: alternative})
    for desideratum in assumptions.desiderata:
        remaining = tuple(item for item in assumptions.desiderata if item != desideratum)
        yield f"desideratum:{desideratum}", replace(assumptions, desiderata=remaining)
    for desideratum in DESIDERATA:
        if desideratum not in assumptions.desiderata:
            yield f"desideratum:{desideratum}", replace(
                assumptions, desiderata=assumptions.desiderata + (desideratum,))


def _diagnostics(derivation: Derivation) -> list[str]:
    diagnostics = list(derivation.issues)
    diagnostics.extend(f"unmet {family}: {bad}" for family, bad in derivation.unmet().items())
    return diagnostics


def _provenance(derivation: Derivation, rules: Mapping[str, Rule], optimizer, gauge: Gauge,
                training: TrainingScale | None, decay_radius: DecayRadius | str) -> tuple[dict, dict]:
    result = {name: {coefficient: [] for coefficient in COEFFICIENTS} for name in rules}
    requires = {}
    independent, init = derivation.derived_with
    for label, assumptions in _ablations(derivation):
        if resolve_assumptions(derivation.graph, assumptions) == derivation.assumptions:
            continue
        try:
            ablated = derive(derivation.graph, assumptions, independent, init)
        except Exception as error:
            requires[label] = [f"solver failure: {error}"]
            continue
        diagnostics = _diagnostics(ablated)
        if diagnostics:
            requires[label] = diagnostics
            continue
        changed = parameterize(ablated, optimizer, gauge, training, decay_radius)
        dependency = ":".join(label.split(":")[:2])
        for name, rule in rules.items():
            if name not in changed:
                raise ValueError(f"provenance ablation {label} omitted parameter {name!r}")
            for coefficient in COEFFICIENTS:
                if getattr(rule, coefficient) != getattr(changed[name], coefficient):
                    if dependency not in result[name][coefficient]:
                        result[name][coefficient].append(dependency)
    dependencies = {name: {coefficient: tuple(labels) for coefficient, labels in entries.items()}
                    for name, entries in result.items()}
    return dependencies, requires


def export_rules(derivation: Derivation, rules: Mapping[str, Rule], *, optimizer,
                 base_sizes: Mapping[str, int | float], gauge: Gauge = MultiplierFree(),
                 training: TrainingScale | None = None,
                 decay_radius: DecayRadius | str = DecayRadius.UPDATE,
                 include_provenance: bool = False) -> dict:
    """Export exact coefficients, reference sizes, and stated assumptions.

    Rules must match the derivation. Base constants are omitted; record optimizer, gauge, and
    user-chosen base constants separately. ``plain_step`` indicates compatibility with an entrywise
    torch optimizer. ``shape`` is display-only.
    """
    used = {axis for rule in rules.values() for coefficient in COEFFICIENTS
            for axis in _axes(getattr(rule, coefficient))}
    sizes = _validate_base_sizes(base_sizes, used)

    rendered = parameterize(derivation, optimizer, gauge, training, decay_radius)
    if dict(rules) != rendered:
        different = sorted(set(rules) | set(rendered))
        different = [name for name in different if rules.get(name) != rendered.get(name)]
        raise ValueError(f"rules do not match the derivation and rendering options: {different}")
    provenance = {name: {coefficient: () for coefficient in COEFFICIENTS} for name in rules}
    requires = {}
    if include_provenance:
        provenance, requires = _provenance(
            derivation, rules, optimizer, gauge, training, decay_radius)
    parameters = {}
    for name, rule in rules.items():
        entries = {}
        for coefficient in COEFFICIENTS:
            value = getattr(rule, coefficient)
            if value is None:
                status = "zero_init" if coefficient == "init_std" else "not_applicable"
                entries[coefficient] = {"status": status, "depends_on": list(provenance[name][coefficient])}
            else:
                entries[coefficient] = {"status": "exponent", "expression": _expression(value),
                                        "depends_on": list(provenance[name][coefficient])}
        parameters[name] = {"shape": rule.shape, "plain_step": rule.plain_step, "entries": entries}
    rests_on = [{"name": stated.name, "statement": stated.statement} for stated in derivation.stated]
    return {"schema_version": SCHEMA_VERSION, "base_sizes": sizes,
            "provenance": {"computed": include_provenance, "method": "single-toggle ablation",
                           "stated_items": "global (not toggleable)",
                           "requires": requires},
            "derivation_rests_on": rests_on, "parameters": parameters}


def load_rules(data: Mapping) -> LoadedRules:
    """Load coefficients, reference sizes, and stated assumptions. Retain optimizer and gauge separately."""
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported rules schema version {data.get('schema_version')!r}")
    result = {}
    provenance = {}
    for name, parameter in data["parameters"].items():
        entries = parameter["entries"]
        missing = set(COEFFICIENTS) - entries.keys()
        if missing:
            raise ValueError(f"{name}: missing coefficients {sorted(missing)}")
        values = {}
        provenance[name] = {}
        for coefficient in COEFFICIENTS:
            entry = entries[coefficient]
            status = entry["status"]
            if status == "exponent":
                values[coefficient] = _decode_expression(entry["expression"], f"{name}.{coefficient}")
            elif status == "zero_init" and coefficient == "init_std":
                values[coefficient] = None
            elif status == "not_applicable" and coefficient in ("lr", "eps", "weight_decay", "one_minus_beta"):
                values[coefficient] = None
            else:
                raise ValueError(f"{name}.{coefficient}: invalid status {status!r}")
            provenance[name][coefficient] = tuple(entry["depends_on"])
        result[name] = Rule(name, parameter["shape"], values["multiplier"], values["init_std"], values["lr"],
                            values["eps"], values["weight_decay"], values["one_minus_beta"],
                            plain_step=parameter["plain_step"])
    used = {axis for rule in result.values() for coefficient in COEFFICIENTS
            for axis in _axes(getattr(rule, coefficient))}
    sizes = _validate_base_sizes(data["base_sizes"], used)
    assumptions = tuple(Stated(item["name"], item["statement"]) for item in data["derivation_rests_on"])
    metadata = data["provenance"]
    requires = {label: tuple(items) for label, items in metadata["requires"].items()}
    return LoadedRules(result, sizes, assumptions, provenance, metadata["computed"], requires)
