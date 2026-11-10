"""Versioned, JSON-safe interchange for parameter scaling rules."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from fractions import Fraction
import math
import typing

from .assumptions import DESIDERATA, Assumptions, Beta, Propagation, Stated
from .capture import Capture, Law, Obligation, Outcome
from .exponents import Envelope, Mono, mono_max, mono_min
from .graph import Tensor
from .calculus import DecayRadius
from .parameterization import Gauge, MultiplierFree, Rule, Status, parameterize
from .roles import ParamRole
from .sde import CertificateStatus, CorrectorStatus, Exposure, TrainingScale, Undetermined
from .errors import CertificateValidationError, DerivationError, NoUpperReading
from .provenance import averages, memoized
from .crossover import BaseCount, Crossover
from .solve import Derivation, Violation, derive, resolve_assumptions

SCHEMA_VERSION = 21
COEFFICIENTS = ("init_std", "multiplier", "lr", "eps", "weight_decay",
                "one_minus_beta1", "one_minus_beta2")


class SafeRule(typing.NamedTuple):
    """The rule without one upper-used assumption: whether it was derived, its diagnostics or why not, the premises it
    rests on and each parameter's own (`_safe`)."""
    derived: bool
    notes: tuple[str, ...]
    rests_on: tuple[Stated, ...]
    parameter_rests_on: dict[str, tuple[Stated, ...]]


@dataclass(frozen=True)
class LoadedRules:
    """Rules, reference sizes, and the assumptions supporting them."""

    rules: dict[str, Rule]
    base_sizes: dict[str, int | float]
    derivation_rests_on: tuple[Stated, ...]
    derivation_assumed: tuple[str, ...]
    diagnostics: tuple[str, ...]          # the derivation's violated checks and unmet desiderata
    unsound: dict[tuple[str, str], tuple[Violation, ...]]    # `Derivation.unsound`
    crossovers: dict[tuple[str, str], tuple[Crossover, ...]]    # `Derivation.crossovers`
    provenance: dict[str, dict[str, tuple[str, ...]]]
    provenance_computed: bool
    provenance_requires: dict[str, tuple[str, ...]]
    numeric_scales: dict[tuple[str, str], tuple[Mono, str]]
    safe_rules: dict[str, SafeRule]     # per upper-used assumption
    # parameter -> assumption -> the coefficients its safe rule changes; None: not computed (`include_safe`)
    safe: dict[str, dict[str, dict[str, Mono | Envelope | Undetermined | None]]] | None


def _mono_data(value: Mono) -> dict:
    return {"kind": "mono", "exponents": {
        axis: str(power) for axis, power in value.powers
    }}


def _expression(value: Mono | Envelope) -> dict:
    """A monomial, or a min / max of expressions (an envelope: a max of mins of monomials)."""
    if isinstance(value, Mono):
        return _mono_data(value)
    if len(value.groups) == 1:
        return {"kind": "min", "terms": [_mono_data(term) for term in value.groups[0]]}
    return {"kind": "max", "terms": [_mono_data(g[0]) if len(g) == 1 else
                                     {"kind": "min", "terms": [_mono_data(term) for term in g]} for g in value.groups]}


def _stated(item: Stated) -> dict:
    return {"name": item.name, "statement": item.statement, "consequence": list(item.consequence),
            "special_cases": list(item.special_cases), "proved": list(item.proved), "check": item.check,
            "irreducible": item.irreducible}


def _load_stated(item, where: str) -> Stated:
    """The one place a `Stated` is built with a computed name: a serialised assumption (`_stated`)."""
    if (not isinstance(item, Mapping) or any(not isinstance(item.get(key), str)
                                             for key in ("name", "statement", "check", "irreducible"))
            or any(not isinstance(item.get(key), list) or not all(isinstance(n, str) for n in item[key])
                   for key in ("consequence", "special_cases", "proved"))):
        raise ValueError(f"{where}: each stated premise must contain string name, statement, check and irreducible "
                         "and the claim-name lists consequence, special_cases and proved")
    return Stated(item["name"], item["statement"], tuple(item["consequence"]), tuple(item["special_cases"]),
                  proved=tuple(item["proved"]), check=item["check"], irreducible=item["irreducible"])


def _rational(value, field: str) -> Fraction:
    try:
        return Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f"{field}: malformed rational {value!r}") from error


def _decode_mono(value, field: str) -> Mono:
    exponents = value["exponents"]
    return Mono.from_dict({axis: _rational(power, f"{field}.{axis}") for axis, power in exponents.items()})


def _decode_monomial_expression(value, field: str) -> Mono:
    if not isinstance(value, Mapping) or value.get("kind") != "mono":
        raise ValueError(f"{field}: expected monomial")
    return _decode_mono(value, field)


def _decode_expression(value, field: str) -> Mono | Envelope:
    kind = value["kind"]
    if kind == "mono":
        return _decode_mono(value, field)
    if kind in ("min", "max"):
        terms = value["terms"]
        if not terms:
            raise ValueError(f"{field}: envelope must contain at least one term")
        decoded = [_decode_expression(term, f"{field}.terms[{i}]") for i, term in enumerate(terms)]
        return (mono_min if kind == "min" else mono_max)(decoded)
    raise ValueError(f"{field}: unknown expression kind {kind!r}")


def _axes(value: Mono | Envelope | None) -> set[str]:
    return set() if value is None or isinstance(value, Undetermined) else value.axes


def _rule_axes(rules) -> set[str]:
    """The axes ``rules``' coefficients and exposures read."""
    return {axis for rule in rules for axis in rule.exposure.scale.axes.union(
        *(_axes(getattr(rule, coefficient)) for coefficient in COEFFICIENTS))}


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
    """`assumptions` with ``name`` set to each other value of its vocabulary that `Assumptions` accepts."""
    for value in _vocabulary(name):
        if value == getattr(assumptions, name):
            continue
        try:
            yield value, replace(assumptions, **{name: value})
        except ValueError:
            continue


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
        "init_coherent": tuple(graph.tensors.values()),
        "coherent_averages": averages(graph),
        "depth_tied": tuple(op.output.name for op in graph.ops if of(op).stream_role == "update"),
        "copy_common": tuple(op.output.name for op in graph.ops),
        "grown_starts": tuple(op.output.name for op in graph.ops if of(op).stream_role == "start"),
    }
    for item in fields(assumptions):
        name = item.name
        # desiderata below; held selections are a measurement's reading; the margin law's beta has no vocabulary
        if name in ("desiderata", "held_selection", "route_margin_exponent"):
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
        if name == "without":     # an upper-used assumption; none without a derivation call to re-run
            for stated in derivation.upper_uses() if derivation.rederive is not None else ():
                yield f"assumption:without:{stated}", replace(assumptions, without=value + (stated,))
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
        elif name in structural_items:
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
            "base": [{"input": b.input, "what": b.what, "size": _mono_data(b.size), "base": b.base, "bound": b.bound}
                     for b in c.base],
            "crossover": c.crossover, "power": c.power, "constant": c.constant, "unit": list(c.unit),
            "conservative": c.conservative, "under": [_stated(a) for a in c.under], "holds": c.holds,
            "regime": c.regime}


def _crossovers(derivation: Derivation) -> list[dict]:
    return [{"quantity": quantity, "name": name, "crossovers": [_crossover(c) for c in found]}
            for (quantity, name), found in derivation.crossovers.items()]


def _load_crossover(c) -> Crossover:
    return Crossover(
        c["tensor"], c["quantity"], c["axis"], c["claim"], c["kind"], _rational(c["leading"], "crossovers.leading"),
        _rational(c["dropped"], "crossovers.dropped"),
        tuple(BaseCount(b["input"], b["what"], _decode_monomial_expression(b["size"], "crossovers.base.size"),
                        b["base"], b["bound"]) for b in c["base"]),
        c["crossover"], c["power"], c["constant"], tuple(c["unit"]), c["conservative"],
        tuple(_load_stated(a, "crossovers.under") for a in c["under"]), c["holds"], c["regime"])


def _load_crossovers(data) -> dict[tuple[str, str], tuple[Crossover, ...]]:
    return {(entry["quantity"], entry["name"]): tuple(_load_crossover(c) for c in entry["crossovers"])
            for entry in data}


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
        without = sorted(set(assumptions.without) - set(derivation.assumptions.without))
        try:
            if without:         # the safe rule (`Derivation.safe_rule`), one channel with `_safe`
                ablated = derivation.safe_rule(*without)
            else:
                with memoized(dict(init)):              # the derivation's zero set
                    resolved = resolve_assumptions(derivation.graph, assumptions)
                if resolved == derivation.assumptions:
                    continue
                ablated = derive(derivation.source, assumptions, independent, init, optimizer)
        except CertificateValidationError:
            raise
        except NoUpperReading as error:
            requires[label] = [f"no assumption-free reading: {error}"]
            continue
        except DerivationError as error:
            requires[label] = [f"solver failure: {error}"]
            continue
        diagnostics = _diagnostics(ablated)
        if diagnostics:
            requires[label] = diagnostics
            continue
        changed = parameterize(ablated, optimizer, gauge, training, decay_radius)
        dependency = label if without else ":".join(label.split(":")[:2])     # without: the assumption's name too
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


def _value(rule: Rule, coefficient: str) -> dict:
    """A rendered coefficient: its expression, or why it has none."""
    value = getattr(rule, coefficient)
    if value is None:
        zero = coefficient == "init_std" and rule.status is not Status.UNREACHED
        return {"status": "zero_init" if zero else "not_applicable"}
    if isinstance(value, Undetermined):
        return {"status": "undetermined", "reason": value.reason}
    return {"status": "exponent", "expression": _expression(value)}


def _rests_on(derivation: Derivation, rules: Mapping[str, Rule]) -> list[dict]:
    """The derivation's premises and every rule's, once each."""
    return [_stated(item) for item in dict.fromkeys((*derivation.stated,
                                                     *(item for rule in rules.values() for item in rule.assumes)))]


def _safe(derivation: Derivation, rules: Mapping[str, Rule], optimizer, gauge: Gauge,
          training: TrainingScale | None, decay_radius: DecayRadius | str) -> tuple[dict, dict, set[str]]:
    """Per upper-used assumption, whether a rule without it was derived (its diagnostics, or why not); per parameter
    the coefficients it changes; the axes those rules read."""
    status, changed, axes = {}, {name: {} for name in rules}, set()
    for assumption in derivation.upper_uses():
        try:
            safe = derivation.safe_rule(assumption)
            rendered = parameterize(safe, optimizer, gauge, training, decay_radius)
        except CertificateValidationError:
            raise
        except DerivationError as error:
            status[assumption] = {"derived": False, "notes": [f"no assumption-free rule derived: {error}"],
                                  "rests_on": [], "parameter_rests_on": {}}
            continue
        status[assumption] = {"derived": True, "notes": _diagnostics(safe), "rests_on": _rests_on(safe, rendered),
                              "parameter_rests_on": {name: [_stated(item) for item in rule.assumes]
                                                     for name, rule in rendered.items()}}
        axes |= _rule_axes(rendered.values())
        for name, rule in rules.items():
            if name not in rendered:
                raise ValueError(f"the rule without {assumption} omits parameter {name!r}")
            if entries := {coefficient: _value(rendered[name], coefficient) for coefficient in COEFFICIENTS
                           if getattr(rendered[name], coefficient) != getattr(rule, coefficient)}:
                changed[name][assumption] = entries
    return status, changed, axes


def export_rules(derivation: Derivation, rules: Mapping[str, Rule], *, optimizer,
                 base_sizes: Mapping[str, int | float], gauge: Gauge = MultiplierFree(),
                 training: TrainingScale | Mapping[str, TrainingScale] | None = None,
                 decay_radius: DecayRadius | str = DecayRadius.UPDATE,
                 include_provenance: bool = False, include_safe: bool = False) -> dict:
    """Rules must match the rendering options; base_sizes must cover every axis they (and the safe rules) read.
    Provenance re-derives each alternative, ``include_safe`` each upper-used assumption; O(1) constants are omitted."""
    used = _rule_axes(rules.values()) | {axis for scale, _ in derivation.numeric_scales.values() for axis in scale.axes}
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
    safe_rules, safe = {}, dict.fromkeys(rules)
    if include_safe:
        safe_rules, safe, safe_axes = _safe(derivation, rules, optimizer, gauge, training, decay_radius)
        _validate_base_sizes(base_sizes, used | safe_axes)
    parameters = {}
    for name, rule in rules.items():
        entries = {coefficient: {**_value(rule, coefficient), "depends_on": list(provenance[name][coefficient])}
                   for coefficient in COEFFICIENTS}
        # Shape is display-only; plain_step permits a stock Torch optimizer (`Transform.plain_step`).
        parameters[name] = {
            "shape": rule.shape,
            "status": rule.status.value,
            "plain_step": rule.plain_step,
            "gradient_coupled_l2": rule.gradient_coupled_l2,
            "exposure": {"scale": _mono_data(rule.exposure.scale),
                         "constant": {"numerator": rule.exposure.constant.numerator,
                                      "denominator": rule.exposure.constant.denominator}},
            "role": {"key": list(rule.role.role_key), "gates": list(rule.role.gates)},
            "rests_on": [_stated(item) for item in rule.assumes],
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
            "entries": entries,
            "safe": safe[name],
        }
    numeric_scales = [{"op": op, "attribute": attribute, "expression": _mono_data(scale), "reason": reason}
                      for (op, attribute), (scale, reason) in sorted(derivation.numeric_scales.items())]
    return {"schema_version": SCHEMA_VERSION, "base_sizes": sizes,
            "provenance": {"computed": include_provenance, "method": "single-toggle ablation",
                           "stated_items": "assumption:without where a reading uses its upper side, else global",
                           "requires": requires},
            "derivation_rests_on": _rests_on(derivation, rules), "derivation_assumed": list(derivation.assumed),
            "diagnostics": _diagnostics(derivation), "unsound": _unsound(derivation),
            "crossovers": _crossovers(derivation),
            "numeric_scales": numeric_scales, "safe_rules": {"computed": include_safe, "assumptions": safe_rules},
            "parameters": parameters}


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


# the coefficients each status but "exponent" may take (and init_std not_applicable for an unreached parameter)
_VALUELESS = {"zero_init": ("init_std",), "undetermined": ("lr", "eps", "weight_decay"),
              "not_applicable": ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")}


def _load_value(entry, coefficient: str, where: str, rule_status: Status):
    """A coefficient `_value` wrote, checked against what the coefficient and the rule's status allow."""
    if coefficient not in COEFFICIENTS:
        raise ValueError(f"{where}: unknown coefficient")
    status = entry["status"]
    if status == "exponent":
        return _decode_expression(entry["expression"], where)
    unreached = (status, coefficient) == ("not_applicable", "init_std") and rule_status is Status.UNREACHED
    if coefficient not in _VALUELESS.get(status, ()) and not unreached:
        raise ValueError(f"{where}: invalid status {status!r}")
    if status != "undetermined":
        return None
    if not isinstance(reason := entry["reason"], str) or not reason:
        raise ValueError(f"{where}: undetermined reason must be a nonempty string")
    return Undetermined(reason)


def load_rules(data: Mapping) -> LoadedRules:
    """Load coefficients, reference sizes, and stated assumptions. Retain optimizer and gauge separately."""
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported rules schema version {data.get('schema_version')!r}")
    result, provenance, safe = {}, {}, {}
    for name, parameter in data["parameters"].items():
        entries = parameter["entries"]
        missing = set(COEFFICIENTS) - entries.keys()
        if missing:
            raise ValueError(f"{name}: missing coefficients {sorted(missing)}")
        assumes = tuple(_load_stated(item, f"{name}.rests_on") for item in parameter["rests_on"])
        try:
            rule_status = Status(parameter["status"])
        except ValueError:
            raise ValueError(f"{name}.status: unknown value {parameter['status']!r}") from None
        values = {coefficient: _load_value(entries[coefficient], coefficient, f"{name}.{coefficient}", rule_status)
                  for coefficient in COEFFICIENTS}
        provenance[name] = {coefficient: tuple(entries[coefficient]["depends_on"]) for coefficient in COEFFICIENTS}
        if parameter["safe"] is not None:
            if not all(parameter["safe"].values()):
                raise ValueError(f"{name}.safe: an assumption listed with no changed coefficient")
            safe[name] = {assumption: {coefficient: _load_value(entry, coefficient,
                                                                f"{name}.safe.{assumption}.{coefficient}", rule_status)
                                       for coefficient, entry in changed.items()}
                          for assumption, changed in parameter["safe"].items()}
        exposure_data = parameter["exposure"]
        constant_data = exposure_data["constant"]
        try:
            if any(type(constant_data[part]) is not int for part in ("numerator", "denominator")):
                raise TypeError("numerator and denominator must be integers")
            constant = Fraction(constant_data["numerator"], constant_data["denominator"])
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
            raise ValueError(f"{name}.exposure.constant: malformed rational ({error!r})") from None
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
                            corrector_status=corrector,
                            offset_certificate_status=offset_certificate,
                            biased_drift=diagnostics["biased_drift"],
                            augmented_state=diagnostics["augmented_state"],
                            memory_class=diagnostics["memory_class"],
                            response_source=diagnostics["response_source"],
                            gradient_coupled_l2=parameter["gradient_coupled_l2"],
                            capture=_load_capture(parameter["capture"], name),
                            exposure=exposure,
                            role=role,
                            plain_step=parameter["plain_step"],
                            status=rule_status)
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
    used = _rule_axes(result.values()) | {axis for scale, _ in numeric_scales.values() for axis in scale.axes}
    used |= {axis for by in safe.values() for changed in by.values() for value in changed.values()
             for axis in _axes(value)}
    computed = data["safe_rules"]["computed"]
    if not isinstance(computed, bool) or (computed and safe.keys() != result.keys()) or (not computed and (
            safe or data["safe_rules"]["assumptions"])):
        raise ValueError("safe: every parameter's safe entry is an object where safe_rules.computed, else null, and "
                         "safe_rules lists no assumption")
    sizes = _validate_base_sizes(data["base_sizes"], used)
    assumptions = tuple(_load_stated(item, "derivation_rests_on") for item in data["derivation_rests_on"])
    notes = {}
    for key in ("derivation_assumed", "diagnostics"):
        raw = data[key]
        if not isinstance(raw, list) or any(not isinstance(item, str) or not item for item in raw):
            raise ValueError(f"{key}: expected a list of nonempty strings")
        notes[key] = tuple(raw)
    metadata = data["provenance"]
    requires = {label: tuple(items) for label, items in metadata["requires"].items()}
    safe_rules = {}
    for assumption, entry in data["safe_rules"]["assumptions"].items():
        if not isinstance(entry["derived"], bool) or not all(isinstance(n, str) and n for n in entry["notes"]):
            raise ValueError(f"safe_rules.{assumption}: expected a boolean derived and nonempty string notes")
        where = f"safe_rules.{assumption}"
        safe_rules[assumption] = SafeRule(
            entry["derived"], tuple(entry["notes"]),
            tuple(_load_stated(item, f"{where}.rests_on") for item in entry["rests_on"]),
            {name: tuple(_load_stated(item, f"{where}.parameter_rests_on.{name}") for item in items)
             for name, items in entry["parameter_rests_on"].items()})
    if unlisted := {a for by in safe.values() for a in by if a not in safe_rules or not safe_rules[a].derived}:
        raise ValueError(f"safe: rules without {sorted(unlisted)}, which safe_rules does not list as derived")
    return LoadedRules(result, sizes, assumptions, notes["derivation_assumed"], notes["diagnostics"],
                       _load_unsound(data["unsound"]), _load_crossovers(data["crossovers"]), provenance,
                       metadata["computed"], requires, numeric_scales, safe_rules, safe if computed else None)
