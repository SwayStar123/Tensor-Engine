"""Versioned, JSON-safe interchange for parameter scaling rules."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
import math

from .assumptions import Stated
from .exponents import Envelope, Mono
from .parameterize import Rule
from .solve import Derivation

SCHEMA_VERSION = 1
COEFFICIENTS = ("init_std", "multiplier", "lr", "eps", "weight_decay", "one_minus_beta")


@dataclass(frozen=True)
class LoadedRules:
    """Rules, reference sizes, and the assumptions supporting them."""

    rules: dict[str, Rule]
    base_sizes: dict[str, int | float]
    derivation_rests_on: tuple[Stated, ...]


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


def export_rules(derivation: Derivation, rules: Mapping[str, Rule], *,
                 base_sizes: Mapping[str, int | float]) -> dict:
    """Export exact coefficients, reference sizes, and stated assumptions.

    Rules must match the derivation. Base constants are omitted; record optimizer, gauge, and
    user-chosen base constants separately. ``plain_step`` indicates compatibility with an entrywise
    torch optimizer. ``shape`` is display-only.
    """
    used = {axis for rule in rules.values() for coefficient in COEFFICIENTS
            for axis in _axes(getattr(rule, coefficient))}
    sizes = _validate_base_sizes(base_sizes, used)

    parameters = {}
    for name, rule in rules.items():
        entries = {}
        for coefficient in COEFFICIENTS:
            value = getattr(rule, coefficient)
            if value is None:
                status = "zero_init" if coefficient == "init_std" else "not_applicable"
                entries[coefficient] = {"status": status}
            else:
                entries[coefficient] = {"status": "exponent", "expression": _expression(value)}
        parameters[name] = {"shape": rule.shape, "plain_step": rule.plain_step, "entries": entries}
    rests_on = [{"name": stated.name, "statement": stated.statement} for stated in derivation.stated]
    return {"schema_version": SCHEMA_VERSION, "base_sizes": sizes,
            "derivation_rests_on": rests_on, "parameters": parameters}


def load_rules(data: Mapping) -> LoadedRules:
    """Load coefficients, reference sizes, and stated assumptions. Retain optimizer and gauge separately."""
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported rules schema version {data.get('schema_version')!r}")
    result = {}
    for name, parameter in data["parameters"].items():
        entries = parameter["entries"]
        missing = set(COEFFICIENTS) - entries.keys()
        if missing:
            raise ValueError(f"{name}: missing coefficients {sorted(missing)}")
        values = {}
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
        result[name] = Rule(name, parameter["shape"], values["multiplier"], values["init_std"], values["lr"],
                            values["eps"], values["weight_decay"], values["one_minus_beta"],
                            plain_step=parameter["plain_step"])
    used = {axis for rule in result.values() for coefficient in COEFFICIENTS
            for axis in _axes(getattr(rule, coefficient))}
    sizes = _validate_base_sizes(data["base_sizes"], used)
    assumptions = tuple(Stated(item["name"], item["statement"]) for item in data["derivation_rests_on"])
    return LoadedRules(result, sizes, assumptions)
