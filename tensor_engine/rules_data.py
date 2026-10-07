"""Versioned, JSON-safe interchange for parameter scaling rules."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from .exponents import Envelope, Mono
from .parameterize import Rule
from .solve import Derivation

SCHEMA_VERSION = 1
COEFFICIENTS = ("init_std", "multiplier", "lr", "eps", "weight_decay", "one_minus_beta")


@dataclass(frozen=True)
class LoadedRules:
    """The two pieces needed to interpret a loaded scaling rule document."""

    rules: dict[str, Rule]
    base_sizes: dict[str, int | float]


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
        return Envelope(kind, tuple(_decode_mono(term, f"{field}.terms[{i}]")
                                    for i, term in enumerate(value["terms"])))
    raise ValueError(f"{field}: unknown expression kind {kind!r}")


def _axes(value: Mono | Envelope | None) -> set[str]:
    if value is None:
        return set()
    terms = value.terms if isinstance(value, Envelope) else (value,)
    return {axis for term in terms for axis, _ in term.powers}


def export_rules(derivation: Derivation, rules: Mapping[str, Rule], *,
                 base_sizes: Mapping[str, int | float]) -> dict:
    """Export derived rules as a versioned JSON-safe coefficient document.

    Args:
        derivation: Source derivation, including its stated assumptions.
        rules: Rendered rules for the same derivation.
        base_sizes: Reference value for every axis used by a coefficient.

    Returns:
        A mapping containing schema version, bases, assumptions, and exact coefficients.

    Assumptions:
        ``rules`` must correspond to ``derivation``. The caller records the optimizer
        and gauge alongside the result; they cannot be inferred from exponents.

    O(1) base constants are deliberately absent: they are user inputs and are always
    undetermined by construction. The exponents are those of the optimizer and gauge the rules
    were rendered for (`parameterize`); the document does not name them, so the caller records
    them alongside. ``plain_step`` says only whether an ordinary entrywise torch optimizer given
    these lr / eps / wd groups executes the rule (False for frozen parameters and manifold steps).
    ``shape`` is a display string, not axis data.
    """
    sizes = dict(base_sizes)
    used = {axis for rule in rules.values() for coefficient in COEFFICIENTS
            for axis in _axes(getattr(rule, coefficient))}
    missing = used - sizes.keys()
    if missing:
        raise ValueError(f"base_sizes: missing axes {sorted(missing)}")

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
    """Load a versioned coefficient document produced by :func:`export_rules`.

    Args:
        data: JSON-decoded mapping in the current schema.

    Returns:
        Rules and their reference axis sizes. The caller must retain the optimizer,
        gauge, and exported assumptions because the schema deliberately does not infer them.
    """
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
            elif status in ("zero_init", "not_applicable"):
                values[coefficient] = None
            else:
                raise ValueError(f"{name}.{coefficient}: unknown status {status!r}")
        result[name] = Rule(name, parameter["shape"], values["multiplier"], values["init_std"], values["lr"],
                            values["eps"], values["weight_decay"], values["one_minus_beta"],
                            plain_step=parameter["plain_step"])
    return LoadedRules(result, dict(data["base_sizes"]))
