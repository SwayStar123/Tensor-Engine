"""The engine's rules as AutoP-named exponent tables: `init:<leaf>`, `hp:<kind>/<leaf>` (kind lr, eps, wd, r1, r2, mult)."""
from __future__ import annotations

from fractions import Fraction

from tensor_engine.exponents import Envelope, Mono

FIELDS = {"init_std": "init:{}", "lr": "hp:lr/{}", "eps": "hp:eps/{}", "weight_decay": "hp:wd/{}",
          "one_minus_beta1": "hp:r1/{}", "one_minus_beta2": "hp:r2/{}", "multiplier": "hp:mult/{}"}


def exponent(value, axis: str):
    """A monomial's exponent along `axis` as a float; anything else (envelope, undetermined) as its text."""
    if isinstance(value, Mono):
        return float(value.get(axis))
    if isinstance(value, (int, Fraction)) and value == 1:
        return 0.0
    return f"{type(value).__name__}: {value}"


def table(rules, axis: str, leaves: dict[str, str], fields=tuple(FIELDS)) -> dict[str, float | str]:
    """`leaves` maps the engine's parameter name to the AutoP leaf; only the listed fields are reported."""
    out = {}
    for param, leaf in leaves.items():
        rule = rules[param]
        for field in fields:
            value = getattr(rule, field)
            if value is not None:
                out[FIELDS[field].format(leaf)] = exponent(value, axis)
    return out


def is_envelope(value) -> bool:
    return isinstance(value, Envelope)


def guarded(derive) -> dict:
    """`derive()`'s table, or the engine's refusal text under "refused" (a capability gap, not a crash)."""
    try:
        return derive()
    except Exception as error:
        return {"refused": f"{type(error).__name__}: {error}"}
