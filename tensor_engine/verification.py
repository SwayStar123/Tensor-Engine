"""How each emitted coefficient is verified: its weakest link, from what its derivation and rendering read.

No narrowing to the rows a coefficient enters is proved (the LP couples them, and every row reads the scales upstream),
so every coefficient of a derivation is charged with every claim it and the rendering computed from
(`Derivation.claims_read`, `parameterize`), the rules of every op kind declaring no claim (`Primitive.claims`), every
assumption the derivation states (`Derivation.stated`, and the rule's own `Rule.assumes`) and its unresolved issues.
A claim is credited when Lean proves what the engine computes from it (`claims.credit`: the `rule` and `executor`
bridges of `tools/formalization_map.py`); a claim without a credit record is not.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import Enum

from .claims.credit import BRIDGES

CREDITED = ("rule", "executor")


class Level(Enum):
    """Weakest first: a coefficient takes its weakest link's level."""
    UNDETERMINED = "undetermined"               # the theory leaves it open (`sde.Undetermined`)
    CONFORMANCE_FAILED = "conformance-failed"   # an executed conformance check misses beyond its calibrated band
    STATED = "stated"                           # rests on named `Stated` assumptions or unresolved issues
    DERIVED = "derived"                         # from theory, but something it reads has no Lean credit
    PROVED = "proved"                           # every claim it reads is Lean-credited; nothing stated or unresolved


@dataclass(frozen=True)
class Verification:
    level: Level
    uncredited: tuple[str, ...] = ()    # the claims read without Lean credit; "<kind> rules": a kind declaring none
    stated: tuple[str, ...] = ()        # the `Stated` assumptions it rests on, by name
    issues: tuple[str, ...] = ()        # the derivation's unresolved issues (`Derivation.unresolved`)
    misses: tuple[str, ...] = ()        # the executed conformance misses it fails (`failed`)


def credited(claim: str) -> bool:
    return BRIDGES.get(claim) in CREDITED


def verified(d, assumes: tuple = (), rendered: Iterable[str] = ()) -> Verification:
    """A coefficient of derivation ``d`` resting on ``assumes`` too and reading the claims ``rendered`` too."""
    from .primitives import of
    graph = d.source if d.source is not None else d.graph
    claims = d.claims_read | set(rendered)
    uncredited = (*sorted(c for c in claims if not credited(c)),
                  *sorted({f"{op.kind} rules" for op in graph.ops if not of(op).claims}))
    stated = tuple(dict.fromkeys(s.name for s in (*d.stated, *assumes)))
    issues = tuple(str(issue) for issue in d.unresolved)
    level = Level.STATED if stated or issues else Level.DERIVED if uncredited else Level.PROVED
    return Verification(level, uncredited, stated, issues)


def statuses(d, rules: Mapping, rendered: Iterable[str]) -> dict[str, dict[str, Verification]]:
    """By rule (a parameter's) and coefficient with a value, its `Verification`; ``rendered``: the claims
    `parameterize` read."""
    from .parameterization import COEFFICIENTS     # cycle: parameterization imports this module
    from .sde import Undetermined
    rendered, out = frozenset(rendered), {}
    for name, rule in rules.items():
        base = verified(d, rule.assumes, rendered)
        out[name] = {c: replace(base, level=Level.UNDETERMINED) if isinstance(v, Undetermined) else base
                     for c in COEFFICIENTS if (v := getattr(rule, c)) is not None}
    return out


def failed(rules: Mapping, misses: Mapping[str, Iterable[str]]) -> dict:
    """``rules`` with executed conformance misses on their coefficients, the determined ones `CONFORMANCE_FAILED`.
    ``misses``: by checked name (a parameter, or a tensor: every rule rests on every row), its misses."""
    found = {name: tuple(texts) for name, texts in misses.items() if texts}
    shared = tuple(t for name, texts in found.items() if name not in rules for t in texts)
    out = dict(rules)
    for name, rule in rules.items():
        if own := (*found.get(name, ()), *shared):
            out[name] = replace(rule, verification={
                c: replace(v, misses=(*v.misses, *own),
                           level=v.level if v.level is Level.UNDETERMINED else Level.CONFORMANCE_FAILED)
                for c, v in rule.verification.items()})
    return out


def uncredited_counts(rules: Mapping) -> Counter:
    """By uncredited claim, how many of ``rules``' coefficients read it."""
    return Counter(claim for rule in rules.values() for v in rule.verification.values() for claim in v.uncredited)


def counts(rules: Mapping) -> str:
    """The coefficients per level, strongest first."""
    found = Counter(v.level for rule in rules.values() for v in rule.verification.values())
    return ", ".join(f"{found[level]} {level.value}" for level in reversed(Level))


def summary(rules: Mapping) -> str:
    """`counts`, then the parameters at each level (with the coefficients there, where not all of theirs)."""
    at: dict[Level, list[str]] = {level: [] for level in Level}
    for name, rule in rules.items():
        for level in Level:
            if here := [c for c, v in rule.verification.items() if v.level is level]:
                at[level].append(name if len(here) == len(rule.verification) else f"{name} [{' '.join(here)}]")
    return "\n".join([counts(rules), *(f"{level.value}: {', '.join(at[level])}" for level in reversed(Level)
                                        if at[level])])
