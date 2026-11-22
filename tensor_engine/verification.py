"""How each emitted coefficient is verified: its weakest link, from what its derivation and rendering read.

No narrowing to the rows a coefficient enters is proved (the LP couples them, and every row reads the scales upstream),
so every coefficient of a derivation is charged (`narrowing` narrows it by re-derivation over declared families) with every claim it and the rendering computed from
(`Derivation.claims_read`, `parameterize`), the rules of every op kind declaring no claim (`Primitive.claims`), every
premise the derivation and its rendering state (`charged`, `assumptions.Kind`) and its unresolved issues. The names that
are no premise (choices, declarations, structure) are charged to no coefficient: `given` reports them once per
derivation. A coefficient a gauge fixes to a constant (`Gauge.fixes`) reads nothing and is a convention.
A claim is credited when Lean proves what the engine computes from it (`claims.credit`: the `rule` and `executor`
bridges of `tools/formalization_map.py`); a claim without a credit record is not.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import Enum

from .assumptions import Kind, Stated
from .claims.credit import BRIDGES

CREDITED = ("rule", "executor")


class Level(Enum):
    """Weakest first: a coefficient takes its weakest link's level."""
    UNDETERMINED = "undetermined"               # the theory leaves it open (`sde.Undetermined`)
    CONFORMANCE_FAILED = "conformance-failed"   # an executed conformance check misses beyond its calibrated band
    STATED = "stated"                           # rests on named premises or unresolved issues
    CONVENTION = "convention"                   # fixed by the gauge alone (`Gauge.fixes`): no content, not proved
    DERIVED = "derived"                         # from theory, but something it reads has no Lean credit
    PROVED = "proved"                           # every claim it reads is Lean-credited; nothing stated or unresolved


@dataclass(frozen=True)
class Verification:
    level: Level
    uncredited: tuple[str, ...] = ()    # the claims read without Lean credit; "<kind> rules": a kind declaring none
    stated: tuple[str, ...] = ()        # the premises (`Kind.PREMISE`) it rests on, by name
    issues: tuple[str, ...] = ()        # the derivation's unresolved issues (`Derivation.unresolved`)
    misses: tuple[str, ...] = ()        # the executed conformance misses it fails (`failed`)


def credited(claim: str) -> bool:
    return BRIDGES.get(claim) in CREDITED


def charged(d, rules: Mapping) -> tuple:
    """The assumptions every coefficient of ``d`` rests on: the derivation's, every parameter's
    (`Derivation.param_stated`) and every rendered rule's (`Rule.assumes`)."""
    return tuple(dict.fromkeys((*d.stated, *(s for found in d.param_stated.values() for s in found),
                                *(s for rule in rules.values() for s in rule.assumes))))


def verified(d, assumes: tuple = (), rendered: Iterable[str] = ()) -> Verification:
    """A coefficient of derivation ``d`` resting on ``assumes`` too and reading the claims ``rendered`` too."""
    from .primitives import of
    graph = d.source if d.source is not None else d.graph
    claims = d.claims_read | set(rendered)
    uncredited = (*sorted(c for c in claims if not credited(c)),
                  *sorted({f"{op.kind} rules" for op in graph.ops if not of(op).claims}))
    stated = tuple(dict.fromkeys(s.name for s in (*d.stated, *assumes) if s.kind is Kind.PREMISE))
    issues = tuple(str(issue) for issue in d.unresolved)
    return Verification(weakest(stated, issues, uncredited), uncredited, stated, issues)


def weakest(stated, issues, uncredited) -> Level:
    """The level of a coefficient with these links and no executed miss."""
    return Level.STATED if stated or issues else Level.DERIVED if uncredited else Level.PROVED


def given(d, rules: Mapping) -> dict[Kind, tuple[str, ...]]:
    """By kind, the names ``d`` and its rendering rest on that are no premise: charged to no coefficient."""
    names = dict.fromkeys(s.name for s in charged(d, rules))
    return {kind: found for kind in Kind if kind is not Kind.PREMISE
            if (found := tuple(n for n in names if Stated.kind_of(n) is kind))}


def stable_given(d, rules: Mapping) -> str:
    """The derivation-level line: what every coefficient's level holds given, beside its own premises."""
    found = given(d, rules)
    return "stable given " + ("; ".join(f"{kind}: {', '.join(names)}" for kind, names in found.items()) or "-")


def statuses(d, rules: Mapping, rendered: Iterable[str], fixed: Iterable[str] = ()) -> dict[str, dict[str, Verification]]:
    """By rule (a parameter's) and coefficient with a value, its `Verification`; ``rendered``: the claims
    `parameterize` read; ``fixed``: the coefficients the gauge fixes to a constant (`Gauge.fixes`)."""
    from .parameterization import COEFFICIENTS     # cycle: parameterization imports this module
    from .sde import Undetermined
    base, fixed = verified(d, charged(d, rules), rendered), set(fixed)
    return {name: {c: Verification(Level.CONVENTION) if c in fixed else
                   replace(base, level=Level.UNDETERMINED) if isinstance(v, Undetermined) else base
                   for c in COEFFICIENTS if (v := getattr(rule, c)) is not None} for name, rule in rules.items()}


def failed(rules: Mapping, misses: Iterable[str]) -> dict:
    """``rules`` with executed conformance misses (`validate.misses`' texts) on every coefficient, the determined ones
    `CONFORMANCE_FAILED`: every row reads the scales upstream and the LP couples them, so a miss implicates them all
    (a convention's value is the gauge's whatever the run does: it keeps its level)."""
    if not (misses := tuple(misses)):
        return dict(rules)
    return {name: replace(rule, verification={c: failed_one(v, misses) for c, v in rule.verification.items()})
            for name, rule in rules.items()}


def failed_one(v: Verification, misses: tuple[str, ...]) -> Verification:
    """``v`` with ``misses`` applied (`failed`)."""
    if not misses or v.level is Level.CONVENTION:
        return v
    return replace(v, misses=(*v.misses, *misses), level=v.level if v.level is Level.UNDETERMINED else Level.CONFORMANCE_FAILED)


def follows(given: Mapping[str, Verification] | None, rendered: Mapping[str, Verification]) -> bool:
    """Whether ``given`` is ``rendered``, or it with executed misses applied (`failed`): never a stronger level."""
    def one(g, r):
        added = g.misses[len(r.misses):]
        level = r.level if not added or r.level is Level.UNDETERMINED else Level.CONFORMANCE_FAILED
        return (g.misses[:len(r.misses)] == r.misses and replace(g, level=r.level, misses=r.misses) == r
                and g.level is level)
    return given is not None and given.keys() == rendered.keys() and all(one(given[c], rendered[c]) for c in given)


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
