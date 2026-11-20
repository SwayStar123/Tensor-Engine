"""How each emitted coefficient is verified: its weakest link, from what its derivation and rendering read.

No narrowing to the rows a coefficient enters is proved (the LP couples them, and every row reads the scales upstream),
so every coefficient of a derivation is charged with every claim it and the rendering computed from
(`Derivation.claims_read`, `parameterize`), the rules of every op kind declaring no claim (`Primitive.claims`), every
assumption the derivation and its rendering state (`charged`) and its unresolved issues.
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
    stated = tuple(dict.fromkeys(s.name for s in (*d.stated, *assumes)))
    issues = tuple(str(issue) for issue in d.unresolved)
    level = Level.STATED if stated or issues else Level.DERIVED if uncredited else Level.PROVED
    return Verification(level, uncredited, stated, issues)


def statuses(d, rules: Mapping, rendered: Iterable[str]) -> dict[str, dict[str, Verification]]:
    """By rule (a parameter's) and coefficient with a value, its `Verification`; ``rendered``: the claims
    `parameterize` read."""
    from .parameterization import COEFFICIENTS     # cycle: parameterization imports this module
    from .sde import Undetermined
    base = verified(d, charged(d, rules), rendered)
    return {name: {c: replace(base, level=Level.UNDETERMINED) if isinstance(v, Undetermined) else base
                   for c in COEFFICIENTS if (v := getattr(rule, c)) is not None} for name, rule in rules.items()}


def failed(rules: Mapping, misses: Mapping[tuple[str, str], Iterable[str]]) -> dict:
    """``rules`` with executed conformance misses on their coefficients, the determined ones `CONFORMANCE_FAILED`.
    ``misses``: by (quantity, checked name) (`validate.misses`), its misses: a parameter's gradient ("param") fails its
    own rule, any other check every rule (every rule rests on every row)."""
    own_of = {name: tuple(texts) for (quantity, name), texts in misses.items() if quantity == "param" and name in rules}
    shared = tuple(t for (quantity, name), texts in misses.items() if quantity != "param" or name not in rules
                   for t in texts)
    out = dict(rules)
    for name, rule in rules.items():
        if own := (*own_of.get(name, ()), *shared):
            out[name] = replace(rule, verification={
                c: replace(v, misses=(*v.misses, *own),
                           level=v.level if v.level is Level.UNDETERMINED else Level.CONFORMANCE_FAILED)
                for c, v in rule.verification.items()})
    return out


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
