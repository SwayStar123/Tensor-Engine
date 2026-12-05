"""How each emitted coefficient is verified: its weakest link, from what its derivation and rendering read.

No narrowing to the rows a coefficient enters is proved (the LP couples them, and every row reads the scales upstream),
so every coefficient of a derivation is charged with every claim it and the rendering computed from
(`Derivation.claims_read`, `parameterize`), the rules of every op kind declaring no claim (`Primitive.claims`), every
assumption the derivation and its rendering state (`charged`) and its unresolved issues.
A claim is credited when Lean proves what the engine computes from it (`claims.credit`: the `rule` and `executor`
bridges of `tools/formalization_map.py`), or when only `Stated` conditions demote it and the derivation states none of
them (per ray: a premise that binds on none of the derivation's rays is not stated); a claim without a credit record is
not.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import Enum

from .checks import Passed
from .claims.credit import BRIDGES, CONDITIONS

CREDITED = ("rule", "executor")
PREFIX_MARK = "…"   # ends a computed Stated name's literal prefix (`tools.formalization_map._literal_names`)


class Level(Enum):
    """Weakest first: a coefficient takes its weakest link's level."""
    UNDETERMINED = "undetermined"               # the theory leaves it open (`sde.Undetermined`)
    CONFORMANCE_FAILED = "conformance-failed"   # an executed conformance check misses beyond its calibrated band
    STATED = "stated"                           # rests on named `Stated` assumptions or unresolved issues
    DERIVED = "derived"                         # from theory, but something it reads has no Lean credit
    PROVED = "proved"                           # every claim it reads is Lean-credited; nothing stated or unresolved


class Outcome(Enum):
    """A coefficient's executed conformance along one axis on the model measured (`coverage.coverage`), worst first."""
    FAILED = "failed"               # a check reading it fails beyond its calibrated band
    UNDETERMINED = "undetermined"   # its coefficient, or a check reading it, has no exponent over the range
    NOT_DERIVED = "not-derived"     # measured, but the derivation refuses its rule (`Rule.refused`): nothing credits it
    UNDERPOWERED = "underpowered"   # no failure, but an identifying check is too noisy to see a `DEPARTURE`
    CONSISTENT = "consistent"       # no check identifies it: its execution, or the law it follows, agrees
    BOUNDED = "bounded"             # identified on one side only: a departure on the other is not tested
    ONSET = "onset"                 # passed at the first step only: its trained regime is unchecked (`coverage`)
    PASSED = "passed"               # identified on both sides by powered checks (the cell names the departure seen)
    REFUSED = "refused"             # conformance refused the module along this axis
    UNCHECKED = "unchecked"         # no check reads it on this model


@dataclass(frozen=True)
class Verification:
    level: Level
    uncredited: tuple[str, ...] = ()    # the claims read without Lean credit; "<kind> rules": a kind declaring none
    stated: tuple[str, ...] = ()        # the `Stated` assumptions it rests on, by name
    issues: tuple[str, ...] = ()        # the derivation's unresolved issues (`Derivation.unresolved`)
    misses: tuple[str, ...] = ()        # the executed conformance misses it fails (`failed`)
    conformance: tuple[tuple[str, Outcome, str], ...] = ()     # (axis, outcome, why) on a measured model (`conformed`)


def credited(claim: str, stated: frozenset[str]) -> bool:
    """Whether Lean proves what the engine computes from ``claim`` on a derivation stating ``stated``: a claim demoted
    only by `Stated` conditions (`claims.credit.CONDITIONS`) is credited where the derivation states none of them, as
    a premise that binds on no ray of it is not stated (`claims.core.read_under`)."""
    return BRIDGES.get(claim) in CREDITED or (claim in CONDITIONS
                                              and not any(_states(stated, c) for c in CONDITIONS[claim]))


def _states(stated: frozenset[str], condition: str) -> bool:
    """Whether ``stated`` holds ``condition``: a name, or any name a computed one's literal prefix starts."""
    prefix = condition.removesuffix(PREFIX_MARK)
    return condition in stated or (prefix != condition and any(name.startswith(prefix) for name in stated))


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
    stated = tuple(dict.fromkeys(s.name for s in (*d.stated, *assumes)))
    uncredited = (*sorted(c for c in claims if not credited(c, frozenset(stated))),
                  *sorted({f"{op.kind} rules" for op in graph.ops if not of(op).claims}))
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


def failed(rules: Mapping, misses: Iterable[str]) -> dict:
    """``rules`` with executed conformance misses (`validate.misses`' texts) on every coefficient, the determined ones
    `CONFORMANCE_FAILED`: every row reads the scales upstream and the LP couples them, so a miss implicates them all."""
    misses = tuple(misses)
    if not misses:
        return dict(rules)
    return {name: replace(rule, verification={
        c: replace(v, misses=(*v.misses, *misses),
                   level=v.level if v.level is Level.UNDETERMINED else Level.CONFORMANCE_FAILED)
        for c, v in rule.verification.items()}) for name, rule in rules.items()}


def conformed(rules: Mapping, cells: Mapping) -> dict:
    """``rules`` with each coefficient's executed conformance per axis (`coverage.coverage`'s ``cells``), never silent:
    an `Outcome` with why; a failed cell is a miss charged as `failed` charges one."""
    misses = [f"{name} {c} ({axis}): {cell.reason}" for name, by_coef in cells.items() for c, by_axis in by_coef.items()
              for axis, cell in by_axis.items() if cell.status is Outcome.FAILED]
    return failed({name: replace(rule, verification={c: replace(v, conformance=tuple(
        (axis, cell.status, cell.reason) for axis, cell in cells.get(name, {}).get(c, {}).items()))
        for c, v in rule.verification.items()}) for name, rule in rules.items()}, misses)


def _follows_one(given: Verification, rendered: Verification) -> Passed:
    """`follows` for one coefficient."""
    added = given.misses[len(rendered.misses):]
    level = rendered.level if not added or rendered.level is Level.UNDETERMINED else Level.CONFORMANCE_FAILED
    return (given.misses[:len(rendered.misses)] == rendered.misses
            and replace(given, level=rendered.level, misses=rendered.misses, conformance=rendered.conformance)
            == rendered and given.level is level)


def follows(given: Mapping[str, Verification] | None, rendered: Mapping[str, Verification]) -> Passed:
    """Whether ``given`` is ``rendered``, or it with executed misses or conformance applied (`failed`, `conformed`):
    never a stronger level."""
    return (given is not None and given.keys() == rendered.keys()
            and all(_follows_one(given[c], rendered[c]) for c in given))


def uncredited_counts(rules: Mapping) -> Counter:
    """By uncredited claim, how many of ``rules``' coefficients read it."""
    return Counter(claim for rule in rules.values() for v in rule.verification.values() for claim in v.uncredited)


def counts(rules: Mapping) -> str:
    """The coefficients per level, strongest first."""
    found = Counter(v.level for rule in rules.values() for v in rule.verification.values())
    return ", ".join(f"{found[level]} {level.value}" for level in reversed(Level))


def summary(rules: Mapping) -> str:
    """`counts`, then the parameters at each level (with the coefficients there, where not all of theirs), then the
    coefficients executed conformance did not pass, or passed only in part, on the model measured (`conformed`)."""
    at: dict[Level, list[str]] = {level: [] for level in Level}
    for name, rule in rules.items():
        for level in Level:
            if here := [c for c, v in rule.verification.items() if v.level is level]:
                at[level].append(name if len(here) == len(rule.verification) else f"{name} [{' '.join(here)}]")
    unverified: dict[str, list[str]] = {}       # executed conformance short of passed, by status and why (`conformed`)
    for name, rule in rules.items():
        for c, v in rule.verification.items():
            for axis, outcome, why in v.conformance:
                if outcome is not Outcome.PASSED or why:        # a passed cell's why: what no check measured
                    key = outcome.value + (f": {why}" if why else "")
                    unverified.setdefault(key, []).append(f"{name} {c} ({axis})")
    return "\n".join([counts(rules), *(f"{level.value}: {', '.join(at[level])}" for level in reversed(Level)
                                        if at[level]),
                      *(f"conformance {outcome}: {', '.join(cells)}" for outcome, cells in unverified.items())])
