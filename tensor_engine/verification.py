"""How each emitted coefficient is verified: its weakest link, in two parts.

`Verification.exists`, shared by every coefficient of a derivation: that the derivation exists and evaluates. It rests
on every claim the solve read (`Derivation.claims_read`), the rules of every op kind declaring no claim
(`Primitive.claims`), every assumption the derivation states and its unresolved issues: LP rows carry no assumption
provenance and the LP couples them, so no narrowing to the rows a coefficient enters is proved.
`Verification.value`, per coefficient: what its rendered value reads given that. A coefficient reading the solve
(`Reads.solve`) takes every LP link; every coefficient takes the claims the rendering read (`parameterize`) where it
reads the solve or a rendering computation (`Reads.rendering`), and the assumptions only its rendering states.
A claim is credited when Lean proves what the engine computes from it (`claims.credit`: the `rule` and `executor`
bridges of `tools/formalization_map.py`); a claim without a credit record is not.
`Verification.checked`: the checks on the user's module its stated premises rest on (`checked`, `ModuleCheck`).
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import Enum

from .assumptions import Stated
from .checks import Passed
from .claims.credit import BRIDGES

CREDITED = ("rule", "executor")


class Level(Enum):
    """Weakest first: a coefficient takes its weakest link's level."""
    UNDETERMINED = "undetermined"               # the theory leaves it open (`sde.Undetermined`)
    CONFORMANCE_FAILED = "conformance-failed"   # an executed conformance check misses beyond its calibrated band
    STATED = "stated"                           # rests on named `Stated` assumptions or unresolved issues
    MODULE_CHECKED = "module-checked"           # stated, each premise's region inside its acceptable one (`checked`)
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
class Part:
    """What one part of a coefficient's status rests on (`Verification.value`, `Verification.exists`)."""
    uncredited: tuple[str, ...] = ()    # the claims read without Lean credit; "<kind> rules": a kind declaring none
    stated: tuple[str, ...] = ()        # the `Stated` assumptions it rests on, by name
    issues: tuple[str, ...] = ()        # the derivation's unresolved issues (`Derivation.unresolved`)

    @property
    def level(self) -> Level:
        return Level.STATED if self.stated or self.issues else Level.DERIVED if self.uncredited else Level.PROVED


@dataclass(frozen=True)
class ModuleCheck:
    """A check of one `Stated` premise on the user's module, scoped to its axis, window and regime. With a ``region`` it
    is a confidence region for the premise's effect, covering it with probability >= 1 - ``level``; without one it is
    calibrated only against departures from the nominal value (consistent, with its ``power`` against ``departure``)
    and never awards (`checked`)."""
    assumption: str                         # the `Stated` premise's name
    check: str                              # the validate function or test that produced it
    axis: str
    window: tuple[float, ...]               # the sizes or ratios measured
    regime: str                             # e.g. "init", "first step"
    acceptable: tuple[float, float]         # the premise effect's acceptable interval, fixed before the run
    level: float                            # its error rate: its share of the family level
    region: tuple[float, float] | None = None
    power: float | None = None              # the chance it sees ``departure``
    departure: float | None = None
    why: str = ""

    def __post_init__(self) -> None:
        spans = (self.acceptable, *(() if self.region is None else (self.region,)))
        if not (0 < self.level < 1 and self.window and all(len(span) == 2 and span[0] <= span[1] for span in spans)
                and (self.power is None) == (self.departure is None)
                and (self.power is None or 0 <= self.power <= 1)):
            raise ValueError(f"{self.assumption} ({self.check}): a level in (0, 1), a nonempty window, ordered "
                             "(lo, hi) intervals and a power in [0, 1] with its departure, got "
                             f"{self.level}, {self.window}, {self.acceptable}, {self.region}, {self.power}, "
                             f"{self.departure}")

    @property
    def inside(self) -> Passed:
        """Whether its region lies wholly inside its acceptable interval (a departure-only check has none)."""
        return (self.region is not None and self.acceptable[0] <= self.region[0]
                and self.region[1] <= self.acceptable[1])

    def __str__(self) -> str:
        scope = (f"`{self.assumption}` by {self.check} along {self.axis} over "
                 f"[{', '.join(f'{x:g}' for x in self.window)}], {self.regime}")
        if self.region is None:
            power = "" if self.power is None else f", power {self.power:.2f} against {self.departure:g}"
            found = f"consistent (no region{power})"
        else:
            found = (f"region [{self.region[0]:+.3g}, {self.region[1]:+.3g}] "
                     f"{'inside' if self.inside else 'not inside'} [{self.acceptable[0]:+.3g}, "
                     f"{self.acceptable[1]:+.3g}] at level {self.level:.3g}")
        return f"{scope}: {found}" + (f": {self.why}" if self.why else "")


@dataclass(frozen=True)
class Verification:
    level: Level                        # the weaker part's, unless a miss fails it or the theory leaves it open
    value: Part = Part()                # what its value reads given the derivation
    exists: Part = Part()               # that the derivation exists and evaluates: shared by every coefficient
    misses: tuple[str, ...] = ()        # the executed conformance misses it fails (`failed`)
    conformance: tuple[tuple[str, Outcome, str], ...] = ()     # (axis, outcome, why) on a measured model (`conformed`)
    checked: tuple[ModuleCheck, ...] = ()   # the checks of the premises it states, scoped (`checked`)

    @property
    def uncredited(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.exists.uncredited, *self.value.uncredited)))

    @property
    def stated(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.exists.stated, *self.value.stated)))

    @property
    def issues(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.exists.issues, *self.value.issues)))


@dataclass(frozen=True)
class Reads:
    """What one rendered coefficient's value reads beyond the derivation's existence (`parameterization._rendered`)."""
    solve: bool = True                  # the LP's solution (a `ParamResult`'s scales; `Gauge.reads_solve`)
    rendering: bool = True              # a rendering computation (the optimizer calculus, the schedule)
    stated: tuple[Stated, ...] = ()     # the assumptions only its rendering states


PART_LEVELS = (Level.STATED, Level.DERIVED, Level.PROVED)     # a `Part`'s, weakest first


def weakest(*levels: Level) -> Level:
    return min(levels, key=list(Level).index)


def credited(claim: str) -> bool:
    return BRIDGES.get(claim) in CREDITED


def charged(d, rules: Mapping) -> tuple:
    """Every assumption ``d`` and its rendering state: the derivation's, every parameter's (`Derivation.param_stated`)
    and every rendered rule's (`Rule.assumes`)."""
    return tuple(dict.fromkeys((*d.stated, *(s for found in d.param_stated.values() for s in found),
                                *(s for rule in rules.values() for s in rule.assumes))))


def _uncredited(claims) -> tuple[str, ...]:
    return tuple(sorted(c for c in claims if not credited(c)))


def exists(d) -> Part:
    """The part every coefficient of ``d`` shares: every link of the solve."""
    from .primitives import of
    graph = d.source if d.source is not None else d.graph
    return Part((*_uncredited(d.claims_read), *sorted({f"{op.kind} rules" for op in graph.ops if not of(op).claims})),
                tuple(dict.fromkeys(s.name for s in charged(d, {}))), tuple(str(issue) for issue in d.unresolved))


def verified(d) -> Verification:
    """A coefficient of derivation ``d`` whose value is the solve's alone (a derived factor, `Derivation.factors`)."""
    shared = exists(d)
    return Verification(shared.level, shared, shared)


def _value(shared: Part, reads: Reads, rendering: tuple[str, ...]) -> Part:
    """A coefficient's value part: ``shared``'s links where it reads the solve, the ``rendering``'s uncredited claims
    where it reads the solve or a rendering computation, and its rendering's own assumptions."""
    solve = shared if reads.solve else Part()
    claims = rendering if reads.solve or reads.rendering else ()
    return Part(tuple(dict.fromkeys((*solve.uncredited, *claims))),
                tuple(dict.fromkeys((*solve.stated, *(s.name for s in reads.stated)))), solve.issues)


def statuses(d, rules: Mapping, rendered: Iterable[str],
             reads: Mapping[str, Mapping[str, Reads]]) -> dict[str, dict[str, Verification]]:
    """By rule (a parameter's) and coefficient with a value, its `Verification`; ``rendered``: the claims
    `parameterize` read; ``reads``: by rule and coefficient, what its value reads."""
    from .parameterization import COEFFICIENTS     # cycle: parameterization imports this module
    from .sde import Undetermined
    shared, rendering = exists(d), _uncredited(rendered)
    found = {}
    for name, rule in rules.items():
        found[name] = {}
        for c in COEFFICIENTS:
            if (v := getattr(rule, c)) is not None:
                value = _value(shared, reads[name][c], rendering)
                level = Level.UNDETERMINED if isinstance(v, Undetermined) else weakest(shared.level, value.level)
                found[name][c] = Verification(level, value, shared)
    return found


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


def awarded(v: Verification) -> Passed:
    """Whether ``v``'s recorded checks earn `Level.MODULE_CHECKED` (`checked`): every claim it reads credited, no
    unresolved issue, each assumption it states with a region check, and every region check inside its acceptable
    interval."""
    regions = [c for c in v.checked if c.region is not None]
    return (not v.uncredited and not v.issues and bool(v.stated) and all(c.inside for c in regions)
            and all(any(c.assumption == name for c in regions) for name in v.stated))


def family(rules: Mapping) -> float:
    """The levels of the distinct region checks ``rules`` record, summed: a false award's bound (`checked`)."""
    return math.fsum(c.level for c in dict.fromkeys(c for rule in rules.values() for v in rule.verification.values()
                                                    for c in v.checked if c.region is not None))


def checked(rules: Mapping, checks: Iterable[ModuleCheck], alpha: float) -> dict:
    """``rules`` with each `Level.STATED` coefficient carrying the ``checks`` of the assumptions it states
    (`Verification.checked`), lifted to `Level.MODULE_CHECKED` where they earn it (`awarded`); a departure-only check
    is recorded as consistent and never awards. Never derived or proved: the level only lifts stated.

    Guarantee: if each region covers its premise's true effect with probability >= 1 - level_i, all the regions of
    this call cover theirs simultaneously with probability >= 1 - sum level_i (union bound, no independence assumed),
    so a false award (an awarded coefficient with some premise effect outside its acceptable interval) has probability
    <= sum level_i <= ``alpha``. It holds only within each check's axis, window and regime: nothing bridges a finite
    window to an asymptotic exponent, so the level is scoped to the windows. ValueError where the region checks' levels
    sum above ``alpha``, or ``rules`` were checked already (a second family would escape the bound)."""
    checks = tuple(checks)
    spent = math.fsum(c.level for c in checks if c.region is not None)
    if not 0 < alpha < 1:
        raise ValueError(f"family level {alpha}: not in (0, 1)")
    if spent > alpha:
        raise ValueError(f"the region checks' levels sum to {spent:.6g}, over the family level {alpha:.6g} by "
                         f"{spent - alpha:.3g}")
    if any(v.checked for rule in rules.values() for v in rule.verification.values()):
        raise ValueError("rules already checked: a second family of checks would escape the union bound")
    out = {}
    for name, rule in rules.items():
        found = {c: replace(v, checked=tuple(k for k in checks if k.assumption in v.stated))
                 if v.level is Level.STATED else v for c, v in rule.verification.items()}
        out[name] = replace(rule, verification={c: replace(v, level=Level.MODULE_CHECKED)
                                                if v.level is Level.STATED and awarded(v) else v
                                                for c, v in found.items()})
    return out


def _follows_one(given: Verification, rendered: Verification) -> Passed:
    """`follows` for one coefficient."""
    added = given.misses[len(rendered.misses):]
    level = (Level.CONFORMANCE_FAILED if added and rendered.level is not Level.UNDETERMINED
             else Level.MODULE_CHECKED if rendered.level is Level.STATED and awarded(given) else rendered.level)
    return (given.misses[:len(rendered.misses)] == rendered.misses
            and replace(given, level=rendered.level, misses=rendered.misses, conformance=rendered.conformance,
                        checked=rendered.checked) == rendered
            and given.level is level and {c.assumption for c in given.checked} <= set(given.stated))


def follows(given: Mapping[str, Verification] | None, rendered: Mapping[str, Verification]) -> Passed:
    """Whether ``given`` is ``rendered``, or it with executed misses, conformance or module checks applied (`failed`,
    `conformed`, `checked`): never a stronger level than those earn."""
    return (given is not None and given.keys() == rendered.keys()
            and all(_follows_one(given[c], rendered[c]) for c in given))


def uncredited_counts(rules: Mapping) -> Counter:
    """By uncredited claim, how many of ``rules``' coefficients read it."""
    return Counter(claim for rule in rules.values() for v in rule.verification.values() for claim in v.uncredited)


def counts(rules: Mapping) -> str:
    """The coefficients per level, strongest first."""
    found = Counter(v.level for rule in rules.values() for v in rule.verification.values())
    return ", ".join(f"{found[level]} {level.value}" for level in reversed(Level))


def parts(rules: Mapping) -> str:
    """The coefficients' value parts per level, strongest first, then the shared existence part's level and size."""
    found = Counter(v.value.level for rule in rules.values() for v in rule.verification.values())
    shared = dict.fromkeys(v.exists for rule in rules.values() for v in rule.verification.values())
    return (f"value given success: {', '.join(f'{found[level]} {level.value}' for level in reversed(PART_LEVELS))}; "
            "derivation exists: " + "; ".join(f"{p.level.value} ({len(p.stated)} assumptions, {len(p.uncredited)} "
                                              f"uncredited claims, {len(p.issues)} issues)" for p in shared))


def summary(rules: Mapping) -> str:
    """`counts`, then `parts`, then the parameters at each level (with the coefficients there, where not all of
    theirs), then the coefficients executed conformance did not pass, or passed only in part, on the model measured
    (`conformed`), then the module checks recorded, each with its scope (`checked`)."""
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
    found = dict.fromkeys(c for rule in rules.values() for v in rule.verification.values() for c in v.checked)
    scoped = [f"module checks (a false award has probability <= {family(rules):.3g}, within each check's axis, window "
              "and regime only):", *map(str, found)] if found else []
    return "\n".join([counts(rules), parts(rules),
                      *(f"{level.value}: {', '.join(at[level])}" for level in reversed(Level) if at[level]),
                      *(f"conformance {outcome}: {', '.join(cells)}" for outcome, cells in unverified.items()),
                      *scoped])
