"""How each emitted coefficient is verified: its weakest link, in two parts.

`Verification.exists`, shared by every coefficient of a derivation: that the derivation exists and evaluates. It rests
on every claim the solve read (`Derivation.claims_read`), the rules of every op kind declaring no claim
(`Primitive.claims`), every assumption the derivation states (`stated`, `param_stated`, the pruning's `unstepped`), its
unresolved issues and decisions it did not derive (`open_decisions`), and all of these of every derivation its LP
reads (`Derivation.upstream`: pretraining). It is not narrowed.
`Verification.value`, per coefficient: what its rendered value reads given that. A coefficient reading the solve
(`Reads.solve`) takes every LP link but the premises test B releases from its form over the LP's variables
(`tagged_solve.released`, its note in `Part.narrowed`); every coefficient takes the claims the rendering read
(`parameterize`) where it reads the solve or a rendering computation (`Reads.rendering`), and the assumptions only its
rendering states.
A claim is credited when Lean proves what the engine computes from it (`claims.credit`: the `rule` and `executor`
bridges of `tools/formalization_map.py`); a claim without a credit record is not.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import Enum

from .assumptions import Decision, Stated
from .checks import Passed
from .claims.credit import BRIDGES

CREDITED = ("rule", "executor")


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
class Part:
    """What one part of a coefficient's status rests on (`Verification.value`, `Verification.exists`)."""
    uncredited: tuple[str, ...] = ()    # the claims read without Lean credit; "<kind> rules": a kind declaring none
    stated: tuple[str, ...] = ()        # the `Stated` assumptions it rests on, by name
    issues: tuple[str, ...] = ()        # the derivation's unresolved issues (`Derivation.unresolved`)
    narrowed: tuple[str, ...] = ()      # what test B released from the solve's links, or why nothing (`tagged_solve`)

    @property
    def level(self) -> Level:
        return Level.STATED if self.stated or self.issues else Level.DERIVED if self.uncredited else Level.PROVED


@dataclass(frozen=True)
class Verification:
    level: Level                        # the weaker part's, unless a miss fails it or the theory leaves it open
    value: Part = Part()                # what its value reads given the derivation
    exists: Part = Part()               # that the derivation exists and evaluates: shared by every coefficient
    misses: tuple[str, ...] = ()        # the executed conformance misses it fails (`failed`)
    conformance: tuple[tuple[str, Outcome, str], ...] = ()     # (axis, outcome, why) on a measured model (`conformed`)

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
    """What one rendered coefficient's value reads beyond the derivation's existence (`parameterization._rendered`).
    A scheduled 1 - beta clock reads its exposure over `Derivation.trained_uses`, which the solve's gradient-scale
    reading selects: it reads the solve."""
    solve: bool = True                  # the LP's solution (a `ParamResult`'s scales, its uses; `GaugeBinding.reads`)
    rendering: bool = True              # a rendering computation (the optimizer calculus, the schedule)
    stated: tuple[Stated, ...] = ()     # the assumptions only its rendering states
    # its value as a form over the LP's variables (each (variable, coefficient)), else why it has none
    form: tuple | str = "its rendering reads more than the LP solution (an evaluated scale or a schedule)"


PART_LEVELS = tuple(Level)[list(Level).index(Level.STATED):]     # a `Part`'s, weakest first


def weakest(*levels: Level) -> Level:
    return min(levels, key=list(Level).index)


def credited(claim: str) -> bool:
    return BRIDGES.get(claim) in CREDITED


def charged(d, rules: Mapping) -> tuple:
    """Every assumption ``d`` and its rendering state: the derivation's, every parameter's (`Derivation.param_stated`),
    the pruning's that shaped the solved graph (`Derivation.unstepped`), every derivation's its LP reads
    (`Derivation.upstream`) and every rendered rule's (`Rule.assumes`)."""
    return tuple(dict.fromkeys((*d.stated, *(s for found in d.param_stated.values() for s in found),
                                *(s for found in d.unstepped.values() for s in found),
                                *(s for sub in d.upstream for s in charged(sub, {})),
                                *(s for rule in rules.values() for s in rule.assumes))))


def open_decisions(decided) -> tuple[str, ...]:
    """The ``decided`` obligations (`Decided`) the engine did not derive, a bounded or failed one, as issues: each is
    unresolved, not a named assumption, so it keeps a part at most `STATED`."""
    return tuple(f"{o.name} {o.outcome.value}: {o.reason}" for o in decided if o.outcome is not Decision.DERIVED)


def _uncredited(claims) -> tuple[str, ...]:
    return tuple(sorted(c for c in claims if not credited(c)))


def exists(d) -> Part:
    """The part every coefficient of ``d`` shares: every link of the solve and of the derivations it reads."""
    from .primitives import of
    graph = d.source if d.source is not None else d.graph
    upstream = [exists(sub) for sub in d.upstream]
    claims = (*_uncredited(d.claims_read), *sorted({f"{op.kind} rules" for op in graph.ops if not of(op).claims}))
    return Part(tuple(dict.fromkeys((*claims, *(c for part in upstream for c in part.uncredited)))),
                tuple(dict.fromkeys(s.name for s in charged(d, {}))),
                tuple(dict.fromkeys((*map(str, d.unresolved), *open_decisions(d.decided),
                                     *(i for part in upstream for i in part.issues)))))


def verified(d) -> Verification:
    """A coefficient of derivation ``d`` whose value is the solve's alone (a derived factor, `Derivation.factors`)."""
    shared = exists(d)
    return Verification(shared.level, shared, shared)


def _value(d, shared: Part, reads: Reads, rendering: tuple[str, ...]) -> Part:
    """A coefficient's value part: ``shared``'s links where it reads the solve, but the premises test B releases from
    its form (`tagged_solve.released`), the ``rendering``'s uncredited claims where it reads the solve or a rendering
    computation, and its rendering's own assumptions."""
    from .tagged_solve import released     # cycle: tagged_solve imports solve, which imports this module's users
    solve = shared if reads.solve else Part()
    freed, note = frozenset(), ""
    if reads.solve and isinstance(reads.form, str):
        note = f"whole solve: {reads.form}"
    elif reads.solve:
        freed, note = released(d, reads.form)
    claims = rendering if reads.solve or reads.rendering else ()
    return Part(tuple(dict.fromkeys((*solve.uncredited, *claims))),
                tuple(dict.fromkeys((*(s for s in solve.stated if s not in freed), *(s.name for s in reads.stated)))),
                solve.issues, (note,) if note else ())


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
                value = _value(d, shared, reads[name][c], rendering)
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
    (`conformed`)."""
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
    return "\n".join([counts(rules), parts(rules),
                      *(f"{level.value}: {', '.join(at[level])}" for level in reversed(Level) if at[level]),
                      *(f"conformance {outcome}: {', '.join(cells)}" for outcome, cells in unverified.items())])
