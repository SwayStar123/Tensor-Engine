"""Graph decisions of stated premises. A `Stated` premise whose truth is a fact of the traced graph registers a decider
(`decides`), the premise's own definition evaluated on the derivation: per site (an op, by output name, or a
parameter) it rules the premise held, refuted, or says nothing. `apply` acts on every ruling alike: held is recorded
derived and no longer stated at the site; refuted withholds the coefficients resting on it there, the premise named
(`solve.refute_premise`); a site without a ruling keeps the premise stated. A rule with a branch that does not need
the premise asks the same graph fact before the solve and takes that branch, so its decider never sees it refuted."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

from .assumptions import Decided, Decision, NotDerived, Stated
from .errors import EngineBug


@dataclass(frozen=True)
class Ruling:
    """A premise decided at ``site``: ``holds`` (derived) or refuted, with why; ``ray``: the ray a refutation is
    witnessed on (None: everywhere)."""
    site: str
    holds: bool
    reason: str
    ray: str | None = None


# premise (or family) name -> (decider, reads the optimizer, the premise where every reading rests on it unstated)
DECIDERS: dict[str, tuple[Callable, bool, Stated | None]] = {}


def decides(premise: Stated, *, optimizer: bool = False, implicit: bool = False):
    """Register ``decider(d, statement) -> Iterable[Ruling]`` for ``premise`` (``decider(d, statement, optimizer)``
    for a premise on the optimizer's step, decided once the transforms' premises are stated). ``implicit``: the
    engine's readings rest on it where it is not stated too, so it is decided on every derivation."""
    def register(decider):
        if premise.name in DECIDERS:
            raise EngineBug(f"{premise.name}: two graph deciders")
        DECIDERS[premise.name] = (decider, optimizer, premise if implicit else None)
        return decider
    return register


def _statements(d, name: str) -> list[Stated]:
    found = [s for s in d.stated if name in (s.name, s.family)]
    for items in d.param_stated.values():
        found += [s for s in items if name in (s.name, s.family)]
    return list(dict.fromkeys(found))


def apply(d, optimizer=None) -> None:
    """Decide each registered premise ``d`` states (`decides`): those on the graph alone without ``optimizer``, those
    on the optimizer's step with it."""
    from .solve import decide, refute_premise, withhold     # cycle: solve applies this module
    refuted, held, refused = set(), set(), set()
    for name, (decider, transform, implicit) in DECIDERS.items():
        if transform != (optimizer is not None):
            continue
        for statement in _statements(d, name) or [s for s in (implicit,) if s is not None]:
            rulings: Iterable[Ruling] = decider(d, statement, optimizer) if transform else decider(d, statement)
            for ruling in rulings:
                if (ruling.site, statement.name) in refuted | held | refused | d.refuted_premises:
                    continue        # ruled under a same-name statement, or withheld by an earlier call
                if ruling.holds:
                    decide(d, statement, Decision.DERIVED, f"{ruling.site}: {ruling.reason}")
                    held.add((ruling.site, statement.name))
                    continue
                # an optimizer premise's site is a parameter, which may share its output's name
                tensor = None if transform else d.graph.tensors.get(ruling.site)
                if tensor is not None and tensor.producer is not None:
                    decided, refusal = refute_premise(tensor.producer, d, statement, (ruling.reason, ruling.ray))
                else:
                    where = f" on ray {ruling.ray}" if ruling.ray else ""
                    reason = f"{ruling.site}: {ruling.reason}{where}"
                    decided = Decided(statement.name, Decision.FAILED, reason, ruling.ray)
                    refusal = NotDerived(f"{reason} (refuted premise: {statement.name})", (ruling.site,))
                decide(d, decided, decided.outcome, decided.reason)
                d.issues.append(refusal)
                # a transform's premise is refused at its parameter alone: `withhold` would drop it from every one
                (refused if transform else refuted).add((ruling.site, statement.name))
    if held | refused:
        discharge(d, held | refused)
    if refuted:
        withhold(d, refuted)


def discharge(d, held: set[tuple[str, str]]) -> None:
    """Drop each premise decided at a site there: from the parameters it is decided at, from a statement's ``at``,
    and the statement itself once it is left at no site and no parameter."""
    d.param_stated = {p: tuple(s for s in items if (p, s.name) not in held) for p, items in d.param_stated.items()}
    kept = {s.name for items in d.param_stated.values() for s in items}
    names = {name for _, name in held}

    def remaining(s: Stated) -> Stated | None:
        if s.name not in names:
            return s
        at = tuple(site for site in s.at if (site, s.name) not in held)
        if s.at and at:
            return replace(s, at=at)
        return None if s.at or s.name not in kept else s
    d.stated = tuple(r for s in d.stated if (r := remaining(s)) is not None)
    d.op_stated = {use: tuple(s for s in items if (use, s.name) not in held) for use, items in d.op_stated.items()}
