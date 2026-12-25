"""Graph decisions of stated premises. A `Stated` premise whose truth is a fact of the traced graph registers a decider
(`decides`), the premise's own definition evaluated on the derivation: per site (an op, by output name, or a
parameter) it rules the premise refuted or says nothing. `apply` withholds the coefficients resting on a refuted one
there, the premise named (`solve.refute_premise`); a site without a ruling keeps the premise stated. These deciders
are not in the verified core, so they only refute: a premise is discharged as derived by a core decision alone. A rule
with a branch that does not need the premise asks the same graph fact before the solve and takes that branch, so its
decider never sees it refuted."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .assumptions import Decided, Decision, NotDerived, Stated
from .errors import EngineBug


@dataclass(frozen=True)
class Ruling:
    """A premise refuted at ``site`` (an op's output, or a parameter where ``parameter``), with why; ``ray``: the ray
    it is witnessed on (None: everywhere)."""
    site: str
    reason: str
    ray: str | None = None
    parameter: bool = False


# premise (or family) name -> (decider, reads the optimizer, the premise where every reading rests on it unstated)
DECIDERS: dict[str, tuple[Callable, bool, Stated | None]] = {}


def decides(premise: Stated, *, optimizer: bool = False, implicit: bool = False):
    """Register ``decider(d, statement) -> list[Ruling]`` for ``premise`` (``decider(d, statement, optimizer)``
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
    refuted = set()
    for name, (decider, transform, implicit) in DECIDERS.items():
        if transform != (optimizer is not None):
            continue
        for statement in _statements(d, name) or [s for s in (implicit,) if s is not None]:
            for ruling in decider(d, statement, optimizer) if transform else decider(d, statement):
                if (ruling.site, statement.name) in refuted | d.refuted_premises:
                    continue        # ruled under a same-name statement, or withheld by an earlier call
                tensor = None if ruling.parameter else d.graph.tensors.get(ruling.site)
                if tensor is not None and tensor.producer is not None:
                    decided, refusal = refute_premise(tensor.producer, d, statement, (ruling.reason, ruling.ray))
                else:
                    where = f" on ray {ruling.ray}" if ruling.ray else ""
                    reason = f"{ruling.site}: {ruling.reason}{where}"
                    decided = Decided(statement.name, Decision.FAILED, reason, ruling.ray)
                    refusal = NotDerived(f"{reason} (refuted premise: {statement.name})", (ruling.site,))
                if refusal in d.issues:
                    continue        # refused by an earlier call
                decide(d, decided, decided.outcome, decided.reason)
                d.issues.append(refusal)
                if not ruling.parameter:    # a parameter's refusal leaves the premise stated: nothing else rests on it
                    refuted.add((ruling.site, statement.name))
    if refuted:
        withhold(d, refuted)
