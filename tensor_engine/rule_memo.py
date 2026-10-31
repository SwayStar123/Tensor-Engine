"""A memo of the change rules an evaluation runs (`solve._delta_terms` on a `solve._EvalContext`): its sweeps (every
stream and copy-deviation round, every built-part re-sweep of `provenance`) call them again on the same inputs.

Scoped to the outermost `solve._derived_propagation` (`scope`), inside which no op, claim or rule set changes. A call is
replayed only when its key (op, assumptions, copy axis, inputs' scales and changes, parameter scales) and everything else
it read of the context (multipliers, copy deviations) are the same: an entry keeps its op and assumptions alive, so
their ids key it."""
from __future__ import annotations

import contextlib
from contextvars import ContextVar
from dataclasses import dataclass

from .claims.core import claim_terms_used, claims_used, log_claim_reads
from .exponents import Envelope
from .rulelang import semantics
from .rules import CHANGE_CHANNELS

_MEMO: ContextVar[dict | None] = ContextVar("rule_memo", default=None)


@contextlib.contextmanager
def scope():
    """A memo for the evaluations inside, unless an enclosing scope has one."""
    if _MEMO.get() is not None:
        yield
        return
    token = _MEMO.set({})
    try:
        yield
    finally:
        _MEMO.reset(token)


def _exact(v):
    """``v`` as a key of its representation (`Envelope` equality is semantic: equal envelopes can print differently)."""
    if isinstance(v, list):
        return tuple(map(_exact, v))
    return (Envelope, v.groups) if isinstance(v, Envelope) else v


def _frozen(terms: dict) -> tuple:
    return tuple((c, tuple(v)) for c, v in terms.items())


def _param(p):
    return None if p is None else (_exact(p.sigma), _exact(p.mu), _exact(p.grown))


class _View:
    """The context a recorded rule call sees: records the multipliers and copy deviations it reads and the issues it
    raises (in order); reading anything else of the context makes the call unrecordable."""
    __slots__ = ("ctx", "assumptions", "deviation_axis", "channel", "emitted", "reads", "effects", "complete")

    def __init__(self, ctx):
        self.ctx = ctx
        self.assumptions = ctx.assumptions
        self.deviation_axis = ctx.deviation_axis
        self.channel = ctx.channel
        self.emitted = None             # set by the rule's caller (`solve._delta_terms`)
        self.reads: list = []
        self.effects: list = []
        self.complete = True

    def factor(self, op):
        value = self.ctx.factor(op)
        self.reads.append(("factor", (op,), _exact(value)))
        return value

    def deviation(self, t, axis):
        value = self.ctx.deviation(t, axis)
        self.reads.append(("deviation", (t, axis), _exact(value)))
        return value

    def require_le(self, expr, bound, why: str) -> None:
        self.effects.append(("require_le", (expr, bound, why)))
        self.ctx.require_le(expr, bound, why)

    def issue(self, message: str) -> None:
        self.effects.append(("issue", (message,)))
        self.ctx.issue(message)

    def emit(self, channel, term) -> None:
        self.emitted[channel].append(term)

    # pure on an evaluation context, as are `regime` and `sound`
    def saturate(self, op, x, cap):
        return self.ctx.saturate(op, x, cap)

    def regime(self, input_index, what, saturates, gain) -> None:
        self.ctx.regime(input_index, what, saturates, gain)

    def sound(self, x):
        return self.ctx.sound(x)

    def __getattr__(self, name):
        self.complete = False
        return getattr(self.ctx, name)


@dataclass(frozen=True)
class _Entry:
    op: object                  # kept alive with the assumptions: their ids are in the key
    assumptions: object
    reads: tuple
    effects: tuple
    claims: tuple
    claim_terms: tuple
    branches: frozenset
    channel: object
    emitted: tuple              # (channel, terms) pairs
    terms: tuple

    def holds(self, ctx) -> bool:
        """Whether ``ctx`` gives every read the recorded value."""
        try:
            return all(_exact(getattr(ctx, name)(*args)) == value for name, args, value in self.reads)
        except KeyError:        # a multiplier ``ctx`` does not have (`factor`)
            return False

    def replay(self, ctx) -> dict:
        for name, args in self.effects:
            getattr(ctx, name)(*args)
        log_claim_reads(self.claims, self.claim_terms)
        semantics.record_taken(self.branches)
        ctx.channel = self.channel
        ctx.emitted = {c: list(terms) for c, terms in self.emitted}
        return {c: list(terms) for c, terms in self.terms}


def delta_terms(compute, op, xs: list, change: dict, live, frozen, ctx) -> dict:
    """``compute(op, xs, change, live, frozen, ctx)`` (`solve._delta_terms` on an evaluation context), replayed with
    its effects (issues, claim reads, rule branches taken, the context's channel and emitted terms) where recorded."""
    memo = _MEMO.get()
    if memo is None:
        return compute(op, xs, change, live, frozen, ctx)
    # the rule's arguments; what else it reads of ``ctx`` is checked per entry (`_Entry.holds`)
    key = (id(op), id(ctx.assumptions), ctx.deviation_axis, _exact(xs),
           tuple(_exact(change[t][c]) for t in op.inputs for c in CHANGE_CHANNELS), _param(live), _param(frozen))
    entries = memo.setdefault(key, [])
    for entry in entries:
        if entry.holds(ctx):
            return entry.replay(ctx)
    view = _View(ctx)
    claims, claim_terms = [], []
    try:
        with claims_used() as claims, claim_terms_used() as claim_terms, semantics.record_branches() as branches:
            terms = compute(op, xs, change, live, frozen, view)
    finally:
        log_claim_reads(claims, claim_terms)        # the enclosing logs' (the branches reach every recording)
        ctx.channel = view.channel
        ctx.emitted = view.emitted
    if view.complete:
        entries.append(_Entry(op, ctx.assumptions, tuple(view.reads), tuple(view.effects), tuple(claims),
                              tuple(claim_terms), frozenset(branches), view.channel,
                              _frozen(view.emitted), _frozen(terms)))
    return terms
