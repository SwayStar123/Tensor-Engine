"""A memo of the change rules a sweep runs (`solve._delta_terms` on a `solve._EvalContext`), scoped to the outermost
`solve._derived_propagation` (`scope`: no op, claim or rule set changes inside). `recorded` also serves
`provenance.built_parts`; `forward_terms` the forward rules; `once` other rule evaluations that read only their key."""
from __future__ import annotations

import contextlib
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import dataclass

from .claims.core import (claim_reads, claim_terms_used, claims_used, log_claim_reads, reads_active, regimes_active,
                          shifting)
from .exponents import exact_key
from .rulelang import semantics
from .rules import CHANGE_CHANNELS

_MEMO: ContextVar[dict | None] = ContextVar("rule_memo", default=None)
_POOL: ContextVar[dict | None] = ContextVar("rule_memo_pool", default=None)
_ONCE: ContextVar[dict | None] = ContextVar("rule_memo_once", default=None)


@contextlib.contextmanager
def scope(fresh: bool = False):
    """A memo for the evaluations inside, unless an enclosing scope has one (``fresh``: a new one regardless)."""
    if _MEMO.get() is not None and not fresh:
        yield
        return
    token, pool_token, once_token = _MEMO.set({}), _POOL.set({}), _ONCE.set({})
    try:
        yield
    finally:
        _ONCE.reset(once_token)
        _POOL.reset(pool_token)
        _MEMO.reset(token)


def _pooled(key, value):
    """The scope's one ``value`` for an exact ``key`` (thousands of entries repeat a few hundred logs and terms)."""
    pool = _POOL.get()
    return value if pool is None else pool.setdefault(key, value)


def _frozen(terms: dict) -> tuple:
    """``terms`` as a tuple, shared between equal ones (`exact_key`: equal envelopes can print differently)."""
    return _pooled(tuple((c, exact_key(v)) for c, v in terms.items()), tuple((c, tuple(v)) for c, v in terms.items()))


def _pooled_logs(logs: "Logs") -> "Logs":
    """``logs``, shared between equal ones (claims by identity, the terms read by exact value)."""
    key = (tuple(map(id, logs.claims)),
           tuple((name, tuple((index, exact_key(out)) for index, out in read)) for name, read in logs.claim_terms),
           None if logs.reads is None else tuple((id(claim), tuple((name, exact_key(v)) for name, v in inputs))
                                                  for claim, inputs in logs.reads),
           logs.branches)
    return _pooled(key, logs)


def param_key(p):
    return None if p is None else (exact_key(p.sigma), exact_key(p.mu), exact_key(p.grown))


class _View:
    """The context a recorded rule call sees: records the values it reads (multipliers, copy deviations, saturations,
    soundness) and the effects it has (issues, regimes; in order); using anything else of the context makes the call
    unrecordable."""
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

    def _read(self, name, *args):
        value = getattr(self.ctx, name)(*args)
        self.reads.append((name, args, exact_key(value)))
        return value

    def _effect(self, name, *args) -> None:
        self.effects.append((name, args))
        getattr(self.ctx, name)(*args)

    def factor(self, op):
        return self._read("factor", op)

    def deviation(self, t, axis):
        return self._read("deviation", t, axis)

    def saturate(self, op, x, cap):
        return self._read("saturate", op, x, cap)

    def sound(self, x):
        return self._read("sound", x)

    def require_le(self, expr, bound, why: str) -> None:
        self._effect("require_le", expr, bound, why)

    def issue(self, message: str) -> None:
        self._effect("issue", message)

    def regime(self, input_index, what, saturates, gain) -> None:
        self._effect("regime", input_index, what, saturates, gain)

    def emit(self, channel, term) -> None:
        if self.emitted is None:        # outside a delta rule's own terms (`forward_terms`): not recordable
            self.complete = False
            self.ctx.emit(channel, term)
        else:
            self.emitted[channel].append(term)

    def __getattr__(self, name):
        self.complete = False
        return getattr(self.ctx, name)


@dataclass(frozen=True)
class Logs:
    """The claim reads and rule branches a computation logged (`recorded`), replayed where it is skipped."""
    claims: tuple
    claim_terms: tuple
    reads: tuple | None     # the readings with their inputs, kept only inside a `claim_reads` block
    branches: frozenset

    def replayable(self) -> bool:
        """Whether a replay here logs all a recomputation would (inside `claim_reads`, it needs the readings)."""
        return self.reads is not None or not reads_active()

    def replay(self) -> None:
        if not self.replayable():
            raise RuntimeError("replaying a computation recorded outside `claim_reads` inside one would drop its readings")
        log_claim_reads(self.claims, self.claim_terms, self.reads)
        semantics.record_taken(self.branches)


def recorded(compute):
    """``compute()`` and its `Logs`; its claim reads also reach the enclosing logs (its branches reach every
    recording)."""
    claims, claim_terms, reads = [], [], None
    try:
        with ExitStack() as stack:
            claims = stack.enter_context(claims_used())
            claim_terms = stack.enter_context(claim_terms_used())
            reads = stack.enter_context(claim_reads()) if reads_active() else None
            branches = stack.enter_context(semantics.record_branches())
            result = compute()
    finally:
        log_claim_reads(claims, claim_terms, reads)
    return result, Logs(tuple(claims), tuple(claim_terms), None if reads is None else tuple(reads),
                        frozenset(branches))


def once(key: tuple, kept, compute):
    """``compute()`` once per ``key`` within the scope (outside one: every time), its `Logs` replayed where it is
    skipped; ``kept``: the objects whose ids ``key`` holds, kept alive with the entry."""
    memo = _ONCE.get()
    if memo is None or regimes_active() or shifting():    # (a replay would skip the regimes or shift the call reads)
        return compute()
    if key in memo and memo[key][1].replayable():
        value, logs, _ = memo[key]
        logs.replay()
        return value
    value, logs = recorded(compute)
    memo[key] = value, logs, kept
    return value


@dataclass(frozen=True)
class _Entry:
    assumptions: object         # kept alive: its id is in the key
    reads: tuple
    effects: tuple
    logs: Logs
    channel: object
    emitted: tuple | None       # (channel, terms) pairs; None for a call that does not set them (`forward_terms`)
    terms: tuple

    def holds(self, ctx) -> bool:
        """Whether ``ctx`` gives every read the recorded value."""
        try:
            return all(exact_key(getattr(ctx, name)(*args)) == value for name, args, value in self.reads)
        except KeyError:        # a multiplier ``ctx`` does not have (`factor`)
            return False

    def replay(self, ctx) -> tuple:
        """Replay the effects on ``ctx``; the recorded (frozen) terms."""
        for name, args in self.effects:
            getattr(ctx, name)(*args)
        self.logs.replay()
        ctx.channel = self.channel
        if self.emitted is not None:
            ctx.emitted = {c: list(terms) for c, terms in self.emitted}
        return self.terms


def _call(key: tuple, ctx, compute, freeze, emitting: bool):
    """(the frozen terms of a recorded call to which ``ctx`` gives the same reads, its effects replayed, None), else
    (None, ``compute(view)``), recorded if it read nothing else of the context. ``emitting``: the call sets the
    context's emitted terms (a delta rule's)."""
    entries = _MEMO.get().setdefault(key, [])
    for entry in entries:
        if entry.logs.replayable() and entry.holds(ctx):
            return entry.replay(ctx), None
    view = _View(ctx)
    try:
        terms, logs = recorded(lambda: compute(view))
    finally:
        ctx.channel = view.channel
        if emitting:
            ctx.emitted = view.emitted
    if view.complete:
        entries.append(_Entry(ctx.assumptions, tuple(view.reads), tuple(view.effects), _pooled_logs(logs), view.channel,
                              _frozen(view.emitted) if emitting else None, freeze(terms)))
    return None, terms


def delta_terms(compute, op, xs: list, change: dict, live, frozen, ctx) -> dict:
    """``compute(op, xs, change, live, frozen, ctx)`` (`solve._delta_terms` on an evaluation context), replayed with
    its effects (issues, claim reads, rule branches taken, the context's channel and emitted terms) where recorded."""
    memo = _MEMO.get()
    if memo is None or regimes_active() or shifting():    # (a replay would skip the regimes, `regimes_read`, or shift)
        return compute(op, xs, change, live, frozen, ctx)
    # the rule's arguments; what else it reads of ``ctx`` is checked per entry (`_Entry.holds`)
    key = (op, id(ctx.assumptions), ctx.deviation_axis, exact_key(xs),
           tuple(exact_key(change[t][c]) for t in op.inputs for c in CHANGE_CHANNELS),
           param_key(live), param_key(frozen))
    replayed, terms = _call(key, ctx, lambda view: compute(op, xs, change, live, frozen, view), _frozen, True)
    return terms if replayed is None else {c: list(by) for c, by in replayed}


def forward_terms(compute, op, xs: list, p, ctx) -> list:
    """``compute(op, xs, p, ctx)`` (`rules.forward` on an evaluation context), replayed with its effects where recorded
    (it reads the context's channel and leaves it as it found it)."""
    memo = _MEMO.get()
    if memo is None or regimes_active() or shifting():    # (a replay would skip the regimes or shift the rule reads)
        return compute(op, xs, p, ctx)
    key = ("forward", op, id(ctx.assumptions), ctx.channel, ctx.deviation_axis, exact_key(xs), param_key(p))
    replayed, terms = _call(key, ctx, lambda view: compute(op, xs, p, view),
                            lambda found: _pooled(("forward", exact_key(found)), tuple(found)), False)
    return terms if replayed is None else list(replayed)
