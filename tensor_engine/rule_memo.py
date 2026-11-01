"""A memo of the change rules a sweep runs (`solve._delta_terms` on a `solve._EvalContext`), scoped to the outermost
`solve._derived_propagation` (`scope`: no op, claim or rule set changes inside). `recorded` also serves
`provenance.built_parts`; `once` other rule evaluations that read only their key."""
from __future__ import annotations

import contextlib
from contextvars import ContextVar
from dataclasses import dataclass

from .claims.core import claim_terms_used, claims_used, log_claim_reads
from .exponents import exact_key
from .rulelang import semantics
from .rules import CHANGE_CHANNELS

_MEMO: ContextVar[dict | None] = ContextVar("rule_memo", default=None)
_POOL: ContextVar[dict | None] = ContextVar("rule_memo_pool", default=None)
_ONCE: ContextVar[dict | None] = ContextVar("rule_memo_once", default=None)


@contextlib.contextmanager
def scope():
    """A memo for the evaluations inside, unless an enclosing scope has one."""
    if _MEMO.get() is not None:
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
           logs.branches)
    return _pooled(key, logs)


def param_key(p):
    return None if p is None else (exact_key(p.sigma), exact_key(p.mu), exact_key(p.grown))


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
        self.reads.append(("factor", (op,), exact_key(value)))
        return value

    def deviation(self, t, axis):
        value = self.ctx.deviation(t, axis)
        self.reads.append(("deviation", (t, axis), exact_key(value)))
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
class Logs:
    """The claim reads and rule branches a computation logged (`recorded`), replayed where it is skipped."""
    claims: tuple
    claim_terms: tuple
    branches: frozenset

    def replay(self) -> None:
        log_claim_reads(self.claims, self.claim_terms)
        semantics.record_taken(self.branches)


def recorded(compute):
    """``compute()`` and its `Logs`; its claim reads also reach the enclosing logs (its branches reach every
    recording)."""
    claims, claim_terms = [], []
    try:
        with claims_used() as claims, claim_terms_used() as claim_terms, semantics.record_branches() as branches:
            result = compute()
    finally:
        log_claim_reads(claims, claim_terms)
    return result, Logs(tuple(claims), tuple(claim_terms), frozenset(branches))


def once(key: tuple, kept, compute):
    """``compute()`` once per ``key`` within the scope (outside one: every time), its `Logs` replayed where it is
    skipped; ``kept``: the objects whose ids ``key`` holds, kept alive with the entry."""
    memo = _ONCE.get()
    if memo is None:
        return compute()
    if key in memo:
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
    emitted: tuple              # (channel, terms) pairs
    terms: tuple

    def holds(self, ctx) -> bool:
        """Whether ``ctx`` gives every read the recorded value."""
        try:
            return all(exact_key(getattr(ctx, name)(*args)) == value for name, args, value in self.reads)
        except KeyError:        # a multiplier ``ctx`` does not have (`factor`)
            return False

    def replay(self, ctx) -> dict:
        for name, args in self.effects:
            getattr(ctx, name)(*args)
        self.logs.replay()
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
    key = (op, id(ctx.assumptions), ctx.deviation_axis, exact_key(xs),
           tuple(exact_key(change[t][c]) for t in op.inputs for c in CHANGE_CHANNELS),
           param_key(live), param_key(frozen))
    entries = memo.setdefault(key, [])
    for entry in entries:
        if entry.holds(ctx):
            return entry.replay(ctx)
    view = _View(ctx)
    try:
        terms, logs = recorded(lambda: compute(op, xs, change, live, frozen, view))
    finally:
        ctx.channel = view.channel
        ctx.emitted = view.emitted
    if view.complete:
        entries.append(_Entry(ctx.assumptions, tuple(view.reads), tuple(view.effects), _pooled_logs(logs), view.channel,
                              _frozen(view.emitted), _frozen(terms)))
    return terms
