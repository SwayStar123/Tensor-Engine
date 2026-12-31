"""A memo of the change rules a sweep runs (`solve._delta_terms` on a `solve._EvalContext`), scoped to the outermost
`solve.derive_for`, `solve._derive` or `solve._derived_propagation` (`scope`: no op, claim or rule set changes
inside; the graph is refreshed before the scope reads it: `solve.unstepped_graph`). `delta_terms` and `typed_delta` serve the sweeps,
`recorded` also `provenance.built_parts`, `forward_terms` the forward rules, `once` other rule evaluations that read
only their key (and the graph and claims, which nothing changes inside a scope). Assumptions are keyed by
representation (`token`)."""
from __future__ import annotations

import contextlib
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, is_dataclass
from fractions import Fraction

from .claims.core import (attribution, captured_regimes, change_regimes_active, claim_reads, claims_computed,
                          claims_used, log_claim_reads, log_computed, log_regimes, reads_active, regimes_active,
                          requirement_read, shifting)
from .defn import memo as structural
from .exponents import _spend, _steps, exact_key, is_envelope, is_mono, maxes_hooked, unmetered
from .rulelang import semantics
from .rules import CHANGE_CHANNELS, operands

_MEMO: ContextVar[dict | None] = ContextVar("rule_memo", default=None)
_POOL: ContextVar[dict | None] = ContextVar("rule_memo_pool", default=None)
_ONCE: ContextVar[OnceMemo | None] = ContextVar("rule_memo_once", default=None)
# Keys before `_call`, `once` or `fixpoint`'s solves empty their memo: a memory bound only (an unsettled sweep keys anew
# each pass); `docs/research/engine_speed.md` P0.12 has the measured sizes and peak memory
MAX_KEYS = 1 << 16
# `_TOKENS` stays unbounded per scope (it holds the ids the keys rely on): 8 to 170 entries (deep, HDiT, MoE)
_TOKENS: ContextVar[tuple[dict, dict] | None] = ContextVar("rule_memo_tokens", default=None)


@contextlib.contextmanager
def scope(fresh: bool = False):
    """A memo for the evaluations inside, unless an enclosing scope has one (``fresh``: a new one regardless)."""
    if _MEMO.get() is not None and not fresh:
        yield
        return
    tokens = [(var, var.set(value)) for var, value in (
        (_MEMO, {}), (_POOL, {}), (_ONCE, OnceMemo()), (_TOKENS, ({}, {})))]
    try:
        with structural.scope():
            yield
    finally:
        for var, reset in reversed(tokens):
            var.reset(reset)


@contextlib.contextmanager
def suspended():
    """No memo for the evaluations inside (`solve._constant_growth`'s sweep at swept scales, which no other repeats)."""
    tokens = [(var, var.set(None)) for var in (_MEMO, _POOL, _ONCE, _TOKENS)]
    try:
        yield
    finally:
        for var, reset in reversed(tokens):
            var.reset(reset)


def _pooled(key, value):
    """The scope's one ``value`` for an exact ``key`` (thousands of entries repeat a few hundred logs and terms)."""
    pool = _POOL.get()
    return value if pool is None else pool.setdefault(key, value)


_ATOMS = (str, int, Fraction, type(None))       # (`Choice`, `Beta` are str; bool is int)


class _Unkeyable(TypeError):
    """A value `_exact` cannot key; the path to it is found only on the way out."""

    def __init__(self, value):
        self.value, self.current, self.path = value, value, []

    def within(self, container, items) -> _Unkeyable:
        """This error one level out, as a new one: ``items`` are ``container``'s (step, item) pairs, one failing."""
        error = _Unkeyable(self.value)
        # "[?]": a field read back as a new object (a property building it per access) is not found by identity
        error.path = [*self.path, next((step for step, item in items if item is self.current), "[?]")]
        error.current = container
        return error

    def __str__(self):
        field = "assumptions" + "".join(reversed(self.path))
        return (f"rule_memo: no exact key for {field}, a {type(self.value).__name__} ({self.value!r}): add its type to "
                "_ATOMS if it compares by value, or make it a frozen value dataclass")


def _exact(value):
    """``value`` as a key of its representation: `exact_key` on envelopes, tuples and frozen value dataclasses item by
    item, monomials and atoms (`_ATOMS`) by value, identity-compared objects (a graph's tensors) by identity; anything
    else raises, naming the field."""
    if is_envelope(value):
        return exact_key(value)
    if is_mono(value) or isinstance(value, _ATOMS):
        return type(value), value
    if isinstance(value, tuple):
        try:
            return tuple, tuple(map(_exact, value))
        except _Unkeyable as error:
            raise error.within(value, ((f"[{i}]", item) for i, item in enumerate(value))) from None
    if is_dataclass(value) and type(value).__eq__ is not object.__eq__:
        try:
            return type(value), tuple(_exact(getattr(value, f.name)) for f in fields(value))
        except _Unkeyable as error:
            raise error.within(value, ((f".{f.name}", getattr(value, f.name)) for f in fields(value))) from None
    if type(value).__eq__ is object.__eq__:
        return type(value), id(value), value
    raise _Unkeyable(value)


_memoized_state = None      # `provenance.memoized_state`, bound on first use (provenance imports this module)


def token(assumptions) -> tuple:
    """The object whose id stands for ``assumptions`` in memo keys: one per representation (`_exact`) and enclosing
    `provenance.memoized` state object, kept alive by the scope (outside one: one per call)."""
    global _memoized_state
    if _memoized_state is None:
        from .provenance import memoized_state as _memoized_state
    maps, state = _TOKENS.get(), _memoized_state()
    if maps is None:
        return state, assumptions
    by_id, by_value = maps
    found = by_id.get((id(assumptions), id(state)))
    if found is None:
        found = by_id[id(assumptions), id(state)] = assumptions, state, by_value.setdefault(
            (id(state), _exact(assumptions)), (state, assumptions))
    return found[2]


def _frozen(terms: dict) -> tuple:
    """``terms`` as a tuple, shared between equal ones (`exact_key`: equal envelopes can print differently)."""
    return _pooled(tuple((c, exact_key(v)) for c, v in terms.items()), tuple((c, tuple(v)) for c, v in terms.items()))


def _pooled_logs(logs: "Logs") -> "Logs":
    """``logs``, shared between equal ones (claims by identity, the readings' inputs by exact value)."""
    key = (tuple(map(id, logs.claims)),
           None if logs.reads is None else tuple((id(claim), tuple((name, exact_key(v)) for name, v in inputs))
                                                  for claim, inputs in logs.reads),
           logs.branches, logs.regimes, logs.steps, logs.computed)
    return _pooled(key, logs)


def param_key(p):
    return None if p is None else (exact_key(p.sigma), exact_key(p.mu), exact_key(p.grown))


def scales_key(scales: dict | None) -> tuple | None:
    """Parameter scales by name, exactly."""
    return None if scales is None else tuple((name, param_key(s)) for name, s in scales.items())


def _apply(ctx, channel, name, args):
    outer, ctx.channel = ctx.channel, channel
    try:
        getattr(ctx, name)(*args)
    finally:
        ctx.channel = outer


class _View:
    """The context a recorded rule call sees: records the values it reads (multipliers, copy deviations, saturations,
    soundness) and the effects it has (issues, regimes; in order); using anything else of the context makes the call
    unrecordable."""
    __slots__ = ("ctx", "assumptions", "deviation_axis", "tied", "channel", "emitted", "reads", "effects", "complete")
    consumer_domain = False     # a recorded forward is never a consumer re-read (`forward_terms`)

    def __init__(self, ctx):
        self.ctx = ctx
        self.assumptions = ctx.assumptions
        self.deviation_axis = ctx.deviation_axis
        self.tied = ctx.tied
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
        self.effects.append((self.channel, name, args))
        _apply(self.ctx, self.channel, name, args)

    def factor(self, op):
        return self._read("factor", op)

    def deviation(self, t, axis):
        return self._read("deviation", t, axis)

    def saturate(self, op, x, cap):
        return self._read("saturate", op, x, cap)

    def sound(self, x):
        return self._read("sound", x)

    def domain(self, op, xs, p, quantity, activations=None):
        # Even an unchecked probe must leave the obligation for a checked replay.
        start = _steps()
        self._effect("domain", op, list(xs), p, quantity, activations)
        if _steps() != start:    # its replay runs the check: Logs.steps would charge this search twice
            self.complete = False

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
    """The claim reads, rule branches and change regimes a computation logged (`recorded`), replayed where it is
    skipped."""
    claims: tuple
    reads: tuple | None     # the readings with their inputs, kept only inside a `claim_reads` block
    branches: frozenset
    regimes: tuple | None = None    # the regimes read, kept only inside a change `regimes_read`
    steps: int = 0      # the normal-form search steps the computation took, charged again on a replay
    computed: frozenset = frozenset()   # the claims it computed from (`claims_computed`): coef / value reads too

    def replayable(self) -> bool:
        """Whether a replay here logs all a recomputation would (inside `claim_reads`, it needs the readings; inside a
        change `regimes_read`, the regimes)."""
        return ((self.reads is not None or not reads_active())
                and (self.regimes is not None or not change_regimes_active()))

    def replay(self) -> None:
        if not self.replayable():
            raise RuntimeError("replaying a computation recorded outside `claim_reads` or a change `regimes_read` "
                               "inside one would drop its readings")
        log_claim_reads(self.claims, self.reads)
        log_computed(self.computed)
        log_regimes(self.regimes)
        semantics.record_taken(self.branches)
        _spend(self.steps)      # a replay charges a `search_budget` as the run did


def recorded(compute):
    """``compute()`` and its `Logs`; its claim reads also reach the enclosing logs (its branches reach every
    recording)."""
    claims, reads, regimes, computed, start = [], None, None, set(), _steps()
    try:
        with ExitStack() as stack:
            claims = stack.enter_context(claims_used())
            computed = stack.enter_context(claims_computed())
            reads = stack.enter_context(claim_reads()) if reads_active() else None
            regimes = stack.enter_context(captured_regimes()) if change_regimes_active() else None
            branches = stack.enter_context(semantics.record_branches())
            result = compute()
    finally:
        log_claim_reads(claims, reads)
        log_regimes(regimes)
    return result, Logs(tuple(claims), None if reads is None else tuple(reads),
                        frozenset(branches), None if regimes is None else tuple(regimes), _steps() - start,
                        frozenset(computed))


def _restart_at(bound: int, memo: dict, *pools: dict) -> None:
    """Empty ``memo`` and ``pools`` once ``memo`` holds ``bound`` keys (a replay equals a run, so a restart changes no
    result)."""
    if len(memo) >= bound:
        memo.clear()
        for pool in pools:
            pool.clear()


def must_run() -> bool:
    """Whether a call must run, not replay: a replay would skip the backward regimes read (by gradient index), the
    shift of the readings, or an attribution's tags and reported maxes (`claims.attainment.Symbolic`)."""
    return regimes_active() or shifting() or attribution() is not None or maxes_hooked()


@dataclass
class OnceMemo:
    """A memo of computations and their replayable logs, bounded by `MAX_KEYS`."""

    entries: dict = field(default_factory=dict)
    hits: int = 0
    calls: int = 0

    def call(self, key: tuple, kept, compute, *, remaining_steps: int | None = None):
        self.calls += 1
        if must_run():
            return compute()
        _restart_at(MAX_KEYS, self.entries)
        entry = self.entries.get(key)
        if entry is not None:
            value, logs, _ = entry
            if logs.replayable() and (remaining_steps is None or logs.steps <= remaining_steps):
                logs.replay()
                self.hits += 1
                return value
        value, logs = recorded(compute)
        self.entries[key] = value, logs, kept
        return value


@contextlib.contextmanager
def discarding(when):
    """The `once` entries stored inside the block, dropped on its exit where ``when()`` holds (a reading taken under a
    deferred refusal, `onset`, which a later call must not replay)."""
    memo = _ONCE.get()
    before = set() if memo is None else set(memo.entries)
    try:
        yield
    finally:
        if memo is not None and when():
            for key in set(memo.entries) - before:
                del memo.entries[key]


def once(key: tuple, kept, compute):
    """``compute()`` once per ``key`` within the scope (outside one: every time), its `Logs` replayed where it is
    skipped; ``kept``: the objects whose ids ``key`` holds, kept alive with the entry. May read the graph and claims."""
    memo = _ONCE.get()
    return compute() if memo is None else memo.call(key, kept, compute)


@dataclass(frozen=True)
class _Entry:
    token: object               # the assumptions' `token`, kept alive: its id is in the key
    reads: tuple
    effects: tuple
    logs: Logs
    channel: object
    emitted: tuple | None       # (channel, terms) pairs; None for a call that does not set them (`forward_terms`)
    terms: tuple

    def holds(self, ctx) -> bool:
        """Whether ``ctx`` gives every read the recorded value."""
        try:
            with unmetered():       # a hit charges its recorded `Logs.steps`, as the computation did
                return all(exact_key(getattr(ctx, name)(*args)) == value for name, args, value in self.reads)
        except KeyError:        # a multiplier ``ctx`` does not have (`factor`)
            return False

    def replay(self, ctx) -> tuple:
        """Replay the effects on ``ctx``; the recorded (frozen) terms."""
        for channel, name, args in self.effects:
            _apply(ctx, channel, name, args)
        self.logs.replay()
        ctx.channel = self.channel
        if self.emitted is not None:
            ctx.emitted = {c: list(terms) for c, terms in self.emitted}
        return self.terms


def _call(key: tuple, held, ctx, compute, freeze, emitting: bool):
    """(True, the frozen terms of a recorded call to which ``ctx`` gives the same reads, its effects replayed), else
    (False, ``compute(view)``), recorded if it read nothing else of the context. ``held``: the assumptions' `token` the
    key holds by id; ``emitting``: the call sets the context's emitted terms (a delta rule's)."""
    memo = _MEMO.get()
    _restart_at(MAX_KEYS, memo, _POOL.get())      # a sweep that does not settle keys every pass anew
    entries = memo.setdefault(key, [])
    for entry in entries:
        if entry.logs.replayable() and entry.holds(ctx):
            return True, entry.replay(ctx)
    view = _View(ctx)
    try:
        terms, logs = recorded(lambda: compute(view))
    finally:
        ctx.channel = view.channel
        if emitting:
            ctx.emitted = view.emitted
    if view.complete:
        entries.append(_Entry(held, tuple(view.reads), tuple(view.effects), _pooled_logs(logs),
                              view.channel, _frozen(view.emitted) if emitting else None, freeze(terms)))
    return False, terms


def delta_terms(compute, op, xs: list, change: dict, live, frozen, ctx) -> dict:
    """``compute(op, xs, change, live, frozen, ctx)`` (`solve._delta_terms` on an evaluation context), replayed with
    its effects (issues, claim reads, rule branches taken, the context's channel and emitted terms) where recorded."""
    memo = _MEMO.get()
    if memo is None or must_run():
        return compute(op, xs, change, live, frozen, ctx)
    # the rule's arguments; what else it reads of ``ctx`` is checked per entry (`_Entry.holds`)
    held = token(ctx.assumptions)
    key = _delta_key(op, held, ctx, xs, change, live, frozen)
    hit, terms = _call(key, held, ctx, lambda view: compute(op, xs, change, live, frozen, view), _frozen, True)
    return {c: list(by) for c, by in terms} if hit else terms


def _delta_key(op, held, ctx, xs: list, change: dict, live, frozen) -> tuple:
    return (op, id(held), ctx.deviation_axis, ctx.tied, exact_key(xs),
            tuple(exact_key(change[t][c]) for t in operands(op) for c in CHANGE_CHANNELS), param_key(live),
            param_key(frozen))


def typed_delta(typed, op, xs: list, change: dict, live, frozen, ctx, zero_inits: tuple):
    """`delta_terms` for ``typed`` (`bound_types.typed_run` of `solve._delta_terms` on a scratch context); with the
    graph, ``zero_inits`` (the parameters zero at init) fixes the `attainment.Unattained` its tags read."""
    memo = _MEMO.get()
    if memo is None or must_run():
        return typed(ctx)
    held = token(ctx.assumptions)
    key = ("typed", zero_inits, requirement_read()) + _delta_key(op, held, ctx, xs, change, live, frozen)
    hit, found = _call(key, held, ctx, typed, _frozen_typed, False)
    if not hit or found is None:
        return found
    kind, parts, tagged = found
    return kind(*({c: list(by) for c, by in part} for part in parts), tagged)


def _frozen_typed(found):
    """A `bound_types.Typed` as its type, its frozen term dicts (`_frozen`) and its flag."""
    return None if found is None else (type(found), tuple(map(_frozen, found[:3])), found.tagged)


def forward_terms(compute, op, xs: list, p, ctx) -> list:
    """``compute(op, xs, p, ctx)`` (`rules.forward` on an evaluation context), replayed with its effects where recorded
    (it reads the context's channel and leaves it as it found it)."""
    memo = _MEMO.get()
    if memo is None or must_run() or getattr(ctx, "consumer_domain", False):
        return compute(op, xs, p, ctx)
    held = token(ctx.assumptions)
    key = ("forward", op, id(held), ctx.channel, ctx.deviation_axis, ctx.tied, exact_key(xs), param_key(p))
    hit, terms = _call(key, held, ctx, lambda view: compute(op, xs, p, view),
                       lambda found: _pooled(("forward", exact_key(found)), tuple(found)), False)
    return list(terms) if hit else terms
