"""Evaluation of the rule language (the Python side of `Rules/Lang.lean`'s `eval`), generic over `Mono`, the solver's
`Affine` and `Envelope` exponents: each rule expression compiles once to a closure of the environment (`evaluate`).
Claims and vocabulary entries are read by name at call time (what tests patch)."""
from __future__ import annotations

import contextlib
import functools
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable

from .. import claims as claims_package
from .. import rules
from ..claims.core import effect_regimes, gradient_of, held_readings, log_held, read_under, requiring
from ..assumptions import GradientScale
from ..errors import DerivationError, TermCount
from ..exponents import ONE
from . import (walk, Absent, Acting, And, Attr, Case, Cat, Change, Claim, Cond, DeviatingAlong, Deviation, Do, Each,
               EffectiveCount, Else, Emit, Expr, Fail, FixedSums, Flag, If, Input, Item, Le, Let, MaxOf, Need, Not,
               OnCopies, OnTestedInput, Or, PropagationGain, Prune, Ref, Regime, Require, RuleSet, Saturate, Scale, Str,
               StrIn, Sub, Sum, SumGains, Term, Times, Under, Unit, UpdateGains, Var)
from .vocabulary import FLAGS, ITEMS, STRS, VARS, attr, current_item, fixes_sums, slot_index

_recording: list[set] = []


@contextlib.contextmanager
def record_branches():
    """Collect the branch arms taken by the rule sets evaluated inside: (rule set, direction, id of the `If` or `Case`,
    arm), an arm being "true" / "false" or the values a `Case`'s alternative lists (labelled by `lean.arms`)."""
    taken: set = set()
    _recording.append(taken)
    try:
        yield taken
    finally:
        _recording.pop()


def record_taken(taken) -> None:
    """Record arms taken elsewhere (a recorded rule call's, `rule_memo`) in every active `record_branches`."""
    for found in _recording:
        found |= taken


@dataclass(slots=True)
class _Env:
    rule_set: RuleSet | None
    direction: str
    op: Any
    xs: list
    dxs: list
    g: Any
    p: Any
    ctx: Any
    assumptions: Callable       # read only by the rules that need them (as is the factor)
    factor: Callable
    bound: dict = field(default_factory=dict)
    held: dict = field(default_factory=dict)        # the regimes and claims each bound value read (`Let`)
    item: int | None = None     # the input an `Each` is at

    @property
    def a(self):
        return self.assumptions()


Run = Callable[[_Env], Any]      # a compiled expression (its terms), condition (whether it holds) or string


def evaluate(node: Expr, env) -> list:
    """The terms of ``node`` (their max is its value)."""
    return _compiled(node)(env)


@functools.lru_cache(maxsize=1 << 12)      # bounded: some rules are built per scope (`defn.rules.ProductRules`)
def _compiled(node: Expr | Cond) -> Run:
    """``node``'s evaluator (a condition's: whether it holds), compiled once per root."""
    return _condition(node) if isinstance(node, Cond) else _evaluator(node)


def _evaluator(node: Expr) -> Run:
    """The closure of the environment computing ``node``'s terms: its type's (`_EVALUATORS`) over its parts'."""
    try:
        build = _EVALUATORS[type(node)]
    except KeyError:
        raise TypeError(node) from None
    return build(node)


def _record(node, env, arm: str) -> None:
    if env.rule_set is not None:
        for found in _recording:
            found.add((env.rule_set.name, env.direction, id(node), arm))


def _one(terms: list, what: str):
    if len(terms) != 1:
        raise TermCount(f"{what}: expected one term, got {len(terms)}")
    return terms[0]


def _opt(terms: list, what: str):
    return None if not terms else _one(terms, what)


def _terms(value) -> list:
    return [] if value is None else [value]


def _str(s) -> Run:
    """A string term's value: a `Str` read from `STRS`, a literal passed through."""
    if isinstance(s, Str):
        name = s.name
        return lambda env: STRS[name](env)
    return lambda env: s


def _combinations(args: list[tuple[str, list]]) -> list[dict]:
    out = [{}]
    for name, terms in args:
        if terms:
            out = [{**combo, name: t} for combo in out for t in terms]
    return out


def _arguments(args: tuple[tuple[str, Expr], ...]) -> tuple[tuple[str, Run], ...]:
    return tuple((name, _evaluator(e)) for name, e in args)


def _claim_combinations(name: str, args: tuple[tuple[str, Run], ...], env) -> tuple:
    """The claim ``name`` and every combination of its arguments' terms."""
    c = getattr(claims_package, name)
    found = [(arg, run(env)) for arg, run in args]
    for arg, terms in found:
        if len(terms) > 1 and any(coef < 0 for term in c.terms for read, coef in term if read == arg):   # not a read
            raise TermCount(f"claim {name}: argument {arg} has {len(terms)} terms and a negative coefficient")
    return c, _combinations(found)


def _eval_Claim(node) -> Run:
    name, args, present = node.name, _arguments(node.args), node.present

    def run(env) -> list:
        c, combos = _claim_combinations(name, args, env)
        out = []
        for combo in combos:
            out += rules._present(c, **combo) if present else c.exponent(**combo)
        return out
    return run


def _components(e: Expr) -> Run:
    """An `Acting`'s components in ``e``'s term order: (part index, its terms) of a `Cat`, (claim-term index, its
    term if present) of a present `Claim`."""
    if isinstance(e, Cat):
        parts = tuple(map(_evaluator, e.parts))
        return lambda env: [(i, part(env)) for i, part in enumerate(parts)]
    name, args = e.name, _arguments(e.args)
    return lambda env: _claim_components(*_claim_combinations(name, args, env))


def _claim_components(c, combos: list[dict]) -> list[tuple[int, list]]:
    if c.counts:
        raise ValueError(f"claim {c.name}: an Acting reads each term as a single-term claim, which would drop its "
                         "crossovers (it declares counts)")
    return [(i, rules._present_terms(c, (i,), **combo)) for combo in combos for i in range(len(c.terms))]


def _effect(run: Run) -> Run:
    """An effect's closure (emitted terms, requirements, regime reads): it runs whatever the enclosing terms become, so
    the regimes its readings read pass every hold (`claims.core.effect_regimes`)."""
    def effect(env) -> list:
        with effect_regimes():
            return run(env)
    return effect


def _eval_Acting(node) -> Run:
    components, init, grown, decorrelates = _components(node.e), node.init, node.grown, node.decorrelates

    def run(env) -> list:
        to_init, to_grown = rules.acting_routes(env.ctx.channel, decorrelates)
        out = []
        for i, terms in components(env):
            out += rules.route(env.ctx, terms, to_init if i in init else to_grown if i in grown else None)
        return out
    return _effect(run)


def _axis(env, attr: str) -> str:
    """The name of the dim the op records in attribute ``attr`` (a copy axis)."""
    return env.op.attrs[attr].name


def _copy_deviation(env, input: int, attr: str) -> list | None:
    """`Context.deviation` of input ``input`` along the axis recorded in ``attr`` (None: off that copy flow)."""
    axis = _axis(env, attr)
    return env.ctx.deviation(env.op.inputs[input], axis)


def _condition(cond: Cond) -> Run:
    try:
        build = _CONDITIONS[type(cond)]
    except KeyError:
        raise TypeError(cond) from None
    return build(cond)


def _deviating_along(cond) -> Run:
    axis = cond.axis
    return lambda env: env.ctx.deviation_axis == _axis(env, axis)


def _on_copies(cond) -> Run:
    input, axis = cond.input, cond.axis
    return lambda env: _copy_deviation(env, input, axis) is not None


def _fixed_sums(cond) -> Run:
    input, axis = cond.input, cond.axis
    return lambda env: fixes_sums(env.op, input, axis)


def _absent(cond) -> Run:
    e = _evaluator(cond.e)
    return lambda env: not e(env)


def _flag(cond) -> Run:
    name = cond.name
    return lambda env: FLAGS[name](env)


def _str_in(cond) -> Run:
    s, values = _str(cond.s), cond.values
    return lambda env: s(env) in values


def _le(cond) -> Run:
    a, b = _evaluator(cond.a), _evaluator(cond.b)
    return lambda env: _one(a(env), "le").le(_one(b(env), "le"))


def _not(cond) -> Run:
    c = _condition(cond.c)
    return lambda env: not c(env)


def _and(cond) -> Run:
    a, b = _condition(cond.a), _condition(cond.b)
    return lambda env: a(env) and b(env)


def _or(cond) -> Run:
    a, b = _condition(cond.a), _condition(cond.b)
    return lambda env: a(env) or b(env)


_CONDITIONS = {
    DeviatingAlong: _deviating_along,
    OnCopies: _on_copies,
    FixedSums: _fixed_sums,
    Absent: _absent,
    Flag: _flag,
    StrIn: _str_in,
    Le: _le,
    Not: _not,
    And: _and,
    Or: _or,
}


def _eval_Input(node) -> Run:
    index = node.index
    return lambda env: [env.xs[index]]


def _eval_Change(node) -> Run:
    index = node.index
    return lambda env: _terms(env.dxs[index])


def _eval_Var(node) -> Run:
    name = node.name
    return lambda env: _terms(VARS[name](env))


def _eval_Item(node) -> Run:
    what, slot = node.what, node.slot

    def run(env) -> list:
        index = current_item(env) if slot is None else slot_index(env.op, slot)
        return [] if index is None else _terms(ITEMS[what](env, index))
    return run


def _items(first: int, env):
    """The inputs from ``first`` on, ``env.item`` set to each in turn."""
    outer = env.item
    try:
        for index in range(first, len(env.op.inputs)):
            env.item = index
            yield index
    finally:
        env.item = outer


def _eval_Each(node) -> Run:
    body, first = _evaluator(node.body), node.first
    return lambda env: [t for _ in _items(first, env) for t in body(env)]


def _eval_Attr(node) -> Run:
    name = node.name
    return lambda env: _terms(attr(env, name))


def _eval_Unit(node) -> Run:
    return lambda env: [ONE]


def _used(run: Run) -> Run:
    """``run``, the regimes and claims its readings read logged only if its terms are present: a part of an absent
    sum or difference reads nothing the result rests on."""
    def used(env) -> list:
        with held_readings() as held:
            out = run(env)
        if out:
            log_held(held)
        return out
    return used


def _eval_Sum(node) -> Run:
    first, *rest = map(_evaluator, node.parts)

    def run(env) -> list:
        out = first(env)
        for part in rest:
            parts = part(env)
            out = [t + u for t in out for u in parts]
        return out
    return _used(run)


def _eval_Sub(node) -> Run:
    a, b = _evaluator(node.a), _evaluator(node.b)

    def run(env) -> list:
        found = a(env)
        subtrahend = _one(b(env), "subtrahend")
        return [t - subtrahend for t in found]
    return _used(run)


def _eval_Scale(node) -> Run:
    e, claim, name, term = _evaluator(node.e), node.claim, node.name, node.term
    return lambda env: _scaled(e(env), getattr(claims_package, claim), name, term)


@rules.constant_read
def _scaled(terms: list, claim, name: str, term: int | None) -> list:
    k = claim.value(name) if term is None else claim.coef(term, name)
    if k < 0 and len(terms) > 1:
        raise TermCount(f"a negative scale of {len(terms)} terms")
    return [t * k for t in terms]


def _positive(by, k):
    """``k``, the value of the `Str` ``by`` a `Times` multiplies by, which must be a positive fraction."""
    if not isinstance(k, Fraction) or k <= 0:
        raise ValueError(f"Times by {by.name} = {k!r}: a positive fraction")
    return k


def _eval_Times(node) -> Run:
    e, by, value = _evaluator(node.e), node.by, _str(node.by)

    def run(env) -> list:
        k = _positive(by, value(env))
        return [t * k for t in e(env)]
    return run


def _eval_Cat(node) -> Run:
    parts = tuple(map(_evaluator, node.parts))
    return lambda env: [t for part in parts for t in part(env)]


def _max(terms: list):
    """The max of the terms (None for none): the scale's own `max`, as a hand-written rule took it."""
    return functools.reduce(lambda a, b: a.max(b), terms) if terms else None


def _eval_MaxOf(node) -> Run:
    e = _evaluator(node.e)
    return lambda env: _terms(_max(e(env)))


def _eval_Prune(node) -> Run:
    e = _evaluator(node.e)
    return lambda env: rules._prune(e(env))


def _eval_EffectiveCount(node) -> Run:
    size, how = _evaluator(node.size), _str(node.how)
    return lambda env: [rules._effective_count(_one(size(env), "effective count size"), how(env))]


def _eval_Saturate(node) -> Run:
    a, b = _evaluator(node.a), _evaluator(node.b)

    def run(env) -> list:
        x = _one(a(env), "saturate")
        cap = _one(b(env), "saturate")
        return [env.ctx.saturate(env.op, x, cap)]
    return run


def _eval_Else(node) -> Run:
    a, b = _evaluator(node.a), _evaluator(node.b)
    return lambda env: a(env) or b(env)


def _term(terms: list, index: int, count: int | None):
    """Term ``index`` of ``terms``, which must have ``count`` terms (None: at least index + 1)."""
    if len(terms) <= index or (count is not None and len(terms) != count):
        raise TermCount(f"term {index} of {len(terms)} (expected {count})")
    return terms[index]


def _eval_Term(node) -> Run:
    e, index, count = _evaluator(node.e), node.index, node.count
    return lambda env: [_term(e(env), index, count)]


def _eval_If(node) -> Run:
    cond, then, orelse = _condition(node.cond), _evaluator(node.then), _evaluator(node.orelse)

    def run(env) -> list:
        taken = cond(env)
        _record(node, env, "true" if taken else "false")
        return then(env) if taken else orelse(env)
    return run


def _arm(cases: tuple, value, env) -> int:
    """The first of a `Case`'s alternatives listing ``value``."""
    arm = next((i for i, (values, _) in enumerate(cases) if value in values), None)
    if arm is None:
        raise DerivationError(f"{env.op.kind} {env.op.output.name}: no rule for {value!r}")
    return arm


def _eval_Case(node) -> Run:
    s, arms = _str(node.s), node.arms()
    cases = tuple((values, _evaluator(e)) for values, e in node.cases)

    def run(env) -> list:
        arm = _arm(cases, s(env), env)
        _record(node, env, arms[arm])
        return cases[arm][1](env)
    return run


def _eval_Need(node) -> Run:
    e, what = _evaluator(node.e), node.what

    def run(env) -> list:
        terms = e(env)
        if not terms:
            raise KeyError(what)
        return terms
    return run


def _eval_Let(node) -> Run:
    """The body with the name bound; the regimes and claims the value read are logged where a `Ref` uses it."""
    name, value, body = node.name, _evaluator(node.value), _evaluator(node.body)

    def run(env) -> list:
        outer, outer_held = env.bound, env.held
        with held_readings() as held:
            bound = value(env)
        env.bound, env.held = {**outer, name: bound}, {**outer_held, name: held}
        try:
            return body(env)
        finally:
            env.bound, env.held = outer, outer_held
    return run


def _eval_Ref(node) -> Run:
    name = node.name

    def run(env) -> list:
        log_held(env.held.get(name, (None, None)))
        return env.bound[name]
    return run


def _require(node, env, e: Run, bound: Run) -> list:
    """``ctx.require_le(term, bound, why)`` for every term of the `Require` ``node`` (``e``, ``bound``: its compiled
    parts)."""
    with requiring():
        terms = e(env)
    if terms:
        why = node.why.format(kind=env.op.kind, name=env.op.output.name)
        bounded = _one(bound(env), "requirement bound")
        for t in terms:
            env.ctx.require_le(t, bounded, why)
    return []


def _eval_Require(node) -> Run:
    e, bound = _evaluator(node.e), _evaluator(node.bound)
    return _effect(lambda env: _require(node, env, e, bound))


class _InputNames:
    """``{inputs[i]}`` of a `Fail` message: the name of input i, read only if the message names it."""

    def __init__(self, op):
        self.op = op

    def __getitem__(self, index: int) -> str:
        return self.op.inputs[index].name


def _fail(what: str, args: tuple[tuple[str, Run], ...], env) -> list:
    named = {name: _one(run(env), f"fail argument {name}") for name, run in args}
    raise DerivationError(what.format(kind=env.op.kind, name=env.op.output.name, inputs=_InputNames(env.op), **named))


def _eval_Fail(node) -> Run:
    what, args = node.what, _arguments(node.args)
    return lambda env: _fail(what, args, env)


def _eval_Deviation(node) -> Run:
    input, axis, otherwise = node.input, node.axis, _evaluator(node.otherwise)

    def run(env) -> list:
        seen = _copy_deviation(env, input, axis)       # []: exact copies
        return otherwise(env) if seen is None else seen
    return run


def _regime_input(node: Regime, op) -> int | None:
    """The input a `Regime` reads (None: the parameter, or the op has no input of that name)."""
    return slot_index(op, node.input_index) if isinstance(node.input_index, str) else node.input_index


def _regime_operands(node: Regime, index: int | None, env) -> list:
    """The operand a `Regime` reads: its input's scale, or its parameter's random part (none without an init,
    accumulated value or live update to constrain)."""
    if node.input_index is None:
        if env.p is None:
            raise DerivationError(f"{env.op.kind} op {env.op.output.name!r} declares its parameter as a regime read, "
                                  "but has none")
        operand = env.p.grown if env.p.sigma is None else env.p.sigma
        return [] if operand is None and env.p.mu is None else [operand]
    if index is None or not 0 <= index < len(env.xs):
        raise DerivationError(f"{env.op.kind} op {env.op.output.name!r} declares the regime read of its input "
                              f"{node.input_index!r}, but has none")
    return [env.xs[index]]


def _eval_Regime(node) -> Run:
    gain = _evaluator(node.gain)

    def run(env) -> list:
        value = _one(gain(env), "regime gain")
        index = _regime_input(node, env.op)
        for operand in _regime_operands(node, index, env):
            rules._regime(env.ctx, env.op, operand, index, node.what, node.saturates, value)
        return []
    return _effect(run)


def _eval_Emit(node) -> Run:
    channel, e = node.channel, _evaluator(node.e)

    def run(env) -> list:
        for t in e(env):
            env.ctx.emit(rules.Channel(channel), t)
        return []
    return _effect(run)


def _eval_Do(node) -> Run:
    effect, then = _evaluator(node.effect), _evaluator(node.then)

    def run(env) -> list:
        effect(env)
        return then(env)
    return run


@contextlib.contextmanager
def unrecorded():
    """Evaluation of what Lean does not read (`walk(lean=True)`): its branches are not the model's."""
    saved = _recording[:]
    _recording.clear()
    try:
        yield
    finally:
        _recording[:] = saved


def _eval_Under(node) -> Run:
    e, stated, init_only = _evaluator(node.e), node.stated, node.init_only
    over = None if node.over is None else _evaluator(node.over)

    def run(env) -> list:
        if init_only and env.a.gradient_scale == GradientScale.TRAINING:
            return e(env)
        count = None
        if over is not None:
            with unrecorded():
                count = _one(over(env), "summed count")
        read_under(*stated, over=count)
        return e(env)
    return run


def _update_gains_args(node) -> Run:
    fan_in, fan_out, how = _evaluator(node.fan_in), _evaluator(node.fan_out), _str(node.how)
    positions, rank = _evaluator(node.positions), _evaluator(node.rank)
    return lambda env: (_one(fan_in(env), "fan_in"), _one(fan_out(env), "fan_out"), how(env),
                        _one(positions(env), "positions"), _opt(rank(env), "rank"))


def _eval_UpdateGains(node) -> Run:
    args, part = _update_gains_args(node), node.part
    return lambda env: rules.update_gains(*args(env), part)


def _tied(env) -> bool:
    """Whether the context is a copy run's on a tied axis."""
    return env.ctx is not None and env.ctx.channel == rules.Channel.DEVIATION and env.ctx.tied   # set on copy runs only


def _eval_OnTestedInput(node) -> Run:
    routed = None if node.routed is None else _condition(node.routed)
    if node.fan_in is not None:
        e, fan_in = _evaluator(node.e), _evaluator(node.fan_in)
        positions = None if node.positions is None else _evaluator(node.positions)

        def tested(env) -> list:
            tied = _tied(env)
            with unrecorded():
                count = _one(fan_in(env), "fan_in")
                over = ONE if positions is None else _one(positions(env), "positions")
            on_routed = routed is not None and routed(env)
            read_under(*rules.tested_use_stated(rules.param_structure(env.op, env.a), over, count, on_routed, tied))
            return e(env)
        return tested
    args, part = _update_gains_args(node.e), node.e.part

    def run(env) -> list:
        tied = _tied(env)
        fan_in, fan_out, how, positions, rank = args(env)
        on_routed = routed is not None and routed(env)
        read_under(*rules.tested_use_stated(how, positions, fan_in, on_routed, tied))
        return rules.update_gains(fan_in, fan_out, how, positions, rank, part)
    return run


def _eval_SumGains(node) -> Run:
    size, how = _evaluator(node.size), _str(node.how)
    return lambda env: rules.sum_gains(_one(size(env), "size"), how(env))


def _eval_PropagationGain(node) -> Run:
    fan_in, fan_out, share, part = _evaluator(node.fan_in), _evaluator(node.fan_out), _evaluator(node.share), node.part
    return lambda env: [rules.propagation_gain(_one(fan_in(env), "fan_in"), _one(fan_out(env), "fan_out"),
                                               _opt(share(env), "share"), part)]


_EVALUATORS = {
    Input: _eval_Input,
    Change: _eval_Change,
    Var: _eval_Var,
    Item: _eval_Item,
    Each: _eval_Each,
    Attr: _eval_Attr,
    Unit: _eval_Unit,
    Sum: _eval_Sum,
    Sub: _eval_Sub,
    Scale: _eval_Scale,
    Times: _eval_Times,
    Cat: _eval_Cat,
    MaxOf: _eval_MaxOf,
    Prune: _eval_Prune,
    EffectiveCount: _eval_EffectiveCount,
    Saturate: _eval_Saturate,
    Else: _eval_Else,
    Claim: _eval_Claim,
    Term: _eval_Term,
    If: _eval_If,
    Case: _eval_Case,
    Need: _eval_Need,
    Let: _eval_Let,
    Ref: _eval_Ref,
    Require: _eval_Require,
    Fail: _eval_Fail,
    Deviation: _eval_Deviation,
    Regime: _eval_Regime,
    Emit: _eval_Emit,
    Acting: _eval_Acting,
    Do: _eval_Do,
    Under: _eval_Under,
    OnTestedInput: _eval_OnTestedInput,
    UpdateGains: _eval_UpdateGains,
    SumGains: _eval_SumGains,
    PropagationGain: _eval_PropagationGain,
}


# ----- the four rules (`Primitive.forward` / `delta` / `backward` / `param_activation`) ----------------------------

def _op_env(op, xs=()):
    return _Env(None, "", op, list(xs), [], None, None, None, lambda: None, lambda: None)


def quantity(e: Expr, op, xs=()):
    """The one term of an expression of the op alone (its sizes and attributes, and its inputs' scales ``xs`` where
    given), outside any rule."""
    return _one(evaluate(e, _op_env(op, xs)), "quantity")


def condition(c: Cond, op) -> bool:
    """Whether a condition of the op alone holds, outside any rule."""
    return _compiled(c)(_op_env(op))


class _Recorder:
    """A context that only records the regime reads of a rule's effects (its other effects are discarded)."""

    def __init__(self):
        self.reads: list = []

    @property
    def assumptions(self):
        raise ValueError("a Regime declaration cannot depend on the assumptions")

    @property
    def channel(self):
        raise ValueError("a Regime declaration cannot depend on the channel")

    def regime(self, input_index, what, saturates, gain):
        self.reads.append((input_index, what, saturates, gain))

    def require_le(self, *_):
        pass

    def emit(self, *_):
        pass

    def factor(self, op):
        return ONE


def _effects(node):
    """The effects a rule evaluates before its value: those of its chain of `Do`s, in order."""
    while isinstance(node, Do):
        yield node.effect
        node = node.then


@functools.cache
def _regime_effects(rs: RuleSet) -> tuple:
    """The effects of ``rs.forward`` that hold its `Regime` reads (none if it has none)."""
    effects = tuple(_effects(rs.forward))
    held = {id(n) for effect in effects for n in walk(effect) if isinstance(n, Regime)}
    if any(isinstance(n, Regime) and id(n) not in held for n in walk(rs.forward)):
        raise ValueError(f"{rs.name}: a Regime outside the effects of its forward's chain of `Do`s")
    return effects if held else ()


def regime_reads(rs: RuleSet, op) -> tuple:
    """The operand reads (`RegimeRead`) ``op``'s forward rule declares, by evaluating its effects on unit scales with a
    recording context (the declared reads depend on the op alone, so the values, which may read the assumptions, are not
    evaluated)."""
    from ..primitives.base import RegimeRead
    effects = _regime_effects(rs)
    if not effects:
        return ()
    recorder = _Recorder()
    p = None if op.param is None else rules.ParamScales(ONE, ONE, ONE)
    env = _Env(rs, "forward", op, [ONE] * len(op.inputs), [], None, p, recorder, lambda: recorder.assumptions,
               lambda: recorder.factor(op))
    for effect in effects:
        evaluate(effect, env)
    marked = [(n, (_regime_input(n, op), n.what)) for n in walk(rs.forward) if isinstance(n, Regime)]
    divisors = {key for n, key in marked if n.divisor}
    desiderata = {key for n, key in marked if n.desideratum}
    return tuple(RegimeRead(*read, divisor=read[:2] in divisors, desideratum=read[:2] in desiderata)
                 for read in recorder.reads)


def forward(rs: RuleSet, op, xs: list, p, ctx) -> list:
    env = _Env(rs, "forward", op, xs, [], None, p, ctx, lambda: ctx.assumptions, lambda: ctx.factor(op))
    return evaluate(rs.forward, env)


def delta(rs: RuleSet, op, xs: list, dxs: list, p, ctx) -> list:
    env = _Env(rs, "delta", op, xs, dxs, None, p, ctx, lambda: ctx.assumptions, lambda: ctx.factor(op))
    return evaluate(rs.delta, env)


def backward(rs: RuleSet, op, xs: list, g, p, factor, a) -> list:
    env = _Env(rs, "backward", op, xs, [], g, p, None, lambda: a, lambda: factor)
    each = isinstance(rs.backward, Each)
    out = []
    for i in _items(0, env) if each else range(len(rs.backward)):
        with gradient_of(i):        # the readings of input i's gradient
            out.append(_max(evaluate(rs.backward.body if each else rs.backward[i], env)))
    return out


def param_activation(rs: RuleSet, op, xs: list, a, factor=ONE):
    if rs.param_activation is None:
        raise AssertionError(f"{op.kind} has no parameter")
    env = _Env(rs, "param_activation", op, xs, [], None, None, None, lambda: a, lambda: factor)
    return _one(evaluate(rs.param_activation, env), "param_activation")
