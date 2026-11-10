"""Evaluation of the rule language (the Python side of `Rules/Lang.lean`'s `eval`), generic over `Mono`, the solver's
`Affine` and `Envelope` exponents. Claims are read by name at call time from the claims package (what tests patch)."""
from __future__ import annotations

import contextlib
import functools
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable

from .. import claims as claims_package
from .. import rules
from ..claims.core import (direction_active, effect_regimes, gradient_of, growing, held_regimes, log_regimes,
                           read_side, read_under, read_upper, reading_at, reading_without, unlogged, unmarked)
from ..errors import DerivationError, NoUpperReading
from ..exponents import ONE, Envelope, Mono, mono_max
from . import (walk, Absent, Acting, And, Attr, Case, Cat, Change, Claim, Cond, DeviatingAlong, Deviation, Do, Each,
               EffectiveCount, Else, Emit, Expr, Fail, FixedSums, Flag, If, Input, Item, Le, Let, MaxOf, Need, Not,
               OnCopies, OnTestedInput, Or, PropagationGain, Prune, Ref, Regime, Require, RuleSet, Saturate, Scale, Str,
               StrIn, Sub, Sum, SumGains, Term, Times, Under, Unit, UpdateGains, Var)
from .vocabulary import FLAGS, ITEMS, STRS, VARS, current_item, fixes_sums, slot_index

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


@dataclass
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
    held: dict = field(default_factory=dict)        # the regimes each bound value's reading read (`_eval_Let`)
    item: int | None = None     # the input an `Each` is at
    # the assumptions read without (`Assumptions.without`); none outside a rule (an op's quantities, its declarations)
    without: Callable = frozenset

    @property
    def a(self):
        return self.assumptions()


def _record(node, env, arm: str) -> None:
    if env.rule_set is not None:
        for found in _recording:
            found.add((env.rule_set.name, env.direction, id(node), arm))


def _one(terms: list, what: str):
    if len(terms) != 1:
        raise ValueError(f"{what}: expected one term, got {len(terms)}")
    return terms[0]


def _opt(terms: list, what: str):
    return None if not terms else _one(terms, what)


def _str(s, env) -> str | None:
    return STRS[s.name](env) if isinstance(s, Str) else s


def _combinations(args: list[tuple[str, list]]) -> list[dict]:
    out = [{}]
    for name, terms in args:
        if terms:
            out = [{**combo, name: t} for combo in out for t in terms]
    return out


def _claim_combinations(node: Claim, env) -> tuple:
    """The claim and every combination of its arguments' terms."""
    c = getattr(claims_package, node.name)
    args = [(name, evaluate(e, env)) for name, e in node.args]
    for name, terms in args:
        if len(terms) > 1 and any(coef < 0 for term in c.terms for arg, coef in term if arg == name):   # not a read
            raise ValueError(f"claim {node.name}: argument {name} has {len(terms)} terms and a negative coefficient")
    return c, _combinations(args)


def _claim(node: Claim, env) -> list:
    c, combos = _claim_combinations(node, env)
    out = []
    with _without(c, env):
        for combo in combos:
            out += rules._present(c, **combo) if node.present else c.exponent(**combo)
    return out


def _without(c, env):
    """The regimes the claim ``c`` is read without (`Assumptions.without`, `claims.core.reading_without`)."""
    if c.regime is None or c.regime.name not in env.without():
        return contextlib.nullcontext()
    return reading_without(frozenset(env.without()))


def _components(e: Expr, env) -> list[tuple[int, list]]:
    """An `Acting`'s components in ``e``'s term order: (part index, its terms) of a `Cat`, (claim-term index, its
    term if present) of a present `Claim`."""
    if isinstance(e, Cat):
        return [(i, evaluate(part, env)) for i, part in enumerate(e.parts)]
    c, combos = _claim_combinations(e, env)
    if c.counts:
        raise ValueError(f"claim {c.name}: an Acting reads each term as a single-term claim, which would drop its "
                         "crossovers (it declares counts)")
    with _without(c, env):
        return [(i, rules._present_terms(c, (i,), **combo)) for combo in combos for i in range(len(c.terms))]


def _effect(evaluator):
    """An effect's evaluator (emitted terms, requirements, regime reads): it runs whatever the enclosing terms become,
    so the regimes its readings read pass every hold (`claims.core.effect_regimes`)."""
    @functools.wraps(evaluator)
    def run(node, env) -> list:
        with effect_regimes():
            return evaluator(node, env)
    return run


@_effect
def _eval_Acting(node, env) -> list:
    to_init, to_grown = rules.acting_routes(env.ctx.channel, node.decorrelates)
    out = []
    for i, terms in _components(node.e, env):
        out += rules.route(env.ctx, terms, to_init if i in node.init else to_grown if i in node.grown else None)
    return out


def _axis(env, attr: str) -> str:
    """The name of the dim the op records in attribute ``attr`` (a copy axis)."""
    return env.op.attrs[attr].name


def _copy_deviation(env, input: int, attr: str) -> list | None:
    """`Context.deviation` of input ``input`` along the axis recorded in ``attr`` (None: off that copy flow)."""
    axis = _axis(env, attr)
    return env.ctx.deviation(env.op.inputs[input], axis)


def holds(cond: Cond, env) -> bool:
    if isinstance(cond, DeviatingAlong):
        return env.ctx.deviation_axis == _axis(env, cond.axis)
    if isinstance(cond, OnCopies):
        return _copy_deviation(env, cond.input, cond.axis) is not None
    if isinstance(cond, FixedSums):
        return fixes_sums(env.op, cond.input, cond.axis)
    if isinstance(cond, Absent):
        return not evaluate(cond.e, env)
    if isinstance(cond, Flag):
        return FLAGS[cond.name](env)
    if isinstance(cond, StrIn):
        return _str(cond.s, env) in cond.values
    if isinstance(cond, Le):
        return _one(evaluate(cond.a, env), "le").le(_one(evaluate(cond.b, env), "le"))
    if isinstance(cond, Not):
        return not holds(cond.c, env)
    if isinstance(cond, And):
        return holds(cond.a, env) and holds(cond.b, env)
    if isinstance(cond, Or):
        return holds(cond.a, env) or holds(cond.b, env)
    raise TypeError(cond)


def _terms(value) -> list:
    return [] if value is None else [value]


def _eval_Input(node, env) -> list:
    return [env.xs[node.index]]


def _eval_Change(node, env) -> list:
    return _terms(env.dxs[node.index])


def _eval_Var(node, env) -> list:
    return _terms(VARS[node.name](env))


def _eval_Item(node, env) -> list:
    index = current_item(env) if node.slot is None else slot_index(env.op, node.slot)
    return [] if index is None else _terms(ITEMS[node.what](env, index))


def _items(first: int, env):
    """The inputs from ``first`` on, ``env.item`` set to each in turn."""
    outer = env.item
    try:
        for index in range(first, len(env.op.inputs)):
            env.item = index
            yield index
    finally:
        env.item = outer


def _eval_Each(node, env) -> list:
    return [t for _ in _items(node.first, env) for t in evaluate(node.body, env)]


def _eval_Attr(node, env) -> list:
    return _terms(env.op.attrs.get(node.name))


def _eval_Unit(node, env) -> list:
    return [ONE]


def _used(evaluate_terms) -> list:
    """``evaluate_terms()``, the regimes its readings read logged only if its terms are present: a part of an absent
    sum or difference reads nothing the result rests on."""
    with held_regimes() as held:
        out = evaluate_terms()
    if out:
        log_regimes(held)
    return out


def _eval_Sum(node, env) -> list:
    def terms():
        out = evaluate(node.parts[0], env)
        for part in node.parts[1:]:
            parts = evaluate(part, env)
            out = [t + u for t in out for u in parts]
        return out
    return _used(terms)


def _eval_Sub(node, env) -> list:
    def terms():
        found = evaluate(node.a, env)
        b = _one(evaluate(node.b, env), "subtrahend")
        return [t - b for t in found]
    return _used(terms)


def _eval_Scale(node, env) -> list:
    return _scaled(evaluate(node.e, env), getattr(claims_package, node.claim), node.name, node.term)


@rules.constant_read
def _scaled(terms: list, claim, name: str, term: int | None) -> list:
    k = claim.value(name) if term is None else claim.coef(term, name)
    if k < 0 and len(terms) > 1:
        raise ValueError(f"a negative scale of {len(terms)} terms")
    return [t * k for t in terms]


def _eval_Times(node, env) -> list:
    k = _str(node.by, env)
    if not isinstance(k, Fraction) or k <= 0:
        raise ValueError(f"Times by {node.by.name} = {k!r}: a positive fraction")
    return [t * k for t in evaluate(node.e, env)]


def _eval_Cat(node, env) -> list:
    return [t for part in node.parts for t in evaluate(part, env)]


def _max(terms: list):
    """The max of the terms (None for none): the scale's own `max`, as a hand-written rule took it."""
    return functools.reduce(lambda a, b: a.max(b), terms) if terms else None


def _eval_MaxOf(node, env) -> list:
    return _terms(_max(evaluate(node.e, env)))


def _eval_Prune(node, env) -> list:
    return rules._prune(evaluate(node.e, env))


def _eval_EffectiveCount(node, env) -> list:
    return [rules._effective_count(_one(evaluate(node.size, env), "effective count size"), _str(node.how, env))]


def _eval_Saturate(node, env) -> list:
    a = _one(evaluate(node.a, env), "saturate")
    b = _one(evaluate(node.b, env), "saturate")
    return [env.ctx.saturate(env.op, a, b)]


def _eval_Else(node, env) -> list:
    return evaluate(node.a, env) or evaluate(node.b, env)


def _eval_Claim(node, env) -> list:
    return _claim(node, env)


def _eval_Term(node, env) -> list:
    terms = evaluate(node.e, env)
    if len(terms) <= node.index or (node.count is not None and len(terms) != node.count):
        raise ValueError(f"term {node.index} of {len(terms)} (expected {node.count})")
    return [terms[node.index]]


def _eval_If(node, env) -> list:
    taken = holds(node.cond, env)
    _record(node, env, "true" if taken else "false")
    return evaluate(node.then if taken else node.orelse, env)


def _eval_Case(node, env) -> list:
    value = _str(node.s, env)
    arm = next((i for i, (values, _) in enumerate(node.cases) if value in values), None)
    if arm is None:
        raise NotImplementedError(f"{env.op.kind} {env.op.output.name}: no rule for {value!r}")
    _record(node, env, node.arms()[arm])
    return evaluate(node.cases[arm][1], env)


def _eval_Need(node, env) -> list:
    terms = evaluate(node.e, env)
    if not terms:
        raise KeyError(node.what)
    return terms


def _eval_Let(node, env) -> list:
    """The body with the name bound; the regimes the value's reading read are logged where a `Ref` uses it."""
    outer, outer_held = env.bound, env.held
    with held_regimes() as held:
        value = evaluate(node.value, env)
    env.bound, env.held = {**outer, node.name: value}, {**outer_held, node.name: held}
    try:
        return evaluate(node.body, env)
    finally:
        env.bound, env.held = outer, outer_held


def _eval_Ref(node, env) -> list:
    log_regimes(env.held.get(node.name))
    return env.bound[node.name]


@_effect
def _eval_Require(node, env) -> list:
    terms = evaluate(node.e, env)
    if terms:
        why = node.why.format(kind=env.op.kind, name=env.op.output.name)
        bound = _one(evaluate(node.bound, env), "requirement bound")
        for t in terms:
            env.ctx.require_le(t, bound, why)
    return []


class _InputNames:
    """``{inputs[i]}`` of a `Fail` message: the name of input i, read only if the message names it."""

    def __init__(self, op):
        self.op = op

    def __getitem__(self, index: int) -> str:
        return self.op.inputs[index].name


def _eval_Fail(node, env) -> list:
    named = {name: _one(evaluate(e, env), f"fail argument {name}") for name, e in node.args}
    raise ValueError(node.what.format(kind=env.op.kind, name=env.op.output.name, inputs=_InputNames(env.op), **named))


def _eval_Deviation(node, env) -> list:
    seen = _copy_deviation(env, node.input, node.axis)       # []: exact copies
    return evaluate(node.otherwise, env) if seen is None else seen


def _regime_input(node: Regime, op) -> int | None:
    """The input a `Regime` reads (None: the parameter, or the op has no input of that name)."""
    return slot_index(op, node.input_index) if isinstance(node.input_index, str) else node.input_index


@_effect
def _eval_Regime(node, env) -> list:
    gain = _one(evaluate(node.gain, env), "regime gain")
    index = _regime_input(node, env.op)
    if node.input_index is None:
        if env.p is None:
            raise DerivationError(f"{env.op.kind} op {env.op.output.name!r} declares its parameter as a regime read, "
                                  "but has none")
        operand = env.p.grown if env.p.sigma is None else env.p.sigma
    elif index is None or not 0 <= index < len(env.xs):
        raise DerivationError(f"{env.op.kind} op {env.op.output.name!r} declares the regime read of its input "
                              f"{node.input_index!r}, but has none")
    else:
        operand = env.xs[index]
    rules._regime(env.ctx, env.op, operand, index, node.what, node.saturates, gain)
    return []


@_effect
def _eval_Emit(node, env) -> list:
    for t in evaluate(node.e, env):
        env.ctx.emit(rules.Channel(node.channel), t)
    return []


def _eval_Do(node, env) -> list:
    evaluate(node.effect, env)
    return evaluate(node.then, env)


@contextlib.contextmanager
def _unrecorded():
    """Evaluation of what Lean does not read (`walk(lean=True)`): its branches are not the model's."""
    saved = _recording[:]
    _recording.clear()
    try:
        yield
    finally:
        _recording[:] = saved


def _eval_Under(node, env) -> list:
    count = None
    if node.over is not None:
        with _unrecorded():
            count = _one(evaluate(node.over, env), "summed count")
    if node.upper is None:
        _premises(node.stated, count, env)
        return evaluate(node.e, env)
    # read without: the upper bound whatever the count, so a graph and its single-axis restriction read alike (``e``
    # can differ from it even where the count is fixed): never shown attained, so an unattained reading
    if named := _named(node.stated, None, env):
        _premises(node.upper_rests_on, None, env)       # the upper replaces the reading: its premises are stated
        return read_upper(tuple(r for r in node.stated if r.name in named), evaluate(node.upper, env))
    read_under(*node.stated, over=count)
    terms = evaluate(node.e, env)
    if not direction_active():
        return terms
    with unlogged(comparison=True), _unrecorded():
        upper = evaluate(node.upper, env)
        upper_free = _at_most(upper, [unmarked(t) for t in terms])      # a nested mark is no part of the comparison
    # the base rule still states the regime: the upper's premises only log a side, whatever the contracted count (they
    # are about the kept axes)
    if upper_free:
        read_side(node.upper_rests_on, [], None, False)
    return read_side(node.stated, terms, count, upper_free)


def _named(stated: tuple, count, env) -> list[str]:
    """The names of ``stated`` the rules are read without (`Assumptions.without`), where ``count`` grows."""
    return sorted({r.name for r in stated} & set(env.without())) if growing(count) else []


def _premises(stated: tuple, count, env) -> None:
    """Read ``stated``, which no reading bounds without: logged with both sides, refused without one of them."""
    if named := _named(stated, count, env):
        raise NoUpperReading(f"{env.op.kind} {env.op.output.name}: no reading without {', '.join(named)}")
    read_under(*stated, over=count)
    read_side(tuple(stated), [], count, False)


def _at_most(upper: list, terms: list) -> bool:
    """Whether the max of ``upper`` is at most that of ``terms`` on every ray: exactly for scales, by a constant
    difference for `Affine` terms (else not shown: False)."""
    if not upper:
        return True
    if all(isinstance(t, (Mono, Envelope)) for t in upper + terms):
        return bool(terms) and mono_max(upper).le(mono_max(terms))
    return all(any(rules.below_by_constant(u, t) for t in terms) for u in upper)


def _update_gains_args(node, env) -> tuple:
    fan_in, fan_out = _one(evaluate(node.fan_in, env), "fan_in"), _one(evaluate(node.fan_out, env), "fan_out")
    return fan_in, fan_out, _str(node.how, env), _one(evaluate(node.positions, env), "positions"), _opt(
        evaluate(node.rank, env), "rank")


def _eval_UpdateGains(node, env) -> list:
    return rules.update_gains(*_update_gains_args(node, env), node.part)


def _eval_OnTestedInput(node, env) -> list:
    if node.fan_in is not None:
        with _unrecorded():
            fan_in = _one(evaluate(node.fan_in, env), "fan_in")
            positions = ONE if node.positions is None else _one(evaluate(node.positions, env), "positions")
        routed = node.routed is not None and holds(node.routed, env)
        _premises(rules.tested_use_stated(rules.param_structure(env.op, env.a), positions, fan_in, routed), None, env)
        return evaluate(node.e, env)
    fan_in, fan_out, how, positions, rank = _update_gains_args(node.e, env)
    _premises(rules.tested_use_stated(how, positions, fan_in, node.routed is not None and holds(node.routed, env)),
              None, env)
    return rules.update_gains(fan_in, fan_out, how, positions, rank, node.e.part)


def _eval_SumGains(node, env) -> list:
    return rules.sum_gains(_one(evaluate(node.size, env), "size"), _str(node.how, env))


def _eval_PropagationGain(node, env) -> list:
    return [rules.propagation_gain(_one(evaluate(node.fan_in, env), "fan_in"),
                                   _one(evaluate(node.fan_out, env), "fan_out"),
                                   _opt(evaluate(node.share, env), "share"), node.part)]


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


def evaluate(node: Expr, env) -> list:
    """The terms of ``node`` (their max is its value)."""
    try:
        handler = _EVALUATORS[type(node)]
    except KeyError:
        raise TypeError(node) from None
    return handler(node, env)


# ----- the four rules (`Primitive.forward` / `delta` / `backward` / `param_activation`) ----------------------------

def _op_env(op, xs=()):
    return _Env(None, "", op, list(xs), [], None, None, None, lambda: None, lambda: None)


def quantity(e: Expr, op, xs=()):
    """The one term of an expression of the op alone (its sizes and attributes, and its inputs' scales ``xs`` where
    given), outside any rule."""
    return _one(evaluate(e, _op_env(op, xs)), "quantity")


def condition(c: Cond, op) -> bool:
    """Whether a condition of the op alone holds, outside any rule."""
    return holds(c, _op_env(op))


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
    with unlogged():        # a declaration on unit scales, not a reading the derivation rests on
        for effect in effects:
            evaluate(effect, env)
    marked = [(n, (_regime_input(n, op), n.what)) for n in walk(rs.forward) if isinstance(n, Regime)]
    divisors = {key for n, key in marked if n.divisor}
    desiderata = {key for n, key in marked if n.desideratum}
    return tuple(RegimeRead(*read, divisor=read[:2] in divisors, desideratum=read[:2] in desiderata)
                 for read in recorder.reads)


def forward(rs: RuleSet, op, xs: list, p, ctx) -> list:
    env = _Env(rs, "forward", op, xs, [], None, p, ctx, lambda: ctx.assumptions, lambda: ctx.factor(op),
               without=lambda: ctx.assumptions.without)
    with _sited(env):
        return evaluate(rs.forward, env)


def delta(rs: RuleSet, op, xs: list, dxs: list, p, ctx) -> list:
    env = _Env(rs, "delta", op, xs, dxs, None, p, ctx, lambda: ctx.assumptions, lambda: ctx.factor(op),
               without=lambda: ctx.assumptions.without)
    with _sited(env):
        return evaluate(rs.delta, env)


def backward(rs: RuleSet, op, xs: list, g, p, factor, a) -> list:
    env = _Env(rs, "backward", op, xs, [], g, p, None, lambda: a, lambda: factor, without=lambda: a.without)
    each = isinstance(rs.backward, Each)
    out = []
    with _sited(env):
        for i in _items(0, env) if each else range(len(rs.backward)):
            with gradient_of(i):        # the readings of input i's gradient
                out.append(_max(evaluate(rs.backward.body if each else rs.backward[i], env)))
    return out


def param_activation(rs: RuleSet, op, xs: list, a, factor=ONE):
    if rs.param_activation is None:
        raise NotImplementedError(f"{op.kind} has no parameter")
    env = _Env(rs, "param_activation", op, xs, [], None, None, None, lambda: a, lambda: factor,
               without=lambda: a.without)
    with _sited(env):
        return _one(evaluate(rs.param_activation, env), "param_activation")


def _sited(env):
    """The site of ``env``'s readings in an open `bound_sides` block (`claims.core.reading_at`)."""
    return reading_at(env.op.output.name, env.direction) if direction_active() else contextlib.nullcontext()
