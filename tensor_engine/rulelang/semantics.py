"""Evaluation of the rule language (the Python side of `Rules/Lang.lean`'s `eval`), generic over `Mono`, the solver's
`Affine` and `Envelope` exponents. Claims are read by name at call time from the claims package (what tests patch)."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any, Callable

from .. import claims as claims_package
from .. import rules
from ..exponents import ONE, Mono, mono_max
from . import (walk, Absent, And, Attr, Case, Cat, Change, Claim, Cond, Do, Else, Emit, Expr, Flag, If, Input, IsMono,
               IsOne, Le, Let, MaxOf, Need, Not, Or, PropagationGain, Ref, Regime, Require, RuleSet, Saturate, Scale, Str, StrIn,
               Sub, Sum, SumGains, Term, Unit, UpdateGains, Var)
from .vocabulary import FLAGS, STRS, VARS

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
    regimes: bool = True        # whether a `Regime` effect is applied (`rules.forward` applies the declared reads itself)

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


def _claim(node: Claim, env) -> list:
    c = getattr(claims_package, node.name)
    args = [(name, evaluate(e, env)) for name, e in node.args]
    for name, terms in args:
        if len(terms) > 1 and any(c.coef(i, name) < 0 for i in range(len(c.terms))):
            raise ValueError(f"claim {node.name}: argument {name} has {len(terms)} terms and a negative coefficient")
    out = []
    for combo in _combinations(args):
        out += rules._present(c, **combo) if node.present else c.exponent(**combo)
    return out


def holds(cond: Cond, env) -> bool:
    if isinstance(cond, Absent):
        return not evaluate(cond.e, env)
    if isinstance(cond, Flag):
        return FLAGS[cond.name](env)
    if isinstance(cond, StrIn):
        return _str(cond.s, env) in cond.values
    if isinstance(cond, Le):
        return _one(evaluate(cond.a, env), "le").le(_one(evaluate(cond.b, env), "le"))
    if isinstance(cond, IsMono):
        return isinstance(_one(evaluate(cond.e, env), "is_mono"), Mono)
    if isinstance(cond, IsOne):
        return _one(evaluate(cond.e, env), "is_one") == ONE
    if isinstance(cond, Not):
        return not holds(cond.c, env)
    if isinstance(cond, And):
        return holds(cond.a, env) and holds(cond.b, env)
    if isinstance(cond, Or):
        return holds(cond.a, env) or holds(cond.b, env)
    raise TypeError(cond)


def _terms(value) -> list:
    return [] if value is None else [value]


def evaluate(node: Expr, env) -> list:
    """The terms of ``node`` (their max is its value)."""
    if isinstance(node, Input):
        return [env.xs[node.index]]
    if isinstance(node, Change):
        return _terms(env.dxs[node.index])
    if isinstance(node, Var):
        return _terms(VARS[node.name](env))
    if isinstance(node, Attr):
        return _terms(env.op.attrs.get(node.name))
    if isinstance(node, Unit):
        return [ONE]
    if isinstance(node, Sum):
        out = evaluate(node.parts[0], env)
        for part in node.parts[1:]:
            terms = evaluate(part, env)
            out = [t + u for t in out for u in terms]
        return out
    if isinstance(node, Sub):
        terms = evaluate(node.a, env)
        b = _one(evaluate(node.b, env), "subtrahend")
        return [t - b for t in terms]
    if isinstance(node, Scale):
        terms = evaluate(node.e, env)
        k = getattr(claims_package, node.claim).value(node.constant)
        if k < 0 and len(terms) > 1:
            raise ValueError(f"a negative scale of {len(terms)} terms")
        return [t * k for t in terms]
    if isinstance(node, Cat):
        return [t for part in node.parts for t in evaluate(part, env)]
    if isinstance(node, MaxOf):
        return _terms(mono_max(evaluate(node.e, env)))
    if isinstance(node, Saturate):
        a = _one(evaluate(node.a, env), "saturate")
        b = _one(evaluate(node.b, env), "saturate")
        return [env.ctx.saturate(env.op, a, b)]
    if isinstance(node, Else):
        return evaluate(node.a, env) or evaluate(node.b, env)
    if isinstance(node, Claim):
        return _claim(node, env)
    if isinstance(node, Term):
        terms = evaluate(node.e, env)
        if len(terms) <= node.index or (node.count is not None and len(terms) != node.count):
            raise ValueError(f"term {node.index} of {len(terms)} (expected {node.count})")
        return [terms[node.index]]
    if isinstance(node, If):
        taken = holds(node.cond, env)
        _record(node, env, "true" if taken else "false")
        return evaluate(node.then if taken else node.orelse, env)
    if isinstance(node, Case):
        value = _str(node.s, env)
        arm = next((i for i, (values, _) in enumerate(node.cases) if value in values), None)
        if arm is None:
            raise NotImplementedError(f"{env.op.kind} {env.op.output.name}: no rule for {value!r}")
        _record(node, env, node.arms()[arm])
        return evaluate(node.cases[arm][1], env)
    if isinstance(node, Need):
        terms = evaluate(node.e, env)
        if not terms:
            raise KeyError(node.what)
        return terms
    if isinstance(node, Let):
        outer = env.bound
        env.bound = {**outer, node.name: evaluate(node.value, env)}
        try:
            return evaluate(node.body, env)
        finally:
            env.bound = outer
    if isinstance(node, Ref):
        return env.bound[node.name]
    if isinstance(node, Require):
        why = node.why.format(kind=env.op.kind, name=env.op.output.name)
        for t in evaluate(node.e, env):
            env.ctx.require_le(t, ONE, why)
        return []
    if isinstance(node, Regime):
        if not env.regimes:
            return []
        gain = _one(evaluate(node.gain, env), "regime gain")
        if node.input_index is None and env.p is None:
            raise AttributeError(f"{env.op.kind} {env.op.output.name}: no parameter regime operand")
        operand = env.p.grown if node.input_index is None and env.p.sigma is None else (
            env.p.sigma if node.input_index is None else env.xs[node.input_index])
        rules._regime(env.ctx, env.op, operand, node.input_index, node.what, node.saturates, gain)
        return []
    if isinstance(node, Emit):
        for t in evaluate(node.e, env):
            env.ctx.emit(rules.Channel(node.channel), t)
        return []
    if isinstance(node, Do):
        evaluate(node.effect, env)
        return evaluate(node.then, env)
    if isinstance(node, UpdateGains):
        fan_in, fan_out = _one(evaluate(node.fan_in, env), "fan_in"), _one(evaluate(node.fan_out, env), "fan_out")
        return rules.update_gains(fan_in, fan_out, _str(node.how, env), _one(evaluate(node.positions, env), "positions"),
                                  _opt(evaluate(node.rank, env), "rank"))
    if isinstance(node, SumGains):
        return rules.sum_gains(_one(evaluate(node.size, env), "size"), _str(node.how, env))
    if isinstance(node, PropagationGain):
        return [rules.propagation_gain(_one(evaluate(node.fan_in, env), "fan_in"),
                                       _one(evaluate(node.fan_out, env), "fan_out"),
                                       _opt(evaluate(node.share, env), "share"))]
    raise TypeError(node)


# ----- the four rules (`Primitive.forward` / `delta` / `backward` / `param_activation`) ----------------------------

def quantity(e: Expr, op):
    """The one term of an expression of the op alone (its sizes and attributes), outside any rule."""
    return _one(evaluate(e, _Env(None, "", op, [], [], None, None, None, lambda: None, lambda: None)), "quantity")


def regime_reads(rs: RuleSet, op) -> tuple:
    """The operand reads (`RegimeRead`) the forward rule declares for ``op``: its taken `Regime` effects, in order."""
    from ..primitives.base import RegimeRead
    env = _Env(rs, "forward", op, [], [], None, None, None, lambda: None, lambda: None)
    reads: list = []

    def walk_regimes(node):
        if isinstance(node, Do):
            walk_regimes(node.effect)
            walk_regimes(node.then)
        elif isinstance(node, If):
            walk_regimes(node.then if holds(node.cond, env) else node.orelse)
        elif isinstance(node, Regime):
            reads.append(RegimeRead(node.input_index, node.what, node.saturates,
                                    _one(evaluate(node.gain, env), "regime gain")))

    if any(isinstance(n, Regime) for n in walk(rs.forward)):      # the conditions on the way read only the op
        walk_regimes(rs.forward)
    return tuple(reads)


def forward(rs: RuleSet, op, xs: list, p, ctx, regimes: bool = True) -> list:
    env = _Env(rs, "forward", op, xs, [], None, p, ctx, lambda: ctx.assumptions, lambda: ctx.factor(op), regimes=regimes)
    return evaluate(rs.forward, env)


def delta(rs: RuleSet, op, xs: list, dxs: list, p, ctx) -> list:
    env = _Env(rs, "delta", op, xs, dxs, None, p, ctx, lambda: ctx.assumptions, lambda: ctx.factor(op))
    return evaluate(rs.delta, env)


def backward(rs: RuleSet, op, xs: list, g, p, factor, a) -> list:
    env = _Env(rs, "backward", op, xs, [], g, p, None, lambda: a, lambda: factor)
    return [mono_max(evaluate(e, env)) for e in rs.backward]


def param_activation(rs: RuleSet, op, xs: list, a, factor=ONE):
    if rs.param_activation is None:
        raise NotImplementedError(f"{op.kind} has no parameter")
    env = _Env(rs, "param_activation", op, xs, [], None, None, None, lambda: a, lambda: factor)
    return _one(evaluate(rs.param_activation, env), "param_activation")
