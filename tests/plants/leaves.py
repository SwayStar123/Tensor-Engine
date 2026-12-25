"""Local arithmetic guards: replay the same program on the same executed operands."""
from dataclasses import replace
from fractions import Fraction
from unittest.mock import patch

from tensor_engine import DerivationError, Graph, Mono
from tensor_engine.defn import bounds, memo, rules, term as t
from tensor_engine.primitives import of
from tests.plants import Plant, guards


def _input():
    g = Graph()
    d = g.dim("d", width=1, base_size=8)
    return g, g.input("x", d, encoding="dense")


def _bind(swapped):
    g = Graph()
    dims = g.dim("a"), g.dim("b")
    x = g.input("x", dims, encoding="dense")
    axes = t.features(dims)
    w = t.Param(axes[::-1] if swapped else axes)
    out = t.co("add", t.Input((t.B, t.P, *axes), 0), w)
    return g.define(t.Defn(out), [x], "shift")


def _product(left, right):
    # Fresh transfer: the watched call must not be a cache hit.
    x = t.Input((), 0)
    a = replace(rules.read(left(x), local=True).transfer)
    b = rules.read(right, local=True).transfer
    return rules._binary("mul", a, b)


def _hand(truncate):
    g, x = _input()
    op = g.add(x, x, "sum").producer
    p = of(op)
    out = p.defn(op).out
    program = p.rule_set
    if truncate:
        program = replace(program, backward=program.backward[:-1])
    with patch.object(p, "rule_set", program):
        return rules.instantiate(op, out, program, requested=rules.read(out))


def _crop(change):
    g, x = _input()
    stored = g.dim("stored", width=1, base_size=16)
    op = g.bias(x, "shift", x.dims, param_dims=(stored,), param_slice=(0, Fraction(1, 2))).producer
    p = of(op)
    a, crop = p.defn(op).out.args
    return rules.instantiate(op, t.co("add", a, change(crop)), p.rule_set)


def _offset(value, change=lambda a: a):
    g, x = _input()
    op = g.offset(x, "shift", 1.).producer
    p = of(op)
    a, _ = p.defn(op).out.args
    return rules.instantiate(op, t.co("add", change(a), t.Const((), value)), p.rule_set)


def _source_product(multiplier):
    g, x = _input()
    a = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    joint = t.co("add", a, t.Input(a.labels, 1))
    out = t.co("mul", t.co("mul", joint, t.Const((), 255.9453125)), t.Const((), multiplier))
    return g.define(t.Defn(out), [x, x], "scaled")


def _divisor(value, certify):
    g, x = _input()
    op = g.scale(x, Mono(), "scale").producer
    op.attrs.update(table_value=[value] * 8, table_divide=True)
    with memo.scope():
        out = memo.term_for(of(op), op).out
        if certify:
            return bounds.known_scale(op, out)
        return rules.instantiate(op, out, of(op).rule_set)


def _untabled(base):
    g, x = _input()
    op = g.scale(x, Mono(), "scale").producer
    op.attrs["base_factor"] = base
    with memo.scope():
        return bounds.known_scale(op, memo.term_for(of(op), op).out)


PLANTS = {
    "tensor_engine.defn.program:Reading.bind.<locals>.apply": guards(_bind, (False,), [(True,)], DerivationError),
    "tensor_engine.defn.rules:_binary": (
        # a second parameter's action; a product of an internal sum
        *guards(_product, (lambda x: x, t.Param(())), [(lambda x: t.co("mul", x, t.Param(())), t.Param(()))],
                DerivationError),
        *guards(_product, (lambda x: x, t.Input((), 1)),
                [(lambda x: t.co("add", x, t.Input((), 1)), t.Input((), 2))], DerivationError)),
    "tensor_engine.defn.program:require": (
        *guards(_hand, (False,), [(True,)], DerivationError),
        *guards(_crop, (lambda c: c,), [
            (lambda c: replace(c, ix=replace(c.ix, hi=0)),),
            (lambda c: replace(c, args=(replace(c.args[0], slots=(("out_dims", 8),)),)),),
        ], DerivationError),
        *guards(_offset, (1.,), [
            (0.,), (1., lambda a: replace(a, labels=a.labels[1:])),
            (1., lambda a: replace(a, one_hot=not a.one_hot))], DerivationError),
        Plant(lambda: _source_product(255.953125), lambda: _source_product(2.), raises=DerivationError, core=True),
        Plant(lambda: _divisor(0., False), lambda: _divisor(2., False), raises=DerivationError, core=True)),
    # rounds to zero at half precision; not finite; overflows half precision
    "tensor_engine.defn.bounds:fixed_scalar": tuple(
        Plant(lambda value=value: bounds.fixed_scalar(value), lambda: bounds.fixed_scalar(2.), core=True)
        for value in (1e-8, float("inf"), 1e10)),
    "tensor_engine.defn.bounds:known_scale": (
        # Nonzero at half precision but its reciprocal overflows; a zero divisor, no known scale.
        Plant(lambda: _divisor(2. ** -20, True), lambda: _divisor(2., True), core=True),
        Plant(lambda: _divisor(0., True), lambda: _divisor(2., True), core=True),
        # a base factor that half precision rounds to zero, with no table
        Plant(lambda: _untabled(1e-8), lambda: _untabled(1.), core=True)),
}
