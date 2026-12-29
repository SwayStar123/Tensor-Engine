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


def _leaf(build, other, key):
    """Bind the executed function from a different attribute than the rule reads."""
    g, x = _input()
    op = build(g, x).producer
    op.attrs["other"] = other
    primitive = of(op)
    definition = primitive.defn(op)
    wrong = replace(definition, out=replace(definition.out, fn=op.attrs[key]))
    with patch.object(primitive, "defn", return_value=wrong):
        return primitive._rules(op)


def _unscaled_selection(eps):
    """The selected-sum builder forbids a floor without a normalizer. Binding must enforce it too."""
    g, scores = _input()
    members, = scores.dims
    values = g.input("values", (members, g.dim("v")), encoding="dense")
    op = g.route(scores, values, members, Mono(), "read", normalize=False, top_base_size=2).producer
    op.attrs["eps"] = eps
    return of(op)._rules(op)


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


PLANTS = {
    "tensor_engine.defn.program:Reading.bind.<locals>.apply": guards(_bind, (False,), [(True,)], DerivationError),
    "tensor_engine.defn.rules:_binary": guards(
        _product, (lambda x: x, t.Input((), 1)),
        [(lambda x: t.co("mul", x, t.Param(())), t.Param(())),
         (lambda x: t.co("add", x, t.Input((), 1)), t.Input((), 2))], DerivationError),
    "tensor_engine.defn.program:require": (
        *guards(lambda key: _leaf(lambda g, x: g.act(x, "relu"), "sigmoid", key),
                ("fn",), [("other",)], DerivationError),
        Plant(lambda: _leaf(lambda g, x: g.step(x, "positive"), "round", "other"),
              lambda: _leaf(lambda g, x: g.step(x, "positive"), "round", "fn"),
              raises=DerivationError, core=True),
        *guards(_unscaled_selection, (0.,), [(1e-6,)], DerivationError),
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
    "tensor_engine.defn.bounds:fixed_scalar": Plant(
        lambda: bounds.fixed_scalar(1e-8), lambda: bounds.fixed_scalar(2.), core=True),
    # Nonzero at half precision but its reciprocal overflows.
    "tensor_engine.defn.bounds:known_scale": Plant(
        lambda: _divisor(2. ** -20, True), lambda: _divisor(2., True), core=True),
}
