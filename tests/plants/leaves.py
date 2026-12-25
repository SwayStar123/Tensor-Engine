"""Local arithmetic guards: replay the same program on the same executed operands."""
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tensor_engine import DerivationError, Graph, Mono
from tensor_engine.defn import bounds, memo, rules, term as t
from tensor_engine.primitives import of, scale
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


def _sum_reading(addends: int):
    """`SumRules.reading` of a claim of ``addends`` ports."""
    claim = SimpleNamespace(args=tuple((f"p{i}", rules.r.Flag("has_param")) for i in range(addends)))
    return rules.SumRules.reading(claim)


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


def _loaded(base):
    g, x = _input()
    op = g.scale(x, Mono(), "scale", base_factor=base).producer
    op.attrs.update(buffer="table", table_divide=True, physical_rank=3, buffer_axis=2)
    return op


def _loaded_divisor(base):
    with memo.scope():
        op = _loaded(base)
        return bounds.loaded_denominators(op, memo.term_for(of(op), op).out)


def _loaded_entry(value):
    ctx = SimpleNamespace(buffer=lambda _: torch.full((4,), value), runtime_size=None)
    return scale._table(_loaded(None), torch.ones(1, 1, 4), ctx)


PLANTS = {
    "tensor_engine.defn.bounds:loaded_denominators": Plant(
        lambda: _loaded_divisor(float("inf")), lambda: _loaded_divisor(2.), core=True),
    # Nonzero in float64, but float16's reciprocal is infinite.
    "tensor_engine.defn.bounds:certified_entries": Plant(
        lambda: bounds.certified_entries(torch.tensor([1e-5]), True),
        lambda: bounds.certified_entries(torch.tensor([2.]), True), core=True),
    "tensor_engine.primitives.scale:_table": Plant(
        lambda: _loaded_entry(1e-5), lambda: _loaded_entry(2.), raises=DerivationError, core=True),
    "tensor_engine.defn.rules:SumRules.reading": guards(_sum_reading, (2,), [(1,), (3,)], DerivationError),
    "tensor_engine.defn.program:Reading.bind.<locals>.apply": guards(_bind, (False,), [(True,)], DerivationError),
    "tensor_engine.defn.rules:_binary": guards(
        _product, (lambda x: x, t.Input((), 1)),
        [(lambda x: t.co("mul", x, t.Param(())), t.Param(())),
         (lambda x: t.co("add", x, t.Input((), 1)), t.Input((), 2))], DerivationError),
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
    "tensor_engine.defn.bounds:fixed_scalar": Plant(
        lambda: bounds.fixed_scalar(1e-8), lambda: bounds.fixed_scalar(2.), core=True),
    # Nonzero at half precision but its reciprocal overflows.
    "tensor_engine.defn.bounds:known_scale": Plant(
        lambda: _divisor(2. ** -20, True), lambda: _divisor(2., True), core=True),
}
