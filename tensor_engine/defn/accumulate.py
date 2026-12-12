"""Contractions in an adjoint, and the gain readings for the sums of a term and its adjoint."""
from __future__ import annotations

from dataclasses import replace

from .. import claims, rules
from ..assumptions import Coherence, SHARED_BATCH_MEAN, TRAINED_GAIN_READING
from ..exponents import ONE
from ..graph import AVERAGED, SUMMED, Dim
from ..primitives import base
from ..rulelang import semantics
from . import diff, structure
from .term import BATCH, KEY, POSITION, Co, Ein, Input, Rec, Red, Sel, walk


def summed(t):
    return tuple(dict.fromkeys(l for a in t.args for l in a.labels if l not in t.labels))


def _length(labels):
    return sum((l.terms for l in labels), ONE)


def _slots(stat):
    return [l for l in stat.over if l.sort in (POSITION, BATCH)]


def count_dims(out):
    if isinstance(out, Rec):
        return (Dim(SUMMED, next(l.terms for l in out.labels if l.sort == POSITION)),)
    if stat := structure.projection(out):
        return (Dim(SUMMED, _length(_slots(stat))),) if _slots(stat) else ()
    for t in walk(out):
        if isinstance(t, Sel):
            return (Dim(AVERAGED, t.k),)
        if isinstance(t, Ein) and (keys := [l for l in summed(t) if l.sort == KEY]):
            return (Dim(AVERAGED, _length(keys)),)
    return ()


def _channels(scan, labels):
    # The read contracts the state's key channels and carries its value channels.
    if len(labels) > 1:
        return "decay"
    return "value-channel" if labels[0] in scan.out.labels else "key-channel"


def _sums(op, defn, d):
    out = defn.out
    primal = set(walk(out))
    selected = {t.along: t.k for t in primal if isinstance(t, Sel)}
    gradients = diff.adjoint(defn)
    # A weighted read reports the value pullback before the weights'.
    items = gradients.items()
    for i, adj in reversed(items) if isinstance(out, Ein) else items:
        if i is None:
            if op.param.trainable:
                yield "weight", None, i
            continue
        if not base.gradient_formed(op, d, i):
            continue
        nodes = walk(adj)
        for t in reversed(nodes) if isinstance(out, Rec) or structure.projection(out) else nodes:
            if t in primal:
                continue
            if isinstance(t, Rec) and t.reverse:
                yield "state", op.attrs["memory"], i
            if isinstance(t, diff.Transpose) and isinstance(t.source, Red):
                stat = t.source
                # A grouped statistic also sums the repeated entries of the split axis.
                radial = isinstance(stat.arg, Co) and stat.arg.fn == "sq"
                name = "radial" if radial else stat.name
                if name:
                    yield name, sum((selected.get(l, l.terms) for l in stat.over), ONE), i
            if not isinstance(t, Ein):
                continue
            labels = summed(t)
            if not labels:
                continue
            if isinstance(out, Rec):
                yield _channels(out, labels), _length(labels), i
            elif structure.matrix(out):
                yield "input", _length(labels), i
            elif selected:
                if set(labels).isdisjoint(selected):
                    yield "score", _length(labels), i
            elif not structure.projection(out):
                name = "value" if any(l.sort == POSITION for l in labels) else "probability"
                yield name, _length(labels), i


def _forward(op, d, t, length, projection, scan, selected):
    from ..primitives import delta_rule, norm, route
    name = t.name
    if scan:
        if isinstance(t, Rec):
            coherence = rules.average_coherence(op, d.assumptions, Coherence.INDEPENDENT)
            return delta_rule._read_sum(name, op.attrs["memory"], coherence, op, d, (delta_rule.TRAINED_MEMORY,))
        aligned = op.inputs[0] is op.inputs[1] or rules.init_coherent(op, d.assumptions)
        return delta_rule._read_sum(name, length, Coherence.ALIGNED if aligned else Coherence.INDEPENDENT, op, d)
    if projection:
        assumes = ()
        if t != projection:
            if not base.couples_slots(op):
                return base.forward_accumulation(op, name, rules.init_gain(length), (norm.LAYER_NORM_UNCORRELATED,))
            assumes = (SHARED_BATCH_MEAN,)
        return base.forward_accumulation(op, name, rules.aligned_gain(length, Coherence.ALIGNED), assumes)
    if selected:
        scores, values = (x.name for x in op.inputs)
        if isinstance(t, Red):
            normaliser = semantics.quantity(route.NORMALIZER, op, [d.forward[scores]])
            return base.forward_accumulation(op, name, normaliser - d.forward[scores], route.spreads(op))
        weight = semantics.quantity(route.WEIGHT, op, [d.trained(scores)])
        return base.product_sum(name, base.derived_factor(op, d) + weight + d.trained(values), op, d,
                                (route.UNCORRELATED_MEMBERS,))
    gain = d.trained(op.output.name)
    if op.param:
        gain = gain - base.derived_factor(op, d) - d.scales[op.param.name].trained
    for x in op.inputs:
        gain = gain - d.trained(x.name)
    return base.forward_accumulation(op, name, gain, (TRAINED_GAIN_READING,))


def _backward(op, d, name, length, i, projection, lookup, out):
    from ..primitives import delta_rule, linear
    if i is None:
        if lookup:
            return linear._row_gradient(op, d)
        spans = _length(_slots(projection)) if projection else None
        return base.weight_gradient(op, d, base.use_positions(op, d.graph), spans=spans)
    what, y = f"{name} gradient", op.output.name
    if structure.matrix(out):
        return linear.input_gradient(op, d, length)
    if isinstance(out, Ein) and any(l.sort == KEY for l in summed(out)):
        gain = d.grad[op.inputs[i].name] - d.grad[y] - d.trained(op.inputs[1 - i].name)
        return base.Accumulation(what, length, gain, (TRAINED_GAIN_READING,), forward=False)
    acc = base.backward_sum(what, length, d)
    if name == "state" and base.backward_coherence(d)[0] == Coherence.ALIGNED and claims.core.growing(length):
        return replace(acc, assumes=acc.assumes + (delta_rule.TRAINED_MEMORY,))
    return acc


def accumulations(prim, op, d, defn):
    from ..primitives import norm
    out = defn.out
    projection = structure.projection(out)
    if projection and (reason := norm._centred_share_failure(op, d)):
        why, ray = reason
        where = f" on ray {ray}" if ray else ""
        base.undeclared(op.kind, f"{norm.BOUNDED_CENTRED_SHARE.name}{where}: {why}")
    nodes = walk(out)
    forward = {t.name: t for t in nodes if isinstance(t, (Ein, Red, Rec)) and t.name}
    selected = any(isinstance(t, Sel) for t in nodes)
    lookup = any(isinstance(t, Input) and t.one_hot for t in nodes)
    declarations = prim.forward_sums(op)
    if selected or isinstance(out, Rec):
        declarations = reversed(declarations)
    sums = [_forward(op, d, forward[s.what], s.length, projection, isinstance(out, Rec), selected)
            for s in declarations]
    gradients = {}
    for name, length, i in _sums(op, defn, d):
        gradients[name] = _backward(op, d, name, length, i, projection, lookup, out)
    return (*sums, *gradients.values())
