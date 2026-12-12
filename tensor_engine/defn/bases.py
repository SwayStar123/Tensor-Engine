"""Finite extents of the labels a forward or adjoint contraction sums. A scaling exponent alone
does not determine an extent, even for an axis that does not grow."""
from __future__ import annotations

import math

from ..crossover import BaseCount
from ..exponents import ONE
from ..graph import Dim, _Unfixed, count_value, total_size
from ..param_geometry import fan_counts
from . import counts, diff, structure
from .contractions import fold_sum, stream_horizon, summed, tap_counts
from .term import ENTRIES, FEATURE, KEY, Co, Ein, Fold, Input, Rec, Red, Sel, walk


def _extent(graph, expr):
    def leaf(x):
        if isinstance(x, Dim) and x.base_size is not None:
            return x.base_size
        if isinstance(x, tuple) and x[1:] in graph.position_extents:
            return graph.position_extents[x[1:]][0]
        raise _Unfixed
    try:
        return count_value(expr, leaf)
    except _Unfixed:
        return None


def label_count(graph, name, labels, groups=1, what=""):
    values = [_extent(graph, lab.dim or lab.extent) for lab in labels]
    base = None if None in values else math.prod(values) // groups
    description = what + " x ".join(l.dim.name if l.dim else l.name for l in labels)
    return BaseCount(name, description, sum((l.terms for l in labels), ONE), base)


def _source_fans(op, graph, product):
    """The read of a vector against a stack has two fan-ins: the sources and the vector's own coordinates."""
    sources = [x for x in walk(product) if isinstance(x, Input) and any(l.sort == ENTRIES for l in x.labels)]
    if len(sources) != 1:
        return
    stack, = sources
    blocks = graph.base_depths.get(graph.stream_of(op.inputs[stack.index]).name)
    entries = sum((l.terms for l in product.labels if l.sort == ENTRIES), ONE)
    yield BaseCount("fan_in", "the depth stack's sources", entries, None if blocks is None else blocks + 1)
    fan = query_fan(product)
    yield BaseCount("fan_out", "the keys' features", fan.size, fan.base)
    yield fan


def query_fan(product):
    dims = tuple(l.dim for l in summed(product) if l.sort == FEATURE)
    sizes = [d.base_size for d in dims]
    base = None if None in sizes else math.prod(sizes)
    return BaseCount("fan_in", "the query's features", total_size(dims), base)


def base_counts(op, graph, defn, dependence):
    out = defn.out
    nodes = walk(out)
    if isinstance(out, Fold) and out.step is not out.stream and (fold_sum(out) or stream_horizon(out)):
        start = graph.stream_of(op.output).name
        yield BaseCount("depth", f"blocks of stream {start}", out.count, graph.base_depths.get(start))
    yield from tap_counts(defn)
    if op.param is not None:
        if structure.matrix(out):
            roles = structure.roles(out)
            sides = (tuple(d for d, r in zip(op.param.shape, roles) if r == role) for role in ("in", "out"))
            lookup = any(isinstance(a, Input) and a.one_hot for a in nodes)
            yield from fan_counts(op, graph, *sides, lookup)
        if query := structure.query(out):
            yield from _source_fans(op, graph, query)
            return
        grad = diff.adjoint(defn).get(None)
        if isinstance(grad, Ein):
            prefix = tuple(l for l in summed(grad) if l.sort == FEATURE)
            if prefix:
                yield label_count(graph, "copies", prefix, what="broadcast over ")
    for t in nodes:
        if isinstance(t, Rec):
            horizon = dependence(op).averaged
            if horizon is None:
                yield BaseCount("size", "memory", t.memory, None)
            else:
                yield BaseCount("size", "effective memory", horizon, None)
            if isinstance(t.out, Ein):
                yield label_count(graph, "key", summed(t.out))
        elif isinstance(t, Red) and isinstance(t.arg, Co) and t.arg.fn == "sq":
            yield label_count(graph, "size", t.over, t.groups)
        elif isinstance(t, Sel) and t.along.dim is not None:
            k = t.executed_k
            top = k if isinstance(k, int) else k.base_size
            yield BaseCount("top", f"members selected of {t.along.dim.name}", t.k, top)
            yield label_count(graph, "over", (t.along,))
        elif isinstance(t, Ein):
            over = summed(t)
            if any(l.sort == KEY for l in over):
                yield label_count(graph, "size", over)
                for a in t.args:
                    axes = tuple(l for l in t.labels if l not in a.labels)
                    if axes and all(l.dim is not None or l.count is not None for l in axes):
                        yield label_count(graph, "count", axes)
            elif set(over).intersection(counts.selection_masks(t)):
                features = tuple(l for l in t.labels if l.sort == FEATURE)
                yield label_count(graph, "size", features, what="value coordinates ")
