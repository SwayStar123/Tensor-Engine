"""Finite extents of the labels a forward or adjoint contraction sums. A scaling exponent alone
does not determine an extent, even for an axis that does not grow."""
from __future__ import annotations

import math

from ..crossover import BaseCount
from ..exponents import ONE
from ..graph import Dim, _Unfixed, count_value
from . import counts, diff
from .contractions import fold_sum, stream_horizon, summed, tap_counts
from .term import FEATURE, KEY, Co, Ein, Fold, Rec, Red, Sel, walk


def _extent(graph, expr):
    def leaf(x):
        if isinstance(x, Dim) and x.base_size is not None:
            return x.base_size
        if isinstance(x, tuple) and x[1:] in graph.counts.position_extents:
            return graph.counts.position_extents[x[1:]][0]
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


def base_counts(op, graph, defn):
    out = defn.out
    nodes = walk(out)
    if isinstance(out, Fold) and out.step is not out.stream and (fold_sum(out) or stream_horizon(out)):
        start = graph.stream_of(op.output).name
        yield BaseCount("depth", f"blocks of stream {start}", out.count, graph.base_depths.get(start))
    yield from tap_counts(defn)
    if op.param is not None:
        grad = diff.adjoint(defn).get(None)
        if isinstance(grad, Ein):
            prefix = tuple(l for l in summed(grad) if l.sort == FEATURE)
            if prefix:
                yield label_count(graph, "copies", prefix, what="broadcast over ")
    for t in nodes:
        if isinstance(t, Rec):
            yield BaseCount("size", "memory", t.memory, None)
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
