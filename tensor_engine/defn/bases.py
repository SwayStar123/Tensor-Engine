"""Finite extents of the labels a forward or adjoint contraction sums. A scaling exponent alone
does not determine an extent, even for an axis that does not grow."""
from __future__ import annotations

import math

from ..crossover import BaseCount
from ..exponents import ONE
from ..graph import Dim, _Unfixed, count_value
from . import diff, structure
from .contractions import summed, tap_counts
from .term import FEATURE, KEY, Ein, Fold, Input, Rec, Sel, walk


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


def _count(graph, name, labels, groups=1, what=""):
    values = [_extent(graph, lab.dim or lab.extent) for lab in labels]
    base = None if None in values else math.prod(values) // groups
    description = what + " x ".join(l.dim.name if l.dim else l.name for l in labels)
    return BaseCount(name, description, sum((l.terms for l in labels), ONE), base)


def base_counts(op, graph, defn):
    from ..primitives import linear, route
    out = defn.out
    nodes = walk(out)
    if isinstance(out, Fold) and out.name and out.step is not out.stream:
        start = graph.stream_of(op.output).name
        yield BaseCount(out.name, f"blocks of stream {start}", out.count, graph.base_depths.get(start))
    yield from tap_counts(defn)
    if op.param is not None:
        if (mat := structure.matrix(out)) and "out" in structure.roles(out):
            roles = structure.roles(out)
            sides = {role: tuple(d for d, r in zip(op.param.shape, roles) if r == role) for role in ("in", "out")}
            lookup = any(isinstance(a, Input) and a.one_hot for a in mat.args)
            yield from linear.fan_counts(op, graph, sides["in"], sides["out"], lookup)
        grad = diff.adjoint(defn).get(None)
        if isinstance(grad, Ein):
            prefix = tuple(l for l in summed(grad) if l.sort == FEATURE)
            if prefix:
                yield _count(graph, "copies", prefix, what="broadcast over ")
    if isinstance(out, Rec) and isinstance(out.out, Ein):
        # The effective memory need not be the sequence extent. Channel sums in the claims are gains, not counts.
        yield BaseCount("size", "effective memory", op.attrs["memory"], None)
        yield _count(graph, "key", summed(out.out))
        return
    if stat := structure.projection(out):
        yield _count(graph, "size", stat.over, stat.groups)
        return
    for t in nodes:
        if isinstance(t, Sel) and t.along.dim is not None and "exposure_constant" in op.attrs:
            k = route.top_base(op)
            top = int(k) if k.denominator == 1 else None
            yield BaseCount("top", f"members selected of {t.along.dim.name}", t.k, top)
            features = tuple(l for l in out.labels if l.sort == FEATURE)
            yield _count(graph, "size", features, what="value coordinates ")
            yield _count(graph, "over", (t.along,))
        if isinstance(t, Ein) and any(l.sort == KEY for l in summed(t)):
            yield _count(graph, "size", summed(t))
            for grad in diff.adjoint(defn).values():
                if isinstance(grad, Ein) and (over := summed(grad)):
                    if all(l.dim is not None or l.count is not None for l in over):
                        yield _count(graph, "count", over)
