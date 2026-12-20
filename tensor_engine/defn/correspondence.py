"""Structural equality of a lowering, one wire at a time.

The local inputs of the emitted term are holes bound to the exact operand subterms already checked.
Local labels may be renamed, but their occurrences, physical order and incidences cannot change.
"""
from __future__ import annotations

from dataclasses import fields

from ..exponents import ONE
from ..graph import Dim
from . import term
from .mask import Inverted


def _extent(n):
    return n.extent if isinstance(n, Dim) and n.extent is not None else n


def _frames(ix):
    return tuple(tuple(_extent(n) for n in frame) for frame in ix.frames())


def _axis(a, b):
    return (isinstance(b, term.Label) and a.sort == b.sort and a.dim == b.dim
            and (b.count is None or b.count == a.count) and (b.extent == "infer" or b.extent == a.extent)
            and not a.packed and not b.packed)


def placed(x, t):
    layout = term.placement(x)
    if layout is None or len(layout) != len(t.labels):
        return False
    axes = term.laid_out(x, tuple(l for l in t.labels if l.sort == term.FEATURE))
    return all(_axis(a, b) for a, b in zip(axes, t.labels, strict=True))


def agrees(cell, actual, op):
    """Match the emitted term to the source with a consistent alpha-renaming at this instruction."""
    source = cell.node
    # A sum builder always emits its (possibly unit) multiplier.
    if (isinstance(source, (term.Ein, term.Red)) and isinstance(actual, term.Co) and actual.fn == "mul"
            and isinstance(actual.args[1], term.Fac) and op.factor == ONE and "base_factor" not in op.attrs):
        actual = actual.args[0]
    labels, inverse, slots = {}, {}, {}
    seen = set()

    def axis(a, b):
        if not _axis(a, b):
            return False
        # Each concatenated part has its own bound axis, even for equal-length slices.
        if not (isinstance(actual, term.Move) and isinstance(actual.ix, term.Cat) and a in actual.ix.axes):
            if inverse.setdefault(b, a) != a:
                return False
        return labels.setdefault(a, b) == b

    def same(a, b):
        if isinstance(a, term.Label):
            return axis(a, b)
        if isinstance(a, tuple):
            return isinstance(b, tuple) and len(a) == len(b) and all(same(u, v) for u, v in zip(a, b))
        if isinstance(a, term.Term):
            if not isinstance(b, term.Term) or not same(a.labels, b.labels) or len(set(a.labels)) != len(a.labels):
                return False
            if isinstance(a, term.Input):
                return (b is cell.operands[a.index].source
                        and a.one_hot == (isinstance(b, term.Input) and b.one_hot))
            if type(a) is not type(b):
                return False
            if (a, b) in seen:
                return True
            seen.add((a, b))
            if isinstance(a, term.Slot):
                return slots.setdefault(a, b) is b
            if isinstance(a, term.Param):
                return ((not b.slots or a.slots == b.slots)
                        and (a.differential is None) == (b.differential is None)
                        and (a.differential is None or same(a.differential, b.differential)))
            if isinstance(a, term.Co) and a.fn == "mul" and isinstance(b.args[0], term.Fac):
                return a.fn == b.fn and a.attr == b.attr and same(a.args, b.args[::-1])
            if isinstance(a, term.Ein) and isinstance(b.args[0], term.Param):
                return same(a.args, b.args[::-1])
            return all(same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a)
                       if f.name not in ("labels", "name", "axes"))
        if isinstance(a, Inverted):
            return a.factor is None and a == b
        if isinstance(a, term.ScaledCount) and isinstance(b, int):
            return a.size == ONE and a.base_size == b
        if isinstance(a, term.Aff):
            return (isinstance(b, term.Aff) and same((a.axis, a.window, a.tap), (b.axis, b.window, b.tap))
                    and _frames(a) == _frames(b) and (a.fill, a.mode, a.reverse) == (b.fill, b.mode, b.reverse))
        if isinstance(a, term.Bc):
            return isinstance(b, term.Bc) and same(a.axis, b.axis) and _extent(a.extent) == _extent(b.extent)
        if isinstance(a, (term.Cat, term.Radix, term.Gat, term.Mod, term.Drop)):
            return type(a) is type(b) and all(same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
        return not callable(a) and not callable(b) and a == b

    return same(actual, source)


def labelled(t):
    """No unnamed permutations at pointwise sites, nor disagreements between labels and executed reductions."""
    if len(set(t.labels)) != len(t.labels):
        return False
    if isinstance(t, term.Co):
        return t.labels == tuple(dict.fromkeys(l for arg in t.args for l in arg.labels))
    if isinstance(t, term.Red):
        if len(set(t.over)) != len(t.over) or not set(t.over) <= set(t.arg.labels):
            return False
        if t.axes and tuple(t.arg.labels.index(l) for l in t.over) != t.axes:
            return False
        return t.labels == term.red(t.how, t.over, t.arg, groups=t.groups).labels
    if isinstance(t, term.Sel):
        return t.labels == t.arg.labels and t.along in t.labels
    return True
