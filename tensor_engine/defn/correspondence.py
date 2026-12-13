"""Structural equality of a lowering, one wire at a time.

The local inputs of the emitted term are holes bound to the exact operand subterms already checked.
Local labels may be renamed, but their occurrences, physical order and incidences cannot change.
"""
from __future__ import annotations

import math
from dataclasses import fields, replace

from ..exponents import ONE
from ..graph import Dim
from . import contractions, term
from .mask import Inverted


def _extent(n):
    return n.extent if isinstance(n, Dim) and n.extent is not None else n


def _frames(ix):
    return tuple(tuple(_extent(n) for n in frame) for frame in ix.frames())


def _axis(a, b):
    return (isinstance(b, term.Label) and a.sort == b.sort and a.dim == b.dim
            and (b.count is None or b.count == a.count))


def features_of(t):
    return tuple(part for l in t.labels if l.sort == term.FEATURE for part in l.packed or (l,))


def placed(x, t):
    layout = term.placement(x)
    if layout is None or len(layout) != len(t.labels):
        return False
    from ..exponents import is_mono
    axes = term.laid_out(x, features_of(t))
    for k, (a, b, stored) in enumerate(zip(axes, t.labels, layout, strict=True)):
        if a.sort == term.POSITION and k in (1, 2) and b.sort == term.KEY:
            a = replace(a, sort=term.KEY)
        if b.count is not None and a.count is None and is_mono(stored):
            a = replace(a, count=stored)
        if not _axis(a, b) or a.packed != b.packed or b.extent not in ("infer", a.extent, stored):
            return False
    return True


def coefficient(op, c):
    """The executed base factor of a literal scale, never a buffer, shaped value or callback."""
    if not isinstance(c, term.Const) or c.labels or c.like is not None or not isinstance(c.value, (float, int)):
        return None
    if not c.value or not math.isfinite(c.value):
        return None
    k = c.value if op == "mul" else 1 / c.value
    return k if k and math.isfinite(k) else None


def _scale(source, op, factor):
    """Factor out exactly the scalar stored by the graph; its remaining Fac is the declared multiplier."""
    inner, expected = source, ONE
    match source:
        case term.Co(fn="mul", args=(x, term.Fac(labels=()))):
            inner, expected = x, factor
    match inner:
        case term.Co(fn="mul" | "div" as fn, args=(arg, term.Const() as c)):
            k = coefficient(fn, c)
        case term.Co(fn="mul", args=(term.Const() as c, arg)):
            k = coefficient("mul", c)
        case _:
            return None
    if k is None or op.attrs.get("base_factor") != k or op.factor != expected:
        return None
    return term.co("mul", arg, term.Fac())


def _mean(actual, op):
    """Cancel the relative count against the declared factor, leaving exactly one division by the count."""
    parts = contractions.scaled_reduction(actual)
    if not parts or "base_factor" in op.attrs:
        return actual
    reduction, kept, ratio = parts
    if kept or ratio is None or op.factor != -ratio.growth:
        return actual
    return replace(reduction, how="mean")


def agrees(cell, actual, op, factor):
    """Match the emitted term to the source with a consistent alpha-renaming at this instruction."""
    source = cell.node
    if (isinstance(actual, term.Co) and actual.fn == "mul" and isinstance(actual.args[0], term.Input)
            and isinstance(actual.args[1], term.Fac) and "base_factor" in op.attrs):
        source = _scale(source, op, factor)
        if source is None:
            return False
        factor = op.factor  # _scale checked the literal and its optional Fac
    elif op.attrs.get("base_factor", 1.) != 1.:
        return False
    if isinstance(source, term.Red) and source.how == "mean":
        actual = _mean(actual, op)
    # A sum builder always emits its (possibly unit) multiplier.
    if (isinstance(source, (term.Ein, term.Red)) and isinstance(actual, term.Co) and actual.fn == "mul"
            and isinstance(actual.args[1], term.Fac) and op.factor == ONE and "base_factor" not in op.attrs):
        actual = actual.args[0]
    labels, inverse, slots = {}, {}, {}
    seen = set()

    def axis(a, b):
        if not _axis(a, b) or not same(a.packed, b.packed) or b.extent != "infer" and not same(a.extent, b.extent):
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
            if isinstance(a, term.Fac):
                return op.has_factor and op.factor == factor
            if isinstance(a, term.Slot):
                return slots.setdefault(a, b) is b
            if isinstance(a, term.Param):
                return a.differential is None and (not b.slots or a.slots == b.slots)
            if isinstance(a, term.Co) and a.fn == "mul" and isinstance(b.args[0], term.Fac):
                return a.fn == b.fn and a.attr == b.attr and same(a.args, b.args[::-1])
            if isinstance(a, term.Ein) and isinstance(b.args[0], term.Param):
                return same(a.args, b.args[::-1])
            return all(same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a)
                       if f.name not in ("labels", "name", "axes"))
        if isinstance(a, term.Numeric):
            return a.op is op and a.attribute == "eps" and op.attrs["eps"] == 0 and b == 0
        if isinstance(a, term.CountRatio):
            return a == b
        if isinstance(a, Inverted):
            return (isinstance(b, Inverted) and a.attention_layout == b.attention_layout
                    and a.fixed_rate is not None and a.fixed_rate == b.fixed_rate)
        if isinstance(a, term.ScaledCount) and isinstance(b, int):
            return a.size == ONE and a.base_size == b
        if isinstance(a, term.Aff):
            return (isinstance(b, term.Aff) and same((a.axis, a.window, a.tap), (b.axis, b.window, b.tap))
                    and same(_frames(a), _frames(b)) and (a.fill, a.mode, a.reverse) == (b.fill, b.mode, b.reverse))
        if isinstance(a, term.Bc):
            return isinstance(b, term.Bc) and same(a.axis, b.axis) and same(_extent(a.extent), _extent(b.extent))
        if isinstance(a, (term.Cat, term.Radix, term.Gat, term.Mod, term.Drop)):
            return type(a) is type(b) and all(same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
        return not callable(a) and not callable(b) and a == b

    return same(actual, source)


def labelled(t):
    """No unnamed permutations at pointwise sites, nor disagreements between labels and executed reductions."""
    if len(set(t.labels)) != len(t.labels):
        return False
    if isinstance(t, term.Co):
        if t.fn == "where":
            return set(t.labels) == {l for a in t.args for l in a.labels}
        return t.labels == tuple(dict.fromkeys(l for arg in t.args for l in arg.labels))
    if isinstance(t, term.Red):
        if len(set(t.over)) != len(t.over) or not set(t.over) <= set(t.arg.labels):
            return False
        if t.axes and not contractions.triangle(t) and tuple(t.arg.labels.index(l) for l in t.over) != t.axes:
            return False
        return t.labels == term.red(t.how, t.over, t.arg, groups=t.groups).labels
    if isinstance(t, term.Sel):
        return t.labels == t.arg.labels and t.along in t.labels
    return True
