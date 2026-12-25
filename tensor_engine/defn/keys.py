"""The key projection of a definition. Labels and symbolic extents cross the wire by index."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

from .. import core
from . import term
from .memo import dependent
from .scalar import _list, _number, program


@dataclass(frozen=True)
class Keys:
    kind: str = "_"
    empty: bool = True
    masked: str | None = None
    zero: str | None = None
    inputs: tuple = ()
    cap: object = None
    read: tuple = ()
    count: object = None
    queries: object = None
    retained: tuple = ()
    diagonal: bool | None = None
    addition: bool = False


def _samples(op, t):
    """Extrema including the entry nearest zero: witnesses for the universal comparisons in ScalarKeys."""
    if isinstance(t, term.Fac):
        value = op.attrs.get("base_factor", 1.)
    elif isinstance(t, term.Const):
        value = t.value
    elif isinstance(t, term.Buf):
        value = t.recorded
    else:
        return ()
    if value is None or callable(value):
        return ()
    if isinstance(value, (int, float)):
        return (_number(value),) if math.isfinite(value) else ()
    import numpy as np
    x = np.asarray(value, dtype=float).ravel()
    if not x.size or not np.isfinite(x).all():
        return ()
    return tuple(map(_number, (x.min(), x.max(), x[np.abs(x).argmin()])))


def _motion(t):
    if not isinstance(t, term.Move) or len(t.args) != 1:
        return "_"

    def prefix(x):
        return tuple(l for l in x.labels if l.sort != term.FEATURE)

    if prefix(t) != prefix(t.args[0]):
        return "broadcast" if isinstance(t.ix, term.Bc) else "_"
    ix = t.ix
    if isinstance(ix, term.Radix):
        if any(l.sort != term.FEATURE for l in (*ix.axes, *ix.outs)):
            return "_"
    elif isinstance(ix, term.Cat) or ix.axis.sort != term.FEATURE:
        return "_"
    if isinstance(ix, term.Aff):
        # A feature cut (both endpoints relative to the source), not a padded window.
        if not (ix.tap is None and isinstance(ix.lo, tuple) and ix.lo[:2] == ("mul", -1)
                and isinstance(ix.hi, tuple) and ix.hi[-1] == ("mul", -1, ix.axis)):
            return "_"
    return "feature"


def _shapes(op, nodes, counts, labels):

    def ref(x):
        if x not in counts:
            counts.append(x)
        return counts.index(x)

    def expr(e):
        if isinstance(e, term.Label):
            return f"at {labels[e]}"
        if isinstance(e, (int, term.Dim)):
            return f"n {ref(e)} {int(not isinstance(e, int) or e > 0)}"
        if not isinstance(e, tuple) or len(e) != 3:
            return "_"
        op, a, b = e
        if op == "=" and isinstance(b, tuple) and len(b) == 4 and b[0] == "table":
            return f"table {min(map(min, b[1]))}"
        name = {"add": "+", "floordiv": "/", "<": "<", "<=": "<=", "and": "&"}.get(op)
        return f"{name} {expr(a)} {expr(b)}" if name else "_"

    def shape(t):
        axes = [_list(labels.setdefault(l, len(labels)) for l in t.labels if sort is None or l.sort == sort)
                for sort in (None, term.KEY, term.POSITION)]
        pred = expr(t.pred) if isinstance(t, term.Pred) else "_"
        sel = f"1 {ref(t.executed_k)}" if isinstance(t, term.Sel) and t.finite else "0"
        bc = radix = pad = rename = "0"
        if isinstance(t, term.Move):
            ix = t.ix
            if isinstance(ix, term.Bc):
                bc = f"1 {labels[ix.axis]} {ref(ix.extent)}"
            if isinstance(ix, term.Radix) and len(ix.axes) == 2 and len(ix.outs) == 1:
                radix = "1 " + " ".join(str(labels[l]) for l in (*ix.axes, *ix.outs))
            if (isinstance(ix, term.Aff) and not ix.lo and not ix.fill and ix.mode == "zeros"
                    and ix.stride == 1 and ix.tap is None and isinstance(ix.hi, tuple)
                    and ix.hi[:2] == ("mod", ix.window) and len(ix.hi) == 3):
                pad = f"1 {labels[ix.axis]} {labels[ix.window]} {ref(ix.hi[2])}"
            if isinstance(ix, (term.Cat, term.Gat, term.Mod)) and ix.out is not None:
                sources = ix.axes if isinstance(ix, term.Cat) else (ix.axis,)
                rename = f"1 {labels[ix.out]} {_list(labels[l] for l in sources if l.sort == term.KEY)}"
        physical = "0"
        if isinstance(t, term.Input):
            x = op.inputs[t.index]
            layout = x.physical_layout
            if (layout is not None and len(layout) == len(t.labels) == 3 + len(x.dims)
                    and layout[3:] == x.dims and t.labels[2].sort in (term.POSITION, term.KEY)):
                physical = f"1 {labels[t.labels[2]]}"
        return " ".join((*axes, pred, sel, bc, radix, pad, _list(_samples(op, t)), _motion(t), physical, rename))

    return " ".join(map(shape, nodes))


@lru_cache(maxsize=16384)
def _reply(request):
    fields = iter(core.ask(request).split())

    def indices():
        return tuple(int(next(fields)) for _ in range(int(next(fields))))

    kind, empty, mask, zero = next(fields), next(fields), next(fields), next(fields)
    diag, addition = next(fields), next(fields)
    return (kind, empty == "1", None if mask == "_" else mask, None if zero == "_" else zero,
            indices(), indices(), indices(), indices(), indices(),
            None if diag == "_" else diag == "1", addition == "1")


@dependent
def _program(op, defn):
    counts = []
    nodes, wire, labels = program(op, defn)
    shapes = _shapes(op, nodes, counts, labels)
    return counts, wire, shapes, labels


def keys(op, defn, own=False, restriction=None):
    if not core.available():
        return Keys("unknown" if any(l.sort == term.KEY for l in defn.out.labels) else "_")
    mask = restriction is not None and restriction.hidden == "-inf"
    empty = restriction is not None and (restriction.empty or restriction.pairs is None)
    return _keys(op, defn, own, mask, empty)


@dependent
def _keys(op, defn, own, mask, empty):
    counts, wire, shapes, labels = _program(op, defn)
    facts = f"{int(own)} {int(mask)} {int(empty)}"
    reply = _reply(f"scalar.keys {wire} {len(counts)} {shapes} {facts}")
    kind, empty, masked, zero, inputs, cap, read, kept, indices, diagonal, addition = reply
    extent = tuple(counts[i] for i in cap)
    limit = ("mul", *extent) if len(extent) == 2 else extent[0] if extent else None
    ordered = list(labels)
    axes = {ordered[i].sort: ordered[i].count for i in indices}
    return Keys(kind, empty, masked, zero, inputs, limit, read, axes.get(term.KEY), axes.get(term.POSITION),
                tuple(ordered[i] for i in kept), diagonal, addition)


@lru_cache(maxsize=1024)
def _resolve(text):
    return core.ask("scalar.pass " + text).split()


def union_empty(parts, along_keys, signs):
    if not core.available():
        return True
    evidence = signs or [(False, False)] * len(parts)
    records = _list(f"{int(r.empty)} {int(nn)} {int(np)}" for r, (nn, np) in zip(parts, evidence, strict=True))
    return _resolve(f"union {int(along_keys)} {int(bool(signs))} {records}") == ["1"]


def propagate(op, held):
    """Pass the restriction chosen by the core, or explain why its pairs are underived."""
    from dataclasses import replace
    from ..primitives.base import HELD, MASKED, KeyRestriction
    if not held:
        return None
    records = _list(f"{i} {int(r.hidden == MASKED)} {int(r.empty)} {action or '_'}"
                    for i, (r, action) in enumerate(held))
    result, *args = _resolve(records)
    if result == "_":
        return None
    r = held[int(args[0])][0]
    if result == "pass":
        return replace(r, empty=args[1] == "1")
    if result == "lost":
        return KeyRestriction(None, r.hidden, f"{op.kind} {op.output.name} does not keep {HELD[r.hidden]}")
    return KeyRestriction(None, r.hidden, f"{op.kind} {op.output.name} combines {args[1]} key restrictions: "
                                          "the keys it leaves visible are not derived")
