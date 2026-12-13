"""The key projection of a definition. Labels and symbolic extents cross the wire by index."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .. import core
from . import term
from .memo import dependent
from .scalar import _list, program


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
    flow: str = "_"


def _shapes(nodes, counts, labels):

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
        return " ".join((*axes, pred, sel, bc, radix, pad, rename))

    return " ".join(map(shape, nodes))


@lru_cache(maxsize=16384)
def _reply(request):
    fields = iter(core.ask(request).split())

    def indices():
        return tuple(int(next(fields)) for _ in range(int(next(fields))))

    kind, flow, empty, mask, zero = (next(fields) for _ in range(5))
    return (kind, empty == "1", None if mask == "_" else mask, None if zero == "_" else zero,
            indices(), indices(), indices(), indices(), indices(), flow)


@dependent
def _program(op, defn):
    counts = []
    nodes, wire, labels = program(op, defn)
    shapes = _shapes(nodes, counts, labels)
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
    kind, empty, masked, zero, inputs, cap, read, kept, indices, flow = reply
    extent = tuple(counts[i] for i in cap)
    limit = ("mul", *extent) if len(extent) == 2 else extent[0] if extent else None
    ordered = list(labels)
    axes = {ordered[i].sort: ordered[i].count for i in indices}
    return Keys(kind, empty, masked, zero, inputs, limit, read, axes.get(term.KEY), axes.get(term.POSITION),
                tuple(ordered[i] for i in kept), flow)


@lru_cache(maxsize=1024)
def _resolve(text):
    return core.ask("scalar.pass " + text).split()


def propagate(op, held):
    """Pass the restriction chosen by the core, or explain why its pairs are underived."""
    from dataclasses import replace
    from ..primitives.base import HELD, MASKED, KeyRestriction
    if not held:
        return None
    if not core.available():
        return KeyRestriction(None, MASKED, "key projection unavailable", empty=True)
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
