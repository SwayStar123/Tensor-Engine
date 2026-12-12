"""The key projection of a definition. Labels and symbolic extents cross the wire by index."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .. import core
from . import term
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


def _shapes(nodes, counts):
    labels = {}

    def ref(x):
        counts.append(x)
        return len(counts) - 1

    def expr(e):
        if isinstance(e, term.Label):
            return "q" if e.sort == term.POSITION else e.sort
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
        bc = f"1 {ref(t.ix.extent)}" if isinstance(t, term.Move) and isinstance(t.ix, term.Bc) else "0"
        return " ".join((*axes, pred, sel, bc))

    return " ".join(map(shape, nodes))


@lru_cache(maxsize=16384)
def _reply(request):
    fields = iter(core.ask(request).split())

    def indices():
        return tuple(int(next(fields)) for _ in range(int(next(fields))))

    kind, empty, mask, zero = next(fields), next(fields), next(fields), next(fields)
    return kind, empty == "1", None if mask == "_" else mask, None if zero == "_" else zero, indices(), indices(), indices()


def keys(op, defn, own=False, restriction=None):
    if defn is None:
        return Keys()
    if not core.available():
        return Keys("unknown" if any(l.sort == term.KEY for l in defn.out.labels) else "_")
    counts = []
    nodes, wire, _ = program(op, defn)
    shapes = _shapes(nodes, counts)
    mask = restriction is not None and restriction.hidden == "-inf"
    empty = restriction is not None and (restriction.empty or restriction.pairs is None)
    facts = f"{int(own)} {int(mask)} {int(empty)}"
    kind, empty, masked, zero, inputs, cap, read = _reply(f"scalar.keys {wire} {shapes} {facts}")
    extent = tuple(counts[i] for i in cap)
    limit = ("mul", *extent) if len(extent) == 2 else extent[0] if extent else None
    axes = {l.sort: l.count for t in nodes for l in t.labels}
    return Keys(kind, empty, masked, zero, inputs, limit, read, axes.get(term.KEY), axes.get(term.POSITION))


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


def retained_keys(out):
    """Trace a surviving key axis back through joins and selections that keep a key per column."""
    keys = {lab for lab in out.labels if lab.sort == term.KEY}
    if keys:
        for t in reversed(term.walk(out)):
            if not isinstance(t, term.Move):
                continue
            ix = t.ix
            if isinstance(ix, term.Cat) and ix.out in keys:
                keys.update(l for l in ix.axes if l.sort == term.KEY)
            if isinstance(ix, (term.Gat, term.Mod)) and ix.out in keys and ix.axis.sort == term.KEY:
                keys.add(ix.axis)
    return keys
