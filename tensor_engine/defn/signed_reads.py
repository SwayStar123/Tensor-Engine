"""Codec for Core.SignedReads: local affine actions in the executed storage frame.

A node lists its consumers. Losses and any unmodelled use start fresh, arbitrary
cotangents; only the core composes the maps or combines paths.
"""
from collections import defaultdict
from fractions import Fraction

from .. import core, rule_memo
from ..exponents import ONE
from . import term
from .memo import term_for
from .reads import _literal


def _scalar(op, definition, t):
    if isinstance(t, term.Fac) and op.has_factor and op.factor == ONE and not definition.normalise:
        base = op.attrs.get("base_factor", 1.)
        if _literal(base):
            return core._fraction(Fraction(float(base)))
    if type(t) is term.Const and not t.labels and t.table is None and _literal(t.value):
        return core._fraction(Fraction(t.value))
    return None


def _action(op, definition, t, i):
    """Scalar action and the changed input label, if any. A gather's unary
    index function is arbitrary and local to this instruction."""
    if isinstance(t, term.Co):
        if t.fn in ("add", "sub", "mul") and len(t.args) == 2:
            if t.fn == "mul":
                q = _scalar(op, definition, t.args[1 - i])
                return None if q is None else (f"mul {q}", {})
            return ("add" if t.fn == "add" else f"sub {i}"), {}
        if t.fn == "neg" and len(t.args) == 1:
            return "neg", {}
    if isinstance(t, term.Move) and len(t.args) == 1:
        ix = t.ix
        if isinstance(ix, term.Bc) or isinstance(ix, term.Radix) and not ix.axes:
            return "copy", {}
        if isinstance(ix, term.Drop):
            return "copy", {ix.axis: (None, False)}
        if isinstance(ix, (term.Mod, term.Gat)):
            return "copy", {ix.axis: (ix.out, True)}
    return None


def _edge(j, labels, source, action):
    if action is None or any(l == term.UNPLACED or l.sort == term.STORAGE for l in labels):
        return None
    if len(set(labels)) != len(labels):
        return None
    code, changes = action
    slots = {lab: i + 1 for i, lab in enumerate(labels)}
    axes = []
    for lab in source:
        target, unary = changes.get(lab, (lab, False))
        if target is not None and target not in slots:
            return None
        axes.append(f"{slots.get(target, 0)} {int(unary)}")
    return " ".join((str(j), code, str(len(axes)), *axes))


def _query(graph, cut):
    from ..primitives import of

    nodes, slots, ranks = [], {}, {}
    uses = defaultdict(list)

    def bind(x, value):
        # Never compose slots across inconsistent storage frames.
        rank = len(value.labels)
        if ranks.setdefault(x, rank) != rank:
            uses[x].append(None)

    def put(edges):
        j = len(nodes)
        nodes.append(" ".join((str(len(edges)), *edges)) if edges and None not in edges else "0")
        return j

    for t in graph.loss_inputs:
        uses[t].append(None)
    for op in reversed(graph.ops):
        y = op.output
        definition = term_for(of(op), op)
        if definition is not None:
            bind(y, definition.out)
        slots[y] = put(uses[y])
        if definition is None or op.stream_role is not None:
            for x in op.inputs:
                uses[x].append(None)
            continue
        out = definition.out
        local, linked = defaultdict(list), set()
        for t in reversed(term.walk(out)):
            j = slots[y] if t is out else put(local[t])
            if isinstance(t, term.Input):
                x = op.inputs[t.index]
                linked.add(t.index)
                bind(x, t)
                link = None if t.one_hot or (id(op), t.index) in cut else ("copy", {})
                uses[x].append(_edge(j, t.labels, t.labels, link))
            for i, a in enumerate(term.children(t)):
                local[a].append(_edge(j, t.labels, a.labels, _action(op, definition, t, i)))
        for i, x in enumerate(op.inputs):
            if i not in linked:
                uses[x].append(None)
    for t in graph.tensors.values():
        if t.producer is None:
            slots[t] = put(uses[t])
    reply = core.ask(" ".join(("reads.signed", str(len(nodes)), *nodes)))
    return frozenset(t for t, j in slots.items() if reply[j] == "1")


def cancelled(graph, cut=frozenset()):
    """Tensors with identically zero total demand, never a proof of a live read."""
    if not core.available():
        return frozenset()
    return rule_memo.once(("signed reads", graph, cut), graph, lambda: _query(graph, cut))
