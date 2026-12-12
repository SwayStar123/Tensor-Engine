"""Structural facts about contractions and reductions."""
from __future__ import annotations

from ..graph import Dim
from . import term


def contracts(t: term.Term) -> bool:
    return isinstance(t, (term.Red, term.Rec)) or isinstance(t, term.Ein) and bool(summed(t))


def output_layout(op, defn: term.Defn):
    """Carry one input's physical axes through a contraction, replacing features by their output dims."""
    x, = op.inputs
    layout = x.physical_layout
    if layout is None:
        return None
    nodes = term.walk(defn.out)
    if not any(map(contracts, nodes)) or any(isinstance(t, term.Move) and not isinstance(t.ix, term.Bc)
                                             for t in nodes):
        return None
    inputs = [t for t in nodes if isinstance(t, term.Input)]
    if len(inputs) != 1:
        return None
    source, result = inputs[0].labels, defn.out.labels
    if source == result and x.dims == op.output.dims:
        return layout
    # Trailing features may follow a whole run of positions under one label.
    start = len(layout) - len(x.dims)
    leading = source[:len(source) - len(x.dims)]
    if (start >= 0 and layout[start:] == x.dims and all(l.sort != term.FEATURE for l in leading)
            and result[:len(leading)] == leading and tuple(l.dim for l in result[len(leading):]) == op.output.dims):
        return (*layout[:start], *op.output.dims)
    if len(source) != len(layout) or any(l.dim != d for l, d in zip(source, layout) if l.sort == term.FEATURE):
        return None
    axes = dict(zip(source, layout))
    axes.update((t.ix.axis, t.ix.extent) for t in nodes if isinstance(t, term.Move))
    out = []
    for lab in result:
        if lab.sort == term.FEATURE:
            out.append(lab.dim)
        elif lab in axes:
            out.append(axes[lab])
        elif isinstance(lab.extent, term.Label) and lab.extent in axes:
            out.append(axes[lab.extent])
        elif isinstance(lab.extent, int):
            out.append(lab.extent)
        else:
            return None
    return tuple(out)


def tap_counts(defn: term.Defn):
    """A window contracted with a tap parameter supplies the taps claim's count."""
    from ..crossover import BaseCount
    for t in term.walk(defn.out):
        if not isinstance(t, term.Ein):
            continue
        for a in t.args:
            if isinstance(a, term.Move) and isinstance(a.ix, term.Aff):
                tap = a.ix.tap
                if (tap is not None and tap not in t.labels and isinstance(a.ix.kernel, Dim)
                        and any(isinstance(w, term.Param) and tap in w.labels for w in t.args)):
                    k = a.ix.kernel
                    yield BaseCount("taps", f"taps {k.name}", k.size, k.base_size)


def summed(t):
    """The axes bound by a reduction or contraction."""
    if isinstance(t, term.Red):
        return t.over
    return tuple(dict.fromkeys(lab for a in t.args for lab in a.labels if lab not in t.labels))
