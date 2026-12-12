"""Physical axes carried by terms that move entries."""
from __future__ import annotations

from ..physical_layout import factors
from . import term


def keeps_entries(out):
    """Row-major views and permutations move every entry once; selections and broadcasts need not."""
    while isinstance(out, term.Move) and isinstance(out.ix, term.Radix):
        out = out.args[0]
    return isinstance(out, term.Input)


def _source(labels, layout):
    if layout is None:
        return None
    positions = [l for l in labels if l.sort == term.POSITION]
    axes, start = {}, 0
    for lab in labels:
        n = len(layout) - len(labels) + 1 if positions == [lab] else 1
        if n < 0 or start + n > len(layout):
            return None
        values = tuple(layout[start:start + n])
        if lab.sort == term.FEATURE and factors(values[0]) != tuple(l.dim for l in lab.packed or (lab,)):
            return None
        axes[lab] = values
        start += n
    return axes if start == len(layout) else None


def _join(op, t):
    ix = t.ix
    if ix.out.sort == term.FEATURE:
        return None
    parts = ix.axes or (ix.out,) * len(t.args)
    axes = {}
    sizes = []
    for arg, part in zip(t.args, parts):
        if not isinstance(arg, term.Input):
            return None
        own = _source(arg.labels, op.inputs[arg.index].physical_layout)
        if own is None or len(own[part]) != 1:
            return None
        sizes.extend(own.pop(part))
        if axes and axes != own:
            return None
        axes = own
    axes[ix.out] = (("add", *sizes),)
    return tuple(d for l in t.labels for d in axes[l])


def output_layout(op, defn):
    """A verified storage layout, leaving selections without an established position extent unplaced."""
    out = defn.out
    if isinstance(out, term.Move) and isinstance(out.ix, term.Cat):
        return _join(op, out)
    if len(op.inputs) != 1:
        return None
    nodes = term.walk(out)
    sources = [t for t in nodes if isinstance(t, term.Input)]
    if len(sources) != 1 or not any(isinstance(t, term.Move) for t in nodes):
        return None
    axes = _source(sources[0].labels, op.inputs[0].physical_layout)
    if axes is None:
        return None
    for t in nodes:
        if not isinstance(t, term.Move):
            continue
        ix = t.ix
        if isinstance(ix, term.Gat):
            return None
        if isinstance(ix, term.Radix):
            for lab, size in zip(ix.outs, ix.extents):
                if lab.sort == term.POSITION:
                    axes[lab] = (size,)
        if isinstance(ix, term.Aff) and ix.axis.sort != term.FEATURE:
            return None
    layout = []
    for lab in out.labels:
        if lab.packed:
            layout.append(("mul", *(l.dim for l in lab.packed)))
        elif lab.sort == term.FEATURE and lab.dim is not None:
            layout.append(lab.dim)
        elif lab in axes:
            layout.extend(axes[lab])
        else:
            return None
    return tuple(layout)
