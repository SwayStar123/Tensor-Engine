"""Physical axes carried by terms that move entries."""
from __future__ import annotations

from dataclasses import replace

from ..graph import Dim, conv_extent
from ..physical_layout import expanded, factors, fixed_extent
from . import term


def axes(before, pairwise=False, tag=""):
    """A distinct label for each storage axis, with packed feature axes naming their factors."""
    dims = tuple(d for d in expanded(before) if isinstance(d, Dim))
    features = iter(replace(f, name=f.name + tag) for f in term.features(dims))
    labels = []
    for i, a in enumerate(before):
        if a == "batch":
            label = term.B
        elif isinstance(a, Dim):
            label = next(features)
        elif len(factors(a)) > 1:
            label = term.Label(f"packed{i}{tag}", term.FEATURE, extent=a, packed=tuple(next(features) for _ in factors(a)))
        else:
            label = term.Label(f"p{i}{tag}", term.KEY if pairwise and i == 2 else term.POSITION,
                               extent=a if isinstance(a, int) else "infer")
        labels.append(label)
    return tuple(labels)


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


def _extent(expr, axes):
    if isinstance(expr, term.Label):
        values = axes[expr]
        return values[0] if len(values) == 1 else ("mul", *values)
    if isinstance(expr, tuple):
        return tuple(_extent(a, axes) for a in expr)
    return expr


def _windows(ix, source):
    frames = ix.frames()
    if len(frames) != len(source):
        return None
    result = []
    for n, (lo, hi, s, d, k) in zip(source, frames):
        if ix.tap is None and (s, d, k) == (1, 1, 1):
            result.append(fixed_extent(("add", n, lo, hi)))
        elif ix.window.extent != "infer":
            result.append(fixed_extent(_extent(ix.window.extent, {ix.axis: (n,)})))
        elif lo != hi:
            return None
        elif len(frames) == 1:
            result.append(conv_extent(n, k, s, lo, d))
        else:
            result.append(("conv", n, k, s, lo, d))
    return tuple(result)


def output_layout(op, defn):
    """A verified storage layout, leaving selections without an established position extent unplaced."""
    out = defn.out
    if isinstance(out, term.Move) and isinstance(out.ix, term.Cat):
        return _join(op, out)
    if len(op.inputs) != 1:
        return None
    nodes = term.walk(out)
    sources = [t for t in nodes if isinstance(t, term.Input)]
    if len(sources) != 1 or any(isinstance(t, (term.Ein, term.Rec, term.Param)) for t in nodes):
        return None
    layout = op.attrs.get("input_shape") or op.inputs[0].physical_layout
    axes = _source(sources[0].labels, layout)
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
                    if size == "infer" and len(ix.axes) == 1 and len(ix.outs) == 1 and ix.axes[0] in axes:
                        size = ("mul", *axes[ix.axes[0]])
                    axes[lab] = (_extent(size, axes),)
        if isinstance(ix, term.Aff):
            if ix.axis.sort == term.BATCH:
                return None
            if ix.axis.sort == term.POSITION:
                windows = _windows(ix, axes.get(ix.axis, ()))
                if windows is None:
                    return None
                axes[ix.window] = windows
    layout = []
    for lab in out.labels:
        if lab.packed:
            layout.append(("mul", *(l.dim for l in lab.packed)))
        elif lab.sort == term.FEATURE and lab.dim is not None:
            layout.append(lab.dim)
        elif lab.sort == term.POSITION and lab.extent != "infer" and lab not in axes:
            layout.append(fixed_extent(_extent(lab.extent, axes)))
        elif lab in axes:
            layout.extend(axes[lab])
        else:
            return None
    return tuple(layout)
