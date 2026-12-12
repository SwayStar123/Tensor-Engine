"""Storage axes as term labels."""
from __future__ import annotations

from dataclasses import replace

from ..graph import Dim
from ..exponents import ONE, is_mono
from ..physical_layout import expanded
from . import term


def axes(before, pairwise=False, tag=""):
    """A distinct label for each storage axis, with packed feature axes naming their factors."""
    dims = tuple(d for d in expanded(before) if isinstance(d, Dim))
    features = tuple(replace(f, name=f.name + tag) for f in term.features(dims))
    return term.bind_axes(before, dims, features, pairwise=pairwise, tag=tag)


def at(axis):
    """The addressed axis and its known neighbours, with an unplaced run on the other side."""
    count = axis + 1 if axis >= 0 else -axis
    slots = tuple(term.Label(f"axis{i}", term.STORAGE) for i in range(count))
    return (*slots, term.UNPLACED) if axis >= 0 else (term.UNPLACED, *slots)


def physical_labels(x):
    from ..primitives.base import laid_out_pairwise
    labels = term.bind_axes(x.physical_layout, x.dims, term.features(x.dims), pairwise=laid_out_pairwise(x))
    return tuple(replace(lab, count=size if is_mono(size) else ONE) if lab.sort in (term.POSITION, term.KEY) else lab
                 for lab, size in zip(labels, x.physical_layout, strict=True))



def window(out):
    """An exposed tap axis, possibly packed with the channels or followed by a spatial flatten."""
    while isinstance(out, term.Move) and isinstance(out.ix, term.Radix):
        out = out.args[0]
    if isinstance(out, term.Move) and isinstance(out.ix, term.Aff) and out.ix.tap is not None:
        return out.ix
    return None


def physical(op, out):
    """The maps that convert from and to physical storage: an exposed window or a recorded spatial input."""
    return window(out) is not None or "input_sizes" in op.attrs and "input_shape" in op.attrs


def copies(out):
    """Each broadcast feature is new, or folded into an existing feature as its low digits."""
    axes = {}
    for t in term.walk(out):
        match t:
            case term.Input():
                axes.update((l, l.dim) for l in t.labels if l.sort == term.FEATURE)
            case term.Move(ix=term.Bc(axis=l)) if l.sort == term.FEATURE:
                axes[l] = None
            case term.Move(ix=term.Radix(axes=(src, extra), outs=(dst,))) if src in axes and axes.get(extra, 0) is None:
                axes[dst] = axes[src]
            case _:
                return None
    return [(l.dim, axes[l]) for l in out.labels if l.sort == term.FEATURE]



def view(op, out):
    """Regroup or select coordinates without duplicating them. A physical identity may have no index steps."""
    if isinstance(out, term.Input):
        return bool(op.attrs.get("physical_identity"))
    while isinstance(out, term.Move) and isinstance(out.ix, (term.Gat, term.Radix, term.Aff)):
        if isinstance(out.ix, term.Aff) and (out.ix.tap is not None or out.ix.fill):
            return False
        out = out.args[0]
    return isinstance(out, term.Input)


def selects_positions(out):
    """A gather of whole positions can change the population, but preserves a bound on each row."""
    return any(isinstance(n, term.Move) and isinstance(n.ix, term.Gat) and n.ix.axis.sort in (
        term.POSITION, term.KEY) for n in term.walk(out))


def keeps_positions(out):
    """A regroup within a position reindexes features alone and leaves each other label in place."""
    while isinstance(out, term.Move):
        x, = out.args
        if isinstance(out.ix, term.Radix):
            if any(l.sort != term.FEATURE for l in (*out.ix.axes, *out.ix.outs)):
                return False
            if not out.ix.axes and any(l.sort != term.FEATURE and x.labels[i] != l
                                       for i, l in enumerate(out.labels)):
                return False
        elif not isinstance(out.ix, term.Aff) or out.ix.axis.sort != term.FEATURE:
            return False
        out = x
    return isinstance(out, term.Input)


def pads(out):
    """A nonzero fill can introduce a distinct position law. Negative padding only crops."""
    for node in term.walk(out):
        if isinstance(node, term.Move) and isinstance(node.ix, term.Aff) and node.ix.fill:
            if any(not isinstance(n, int) or n > 0 for n in (node.ix.lo, node.ix.hi)):
                return True
    return False


def _bin(mask, src):
    """The adaptive interval intersecting this bin, in units of 1/output_size."""
    if not isinstance(mask, term.Pred):
        return False
    match mask.pred:
        case ("and", ("<", ("mul", term.Label() as dst, n), ("mul", ("add", i, 1), size)), other):
            return (n == ("size", src) and i == src and isinstance(size, int) and size > 0
                    and dst.extent == size and dst != src
                    and other == ("<", ("mul", src, size), ("mul", ("add", dst, 1), n)))
    return False


def _frame(op, mask, tap, source):
    """A fixed tap mask and the window whose points it bounds. The kernel requires nonempty spatial axes."""
    from .. import core
    if not isinstance(mask, term.Pred) or not core.available():
        return None
    match mask.pred:
        case ("and", ("<=", low, ("add", ("mul", term.Label() as win, stride),
                                   ("mul", j, dilation), shift) as offset),
              ("<", same, ("add", ("size", term.Label() as src), pad))):
            if (j != tap or offset != same or low != -pad or pad < 0 or shift > 0
                    or not isinstance(tap.extent, int) or not isinstance(win.extent, tuple)
                    or win.extent[:-1] != ("pool", src, tap.extent, stride, -shift, dilation)):
                return None
            extent = src.extent
            layout = op.attrs.get("input_shape")
            if layout and source is not None and len(layout) == len(source.labels) and src in source.labels:
                extent = layout[source.labels.index(src)]
            n = extent if isinstance(extent, int) else 1
            if n > 0 and core.ask(f"scalar.taps {-shift} {dilation} {tap.extent} {n}") == "1":
                return src, win, stride, dilation, -shift
    return None


def count_mask(op, node):
    """A product of nonempty indicator sums is a positive integer."""
    if isinstance(node, term.Red) and node.how == "sum" and len(node.over) == 1 and node.groups == 1:
        axis, = node.over
        return _bin(node.arg, axis) or _frame(op, node.arg, axis, None) is not None
    if isinstance(node, term.Co) and node.fn == "mul":
        return all(isinstance(a, term.Const) and a.value == 1 or count_mask(op, a) for a in node.args)
    return False


def winner_source(op, node):
    """A maximum copies a payload, not a padding entry, only with a real witness in every window."""
    if not isinstance(node, term.Red) or node.how != "max" or node.first is None or node.groups != 1:
        return None
    x, mask = node.arg, node.first
    if len(node.over) == 1 and _bin(mask, node.over[0]) and isinstance(x, term.Co) and x.fn == "where":
        return x.args[1] if x.args[0] is mask else None
    frames = []
    for tap in reversed(node.over):
        if not (isinstance(mask, term.Co) and mask.fn == "mul" and isinstance(x, term.Move)
                and isinstance(x.ix, term.Aff) and x.ix.tap == tap):
            return None
        mask, predicate = mask.args
        frames.append((x.ix, predicate))
        x, = x.args
    if not isinstance(mask, term.Const) or mask.value != 1 or not isinstance(x, term.Input):
        return None
    for ix, predicate in frames:
        if (_frame(op, predicate, ix.tap, x) != (ix.axis, ix.window, ix.stride, ix.dilation, ix.lo)
                or ix.kernel != ix.tap.extent or ix.reverse or ix.mode != "zeros" or predicate.pred[1][1] != 0):
            return None
    return x
