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
    labels = term.laid_out(x, term.features(x.dims))
    return tuple(replace(lab, count=size if is_mono(size) else ONE) if lab.sort == term.POSITION else lab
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


def pooling(out):
    """A window maximum or a normalised sum, not a sum selecting one slot during a resize."""
    match out:
        case term.Red(how="max"):
            return out
        case term.Co(fn="div", args=(term.Red(how="sum") as total, _)):
            return total
    return None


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


def extents(out, size):
    """A join fixes its output feature's size to the sum of its parts."""
    if isinstance(out, term.Move) and isinstance(out.ix, term.Cat):
        join = out.ix
        if join.out.sort == term.FEATURE and join.axes and all(l.dim is not None for l in join.axes):
            return {join.out.dim.name: sum(size(l.dim) for l in join.axes)}
    return {}


def validate(out, op, size):
    """Check joins, integral repetitions and ranges read from parameter storage."""
    if axes := extents(out, size):
        axis = out.ix.out.dim
        if size(axis) != axes[axis.name]:
            raise ValueError(f"concat {op.output.name}: output feature extent {size(axis)} does not equal "
                             f"the sum of input extents {axes[axis.name]}")
    if isinstance(out, term.Move) and (pairs := copies(out)):
        from ..primitives.expand import check_repeat
        for dst, src in pairs:
            if src is not None:
                check_repeat(f"expand {op.output.name}", src, dst, size(src), size(dst))
    match out:
        case term.Co(fn="add", args=(_, term.Move(ix=term.Aff() as crop, args=(term.Param(),)))):
            from ..primitives.bias import Bias
            Bias._slice_bounds(op, size(crop.axis.dim), size(crop.window.dim))
        case term.Co(fn="add", args=(_, term.Ein(args=(
                term.Pred(pred=("=", axis, ("table", index, _, _))), term.Param() as table)))) if axis in table.labels:
            if max(row for keys in index for row in keys) >= size(axis.dim):
                raise ValueError(f"score bias {op.output.name}: its index table reads beyond the {axis.dim} rows")
