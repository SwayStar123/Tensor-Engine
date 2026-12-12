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


def copies(out):
    """Each broadcast feature is new, or folded into an existing feature as its low digits."""
    plan = repeated_axes(out)
    if not plan or not isinstance(plan[0], term.Input):
        return None
    source, slots = plan
    dims = tuple(l.dim for l in source.labels if l.sort == term.FEATURE)
    outputs = (l.dim for l in out.labels if l.sort == term.FEATURE)
    return [(d, None if i is None else dims[i]) for d, i in zip(outputs, slots, strict=True)]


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


def repeated_axes(out):
    """The inverse incidence of an insertion or a whole-axis repeat, cutting at its operand."""
    x = out
    origins = {l: l for l in out.labels if l.sort == term.FEATURE}
    while isinstance(x, term.Move) and len(x.args) == 1:
        arg, = x.args
        match x.ix:
            case term.Bc(axis=dst, extent=count) if (
                    dst.sort == term.FEATURE and dst.dim is not None and count in (dst.dim, dst.dim.extent)
                    and tuple(l for l in x.labels if l != dst) == arg.labels):
                src = None
            case term.Radix(axes=(src, extra), outs=(dst,), extents=()) if (
                    isinstance(arg, term.Move) and src.dim is not None and dst.dim is not None
                    and arg.ix == term.Bc(extra, ("floordiv", dst.dim, src))
                    and extra.count == dst.dim.size - src.dim.size and dst in x.labels):
                k = x.labels.index(dst)
                if (arg.labels != (*x.labels[:k], src, extra, *x.labels[k + 1:])
                        or arg.args[0].labels != (*x.labels[:k], src, *x.labels[k + 1:])):
                    return None
                arg = arg.args[0]
            case _:
                break
        origins = {l: src if before == dst else before for l, before in origins.items()}
        x = arg
    if x is out and not isinstance(x, term.Input):
        return None
    features = tuple(l for l in x.labels if l.sort == term.FEATURE)
    if tuple(l for l in origins.values() if l is not None) != features:
        return None
    return x, tuple(None if l is None else features.index(l) for l in origins.values())
