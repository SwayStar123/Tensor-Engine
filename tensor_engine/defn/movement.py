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


def missing_winner(op, out):
    """Some window may select only padding, making its maximum negative infinity."""
    return any(isinstance(t, term.Red) and t.first is not None and winner_source(op, t) is None
               for t in term.walk(out))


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
