"""Coordinates and fixed affine maps of individual entries."""
from dataclasses import replace

from ..exponents import ONE, is_mono
from ..graph import Dim, exact_count, parameter_axes
from . import term


def _unit_slice(start, stop, step):
    start = 0 if start is None else start
    return step in (None, 1) and isinstance(start, int) and start >= 0 and stop == start + 1


def _singleton(tensor, axis):
    """A recorded singleton or a unit slice along this physical axis, checked by Drop at execution."""
    layout = tensor.physical_layout
    if layout is not None and axis < len(layout):
        extent = layout[axis]
        if exact_count(extent) == 1:
            return True
        if isinstance(extent, tuple) and extent[0] == "slice":
            return _unit_slice(*extent[2:])
    if tensor.producer is None:
        return False
    attrs = tensor.producer.attrs
    pick = attrs.get("position_index")
    if pick is None:
        pick = attrs.get("physical_index")
    if pick is None or not isinstance(pick[0], int):
        return False
    parent = tensor.producer.inputs[0].physical_layout
    pos = pick[0] if pick[0] >= 0 or parent is None else len(parent) + pick[0]
    if pos != axis:
        return False
    index = pick[1]
    if isinstance(index, slice):
        return _unit_slice(index.start, index.stop, index.step)
    return isinstance(index, (tuple, list)) and len(index) == 1


def _peer(op, axis, graph=None):
    """A proved scale of the executed broadcast axis, not the singleton that is copied onto it."""
    from ..counts import count_scale
    peers = [x.physical_layout for x in op.inputs if not _singleton(x, axis)]
    sizes = set()
    for layout in peers:
        if layout is None or axis >= len(layout):
            return None
        extent = layout[axis]
        if is_mono(extent):
            sizes.add(extent)
        elif isinstance(extent, Dim):
            sizes.add(extent.size)
        elif exact_count(extent) is not None:
            sizes.add(ONE)
        elif graph is not None and (scales := count_scale(graph, extent)):
            sizes.update(scales)
        else:
            return None
    return next(iter(sizes)) if len(sizes) == 1 else None


def inputs(op) -> tuple[term.Term, ...]:
    x = next((t for t in op.inputs if t.physical_layout is not None), op.inputs[0])
    features = term.features(x.dims)
    channel = op.attrs.get("channel_axis")
    labels = term.laid_out(x, features)
    if x.physical_layout is None and x.placement is None and channel == 1:
        labels = (term.B, *features, term.UNPLACED)
    if len(op.inputs) == 1:
        return (term.Input(labels, 0),)
    singles = [{k for k, lab in enumerate(labels) if lab.sort in (term.BATCH, term.POSITION)
                and _singleton(tensor, k)} for tensor in op.inputs]
    common = set.intersection(*singles)
    copies = set.union(*singles) - common
    labels = tuple(replace(l, count=_peer(op, k)) if k in copies else l for k, l in enumerate(labels))
    args = []
    for i, axes in enumerate(singles):
        copy = axes - common
        source = tuple(term.Label(f"singleton{k}:{i}", lab.sort, extent=1) if k in copy else lab
                       for k, lab in enumerate(labels))
        value = term.Input(source, i)
        for k in sorted(copy):
            slot, lab = source[k], labels[k]
            kept = tuple(l for l in value.labels if l != slot)
            value = term.move(kept, term.Drop(slot), value)
            value = term.move((*labels[:k + 1], *source[k + 1:]), term.Bc(lab, lab), value)
        args.append(value)
    return tuple(args)


def broadcasts(defn):
    """The axes expanded to a peer's extent, per input."""
    axes = {}
    for value in term.walk(defn.out):
        if not isinstance(value, term.Move) or not isinstance(value.ix, term.Bc):
            continue
        if value.ix.axis != value.ix.extent:
            continue
        source = value
        while isinstance(source, term.Move) and isinstance(source.ix, (term.Drop, term.Bc)):
            source, = source.args
        if isinstance(source, term.Input):
            axes.setdefault(source.index, set()).add(value.labels.index(value.ix.axis))
    return axes


def copies(op, graph, axes):
    sizes = [_peer(op, k, graph) for k in axes]
    return None if None in sizes else sum(sizes, ONE)


def weight(op) -> term.Param:
    """A learned multiplier or shift along the input axes it indexes, matching repeated dims from the right."""
    x = op.inputs[0]
    features = term.features(x.dims)
    channel = op.attrs.get("channel_axis")
    # A logical singleton position need not have an executed axis (a batch of vectors).
    layout = x.placement or x.physical_layout
    if channel is not None and layout is not None and (layout[channel],) == op.param.out_dims:
        labels = (term.laid_out(x, features)[channel],)
    else:
        axes = parameter_axes(x.dims, op.param.out_dims, op.output.name)
        labels = tuple(features[k] for k in axes)
    return term.Param(labels, tuple(("out_dims", j) for j in range(len(labels))))


def same_coordinates(out: term.Term, *, layout=False) -> bool:
    """Every input occurs in the output layout, combined only coordinatewise. A statistic can mix entries
    without changing the layout; a constant can borrow just the shape."""
    live = set()
    for t in term.walk(out):
        if isinstance(t, term.Input):
            if t.labels != out.labels:
                return False
        elif any(a in live for a in t.operands):
            if not isinstance(t, (term.Co, term.Stop, term.Fold)) and not (layout and isinstance(t, term.Red)):
                return False
        else:
            continue
        live.add(t)
    return out in live or layout and isinstance(out, term.Const) and out.like is not None


def peer_source(t):
    """A singleton expanded to a peer's matching axis without a permutation."""
    match t:
        case term.Move(ix=term.Bc(axis=dst, extent=n), args=(
                term.Move(ix=term.Drop(axis=src), args=(x,)) as dropped,)) if (
                    n == dst and dst.sort == src.sort and dst.sort in (term.BATCH, term.POSITION)
                    and src.extent == 1 and src in x.labels
                    and tuple(l for l in x.labels if l != src) == dropped.labels
                    and tuple(dst if l == src else l for l in x.labels) == t.labels):
            return x
    return None


def implicit(out):
    """Leave a singleton slot's repetitions to the array kernel. Slot norms take a maximum over those repetitions."""
    from dataclasses import replace
    if not isinstance(out, (term.Co, term.Fold)):
        return out
    rewritten = {}
    for t in term.walk(out):
        match t:
            case term.Move() if (x := peer_source(t)):
                rewritten[t] = rewritten.get(x, x)
            case term.Co() if any(a in rewritten for a in t.args):
                rewritten[t] = replace(t, args=tuple(rewritten.get(a, a) for a in t.args))
            case term.Red() if t.arg in rewritten:
                rewritten[t] = replace(t, arg=rewritten[t.arg])
            case term.Fold() if t.step in rewritten or t.stream in rewritten:
                rewritten[t] = replace(t, step=rewritten.get(t.step, t.step), stream=rewritten.get(t.stream, t.stream))
    return rewritten.get(out, out)
