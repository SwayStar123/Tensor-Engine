"""Coordinates and fixed affine maps of individual entries."""
from ..errors import DerivationError
from ..graph import exact_count, parameter_axes
from . import term


def _singleton(tensor, axis):
    """A recorded singleton or a unit slice along this physical axis, checked by Drop at execution."""
    layout = tensor.physical_layout
    if layout is not None and axis < len(layout) and exact_count(layout[axis]) == 1:
        return True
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
        start = 0 if index.start is None else index.start
        return index.step in (None, 1) and isinstance(start, int) and start >= 0 and index.stop == start + 1
    return isinstance(index, (tuple, list)) and len(index) == 1


def _labels(x, channel_axis):
    features = term.features(x.dims)
    if term.placement(x) is None and channel_axis == 1 and len(features) == 1:
        return (term.B, *features, term.UNPLACED)
    return term.laid_out(x, features)


def inputs(op) -> tuple[term.Term, ...]:
    x = next((t for t in op.inputs if t.physical_layout is not None), op.inputs[0])
    labels = _labels(x, op.attrs.get("channel_axis"))
    if len(op.inputs) == 1:
        return (term.Input(labels, 0),)
    singles = [{k for k, lab in enumerate(labels) if lab.sort in (term.BATCH, term.POSITION)
                and _singleton(tensor, k)} for tensor in op.inputs]
    common = set.intersection(*singles)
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
    from ..counts import count_scale
    from ..exponents import ONE
    count = ONE
    for axis in axes:
        peers = [x.physical_layout for x in op.inputs if not _singleton(x, axis)]
        layout = next((p for p in peers if p is not None and axis < len(p)), None)
        if layout is None:
            return None
        scales = count_scale(graph, layout[axis])
        if not scales or len(scales) != 1:
            return None
        count += scales[0]
    return count


def parameter_labels(x, dims, channel_axis=None):
    """Match logical occurrences to the axes the executor will broadcast against, not just to equal sizes."""
    features = term.features(x.dims)
    labels = _labels(x, channel_axis)
    if channel_axis is not None:
        if len(dims) == 1 and -len(labels) <= channel_axis < len(labels):
            channel = labels[channel_axis]
            before = labels[:channel_axis] if channel_axis >= 0 else labels[channel_axis:]
            if term.UNPLACED not in before and channel.sort == term.FEATURE and channel.dim == dims[0]:
                return (channel,)
        raise DerivationError(f"{x.name}: channel axis {channel_axis} does not bind the parameter's feature")
    # Gain inserts singleton axes among the logical features; bias and lerp only allow a suffix.
    axes = parameter_axes(x.dims, dims, x.name)
    start = len(labels) - len(features)
    if any(start + k < 0 or labels[start + k] != features[k] for k in axes):
        raise DerivationError(f"{x.name}: parameter broadcast would not read the declared feature axes "
                              "in the executed layout")
    return tuple(features[k] for k in axes)


def weight(op) -> term.Param:
    labels = parameter_labels(op.inputs[0], op.param.out_dims, op.attrs.get("channel_axis"))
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
