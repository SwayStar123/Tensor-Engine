"""Coordinates and fixed affine maps of individual entries."""
from dataclasses import replace

from ..errors import DerivationError
from ..exponents import ONE, is_mono
from ..graph import Dim, exact_count, parameter_axes
from . import term


def _unit_slice(start, stop, step):
    start = 0 if start is None else start
    return step in (None, 1) and isinstance(start, int) and start >= 0 and stop == start + 1


def singleton(tensor, axis):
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


def _peer(op, axis, graph):
    """A proved scale of the executed broadcast axis, not the singleton that is copied onto it."""
    from ..counts import count_scale, largest_scale
    peers = [x.physical_layout for x in op.inputs if not singleton(x, axis)]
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
        elif graph is not None and extent is not None:
            sizes.add(largest_scale(count_scale(graph, extent)))
        else:
            return None
    return next(iter(sizes)) if len(sizes) == 1 else None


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
                and singleton(tensor, k)} for tensor in op.inputs]
    common = set.intersection(*singles)
    copies = set.union(*singles) - common
    labels = tuple(replace(l, count=_peer(op, k, op.counts)) if k in copies else l for k, l in enumerate(labels))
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
        if not isinstance(value, term.Move):
            continue
        match value.ix:
            case term.Bc(axis=target, extent=bound) if target == bound:
                pass
            case term.Mod(axis=src, out=target, extent=("broadcast", *parts)) if (
                    src.extent == 1 and any(p.extent != 1 for p in parts)):
                pass
            case _:
                continue
        source = value
        while isinstance(source, term.Move) and isinstance(source.ix, (term.Drop, term.Bc, term.Mod)):
            source, = source.args
        if isinstance(source, term.Input):
            axes.setdefault(source.index, set()).add(value.labels.index(target))
    return axes


def copies(op, graph, axes):
    sizes = [_peer(op, k, graph) for k in axes]
    return None if None in sizes else sum(sizes, ONE)


def pullback(op, defn, gradients, assumptions):
    """Sum a pointwise cotangent over the same copies its arithmetic accumulation counts."""
    from .. import claims
    from ..assumptions import GradientScale, TRAINED_GAIN_READING, UNCORRELATED_COPY_GRADIENTS
    from ..claims.core import gradient_of, read_under
    from .program import require
    axes = broadcasts(defn)
    if not axes:
        return gradients

    def summed(i, g):
        length = copies(op, op.counts, axes[i])
        require(length is not None, defn.out, "a bound extent for the peer broadcast")
        if g is None or length == ONE:
            return g
        with gradient_of(i):
            common, noise = claims.BROADCAST_BACKWARD_SUM.exponent(copies=length, mean=g, noise=g)
            trained = assumptions.gradient_scale == GradientScale.TRAINING
            read_under(TRAINED_GAIN_READING if trained else UNCORRELATED_COPY_GRADIENTS, over=length)
            return common if trained else noise
    return [summed(i, g) if i in axes else g for i, g in enumerate(gradients)]


def broadcast_layout(defn, layouts):
    """Keep the non-singleton peer's extent through successive pointwise broadcasts."""
    axes = broadcasts(defn)
    if not axes or any(layout is None or len(layout) != len(defn.out.labels) for layout in layouts):
        return None
    result = []
    for k, entries in enumerate(zip(*layouts, strict=True)):
        held = {entry for i, entry in enumerate(entries) if i not in axes or k not in axes[i]}
        if len(held) != 1:
            return None
        result.append(held.pop())
    return tuple(result)


def parameter_labels(x, dims, channel_axis=None, *, name, labels=None):
    """Match logical occurrences to the axes the executor will broadcast against, not just to equal sizes."""
    if labels is None:
        labels = _labels(x, channel_axis)
    if channel_axis is not None:
        if len(dims) == 1 and -len(labels) <= channel_axis < len(labels):
            channel = labels[channel_axis]
            before = labels[:channel_axis] if channel_axis >= 0 else labels[channel_axis:]
            if (term.UNPLACED not in before and channel.sort == term.FEATURE and not channel.packed
                    and channel.dim == dims[0]):
                return (channel,)
        raise DerivationError(f"{name}: channel axis {channel_axis} does not bind the parameter's feature")
    # Gain inserts singleton axes among the logical features; bias and lerp only allow a suffix.
    axes = parameter_axes(x.dims, dims, name)
    start = len(labels) - len(x.dims)
    if any(start + k < 0 or labels[start + k].sort != term.FEATURE
           or labels[start + k].packed or labels[start + k].dim != x.dims[k] for k in axes):
        raise DerivationError(f"{name}: parameter broadcast would not read the declared feature axes "
                              "in the executed layout")
    return tuple(labels[start + k] for k in axes)


def weight(op, labels=None) -> term.Param:
    labels = parameter_labels(op.inputs[0], op.param.out_dims, op.attrs.get("channel_axis"),
                              name=op.param.name, labels=labels)
    return term.parameter(labels)


def stores(op, w):
    """A plain, one-sided parameter, possibly indexed by the slots of a block."""
    dims = tuple(l.extent if l.sort == term.ENTRIES else l.dim for l in w.labels)
    return (op.param is not None and w.differential is None and not op.param.in_dims and not op.param.group_dims
            and dims == op.param.out_dims and w.slots == term.parameter_slots(w.labels))


def binds_weight(op, x, w):
    """A plain broadcast uses the stored slots in order, at the exact input occurrences."""
    return stores(op, w) and w.labels == weight(op, x.labels).labels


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


def binary_inputs(out):
    """Two operands aligned coordinatewise, including a peer's repetitions of a singleton slot."""
    if (isinstance(out, term.Co) and out.fn in ("add", "mul") and len(out.args) == 2
            and all(a.labels == out.labels for a in out.args)):
        if all(isinstance(a, term.Input) for a in out.args):
            return out.args
        args = implicit(out).args
        if all(isinstance(a, term.Input) for a in args):
            return args
    return None
