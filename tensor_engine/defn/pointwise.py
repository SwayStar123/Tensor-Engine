"""Coordinates and fixed affine maps of individual entries."""

from dataclasses import replace
from numbers import Integral

from ..errors import DerivationError
from ..exponents import ONE, is_mono
from ..graph import Dim, exact_count, parameter_axes, position_pick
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
    pick = position_pick(attrs) or attrs.get("physical_index")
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


def _rank(op) -> int:
    """The executed rank of the op: its longest recorded layout (torch aligns the others to its trailing axes)."""
    return max((len(x.physical_layout) for x in op.inputs if x.physical_layout is not None), default=0)


def _missing(op, x) -> int | None:
    """How many leading executed axes ``x`` lacks: a shorter layout is broadcast along them. An operand with no recorded
    layout has the canonical (batch, one position axis, dims) unless its producer drops an axis; where that is not the
    op's rank, its axes are unknown (None)."""
    rank = _rank(op)
    if x.physical_layout is not None:
        return rank - len(x.physical_layout)
    pick = position_pick(x.producer.attrs) if x.producer is not None else None
    dropped = pick is not None and isinstance(pick[1], Integral)
    return 0 if not rank or 2 + len(x.dims) - dropped == rank else None


def _absent(op, x, axis) -> bool:
    """Whether ``x`` holds one coordinate along executed ``axis``: it lacks the axis or records a singleton there."""
    own = axis - _missing(op, x)
    return own < 0 or _singleton(x, own)


def _peer(op, axis):
    """A proved scale of the executed broadcast axis, not the singleton that is copied onto it."""
    from ..counts import count_scale, largest_scale
    peers = [x for x in op.inputs if not _absent(op, x, axis)]
    sizes = set()
    for x in peers:
        layout, own = x.physical_layout, axis - _missing(op, x)
        if layout is None or own >= len(layout):
            return None
        extent = layout[own]
        if is_mono(extent):
            sizes.add(extent)
        elif isinstance(extent, Dim):
            sizes.add(extent.size)
        elif exact_count(extent) is not None:
            sizes.add(ONE)
        elif op.counts is not None and extent is not None:
            sizes.add(largest_scale(count_scale(op.counts, extent)))
        else:
            return None
    return next(iter(sizes)) if len(sizes) == 1 else None


def _labels(x, channel_axis):
    features = term.features(x.dims)
    if term.placement(x) is None and channel_axis == 1 and len(features) == 1:
        return (term.B, *features, term.UNPLACED)
    return term.laid_out(x, features)


def inputs(op) -> tuple[term.Term, ...]:
    """The op's inputs as terms over its executed labels: a singleton batch or position axis is dropped and broadcast
    to the peer's extent, a leading axis a shorter layout lacks is broadcast; a DerivationError names an operand whose
    axes are unknown."""
    x = next((t for t in op.inputs if t.physical_layout is not None and len(t.physical_layout) == _rank(op)),
             op.inputs[0])
    placed = _labels(x, op.attrs.get("channel_axis"))
    if len(op.inputs) == 1:
        return (term.Input(placed, 0),)
    gone = [_missing(op, t) for t in op.inputs]
    if None in gone:
        unknown = next(t.name for t, n in zip(op.inputs, gone) if n is None)
        raise DerivationError(f"{op.output.name}: the axes of operand {unknown} are unknown (no recorded layout, and "
                              f"its rank is not the op's), so the broadcast between them is not derived")
    lacking = [set(range(n)) for n in gone]
    singles = [{k for k, lab in enumerate(placed) if k not in gone and lab.sort in (term.BATCH, term.POSITION)
                and _singleton(t, k - len(gone))} | gone for t, gone in zip(op.inputs, lacking)]
    common = set.intersection(*singles)
    copies = set.union(*singles) - common
    labels = tuple(replace(lab, count=_peer(op, k)) if k in copies else lab
                   for k, lab in enumerate(placed))
    args = []
    for i, (axes, gone) in enumerate(zip(singles, lacking)):
        copy = (axes - common) | gone
        source = tuple(term.Label(f"singleton{k}:{i}", lab.sort, extent=1, width=1)
                       if k in copy and k not in gone else lab for k, lab in enumerate(labels))
        value = term.Input(tuple(lab for k, lab in enumerate(source) if k not in gone), i)
        for k in sorted(copy):
            if k not in gone:
                kept = tuple(lab for lab in value.labels if lab != source[k])
                value = term.move(kept, term.Drop(source[k]), value)
            ahead = tuple(lab for j, lab in enumerate(source[k + 1:], k + 1) if j not in gone)
            value = term.move((*labels[:k + 1], *ahead), term.Bc(labels[k], labels[k]), value)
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


def copies(op, axes):
    sizes = [_peer(op, k) for k in axes]
    return None if None in sizes else sum(sizes, ONE)


def summed(defn):
    """The broadcast axes, per input, whose copies a gradient sums: all but the batch and positions, which
    `base.weight_gradient` counts (they are per example and position). A parameter behind an operand broadcast from a
    singleton position is not corrected: the todo R10 gap."""
    labels = defn.out.labels
    return {i: kept for i, ks in broadcasts(defn).items()
            if (kept := {k for k in ks if labels[k].sort not in (term.BATCH, term.POSITION)})}


def pullback(op, defn, gradients, assumptions):
    """Sum a pointwise cotangent over the copies of the axes `summed` names (as its arithmetic accumulation does)."""
    from .. import claims
    from ..assumptions import GradientScale, TRAINED_GAIN_READING, UNCORRELATED_COPY_GRADIENTS
    from ..claims.core import gradient_of, read_under
    from .program import require
    axes = summed(defn)
    if not axes:
        return gradients

    def total(i, g):
        length = copies(op, axes[i])
        require(length is not None, defn.out, "a bound extent for the peer broadcast")
        if g is None or length == ONE:
            return g
        with gradient_of(i):
            common, noise = claims.BROADCAST_BACKWARD_SUM.exponent(copies=length, mean=g, noise=g)
            trained = assumptions.gradient_scale == GradientScale.TRAINING
            read_under(TRAINED_GAIN_READING if trained else UNCORRELATED_COPY_GRADIENTS, over=length)
            return common if trained else noise
    return [total(i, g) if i in axes else g for i, g in enumerate(gradients)]


def broadcast_layout(defn, layouts):
    """Keep the non-singleton peer's extent through successive pointwise broadcasts."""
    axes = broadcasts(defn)
    if not axes or any(layout is None or len(layout) != len(defn.out.labels) for layout in layouts):
        return None
    from .memo import TupleIndex, table
    index = table(broadcast_layout).setdefault(TupleIndex, TupleIndex())
    result = []
    for k, entries in enumerate(zip(*layouts, strict=True)):
        held = {index.key(entry): entry for i, entry in enumerate(entries) if i not in axes or k not in axes[i]}
        if len(held) != 1:
            return None
        result.append(next(iter(held.values())))
    return tuple(result)


def parameter_labels(x, dims, channel_axis=None, *, name):
    """Match logical occurrences to the axes the executor will broadcast against, not just to equal sizes."""
    features = term.features(x.dims)
    labels = _labels(x, channel_axis)
    if channel_axis is not None:
        if len(dims) == 1 and -len(labels) <= channel_axis < len(labels):
            channel = labels[channel_axis]
            before = labels[:channel_axis] if channel_axis >= 0 else labels[channel_axis:]
            if term.UNPLACED not in before and channel.sort == term.FEATURE and channel.dim == dims[0]:
                return (channel,)
        raise DerivationError(f"{name}: channel axis {channel_axis} does not bind the parameter's feature")
    # Gain inserts singleton axes among the logical features; bias and lerp only allow a suffix.
    axes = parameter_axes(x.dims, dims, name)
    start = len(labels) - len(features)
    if any(start + k < 0 or labels[start + k] != features[k] for k in axes):
        raise DerivationError(f"{name}: parameter broadcast would not read the declared feature axes "
                              "in the executed layout")
    return tuple(features[k] for k in axes)


def differential(op) -> term.Const | None:
    """The derivative of the op's value-changing parameter map at its init value, a constant resolved through the
    context; None without one."""
    if not op.value_mapped:
        return None

    def derivative(ctx):
        from ..primitives.base import init_gain, mapped_parameter
        return mapped_parameter(op.attrs["parameter_map"], init_gain(op, ctx))[1]
    return term.Const((), derivative)


def weight(op, start=term.Start.DRAW) -> term.Param:
    labels = parameter_labels(op.inputs[0], op.param.out_dims, op.attrs.get("channel_axis"), name=op.param.name)
    return term.Param(labels, tuple(("out_dims", j) for j in range(len(labels))), differential=differential(op),
                      start=start)


def carries(out: term.Term) -> bool:
    """Whether each output coordinate reads its inputs only at that coordinate (broadcasts allowed) and every table
    varying over coordinates (a constant, buffer or predicate with labels) is only added: a first-step gradient's
    per-coordinate scale then passes to each input unchanged."""
    live, tables = set(), []
    for t in term.walk(out):
        if isinstance(t, (term.Const, term.Buf, term.Pred)) and t.labels:
            tables.append(t)
        if isinstance(t, term.Input) or any(a in live for a in t.operands):
            if not isinstance(t, (term.Input, term.Co, term.Stop, term.Fold)) and not (
                    isinstance(t, term.Move) and isinstance(t.ix, (term.Bc, term.Drop))):
                return False
            live.add(t)
    return out in live and all(_added(out, table) for table in tables)


def _added(t: term.Term, table: term.Term) -> bool:
    """Whether every path from ``t`` down to ``table`` passes only sums, stops, folds and broadcasts."""
    if t is table:
        return True
    below = [a for a in t.operands if a is table or table in term.walk(a)]
    if not below:
        return True
    passing = (isinstance(t, term.Co) and t.fn in ("add", "sub", "neg", "identity")
               or isinstance(t, (term.Stop, term.Fold))
               or isinstance(t, term.Move) and isinstance(t.ix, (term.Bc, term.Drop)))
    return passing and all(_added(a, table) for a in below)


def scalar_ports(out):
    """Physical leaves of a coordinate program over one input and
    unlabelled scalar constants. Share this structural projection across
    roots. It says nothing about linearity or the values of the gains."""
    from .memo import table
    from numbers import Real
    known, pending = table(scalar_ports), [out]
    while pending:
        node = pending.pop()
        if node in known:
            continue
        if isinstance(node, term.Input):
            ports = (node,)
        elif isinstance(node, term.Fac) and not node.labels:
            ports = (node,)
        elif (isinstance(node, term.Const) and not node.labels and node.like is None
              and node.table is None and isinstance(node.value, Real)):
            ports = ()
        elif isinstance(node, term.Co):
            missing = [v for v in node.args if v not in known]
            if missing:
                pending.extend([node, *missing])
                continue
            ports = None
            if all(known[v] is not None for v in node.args):
                leaves = [p for v in node.args for p in known[v]]
                inputs = {p.index: p for p in leaves if isinstance(p, term.Input)}
                if (len(inputs) <= 1 and (inputs or not node.labels)
                        and all(p.labels == node.labels for p in leaves if isinstance(p, term.Input))):
                    fac = [p for p in leaves if isinstance(p, term.Fac)]
                    ports = (*inputs.values(), *fac[:1])
        else:
            ports = None
        known[node] = ports
    return known[out]


def same_coordinates(out: term.Term, *, layout=False) -> bool:
    """Every input occurs in the output layout, combined only coordinatewise. A statistic can mix entries
    without changing the layout; a constant can borrow just the shape."""
    ports = scalar_ports(out)
    if ports is not None:
        return any(isinstance(n, term.Input) for n in ports)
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


def sources(op, out) -> tuple[int, ...]:
    """The inputs a coordinatewise ``out`` retains the live position sources of: all, none of those a zero-initialised
    parameter multiplies."""
    from .slots import read
    if not same_coordinates(out) or op.param is not None and op.param.zero_init and read(op, out).gates:
        return ()
    return tuple(range(len(op.inputs)))
