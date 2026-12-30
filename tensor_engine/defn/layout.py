"""Physical output layouts of labelled terms."""
from contextvars import ContextVar

from ..assumptions import Stated
from ..physical_layout import factors, fixed_extent
from . import contractions, memo, pointwise, structure, term


DENSE_SEQUENCES = Stated(
    "dense pair operands",
    "The sequences feeding bound pair contractions are dense over their declared full position and feature "
    "domains at every size. Layout checks do not prove the absence of sparse support through their producers.")


sequence_sources = ContextVar("sequence_sources", default=None)


def sequence_layout(seq, axes, dims):
    """The full physical extent of each retained sequence coordinate, including keys."""
    return ("batch", *(seq for _ in axes), *dims)


def dense_sequence(x, node, counts):
    """Replay ordinary sequence layouts; crossing a previous pair-valued subgraph is not yet supported."""
    from ..param_geometry import is_lookup_input
    from ..primitives import of
    from .program import require
    scope = sequence_sources.get()
    known = memo.checked_sequences(counts) if scope is None else scope
    missing = "a full sequence layout established by the current producer inputs"
    pending = [(x, False)]
    active = set()
    while pending:
        source, done = pending.pop()
        if source in known:
            continue
        producer = source.producer
        if producer is not None and not done:
            require(source not in active and producer.stream_role is None, node, "a contraction law for late stream reads")
            active.add(source)
            pending.append((source, True))
            pending.extend((parent, False) for parent in producer.inputs)
            continue
        require(not is_lookup_input(source), node, "a sparse contraction law for lookup inputs")
        # A separately counted input need not have the sequence length even at equal growth.
        require((source.name, 1) not in counts.position_extents, node,
                "a common finite sequence extent for the pair contraction")
        expected = ("batch", counts.seq, *source.dims)
        require(source.physical_layout == expected, node, missing)
        if producer is not None:
            active.remove(source)
            require(producer.output is source and all(source_layout(producer, i) == parent.physical_layout
                    for i, parent in enumerate(producer.inputs)) and of(producer).output_layout(producer) == expected,
                    node, missing)
            _live_ports(producer, counts.seq)
        if scope is None:
            memo.watch_sequence(source, counts)
        known.add(source)


def _keys(placement):
    return tuple(k for k, axis in enumerate(placement or ())
                 if isinstance(axis, term.Label) and axis.sort == term.KEY)


def _fixed_domains(out):
    """Only literal scalars are known not to expand a singleton through implicit table broadcasting."""
    from fractions import Fraction
    from .program import require
    for node in term.walk(out):
        if isinstance(node, (term.Const, term.Buf)):
            require(isinstance(node, term.Const) and not node.labels and type(node.value) in (float, int, Fraction),
                    node, "fixed operands proven not to expand the sequence layout")


def _live_ports(op, seq):
    """Match the ordered feature occurrences of every wire, including a projection's retained prefix."""
    from ..primitives import of
    from .memo import term_for
    from .program import dims, require
    definition = term_for(of(op), op)
    if definition is None:
        require(False, term.Input((), 0), "labelled sequence operands")
    out = definition.out
    _fixed_domains(out)
    ports = [(out, op.output)]
    for node in term.walk(out):
        # A feature carrying a distinct extent expression need not have its nominal dimension's size.
        require(all(l.dim is not None and l.extent == "infer" and not l.packed
                    for l in node.labels if l.sort == term.FEATURE), node,
                "feature extents established by the declared dimensions")
        if isinstance(node, term.Move):
            require(all(a.labels == node.labels for a in node.args), node,
                    "an extent-preserving coordinate domain for sequence operands")
        if isinstance(node, term.Input):
            ports.append((node, op.inputs[node.index]))
        if isinstance(node, term.Param):
            require(op.param is not None and dims(node) == op.param.shape, node, "the ordered parameter axes")
    for port, wire in ports:
        keys = _keys(term.placement(wire))
        lead = 2 + len(keys)
        if keys:
            require(wire.physical_layout == sequence_layout(seq, port.labels[1:lead], wire.dims), port,
                    "the full physical layout of the bound pair")
        require(dims(port) == wire.dims and len(port.labels) == lead + len(wire.dims)
                and len(set(port.labels)) == len(port.labels) and port.labels[0].sort == term.BATCH
                and all(l.sort == term.FEATURE for l in port.labels[lead:]), port,
                "the ordered feature axes of the bound contraction")
        require(all(l.sort in (term.POSITION, term.KEY) and l.count in (None, seq)
                    and (l.extent in (None, "infer") or i in keys and l.extent == seq)
                    and l.width in (None, 1) and l.dim is None for i, l in enumerate(port.labels[1:lead], 1)), port,
                "the full sequence counts on bound pair coordinates")
    return definition


def _pair_axes(op, defn, inputs):
    """A full pair can be used coordinatewise or contracted over all keys. No selected extent is inferred."""
    from .program import require
    bound = {i: slots for i, slots in enumerate(inputs) if slots}
    if not bound:
        return ()
    if defn is None:
        require(False, term.Input((), next(iter(bound))), "a labelled use of the bound pair axes")
    out = defn.out
    _fixed_domains(out)
    require(op.stream_role is None, out, "a contraction law for late stream reads")
    require(op.param is None or not op.counts.seq.powers, out,
            "a parameter-gradient multiplicity law over growing key rows")
    if len(bound) == len(op.inputs) and pointwise.same_coordinates(out, layout=True):
        # Use the established key slots, even if a local kernel calls a key a position.
        keys = next(iter(bound.values()))
        for i, slots in bound.items():
            source = op.inputs[i]
            placed = term.bind_axes(term.placement(source), source.dims, term.features(source.dims))
            require(keys == slots and len(out.labels) == len(placed) and all(
                lab != term.UNPLACED and (lab.sort == slot.sort or slot.sort == term.KEY and lab.sort == term.POSITION)
                for lab, slot in zip(out.labels, placed)), out, "consistent physical roles for bound pair axes")
        return keys
    action = contractions.pairs(defn).weights
    require(action, out, "a full pair layout or an extent and adjoint law for this coordinate map")
    weights, values = action
    v = op.inputs[values]
    require(bound.keys() == {weights}, out, "full sequence values for the key contraction")
    dense_sequence(v, out, op.counts)
    return ()


def result_placement(op, defn, *, bind_keys=False):
    """The axes known even when their extents are not, for the next operation to bind."""
    inputs = tuple(_keys(term.placement(x)) for x in op.inputs)
    retained = _pair_axes(op, defn, inputs)
    if defn is None or any(l == term.UNPLACED or l.sort == term.STORAGE for l in defn.out.labels):
        return None
    axes = []
    for i, lab in enumerate(defn.out.labels):
        if lab.sort == term.BATCH:
            axes.append("batch")
        elif lab.sort == term.FEATURE:
            axes.append(("mul", *(l.dim for l in lab.packed)) if lab.packed else lab.dim)
        elif i in retained or bind_keys and lab.sort == term.KEY:
            # Preserve a bound role through subsequent labelled operations, never its scale or extent.
            axes.append(term.Label(lab.name, term.KEY))
        else:
            axes.append(("position", op.output.name, i))
    if bind_keys or any(inputs):
        op.pair_slots = (*inputs, _keys(axes))
    return tuple(axes)


@memo.scope()
def require_pair_layouts(graph):
    """Replay full-pair obligations on the live operands, including after pruning and stream redirection."""
    from .. import core
    from ..primitives import of
    from ..primitives.base import KEPT, MASKED, NARROWED, key_position_count, visible_keys
    from .program import require
    if not any(op.pair_slots for op in graph.ops) and not any(
            x.placement and _keys(x.placement) for x in graph.tensors.values()):
        return
    require(core.available(), term.Input((), 0), core.UNAVAILABLE.name + ": cannot replay the bound pair domain")
    live = {x for name, x in graph.tensors.items() if x.name == name and x.producer is None
            and x.encoding is not None and not _keys(term.placement(x))}
    token = sequence_sources.set(set())
    try:
        for op in graph.ops:
            y = op.output
            linked = (y.producer is op and graph.tensors.get(y.name) is y and all(x in live for x in op.inputs))
            inputs = tuple(_keys(term.placement(x)) for x in op.inputs)
            keys = _keys(term.placement(y))
            if not op.pair_slots and not any(inputs) and not keys:
                if linked:
                    live.add(y)
                continue
            require(linked, term.Input((), 0), "the live producer of each bound pair and sequence operand")
            require((*inputs, keys) == op.pair_slots, term.Input((), 0), "the bound pair axes on the executed operands")
            definition = _live_ports(op, graph.counts.seq)
            out = definition.out
            require(op.counts is graph.counts and key_position_count(op) is None, out,
                    "the graph's full finite sequence count")
            if any(inputs):
                require(_pair_axes(op, definition, inputs) == keys, out, "the executed key-axis map")
                # The input norm excludes masked entries. They cannot silently re-enter the output bound.
                if any((held := visible_keys(x)) is not None and held.hidden == MASKED for x in op.inputs):
                    require(of(op).hidden_after(op, MASKED) in (KEPT, NARROWED), out,
                            "a magnitude law for released or unresolved masked entries")
            else:
                require(contractions.pairs(definition).scores and definition.normalise, out,
                        "the executed pair contraction over a nonempty feature suffix")
                for x in op.inputs:
                    dense_sequence(x, out, graph.counts)
            live.add(y)
    finally:
        sequence_sources.reset(token)


def layout_map(op, defn, layout):
    """Image of a supplied layout, not necessarily the layout used at binding time."""
    from ..index_maps import position_map
    from ..lipschitz import layout_of
    layouts = [layout, *(layout_of(x) for x in op.inputs[1:])]
    if defn is not None:
        # A storage permutation acts on slots, even if the hypothetical features
        # are not in the same slots as the labels bound at graph construction.
        match defn.out:
            case term.Move(args=(term.Input() as x,), ix=term.Radix(axes=(), outs=())) as y:
                slots = {l: j for j, l in enumerate(x.labels)}
                if len(slots) != len(x.labels) or len(layout) != len(x.labels):
                    return None
                return tuple(layout[slots[l]] for l in y.labels)
        for node in term.walk(defn.out):
            if isinstance(node, term.Move):
                ix = node.ix
                if isinstance(ix, term.Gat) and isinstance(ix.ids, slice) and ix.ids.step not in (None, 1):
                    return None
                if isinstance(ix, term.Aff) and ix.tap is None and not all(isinstance(n, int) for n in (ix.lo, ix.hi)):
                    return None
        image = output_layout(op, defn, layouts)
        if image is not None:
            return image
        if op.param is not None and structure.parameter(defn.out).matrix:
            return None
    positions = position_map(op)
    return layout if (positions.gathers or positions.keeps) and all(x == layout for x in layouts) else None


def output_layout(op, defn, layouts=None):
    if layouts is None:
        layouts = [tensor.physical_layout for tensor in op.inputs]
        if len(layouts) == 1:
            layouts[0] = source_layout(op)
    if layouts and layouts[0] is not None and all(layout == layouts[0] for layout in layouts[1:]):
        if pointwise.same_coordinates(defn.out, layout=True):
            return layouts[0]
    nodes = term.walk(defn.out)
    if any(isinstance(t, term.Move) for t in nodes) or any(
            isinstance(l.extent, tuple) and l.extent[0] == "resize" for l in defn.out.labels):
        if len(layouts) > 1:
            peer = pointwise.broadcast_layout(defn, layouts)
            if peer is not None:
                return peer
        layout = _move(op, defn, layouts)
        if layout is not None:
            return layout
    if not layouts or layouts[0] is None:
        return None
    return _contract(op, defn, layouts[0]) if len(layouts) == 1 else _block_layout(op, defn.out, layouts[0])


def _block_layout(op, out, layout):
    """A window whose stride and kernel coincide yields one position per complete block."""
    x = op.inputs[0]
    if layout is None or len(layout) != 2 + len(x.dims) or layout[0] != "batch" or layout[2:] != x.dims:
        return None
    if len(out.labels) != 2 + len(op.output.dims) or out.labels[0] != term.B or tuple(
            lab.dim for lab in out.labels[2:]) != op.output.dims:
        return None
    for node in term.walk(out):
        if not isinstance(node, term.Move) or not isinstance(node.ix, term.Aff):
            continue
        ix, source = node.ix, node.args[0]
        if (isinstance(source, term.Input) and source.index == 0 and source.labels[:2] == (term.B, ix.axis)
                and ix.axis.sort == term.POSITION and ix.window == out.labels[1] and ix.tap is not None
                and ix.stride == ix.kernel and ix.lo == ix.hi == 0 and ix.dilation == 1):
            return ("batch", ("floordiv", layout[1], ix.kernel), *op.output.dims)
    return None


def _projection(op, out, layout):
    """A matrix reads trailing features. A windowed matrix reads a possibly packed channel axis."""
    x, = op.inputs
    windows = [t.ix for t in term.walk(out) if isinstance(t, term.Move) and isinstance(t.ix, term.Aff)]
    if not windows:
        start = len(layout) - len(x.dims)
        return (*layout[:start], *op.output.dims) if start >= 0 and layout[start:] == x.dims else None
    if (len(layout) != len(windows) + 2 or layout[0] != "batch" or factors(layout[1]) != x.dims
            or any(ix.stride is None for ix in windows)):
        return None
    axes = dict(zip(out.labels[2:], layout[2:], strict=True))
    for ix in windows:
        if ix.axis not in axes or (sizes := _windows(ix, (axes[ix.axis],))) is None:
            return None
        axes[ix.window], = sizes
    channel = out.labels[1]
    result = ("mul", *(l.dim for l in channel.packed)) if channel.packed else channel.dim
    return ("batch", result, *(axes[l] for l in out.labels[2:]))


def _contract(op, defn: term.Defn, layout):
    """Carry one input's physical axes through a contraction, replacing features by their output dims."""
    x, = op.inputs
    if layout is None:
        return None
    nodes = term.walk(defn.out)
    if op.param is not None and structure.parameter(defn.out).matrix:
        return _projection(op, defn.out, layout)
    if not any(map(contractions.contracts, nodes)) or any(isinstance(t, term.Move) and not isinstance(t.ix, term.Bc)
                                             for t in nodes):
        return None
    inputs = [t for t in nodes if isinstance(t, term.Input)]
    if len(inputs) != 1:
        return None
    source, result = inputs[0].labels, defn.out.labels
    if source == result and x.dims == op.output.dims:
        return layout
    # Trailing features may follow a whole run of positions under one label.
    start = len(layout) - len(x.dims)
    leading = source[:len(source) - len(x.dims)]
    if (start >= 0 and layout[start:] == x.dims and all(l.sort != term.FEATURE for l in leading)
            and result[:len(leading)] == leading and tuple(l.dim for l in result[len(leading):]) == op.output.dims):
        return (*layout[:start], *op.output.dims)
    if len(source) != len(layout) or any(l.dim != d for l, d in zip(source, layout) if l.sort == term.FEATURE):
        return None
    axes = dict(zip(source, layout))
    axes.update((t.ix.axis, t.ix.extent) for t in nodes if isinstance(t, term.Move))
    out = []
    for lab in result:
        if lab.sort == term.FEATURE:
            out.append(lab.dim)
        elif lab in axes:
            out.append(axes[lab])
        elif isinstance(lab.extent, term.Label) and lab.extent in axes:
            out.append(axes[lab.extent])
        elif isinstance(lab.extent, int):
            out.append(lab.extent)
        else:
            return None
    return tuple(out)


def source_layout(op, index=0):
    """A layout verified at a unary use, otherwise the operand's. An empty shape records no axes."""
    shape = op.attrs.get("input_shape") if len(op.inputs) == 1 else None
    return shape or op.inputs[index].physical_layout


def source_axes(op, source):
    """Bind the input labels to their storage axes."""
    return _source(source.labels, source_layout(op, source.index))


def _source(labels, layout):
    if layout is None or len(labels) != len(layout):
        return None
    axes = {}
    for lab, value in zip(labels, layout):
        if lab.sort == term.FEATURE and factors(value) != tuple(l.dim for l in lab.packed or (lab,)):
            return None
        axes[lab] = (value,)
    return axes


def _common_size(sizes):
    """The common broadcast extent if determined: a nonsingleton operand fixes it."""
    if all(n == sizes[0] for n in sizes):
        return sizes[0]
    fixed = {n for n in sizes if isinstance(n, int) and n != 1}
    return fixed.pop() if len(fixed) == 1 else None


def _join(op, t, layouts):
    ix = t.ix
    if ix.out.sort == term.FEATURE:
        if any(l.dim is None for l in ix.axes):
            return None
        n = len(t.labels) - len(op.output.dims)
        if any(shape is None or shape[n:] != x.dims for x, shape in zip(op.inputs, layouts)):
            return None
        lead = tuple(_common_size(sizes) for sizes in zip(*(shape[:n] for shape in layouts)))
        return None if None in lead else (*lead, *op.output.dims)
    parts = ix.axes or (ix.out,) * len(t.args)
    axes = {}
    sizes = []
    for arg, part in zip(t.args, parts):
        if not isinstance(arg, term.Input):
            return None
        own = _source(arg.labels, layouts[arg.index])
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
        else:
            result.append(("conv", n, k, s, lo, d))
    return tuple(result)


def _move(op, defn, layouts):
    """A verified storage layout, leaving selections without an established position extent unplaced."""
    out = defn.out
    if isinstance(out, term.Move) and isinstance(out.ix, term.Cat):
        return _join(op, out, layouts)
    if len(op.inputs) != 1:
        return None
    nodes = term.walk(out)
    sources = [t for t in nodes if isinstance(t, term.Input)]
    if len(sources) != 1 or any(isinstance(t, (term.Ein, term.Rec, term.Param)) for t in nodes):
        return None
    axes = _source(sources[0].labels, layouts[0])
    if axes is None:
        return None
    for t in nodes:
        if not isinstance(t, term.Move):
            continue
        ix = t.ix
        if isinstance(ix, term.Gat):
            # Leave batch roles, dropped axes and rounded strides to a recorded execution layout.
            if ix.axis not in axes or ix.axis.sort == term.BATCH or ix.out is None:
                return None
            n, = axes[ix.axis]
            if isinstance(ix.ids, slice):
                if ix.ids.step not in (None, 1):
                    return None
                axes[ix.out] = (fixed_extent(("slice", n, ix.ids.start, ix.ids.stop, ix.ids.step)),)
            else:
                axes[ix.out] = (len(ix.ids),)
        if isinstance(ix, term.Radix):
            for lab, size in zip(ix.outs, ix.extents):
                if lab.sort == term.BATCH:
                    axes[lab] = ("batch",)
                if lab.sort == term.POSITION:
                    if size == "infer" and len(ix.axes) == 1 and len(ix.outs) == 1 and ix.axes[0] in axes:
                        size = ("mul", *axes[ix.axes[0]])
                    if size == "infer":
                        return None
                    axes[lab] = (_extent(size, axes),)
        if isinstance(ix, term.Aff):
            if ix.axis.sort == term.BATCH or ix.axis.sort == term.FEATURE and ix.window.dim == ix.axis.dim:
                return None
            if ix.axis.sort == term.POSITION:
                windows = _windows(ix, axes.get(ix.axis, ()))
                if windows is None:
                    return None
                axes[ix.window] = windows
    layout = []
    for lab in out.labels:
        if isinstance(lab.extent, tuple) and lab.extent[0] == "resize" and lab.sort != term.POSITION:
            return None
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
