"""Physical output layouts of labelled terms."""
from ..physical_layout import factors, fixed_extent
from . import contractions, pointwise, structure, term


def result_placement(op, defn):
    """The axes known even when their extents are not, for the next operation to bind."""
    if defn is None or any(l == term.UNPLACED or l.sort == term.STORAGE for l in defn.out.labels):
        return None
    axes = []
    for i, lab in enumerate(defn.out.labels):
        if lab.sort == term.BATCH:
            axes.append("batch")
        elif lab.sort == term.FEATURE:
            axes.append(("mul", *(l.dim for l in lab.packed)) if lab.packed else lab.dim)
        else:
            axes.append(("position", op.output.name, i))
    return tuple(axes)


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
    return layout if (positions.gathers or positions.keeps) and _same(layouts) else None


def _same(values):
    """Compare extent DAGs without expanding either one or rebuilding the result."""
    from .memo import TupleIndex, table
    if len(values) < 2 or all(x is values[0] for x in values):
        return True
    index = table(_same).setdefault(TupleIndex, TupleIndex())
    return len(set(map(index.key, values))) == 1


def output_layout(op, defn, layouts=None):
    if layouts is None:
        layouts = [tensor.physical_layout for tensor in op.inputs]
        if len(layouts) == 1:
            layouts[0] = source_layout(op)
    if len(layouts) == 1 and isinstance(defn.out, term.Move) and term.view_source(defn.out) is not None:
        return _move(op, defn, layouts)
    if layouts and layouts[0] is not None and _same(layouts):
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
    if _same(sizes):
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
        if axes and (axes.keys() != own.keys() or not all(_same((axes[l], own[l])) for l in axes)):
            return None
        axes = own
    axes[ix.out] = (("add", *sizes),)
    return tuple(d for l in t.labels for d in axes[l])


def _extent(expr, axes, memo=None):
    """Substitute one axis binding into a count DAG without expanding shared children."""
    from .memo import map_tuples

    def reference(item):
        # An unbound label takes its own extent, just as in run._count.
        if isinstance(item, term.Label) and item not in axes and item.extent != "infer":
            return item.extent

    def bind(item):
        if not isinstance(item, term.Label):
            return item
        if item not in axes:
            return item.dim if item.extent == "infer" else item.extent
        values = axes[item]
        return values[0] if len(values) == 1 else ("mul", *values)
    return map_tuples(expr, bind, memo=memo, reference=reference)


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


class _Frame:
    """Persistent label bindings. A movement owns only its writes;
    counts may still read names dropped several movements ago."""

    def __init__(self, base=None, initial=None):
        self.base = base
        self.local = initial if initial is not None else {}

    def get(self, lab, default=None):
        frame = self
        while frame is not None and lab not in frame.local:
            frame = frame.base
        return default if frame is None else frame.local[lab]

    def __contains__(self, lab):
        return self.get(lab) is not None

    def __getitem__(self, lab):
        return self.get(lab)


def _move(op, defn, layouts):
    """A verified storage layout, leaving selections without an established position extent unplaced."""
    out = defn.out
    if isinstance(out, term.Move) and isinstance(out.ix, term.Cat):
        return _join(op, out, layouts)
    if len(op.inputs) != 1:
        return None
    from .memo import CountMemo, TupleIndex, table
    cache = table(_move)
    index = cache.setdefault(TupleIndex, TupleIndex())
    source = term.view_source(out)
    prefixes, previous = None, None
    if source is not None:
        prefixes = cache.setdefault(index.key(layouts[0]), {})
        nodes, cursor = [], out
        while cursor is not source and cursor not in prefixes:
            nodes.append(cursor)
            cursor, = cursor.args
        nodes.reverse()
        previous = prefixes.get(cursor)
        initial = {} if previous is not None else _source(source.labels, layouts[0])
    else:
        nodes = term.walk(out)
        sources = [t for t in nodes if isinstance(t, term.Input)]
        if len(sources) != 1 or any(isinstance(t, (term.Ein, term.Rec, term.Param)) for t in nodes):
            return None
        initial = _source(sources[0].labels, layouts[0])
    if initial is None:
        return None
    axes = _Frame(previous, initial)
    memo, bound = cache.setdefault(previous, (CountMemo(term.Label), {}))
    dirty = bound.keys() | initial.keys()

    def assign(lab, sizes):
        axes.local[lab] = sizes
        dirty.add(lab)

    def extent(expr):
        # A later producer may restore exactly the same frame. Invalidate
        # only when a substitution actually reads a changed binding.
        for lab in dirty:
            new = index.key(axes[lab]) if lab in axes else None
            if bound.get(lab) != new:
                memo.rebind(lab)
                if new is None:
                    bound.pop(lab, None)
                else:
                    bound[lab] = new
        dirty.clear()
        return _extent(expr, axes, memo=memo)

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
                assign(ix.out, (fixed_extent(("slice", n, ix.ids.start, ix.ids.stop, ix.ids.step)),))
            else:
                assign(ix.out, (len(ix.ids),))
        if isinstance(ix, term.Radix):
            for lab, size in zip(ix.outs, ix.extents):
                if lab.sort == term.BATCH:
                    assign(lab, ("batch",))
                if lab.sort == term.POSITION:
                    if size == "infer" and len(ix.axes) == 1 and len(ix.outs) == 1 and ix.axes[0] in axes:
                        size = ("mul", *axes[ix.axes[0]])
                    if size == "infer":
                        return None
                    assign(lab, (extent(size),))
        if isinstance(ix, term.Aff):
            if ix.axis.sort == term.BATCH or ix.axis.sort == term.FEATURE and ix.window.dim == ix.axis.dim:
                return None
            if ix.axis.sort == term.POSITION:
                windows = _windows(ix, axes.get(ix.axis, ()))
                if windows is None:
                    return None
                assign(ix.window, windows)
        if prefixes is not None:
            prefixes[t] = axes
            axes = _Frame(axes)
    layout = []
    for lab in out.labels:
        if isinstance(lab.extent, tuple) and lab.extent[0] == "resize" and lab.sort != term.POSITION:
            return None
        if lab.packed:
            layout.append(("mul", *(l.dim for l in lab.packed)))
        elif lab.sort == term.FEATURE and lab.dim is not None:
            layout.append(lab.dim)
        elif lab.sort == term.POSITION and lab.extent != "infer" and lab not in axes:
            layout.append(fixed_extent(extent(lab.extent)))
        elif lab in axes:
            layout.extend(axes[lab])
        else:
            return None
    return tuple(layout)
