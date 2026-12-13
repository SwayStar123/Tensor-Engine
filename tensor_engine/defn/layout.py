"""Physical output layouts of labelled terms."""
from ..physical_layout import factors, fixed_extent
from . import contractions, pointwise, term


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


def output_layout(op, defn):
    layouts = [tensor.physical_layout for tensor in op.inputs]
    if layouts and layouts[0] is not None and all(layout == layouts[0] for layout in layouts[1:]):
        if pointwise.same_coordinates(defn.out, layout=True):
            return layouts[0]
    nodes = term.walk(defn.out)
    if any(isinstance(t, term.Move) for t in nodes):
        if len(layouts) > 1 and not (isinstance(defn.out, term.Move) and isinstance(defn.out.ix, term.Cat)):
            peer = pointwise.broadcast_layout(defn, layouts)
            if peer is not None:
                return peer
        layout = _move(op, defn)
        if layout is not None:
            return layout
    if not layouts or layouts[0] is None:
        return None
    return _contract(op, defn) if len(layouts) == 1 else _block_layout(op, defn.out)


def _block_layout(op, out):
    """A window whose stride and kernel coincide yields one position per complete block."""
    x = op.inputs[0]
    layout = x.physical_layout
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


def _contract(op, defn: term.Defn):
    """Carry one input's physical axes through a contraction, replacing features by their output dims."""
    x, = op.inputs
    layout = x.physical_layout
    if layout is None:
        return None
    nodes = term.walk(defn.out)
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


def _join(op, t):
    ix = t.ix
    if ix.out.sort == term.FEATURE:
        if any(l.dim is None for l in ix.axes):
            return None
        n = len(t.labels) - len(op.output.dims)
        layouts = [x.physical_layout for x in op.inputs]
        if any(shape is None or shape[n:] != x.dims for x, shape in zip(op.inputs, layouts)):
            return None
        expanded = pointwise.broadcasts(term.Defn(t))
        lead = tuple(_common_size(tuple(s for i, s in enumerate(sizes) if k not in expanded.get(i, ())))
                     for k, sizes in enumerate(zip(*(shape[:n] for shape in layouts))))
        return None if None in lead else (*lead, *op.output.dims)
    parts = ix.axes or (ix.out,) * len(t.args)
    axes = {}
    sizes = []
    for arg, part in zip(t.args, parts):
        if not isinstance(arg, term.Input):
            return None
        own = _source(arg.labels, op.inputs[arg.index].physical_layout)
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


def _move(op, defn):
    """A verified storage layout, leaving selections without an established position extent unplaced."""
    out = defn.out
    if isinstance(out, term.Move) and isinstance(out.ix, term.Cat):
        return _join(op, out)
    if len(op.inputs) != 1:
        return None
    nodes = term.walk(out)
    sources = [t for t in nodes if isinstance(t, term.Input)]
    if len(sources) != 1 or any(isinstance(t, (term.Ein, term.Rec, term.Param)) for t in nodes):
        return None
    axes = source_axes(op, sources[0])
    if axes is None:
        return None
    for t in nodes:
        if not isinstance(t, term.Move):
            continue
        ix = t.ix
        if isinstance(ix, term.Gat) and ix.out is not None:
            if ix.axis not in axes:
                return None
            n, = axes[ix.axis]
            if isinstance(ix.ids, slice):
                axes[ix.out] = (fixed_extent(("slice", n, ix.ids.start, ix.ids.stop, ix.ids.step)),)
            else:
                axes[ix.out] = (len(ix.ids),)
        if isinstance(ix, term.Radix):
            for lab, size in zip(ix.outs, ix.extents or ()):
                if lab.sort == term.POSITION:
                    if size == "infer" and len(ix.axes) == 1 and len(ix.outs) == 1 and ix.axes[0] in axes:
                        size = ("mul", *axes[ix.axes[0]])
                    axes[lab] = (_extent(size, axes),)
        if isinstance(ix, term.Aff):
            if ix.axis.sort == term.BATCH:
                return None
            if ix.axis.sort == term.POSITION:
                windows = _windows(ix, axes.get(ix.axis, ()))
                if windows is None:
                    return None
                axes[ix.window] = windows
    layout = []
    for lab in out.labels:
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


def propagate(op, out, layout):
    """Carry feature placement through an unrecorded layout, not its concrete extents."""
    from ..graph import Dim
    from ..index_maps import position_map
    from ..lipschitz import layout_of
    from . import movement, structure

    match out:
        case term.Co(fn="mul", args=(product, term.Fac())) if (mat := structure.matrix(product)):
            # A patch contraction substitutes channels, a plain matrix substitutes trailing features.
            before, after = op.inputs[0].dims, op.output.dims
            if len(before) != len(after) or any(layout.count(d) != 1 for d in before):
                return None
            if layout[len(layout) - len(before):] != before and not movement.window(mat.args[0]):
                return None
            swap = dict(zip(before, after))
            return tuple(swap.get(d, d) if isinstance(d, Dim) else d for d in layout)
        case term.Move(ix=term.Radix(axes=(), outs=()), args=(term.Input() as x,)) if out.labels != x.labels:
            if len(layout) != len(x.labels):
                return None
            return tuple(layout[x.labels.index(l)] for l in out.labels)
    if movement.physical(op, out) and not movement.window(out) and not movement.pooling(out):
        # A fixed resize or offset preserves axis roles. A runtime pad can change their growth.
        for t in term.walk(out):
            if isinstance(t, term.Move) and isinstance(t.ix, term.Aff):
                if not all(isinstance(n, int) for n in (t.ix.lo, t.ix.hi)):
                    return None
        return layout
    if movement.view(op, out) and any(isinstance(t, term.Move) and isinstance(t.ix, term.Gat)
                                      and isinstance(t.ix.ids, slice) and t.ix.ids.step not in (None, 1)
                                      for t in term.walk(out)):
        return None
    positions = position_map(op)
    return layout if (positions.gathers or positions.keeps) and all(
        layout_of(x) == layout for x in op.inputs[1:]) else None
