"""Read the fan of a fixed gather, a feature replication or the slices of a disjoint join."""
from ..assumptions import CONTRACTED_CONCAT_AXIS, INPUT_PROPORTIONAL_UPDATE, UNCORRELATED_COPY_GRADIENTS, GradientScale
from . import movement, program, term
from .program import Reading, require
from .rules import Transfer, identity, summary
from ..rulelang import G, NOTHING, TRAINING, Absent, Cat, Each, If, Item, MaxOf, Sub, Sum, Var, Flag, claim, pick, present


def _share(part: str):
    """A part's scale + (size - total) / 2 (claims.CONCAT_FORWARD: the size-weighted mean square), the total being the
    largest part's size."""
    return present("CONCAT_FORWARD", a=Item(part), size_a=Item("size"), total=Var("dominant_input_size"))


FORWARD = Each(_share("input"))
# Each input gets its slice of g (a gather, claims.RESHAPE_FORWARD): g's scale if g's entries are alike over the parts
# (at init: g = W^T delta with W random). The size-weighted identity ms(g) = sum size_i ms(g_i) / total fixes only the
# slices' weighted mean. In training a downstream grown weight adds a part of g proportional to the forward activation
# cat(xs), whose slice i has relative scale x_i - x_cat, if the consumer's update is proportional to its input (an upper
# bound where its columns are alike; `solve._concat_built` decides which, or states it).
SLICE = MaxOf(claim("RESHAPE_FORWARD", x=G))


def _slices(self, op, assumptions=None):
    if op.attrs["along"] != "features" or (assumptions is not None
                                           and assumptions.gradient_scale != GradientScale.TRAINING):
        return ()
    return self.assumes


def _contracted(self, op, d, optimizer):
    from ..primitives.concat import contracts_joined_axis
    if INPUT_PROPORTIONAL_UPDATE not in self.stated(op):
        return ()
    readers = [r for r in d.graph.ops if op.output in r.inputs]
    return () if contracts_joined_axis(op, readers) else (CONTRACTED_CONCAT_AXIS,)


def join():
    """Forward energy is additive. In training take the larger of the slice and the proportional update."""
    change = Each(If(Absent(Item("change")), NOTHING, _share("change")))
    trained = MaxOf(Cat(SLICE, Sub(Sum(SLICE, Item("input")), MaxOf(FORWARD))))
    return Transfer(FORWARD, change, lambda g: Each(If(TRAINING, trained, SLICE)),
                    (INPUT_PROPORTIONAL_UPDATE,), stated=_slices, upstream=_contracted)


def _parts(t):
    """Expose the parts before any position broadcasting, verifying the extent against all peer ports."""
    args = list(t.args)
    while args and isinstance(args[0], term.Move) and isinstance(args[0].ix, term.Mod):
        mappings = [arg.ix for arg in args if isinstance(arg, term.Move) and isinstance(arg.ix, term.Mod)]
        if len(mappings) != len(args):
            break
        target = mappings[0].out
        extent = ("broadcast", *(ix.axis for ix in mappings))
        if not all(ix == term.Mod(ix.axis, target, extent=extent) and target.sort == ix.axis.sort != term.FEATURE
                   and ix.axis in arg.args[0].labels and len(arg.args) == 1
                   and arg.labels == tuple(target if l == ix.axis else l for l in arg.args[0].labels)
                   for ix, arg in zip(mappings, args)):
            break
        args = [arg.args[0] for arg in args]
    return args


def joined(t, visit):
    axis, parts = t.ix.out, t.ix.axes
    require(len(parts) == len(t.args) and axis in t.labels and all(
            part in x.labels and tuple(axis if l == part else l for l in x.labels) == t.labels
            for part, x in zip(parts, t.args)), t, "a disjoint join on one common axis")
    operands = tuple(map(visit, _parts(t)))
    if axis.sort == term.FEATURE:
        features = [l for l in t.labels if l.sort == term.FEATURE]
        index = features.index(axis)

        def applies(op):
            return (op.attrs.get("along") == "features" and op.attrs.get("joined") == index
                    and op.attrs.get("axis") == axis.dim
                    and all(part.dim == x.dims[index] for x, part in zip(op.inputs, parts)))
        return Reading(t, operands, lambda g, n, k, *xs: g.concat(list(xs), program.dims(t), n),
                       summary(join, 0), domain=applies)
    index = t.labels.index(axis)

    def positions(op):
        from ..primitives.concat import _joined_axis
        return op.attrs.get("along") == "positions" and _joined_axis(op, len(t.labels)) == index
    return Reading(t, operands,
                   lambda g, n, k, *xs: g.concat(list(xs), program.dims(t), n, along="positions", physical_axis=index),
                   summary(join, 0), domain=positions)


def repeat(x):
    copies = Sub(Var("output_size"), Var("input_size"))

    def pull(g):
        summed = claim("BROADCAST_BACKWARD_SUM", copies=copies, mean=g, noise=g)
        return x.pull(pick(summed, Flag("copy_common"), (UNCORRELATED_COPY_GRADIENTS,), copies))
    return Transfer(claim("EXPAND_FORWARD", x=x.value), present("EXPAND_FORWARD", x=x.change), pull)


def repetitions(t, source, slots, visit):
    """Each surviving input axis has one occurrence; whole repetitions make up the remaining digits."""
    added = tuple(i for i, index in enumerate(slots) if index is None)

    def applies(op):
        return (op.attrs.get("sources") == slots and op.output.dims == program.dims(t)
                and op.inputs[0].dims == program.dims(source))
    return Reading(t, (visit(source),), lambda g, n, k, x: g.expand(x, program.dims(t), n, new=added),
                   summary(repeat, 1), domain=applies)


def patches(t, visit):
    """A fixed-size tap axis gathers a bounded number of entries, including in its transpose."""
    if movement.window(t) is None:
        return None
    x, radices, frames = t, [], []
    while isinstance(x, term.Move) and isinstance(x.ix, term.Radix):
        radices.append(x.ix)
        x, = x.args
    while isinstance(x, term.Move) and isinstance(x.ix, term.Aff) and x.ix.tap is not None:
        ix, source = x.ix, x.args[0]
        if (ix.reverse or ix.mode != "zeros" or ix.fill != 0 or ix.axis not in source.labels
                or ix.axis.sort not in (term.POSITION, term.STORAGE) or ix.tap.sort != term.FEATURE
                or not all(isinstance(n, int) and n > 0 for n in (ix.stride, ix.kernel, ix.dilation))
                or x.labels != (*tuple(ix.window if l == ix.axis else l for l in source.labels), ix.tap)):
            return None
        frames.append(ix)
        x = source
    frames.reverse()
    if not frames:
        return None
    if not radices:
        ix, = frames
        if ix.lo or ix.hi or ix.dilation != 1:
            return None
        axis = x.labels.index(ix.axis)
        config = dict(kind="tensor", dimension=axis, step=ix.stride, size=ix.kernel)
    else:
        if len(frames) != 2 or len(radices) not in (2, 3) or tuple(ix.axis for ix in frames) != x.labels[2:]:
            return None
        flat, taps = radices[-2:]
        if (taps.axes != tuple(ix.tap for ix in frames) or flat.axes != tuple(ix.window for ix in frames)
                or len(taps.outs) != 1 or len(flat.outs) != 1 or any(ix.lo != ix.hi for ix in frames)
                or len(radices) == 3 and radices[0].axes != (x.labels[1], *taps.outs)):
            return None
        config = dict(kind="spatial", kernel_size=tuple(ix.kernel for ix in frames),
                      stride=tuple(ix.stride for ix in frames), padding=tuple(ix.lo for ix in frames),
                      dilation=tuple(ix.dilation for ix in frames), split_taps=len(radices) == 2)

    def applies(op):
        from ..primitives.spatial_pool import _pair
        actual = op.attrs["unfold"]
        if actual["kind"] != config["kind"] or op.inputs[0].size != op.output.size:
            return False
        if not radices:
            return (actual["dimension"] % len(x.labels) == axis and actual["step"] == ix.stride
                    and actual["size"] == ix.kernel)
        return (actual.get("split_taps", False) == config["split_taps"]
                and all(_pair(actual.get(key, default)) == config[key] for key, default in
                        (("kernel_size", None), ("padding", 0), ("dilation", 1), ("stride", 1))))
    return Reading(t, (visit(x),), lambda g, n, k, a: g.unfold(a, program.dims(t), n, config),
                   identity(), domain=applies)
