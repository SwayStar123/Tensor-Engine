"""Fixed padding and nearest-neighbour resizing of physical spatial axes, and cyclic rolls of physical axes."""
from __future__ import annotations

from ..objectives import CROSS_ENTROPY
from ..defn import movement, term
from ..defn.layout import source_layout
from .. import lineage, provenance, rulelang
from ..errors import FirstStepRefused, LimitRefusal, UnsupportedMeasurementError
from ..exponents import ONE
from ..graph import DENSE, Dim, count_value
from ..lipschitz import OpBound, const, feature_axes, largest, no_rule, scaled
from ..physical_layout import PhysicalLayout, factors, fixed_extent
from ..rulelang import DX, G, ONE_, Cat, Flag, If, Input, NOTHING
from ..index_maps import IndexMap, Map, lead_axes, position_wise, unknown
from .base import MOVES_COORDINATES, Dependence, Primitive, Sums, own_first, passes, rescaled
from .dependence import Gather
from .offset import runtime_leaf


def inserts_constant(transform) -> bool:
    """Padding writes a nonzero constant only where some amount is positive (negative amounts crop)."""
    return transform[0] == "pad" and transform[2] not in (None, 0) and any(amount > 0 for amount in transform[1])


def _relation(transform, rank: int, positions: tuple[int, ...]):
    """How a pad or resize reads the positions (the row-major ``positions`` axes): untouched, else cropped (each output
    position one input position), resized by integer factors (one each, every input position read by some) or padded
    (a padded position reads none: not known)."""
    moved = set(_moved_axes(transform, rank)) & set(positions)
    if not moved:
        return "identity"
    if transform[0] == "interpolate":
        scales = transform[1] if isinstance(transform[1], (tuple, list)) else (transform[1],)
        return "window", all(type(f) is int and f >= 1 for f in scales)
    amounts = [transform[1][2 * (rank - 1 - a) + k] for a in moved for k in (0, 1)]
    return ("window", False) if all(isinstance(amount, int) and amount <= 0 for amount in amounts) else "top"


def _moved_axes(transform, rank: int) -> tuple[int, ...]:
    """The physical axes (of ``rank``) whose entries the transform moves: rolled, padded or resized."""
    if transform[0] == "roll":
        return tuple(axis % rank for shift, axis in zip(transform[1], transform[2]) if shift)
    if transform[0] == "pad":       # F.pad's (before, after) pairs, last axis first
        pad = transform[1]
        return tuple(rank - 1 - k for k in range(len(pad) // 2) if pad[2 * k] != 0 or pad[2 * k + 1] != 0)
    if transform[0] == "interpolate":
        return tuple(range(2, rank))    # a resize of the axes after (batch, channel)
    raise ValueError(f"unknown spatial transform {transform[0]!r}")


def _nearest(x, i, scale):
    src = x.labels[i]
    dst = term.Label(f"resized{i}", src.sort, src.dim, extent=("resize", src, scale))
    labels = (*x.labels[:i], dst, *x.labels[i + 1:])
    if int(scale) == scale:
        copy = term.Label(f"repeat{i}", term.POSITION)
        copies = term.move((*x.labels, copy), term.Bc(copy, int(scale)), x)
        return term.move(labels, term.Radix((src, copy), (dst,)), copies)
    mask = term.pred(("=", src, ("floor32", dst, 1 / scale)))
    if len(labels) == 4:
        # The 2D nearest kernel uses exact copy and doubling when the rounded extents match.
        n, m = ("size", src), ("size", dst)
        doubled = term.pred(("=", src, ("floordiv", dst, 2)))
        mask = term.co("where", term.pred(("=", m, ("mul", 2, n))), doubled, mask)
        mask = term.co("where", term.pred(("=", m, n)), term.pred(("=", src, dst)), mask)
    selected = term.Co((*labels, src), "where", (mask, x, term.Const((), 0.)))
    return term.red("sum", (src,), selected)


class SpatialTransform(Gather, Primitive):
    kind = "spatial_transform"
    assumes = ()
    sums_operands = False
    unit_constant = False
    first_step_excluded = "spatial transform requires first-step gradient statistics"
    tp_layout_transform = True
    builders = ("spatial_transform",)

    def affine(self, op):
        return True

    def output_layout(self, op):
        shape = list(op.attrs["input_shape"] or op.inputs[0].physical_layout or ())
        if not shape:
            return None
        transform = op.attrs["transform"]
        if transform[0] == "pad":
            for k, (before, after) in enumerate(zip(transform[1][::2], transform[1][1::2])):
                if before != 0 or after != 0:
                    axis = len(shape) - 1 - k
                    if shape[axis] == "batch" or any(isinstance(d, Dim) for d in factors(shape[axis])):
                        return None
                    shape[axis] = fixed_extent(("add", shape[axis], before, after))
        elif transform[0] == "interpolate":
            scales = transform[1] if isinstance(transform[1], (tuple, list)) else [transform[1]] * (len(shape) - 2)
            for axis, scale in enumerate(scales, 2):
                if any(isinstance(d, Dim) for d in factors(shape[axis])):
                    return None
                shape[axis] = fixed_extent(("resize", shape[axis], scale))
        return tuple(shape)

    sums = Sums.NONE  # padding, resizing, a roll: its backward adds a fixed window of copies, not a scaling axis

    @staticmethod
    def spatial_transform(graph, x, name, transform, input_shape=None, input_sizes=None):
        if transform[0] == "roll" and (not input_shape or any(input_shape[d] == "batch" for d in transform[2])):
            raise ValueError(f"{name}: a roll needs its input's physical shape and must not roll the batch axis, "
                             "which mixes examples")
        return graph._op(SpatialTransform.kind, (x,), x.dims, name, transform=tuple(transform),
                         input_shape=tuple(input_shape or ()), input_sizes=tuple(input_sizes or ()))

    def index_map(self, op):
        # a roll is a bijection of entries: of features within a position, or of positions, or of keys
        transform, shape = op.attrs["transform"], op.attrs["input_shape"] or op.inputs[0].physical_layout
        if not shape:
            return unknown(op)
        positions, keys = lead_axes(op.inputs[0], shape)
        if transform[0] != "roll":      # a pad (a crop) of trailing axes, a resize of the spatial ones (2 on)
            moved = set(_moved_axes(transform, len(shape)))
            return IndexMap((Map(_relation(transform, len(shape), positions),
                                 "top" if moved & set(keys) else "identity", passes=moved <= {*positions, *keys}),),
                            None)
        rolled = set(_moved_axes(transform, len(shape)))
        if not rolled & {*positions, *keys}:
            return position_wise(op)
        return IndexMap((Map("permute" if rolled & set(positions) else "identity",
                             "permute" if rolled & set(keys) else "identity", passes=rolled <= {*positions, *keys}),),
                        None)

    def layout_map(self, op, layout):
        # a constant resize, or a pad or crop by fixed amounts, shifts an extent by a constant factor or offset: the
        # axes (and which grow with the input) stay; runtime amounts (`count_value`) leave the extent unknown
        transform = op.attrs["transform"]
        fixed = transform[0] != "pad" or all(isinstance(amount, int) for amount in transform[1])
        return layout if fixed else None

    rule_set = rulelang.RuleSet("spatial_transform", forward=Cat(Input(0), If(Flag("inserts_constant"), ONE_, NOTHING)),
                               delta=DX, backward=(G,))

    def rescaling(self, op):
        return rescaled(op, {} if inserts_constant(op.attrs["transform"]) else {0: 1})   # zeros or a crop: linear

    def law(self, op, ins, sweep):
        return None if inserts_constant(op.attrs["transform"]) else super().law(op, ins, sweep)    # padding constants

    def coordinate_scale_input(self, op, dims):
        return 0 if self.rescaling(op).homogeneous else None

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()     # its input's entries rearranged

    def lineage(self, op, ins, sweep):
        # lineage indexes every graph Dim (feature or spatial): moving one, or an unrecorded layout, spreads the reads;
        # a batch or fixed-size axis is not a Dim, its entries untracked
        shape = op.attrs["input_shape"]
        moves = not shape or any(isinstance(d, Dim) for a in _moved_axes(op.attrs["transform"], len(shape))
                                 for d in factors(shape[a]))
        return lineage.spread(ins[0], op.output.dims) if moves else ins[0]

    def own_gains(self, op):
        return own_first(MOVES_COORDINATES)

    def forward_zero(self, op, z, pz):
        return z[0] and not inserts_constant(op.attrs["transform"])

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def invariance(self, op, out, copies):
        return [passes(out)]

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0]) if inserts_constant(op.attrs["transform"]) else xs[0]

    def flip_parity(self, op, xs, w):
        generic = inserts_constant(op.attrs["transform"])
        return provenance.par_generic(*filter(None, xs)) if generic else super().flip_parity(op, xs, w)

    def lipschitz_layouts(self, op):
        return True                    # checks its channel axis

    def lipschitz(self, op, xs, weight, ctx):
        transform, shape = op.attrs["transform"], op.attrs["input_shape"]
        if transform[0] == "roll":
            return scaled(xs[0])       # a permutation of entries on any layout keeps every norm
        if not shape or feature_axes(op.inputs[0]) != (1 - len(shape),):
            return no_rule(op, "no bound derived: no layout places its input's channels before the spatial axes")
        if transform[0] == "pad" and any(amount != 0 for amount in transform[1][2 * (len(shape) - 2):]):
            return no_rule(op, "no bound derived: it pads the channel axis")
        # each output slot copies an input slot (a nearest resize, a crop) or holds the pad constant in every channel
        x = xs[0]
        v = abs(transform[2]) if inserts_constant(transform) else 0.0
        norm = x.norm if x.norm in ("rms", "max") else "rms"
        return OpBound((norm,), (const(1.0),), largest(x.size_in(norm), v), norm,
                       also={"max": largest(x.size_in("max"), v)})

    def defn(self, op):
        def execute(xs, w, ctx):
            import torch.nn.functional as F

            transform = op.attrs["transform"]
            if transform[0] == "pad":
                _, pad, value = transform
                if any(type(amount) is not int for amount in pad):     # amounts of runtime extents (`count_value`)
                    pad = tuple(count_value(amount, runtime_leaf(ctx)) for amount in pad)
                    if op.attrs.get("crop") and any(not 0 <= -before <= size + after <= size for size, before, after
                                                    in zip(xs[0].shape[::-1], pad[::2], pad[1::2])):
                        raise UnsupportedMeasurementError(f"{op.output.name}: at runtime the slice's bounds "
                                                          "leave the axis or cross (start > "
                                                          "stop), which Python clamps, "
                                                          "wraps or empties and a crop would pad or fail on")
                return F.pad(xs[0], pad, mode="constant", value=value)
            if transform[0] == "interpolate":
                return F.interpolate(xs[0], scale_factor=transform[1], mode="nearest")
            _, shifts, dims = transform
            return xs[0].roll(shifts, dims)

        x = op.inputs[0]
        shape = source_layout(op) or ("batch", *x.dims, "height", "width")
        out = term.Input(movement.axes(shape), 0)
        transform = op.attrs["transform"]
        if transform[0] == "roll":
            for shift, axis in zip(transform[1], transform[2]):
                lab = out.labels[axis]
                out = term.move(out.labels, term.Mod(lab, lab, shift), out)
        elif transform[0] == "pad":
            for k, (lo, hi) in enumerate(zip(transform[1][::2], transform[1][1::2])):
                if lo != 0 or hi != 0:
                    lab = out.labels[-1 - k]
                    dst = term.Label(f"pad{k}", lab.sort, lab.dim)
                    ix = term.Aff(lab, dst, lo=lo, hi=hi, fill=transform[2] or 0.)
                    out = term.move(tuple(dst if l == lab else l for l in out.labels), ix, out)
        elif transform[0] == "interpolate":
            scale = transform[1]
            scales = scale if isinstance(scale, (tuple, list)) else (scale,) * (len(shape) - 2)
            for i, factor in enumerate(scales, 2):
                out = _nearest(out, i, factor)
        else:
            raise ValueError(f"{op.output.name}: unknown spatial transform {transform[0]!r}")
        return term.Defn(out, execute)

    def predict(self, op, xs, ctx):
        raise FirstStepRefused(f"{op.output.name}: spatial-transform moment statistics are not implemented")

    def limit(self, op, model, xs, layer, name):
        from ..tp.series import Series     # tp imports torch, which primitives load lazily
        from ..tp.tape import Node

        model.validate_axes(xs[0], op.inputs[0], op, name)
        shape = op.attrs["input_shape"] or op.inputs[0].physical_layout
        source = PhysicalLayout(op.inputs[0], model, shape, op.attrs["input_sizes"])
        target = PhysicalLayout(op.output, model)
        transform = lambda value: target.tape(self.run(op, [source.physical(value)], None, model.ctx))
        constant = transform(xs[0].zeros(model.tape.dtype))
        linear = lambda value: transform(value) - constant
        out = model.fixed_map(xs[0], linear, model.act_axes(op.output), name)
        if bool(constant.any()):
            return model.tape.add(out, Node.leaf(Series.of(constant), out.axes, out.shape), name)
        return out

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        raise LimitRefusal(
            f"{op.output.name}: spatial-transform fluctuation requires position covariance statistics")

    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES,
                               kwargs=(("base", {"in": 16, "width": 32, "out": 8}),
                                                          ("seq", 4), ("batch", 2), ("seeds", 16)))


def conformance_graph():
    from ..graph import Graph

    g = Graph()
    width = g.dim("width", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), width, "W_in")
    spatial = g.reshape(h, h.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", width, 2, 2), source_batch_axis=0)
    transformed = g.spatial_transform(spatial, "nearest", ("interpolate", (2, 3)),
                                      input_shape=("batch", width, 2, 2), input_sizes=(2, 32, 2, 2))
    transformed = g.spatial_transform(transformed, "crop_pad", ("pad", (-1, 1, -1, 2), 0.25),
                                      input_shape=("batch", width, 4, 6), input_sizes=(2, 32, 4, 6))
    transformed = g.spatial_transform(transformed, "roll", ("roll", (3, 2, -1), (1, 2, 3)),
                                      input_shape=("batch", width, 5, 6), input_sizes=(2, 32, 5, 6))
    tokens = g.reshape(transformed, transformed.dims, "tokens")
    tokens.producer.attrs.update(physical_shape=("batch", 30, width), source_batch_axis=0)
    tokens.layout = ("batch", ONE, width)
    averaged = g.position_reduce(tokens, "mean", keepdim=True)
    g.loss(g.linear(averaged, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g
