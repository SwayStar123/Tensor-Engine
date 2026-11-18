"""Fixed-count spatial pooling: scale-preserving, with nonlinear max provenance."""
import math

from .. import provenance, rulelang
from ..errors import DerivationError, LimitRefusal
from ..lipschitz import OpBound, const, feature_axes, least, no_rule, scaled
from ..physical_layout import PhysicalLayout, factors, fixed_extent
from .base import Dependence, PositionMap, Primitive, Sums, passes, same_axes
from .reshape import Reshape
from .position_reduce import fixed_reduction_dims, reduction_shape


def _pair(value):
    """PyTorch's pair normalisation: a one-element sequence repeats, a scalar doubles."""
    values = tuple(value) if isinstance(value, (tuple, list)) else (value,)
    return values * 2 if len(values) == 1 else values


def _max_pool_windows(value, config, adaptive):
    import torch
    import torch.nn.functional as F

    if adaptive:
        maxima = F.adaptive_max_pool2d(value, **config)
        out_height, out_width = maxima.shape[-2:]
        height, width = value.shape[-2:]
        rows = torch.arange(out_height, device=value.device)
        columns = torch.arange(out_width, device=value.device)
        row_start = torch.div(rows * height, out_height, rounding_mode="floor")
        row_end = torch.div((rows + 1) * height + out_height - 1, out_height, rounding_mode="floor")
        column_start = torch.div(columns * width, out_width, rounding_mode="floor")
        column_end = torch.div((columns + 1) * width + out_width - 1, out_width, rounding_mode="floor")
        window_height = int((row_end - row_start).max())
        window_width = int((column_end - column_start).max())
        row_indices = row_start[:, None] + torch.arange(window_height, device=value.device)
        column_indices = column_start[:, None] + torch.arange(window_width, device=value.device)
        valid_rows = row_indices < row_end[:, None]
        valid_columns = column_indices < column_end[:, None]
        indices = (row_indices.clamp_max(height - 1)[:, None, :, None] * width
                   + column_indices.clamp_max(width - 1)[None, :, None, :])
        valid = valid_rows[:, None, :, None] & valid_columns[None, :, None, :]
    else:
        maxima = F.max_pool2d(value, **config)
        out_height, out_width = maxima.shape[-2:]
        height, width = value.shape[-2:]
        kernel = _pair(config["kernel_size"])
        stride = _pair(config.get("stride") or config["kernel_size"])
        padding = _pair(config.get("padding", 0))
        dilation = _pair(config.get("dilation", 1))
        rows = (torch.arange(out_height, device=value.device)[:, None] * stride[0] - padding[0]
                + torch.arange(kernel[0], device=value.device) * dilation[0])
        columns = (torch.arange(out_width, device=value.device)[:, None] * stride[1] - padding[1]
                   + torch.arange(kernel[1], device=value.device) * dilation[1])
        valid_rows = (rows >= 0) & (rows < height)
        valid_columns = (columns >= 0) & (columns < width)
        indices = (rows.clamp(0, height - 1)[:, None, :, None] * width
                   + columns.clamp(0, width - 1)[None, :, None, :])
        valid = valid_rows[:, None, :, None] & valid_columns[None, :, None, :]

    return maxima.shape, indices.reshape(1, 1, out_height * out_width, -1), valid.reshape(
        1, 1, out_height * out_width, -1)


def _max_pool_winners(value, physical, shape, config, adaptive):
    """(winner per window, output shape, the series whose orders decided them, windows tied: `select.topk_mask`)."""
    import torch

    from ..tp.select import _compare, topk_mask     # tp imports torch, which primitives load lazily
    from ..tp.series import Series

    zero = physical(torch.zeros(shape, dtype=torch.float64))
    out_shape, indices, valid = _max_pool_windows(zero, config, adaptive)
    batch, channels = zero.shape[:2]
    indices = indices.expand(batch, channels, -1, -1)
    valid = valid.expand_as(indices)
    if not bool(valid.any(-1).all()):
        raise LimitRefusal("max pooling has an all-padding window (-inf), requiring a structural output mask")
    def gathered(c):
        return physical(c.expand(shape)).flatten(2).unsqueeze(2).expand(-1, -1, indices.shape[2], -1).gather(-1, indices)
    candidates = Series(floor=value.floor and value.floor.mapped(gathered, [shape]))     # its incomplete orders decide nothing
    for e, term in value.items():
        candidates.add_term(e, gathered(term.coef), {})
    if any(not bool(torch.isfinite(t.coef[valid]).all()) for t in candidates.terms.values()):
        raise LimitRefusal("max pooling over a non-finite entry has no limit selection")
    chosen, ties = topk_mask(candidates, 1, -1, indices.shape, valid)
    position = chosen.to(torch.int64).argmax(-1, keepdim=True)
    orders = sorted(candidates.terms, reverse=True)
    used = set()
    if orders:
        keys = [candidates.terms[e].coef for e in orders]
        every = torch.arange(indices.shape[-1]).expand(indices.shape)
        _, first, _ = _compare(keys, position, every)
        used = {orders[i] for i in first[..., 0, :][valid].unique().tolist() if i < len(orders)}
    selection = Series({e: term for e, term in value.items() if e in used}, value.floor)
    return indices.gather(-1, position).squeeze(-1), out_shape, selection, ties


def _pool(kind, value, config):
    import torch.nn.functional as F

    functions = {"adaptive_avg": F.adaptive_avg_pool2d, "adaptive_max": F.adaptive_max_pool2d,
                 "avg": F.avg_pool2d, "max": F.max_pool2d}
    return functions[kind](value, **config)


def _windows(op, shape, out_shape):
    """Which input index each output index's window covers, along each of the two spatial axes."""
    from .dependence import windows
    config = op.attrs["spatial_pool"]
    adaptive = config["kind"].startswith("adaptive")
    kernel, padding, dilation = (_pair(config.get(key, default)) for key, default in
                                 (("kernel_size", 1), ("padding", 0), ("dilation", 1)))
    stride = _pair(config.get("stride") or kernel)
    return tuple(windows(shape[i - 2], out_shape[i - 2], kernel[i], stride[i], padding[i], dilation[i], adaptive).any(1)
                 for i in range(2))


class SpatialPool(Reshape):
    limit_masked = False
    kind = "spatial_pool"
    tp_layout_transform = True
    builders = ("spatial_pool",)

    def axis_links(self, op):
        return same_axes(op, [0])

    claims = ()                             # no reshape claim: a pool is not a regrouping
    lineage = Primitive.lineage             # channel by channel over positions (untracked), not a regrouping
    flip_sum = False                        # not a gather's sum of entries: a max selects by value

    # ----- sign flips (`measurable`): not Reshape's entry copy or regroup ---------------------------------------------
    def odd_slots(self, op):
        # an average is linear in its input; a max is not odd (max(-x) = -min(x))
        return () if "max" in op.attrs["spatial_pool"]["kind"] else (0,)

    def flip_local(self, op, dim, index):
        # an average pools each channel alone: negating a channel's slice negates its pooled entries alone
        return "max" not in op.attrs["spatial_pool"]["kind"]

    def alike_map(self, op, level, axes):
        # an average is one fixed linear map of every channel's positions: i.i.d. or exchangeable channels stay so
        return None if "max" in op.attrs["spatial_pool"]["kind"] else level

    def entry_maps(self, op):
        # no entry copy: a max selects by value and an average mixes positions; neither keeps zero cross moments
        return False, frozenset()

    sums = Sums.NONE  # a max, or an average over a fixed window of fixed spatial dims: no scaling axis

    def position_map(self, op):
        # not Reshape's True for a regrouping: windows over spatial positions
        return PositionMap()

    def output_layout(self, op):
        shape, config = op.attrs["input_shape"], op.attrs["spatial_pool"]
        if config["kind"].startswith("adaptive"):
            sizes = tuple(old if new is None else new for old, new in zip(shape[2:], _pair(config["output_size"])))
        else:
            kernel = _pair(config["kernel_size"])
            stride = _pair(config.get("stride") or config["kernel_size"])
            padding, dilation = _pair(config.get("padding", 0)), _pair(config.get("dilation", 1))
            sizes = tuple(fixed_extent(("pool", shape[i + 2], kernel[i], stride[i], padding[i], dilation[i],
                                        bool(config.get("ceil_mode", False)))) for i in range(2))
        return (*shape[:2], *sizes)

    @staticmethod
    def spatial_pool(graph, x, name, config, input_shape=None, input_sizes=None):
        input_shape = reduction_shape(x, name, input_shape)
        reduced = fixed_reduction_dims(x, (2, 3), name, input_shape)
        if any(dim in x.dims for dim in reduced):
            raise DerivationError(f"{name}: spatial_pool feature-axis reduction is not represented in output "
                                  "dimensions")
        if (len(input_shape) != 4 or input_shape[0] != "batch"
                or factors(input_shape[1]) != x.dims):
            raise ValueError(f"{name}: spatial_pool unverified reduction layout for {x.name}; "
                             "requires verified (batch, channel, height, width) axis roles")
        return graph._op(SpatialPool.kind, (x,), x.dims, name, spatial_pool=dict(config),
                         reduced_dims=reduced, input_shape=tuple(input_shape), input_sizes=tuple(input_sizes or ()))

    def keeps_entries(self, op):
        return False

    def dependence(self, op):
        return Dependence()     # its moments are not predicted (`predict` raises); a mean over a fixed window

    rule_set = rulelang.identity("spatial_pool")

    def invariance(self, op, out, copies):
        return [passes(out)]

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0]) if "max" in op.attrs["spatial_pool"]["kind"] else xs[0]

    def flip_parity(self, op, xs, w):
        generic = "max" in op.attrs["spatial_pool"]["kind"]
        return provenance.par_generic(*filter(None, xs)) if generic else super().flip_parity(op, xs, w)

    def lipschitz_layouts(self, op):
        return True                    # checks its channel axis

    def lipschitz(self, op, xs, weight, ctx):
        if feature_axes(op.inputs[0]) != (1 - len(op.attrs["input_shape"]),):
            return no_rule(op, "no bound derived: no layout places its input's channels on the axis it pools")
        config, x = op.attrs["spatial_pool"], xs[0]
        window = x.numel if config["kind"].startswith("adaptive") else const(math.prod(_pair(config["kernel_size"])))
        if "max" in config["kind"]:
            # per channel |max_j u_j - max_j v_j| <= max_j |u_j - v_j| over the m window positions, and
            # sum_c max_j u_jc^2 is at most min(m, C) times a position's sum of squares (adaptive: m unknown, C)
            spread = least(window, x.numel) ** 0.5
            return OpBound(("rms",), (spread,), least(spread * x.size_in("rms"), x.size_in("max")),
                           also={"max": x.size_in("max")})
        # an average: nonnegative weights over the window's positions summing to at most 1 (padding counts as zero),
        # a convex combination of slots in every per-slot norm; a divisor override d: weights summing to m / d
        override = config.get("divisor_override")
        return scaled(x, window / override if override else 1.0)

    def constants(self, op, step):
        # an exact zero where every entry of the window is (not a gather: `Reshape.constants`)
        from .dependence import einsum, zero_unless
        a, b = _windows(op, step.shapes[0], step.out_shape)
        return zero_unless(einsum("...ij,pi,qj->...pq", step.nonzero(0), a, b), step.out_shape)

    def demand(self, op, step, out):
        # each output reads its window along each of the two spatial axes (a max's winner is value dependent: any entry
        # of its window may be it)
        from .dependence import einsum
        a, b = _windows(op, step.shapes[0], out.shape)
        return [einsum("...pq,pi,qj->...ij", out, a, b)], None

    def run(self, op, xs, w, ctx):
        config = dict(op.attrs["spatial_pool"])
        return _pool(config.pop("kind"), xs[0], config)

    def predict(self, op, xs, ctx):
        raise DerivationError(f"{op.output.name}: spatial pooling moment statistics are not implemented")

    def first_step(self, op, xs, y, sc):
        raise DerivationError(f"{op.output.name}: spatial pooling requires first-step gradient statistics")

    def limit(self, op, model, xs, layer, name):
        model.validate_axes(xs[0], op.inputs[0], op, name)
        shape = op.attrs["input_shape"]
        source = PhysicalLayout(op.inputs[0], model, shape, op.attrs["input_sizes"])
        target = PhysicalLayout(op.output, model)
        config = dict(op.attrs["spatial_pool"])
        kind = config.pop("kind")
        if "max" in kind:
            from ..tp.select import TIED, refuse_untracked
            refuse_untracked(xs[0], model.refuse, name)
            winners, out_shape, selection, ties = _max_pool_winners(xs[0].value, source.physical, xs[0].shape,
                                                                    config, kind == "adaptive_max")
            if ties:
                model.refuse(f"{name}: {TIED} at {ties} windows")

            def pool(value):
                physical = source.physical(value)
                return target.tape(physical.flatten(2).gather(-1, winners).reshape(out_shape))
        else:
            pool = lambda value: target.tape(self.run(op, [source.physical(value)], None, model.ctx))
            selection = None
        return model.fixed_map(xs[0], pool, model.act_axes(op.output), name, selection=selection,
                               data=(xs[0],) if selection is not None else ())

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        raise LimitRefusal(
            f"{op.output.name}: spatial_pool fluctuation requires position covariance statistics"
        )

    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES, optimizers=("adam",),
                               kwargs=(("base", {"in": 16, "width": 32, "out": 8}),
                                       ("seq", 4), ("batch", 2), ("seeds", 20)))


def conformance_graph():
    from ..graph import DENSE, Graph

    g = Graph()
    width = g.dim("width", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), width, "W_in")
    spatial = g.reshape(h, h.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", width, 2, 2), source_batch_axis=0)
    out = g.dim("out")
    for kind in ("avg", "max"):
        pooled = g.spatial_pool(spatial, kind + "_pool", {"kind": kind, "kernel_size": 2},
                                input_sizes=(2, 16, 2, 2))
        tokens = g.reshape(pooled, pooled.dims, kind + "_tokens")
        tokens.producer.attrs.update(physical_shape=("batch", 1, width), source_batch_axis=0)
        g.loss(g.linear(tokens, out, "W_" + kind))
    return g
