"""Fixed-count spatial pooling: scale-preserving, with nonlinear max provenance."""
import math

from .. import provenance, rulelang
from ..lipschitz import OpBound, const, feature_axes, least, no_rule, scaled
from .base import Dependence, PositionMap, Primitive, Sums, passes, same_axes
from .reshape import Reshape
from .position_reduce import fixed_reduction_dims, reduction_shape


def _pair(value):
    """PyTorch's pair normalisation: a one-element sequence repeats, a scalar doubles."""
    values = tuple(value) if isinstance(value, (tuple, list)) else (value,)
    return values * 2 if len(values) == 1 else values


def _max_pool_unique_winners(value, config, adaptive):
    import torch
    import torch.nn.functional as F

    if adaptive:
        maxima, winners = F.adaptive_max_pool2d(value, return_indices=True, **config)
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
        maxima, winners = F.max_pool2d(value, return_indices=True, **config)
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

    indices = indices.reshape(1, 1, out_height * out_width, -1)
    valid = valid.reshape(1, 1, out_height * out_width, -1)
    flat = value.flatten(2).unsqueeze(2).expand(-1, -1, out_height * out_width, -1)
    candidates = flat.gather(3, indices.expand(value.shape[0], value.shape[1], -1, -1))
    remaining = valid & (indices != winners.flatten(2).unsqueeze(-1))
    runner_up = candidates.masked_fill(~remaining, -torch.inf).max(dim=-1).values
    return (runner_up != maxima.flatten(2)).reshape_as(maxima)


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

    def regroups(self, op):
        return ()

    def entry_maps(self, op):
        # no entry copy: a max selects by value and an average mixes positions; neither keeps zero cross moments
        return False, frozenset()

    sums = Sums.NONE  # a max, or an average over a fixed window of fixed spatial dims: no scaling axis

    def position_map(self, op):
        # not Reshape's True for a regrouping: windows over spatial positions
        return PositionMap()

    def output_layout(self, op):
        """Pooling changes physical extents; its builder does not establish the output layout."""
        return None

    @staticmethod
    def spatial_pool(graph, x, name, config, input_shape=None, input_sizes=None):
        input_shape = reduction_shape(x, name, input_shape)
        reduced = fixed_reduction_dims(x, (2, 3), name, input_shape)
        if any(dim in x.dims for dim in reduced):
            raise ValueError(f"{name}: spatial_pool feature-axis reduction is not represented in output dimensions")
        if (len(input_shape) != 4 or input_shape[0] != "batch"
                or len(x.dims) != 1 or input_shape[1] != x.dims[0]):
            raise ValueError(f"{name}: spatial_pool unverified reduction layout for {x.name}; "
                             "requires canonical (batch, feature, height, width) axis roles")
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
        raise NotImplementedError(f"{op.output.name}: spatial pooling moment statistics are not implemented")

    def first_step(self, op, xs, y, sc):
        raise NotImplementedError(f"{op.output.name}: spatial pooling requires first-step gradient statistics")

    def limit(self, op, model, xs, layer, name):
        shape = op.attrs["input_shape"]
        expected_axes = model.act_axes(op.inputs[0])
        if xs[0].axes != expected_axes:
            raise ValueError(f"spatial_pool {name}: TP axis order for input {op.inputs[0].name!r} is "
                             f"{xs[0].axes}, expected {expected_axes}")
        channel = shape[1]
        if channel != op.inputs[0].dims[0]:
            raise NotImplementedError(f"{name}: spatial_pool TP channel layout does not match its feature dimension")

        sizes = op.attrs["input_sizes"]
        if len(sizes) != 4:
            raise NotImplementedError(f"{name}: spatial_pool TP requires concrete physical input sizes")
        height, width = sizes[2:]

        canonical = len(xs[0].axes) == 3 and xs[0].axes[:2] == ("B", "P")

        def physical(value):
            if not canonical:
                return value
            batch, _, features = value.shape
            if height * width != value.shape[1]:
                raise ValueError(f"{name}: spatial_pool input has {value.shape[1]} positions, expected {height * width}")
            return value.transpose(1, 2).reshape(batch, features, height, width)

        def pool(value):
            pooled = self.run(op, [physical(value)], None, model.ctx)
            return pooled.flatten(2).transpose(1, 2)

        kind = op.attrs["spatial_pool"]["kind"]
        if "max" in kind and xs[0].value.lead is None:
            raise NotImplementedError(
                f"{name}: {kind} TP series requires a unique leading winner in every pooling window"
            )
        if "max" in kind:
            leading = xs[0].value.terms[xs[0].value.lead].coef
            leading_physical = physical(leading)
            config = dict(op.attrs["spatial_pool"])
            config.pop("kind")
            unique = _max_pool_unique_winners(leading_physical, config, kind == "adaptive_max")
            if not bool(unique.all()):
                raise NotImplementedError(
                    f"{name}: {kind} TP series requires a unique leading winner in every pooling window"
                )

        return model.smooth(pool, op, xs[0], model.act_axes(op.output), name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        raise NotImplementedError(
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
