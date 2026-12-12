"""Fixed-count spatial pooling: scale-preserving, with nonlinear max provenance."""
from ..objectives import CROSS_ENTROPY
import math

from ..defn import movement, term
from .. import provenance, rulelang
from ..errors import DerivationError, FirstStepRefused, LimitRefusal
from ..lipschitz import OpBound, const, feature_axes, least, no_rule, scaled
from ..physical_layout import PhysicalLayout, factors
from ..index_maps import IndexMap, Map
from .base import first_order, Dependence, Primitive, Sums, passes, rescaled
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
    for e, item in value.items():
        candidates.add_term(e, gathered(item.coef), {})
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


def _may_be_empty(op):
    """A dilated maximum can jump from left padding straight into right padding."""
    config = op.attrs["spatial_pool"]
    if config["kind"] != "max":
        return False
    pads = _pair(config.get("padding", 0))
    steps = _pair(config.get("dilation", 1))
    # Windows start before the end. From a negative start the first nonnegative tap lies in [0, dilation).
    return any(p and d > 1 and (type(n) is not int or n < d)
               for n, p, d in zip(op.attrs["input_shape"][2:], pads, steps))


def covers(config, sizes) -> bool:
    """Whether every input position lies in some window at every shape (``sizes``: the spatial extents): adaptive
    windows tile the input; fixed ones of contiguous taps leave no gap where the stride is at most the kernel, and reach
    the end in ceil mode or where the remainder (n + 2p - k) mod s is at most the padding (any remainder below s where
    the extent n is not fixed)."""
    if config["kind"].startswith("adaptive"):
        return True
    kernel, padding, dilation = (_pair(config.get(key, default)) for key, default in
                                 (("kernel_size", 1), ("padding", 0), ("dilation", 1)))
    stride = _pair(config.get("stride") or kernel)
    ceil = bool(config.get("ceil_mode", False))
    return all((d == 1 or k == 1) and s <= k and (ceil or (n + 2 * p - k if type(n) is int else s - 1) % s <= p)
               for n, k, s, p, d in zip(sizes, kernel, stride, padding, dilation))


def _adaptive(x, axis, size, maximum):
    """The bin [floor(i*n/m), ceil((i+1)*n/m)) along one spatial axis."""
    src = x.labels[axis]
    if size is None:
        return x
    dst = term.Label(f"bin{axis}", term.POSITION, extent=size)
    n = ("size", src)
    mask = term.pred(("and", ("<", ("mul", dst, n), ("mul", ("add", src, 1), size)),
                      ("<", ("mul", src, size), ("mul", ("add", dst, 1), n))))
    labels = (*x.labels[:axis], dst, *x.labels[axis + 1:])
    fill = term.Const((), -math.inf if maximum else 0.)
    values = term.Co((*labels, src), "where", (mask, x, fill))
    if maximum:
        return term.red("max", (src,), values, first=mask)
    return term.co("div", term.red("sum", (src,), values), term.red("sum", (src,), mask))


def _fixed(x, config, maximum):
    kernel = _pair(config["kernel_size"])
    stride = _pair(config.get("stride") or kernel)
    padding = _pair(config.get("padding", 0))
    dilation = _pair(config.get("dilation", 1))
    value, divisor = x, term.Const((), 1.)
    taps = []
    for i, (src, k, s, p, d) in enumerate(zip(x.labels[2:], kernel, stride, padding, dilation)):
        extent = ("pool", src, k, s, p, d, bool(config.get("ceil_mode")))
        window = term.Label(f"window{i}", term.POSITION, extent=extent)
        tap = term.Label(f"tap{i}", term.FEATURE, extent=k)
        taps.append(tap)
        hi = p
        if config.get("ceil_mode"):
            hi = ("add", ("mul", s, extent), d * (k - 1) + 1 - s - p, ("mul", -1, src))
        ix = term.Aff(src, window, tap, lo=p, hi=hi, stride=s, dilation=d, kernel=k, fill=-math.inf if maximum else 0.)
        labels = tuple(window if lab == src else lab for lab in value.labels)
        value = term.move((*labels, tap), ix, value)
        if maximum or config.get("divisor_override") is None:
            pad = p if not maximum and config.get("count_include_pad", True) else 0
            offset = ("add", ("mul", window, s), ("mul", tap, d), -p)
            mask = term.pred(("and", ("<=", -pad, offset), ("<", offset, ("add", ("size", src), pad))))
            divisor = term.co("mul", divisor, mask if maximum else term.red("sum", (tap,), mask))
    if maximum:
        return term.red("max", tuple(taps), value, first=divisor)
    if config.get("divisor_override") is not None:
        divisor = term.Const((), config["divisor_override"])
    return term.co("div", term.red("sum", tuple(taps), value), divisor)


class SpatialPool(Primitive):
    limit_masked = False
    kind = "spatial_pool"
    assumes = ()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_excluded = "spatial pooling requires first-step gradient statistics"
    tp_layout_transform = True
    carries_copies = True                   # channel by channel: identical channels pool alike
    builders = ("spatial_pool",)

    def index_map(self, op):
        # each output position (row-major over the spatial axes) pools a window of input positions per channel; a max's
        # backward reaches only each window's argmax, so only an average's windows cover
        config = op.attrs["spatial_pool"]
        covered = "max" not in config["kind"] and covers(config, op.attrs["input_shape"][2:])
        return IndexMap((Map(("window", covered), "top", unsure=_may_be_empty(op)),), None)

    def carried(self, op):
        return op.inputs                    # per channel

    def local_along(self, op, dim, index):
        return dim in op.inputs[0].dims     # a channel's entries pool into that channel, over a fixed window

    def linear_inputs(self, op):
        return () if "max" in op.attrs["spatial_pool"]["kind"] else (0,)      # an average is linear, a max is not

    def rescaling(self, op):
        return rescaled(op, {0: 1})        # an average or a max: positively homogeneous of degree one

    def forward_zero(self, op, z, pz):
        return z[0] and not _may_be_empty(op)

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    sums = Sums.NONE  # a max, or an average over a fixed window of fixed spatial dims: no scaling axis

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

    def kinked(self, op):
        return "max" in op.attrs["spatial_pool"]["kind"]       # the maximum jumps where two entries cross

    def dead_entries(self, op):
        return "max" in op.attrs["spatial_pool"]["kind"]       # an entry below its window's maximum passes none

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
        if _may_be_empty(op):
            return no_rule(op, "max pooling may return -inf on an all-padding window")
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
        # An empty maximum is -inf, not a window of zeros.
        from .dependence import einsum, zero_unless
        a, b = _windows(op, step.shapes[0], step.out_shape)
        result = zero_unless(einsum("...ij,pi,qj->...pq", step.nonzero(0), a, b), step.out_shape)
        if op.attrs["spatial_pool"]["kind"] == "max":
            present = a.any(1)[:, None] & b.any(1)[None, :]
            return result.masked_fill(~present, -math.inf)
        return result

    def defn(self, op):
        def execute(xs, w, ctx):
            config = dict(op.attrs["spatial_pool"])
            return _pool(config.pop("kind"), xs[0], config)

        config = op.attrs["spatial_pool"]
        maximum = "max" in config["kind"]
        out = term.Input(movement.axes(op.attrs["input_shape"]), 0)
        if config["kind"].startswith("adaptive"):
            # Reduce the innermost axis first so ties choose the first row, then the first column.
            bins = tuple(enumerate(_pair(config["output_size"]), 2))
            for i, size in reversed(bins) if maximum else bins:
                out = _adaptive(out, i, size, maximum)
        else:
            out = _fixed(out, config, maximum)
        return term.Defn(out, execute)

    def predict(self, op, xs, ctx):
        raise FirstStepRefused(f"{op.output.name}: spatial pooling moment statistics are not implemented")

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
        g.loss(g.linear(tokens, out, "W_" + kind), CROSS_ENTROPY)
    return g
