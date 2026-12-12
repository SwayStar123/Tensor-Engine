"""Fixed sliding-window gathers over physical position axes."""
from __future__ import annotations

from ..objectives import CROSS_ENTROPY
from ..defn import term
from .. import provenance, rulelang
from ..errors import DerivationError, FirstStepRefused, LimitRefusal, UnlinkedAxes
from ..graph import Dim
from ..lipschitz import OpBound, const, feature_axes, no_rule
from ..physical_layout import PhysicalLayout, expanded
from ..index_maps import IndexMap, Map
from .base import first_order, MOVES_COORDINATES, Dependence, Primitive, Sums, own_first, passes, rescaled
from .dependence import Gather
from .reshape import _axes
from .spatial_pool import _pair, covers

EXTENT_DEFAULTS = {"kernel_size": 1, "stride": 1, "padding": 0, "dilation": 1}


def _require_layouts(op, *layouts, refusal=UnlinkedAxes):
    if any(layout is None for layout in layouts):
        raise refusal(f"{op.output.name}: the unfold's executed layouts are not recorded")


class Unfold(Gather, Primitive):
    limit_masked = False
    kind = "unfold"
    assumes = ()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    tp_layout_transform = True
    first_step_excluded = "unfold requires first-step gradient statistics"
    builders = ("unfold",)
    rule_set = rulelang.identity("unfold")        # each output entry is an input entry
    affine = True                           # a gather (padding adds zeros)
    carries_copies = True                   # its linked channel axis takes identical slices to identical slices

    sums = Sums.NONE  # a gather: its backward adds a fixed window of overlapping copies, not a scaling axis

    def carried(self, op):
        return op.inputs                    # its channel coordinates, regrouped with the taps

    def rescaling(self, op):
        return rescaled(op, {0: 1})

    def own_gains(self, op):
        return own_first(MOVES_COORDINATES)

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    @staticmethod
    def unfold(graph, x, dims, name, config):
        return graph._op(Unfold.kind, (x,), tuple(dims), name, unfold=dict(config))

    def index_map(self, op):
        # each output position (window) reads its taps' input positions; a spatial unfold's windows may cover them all
        config, layout = op.attrs["unfold"], op.inputs[0].physical_layout
        spatial = config["kind"] == "spatial" and layout is not None and len(layout) == 4
        return IndexMap((Map(("window", spatial and covers(config, layout[2:])), "top"),), None)

    def axis_links(self, op):
        """Kept feature coordinates, including the channel factor of merged channel/tap storage."""
        before, after = op.inputs[0].physical_layout, self.output_layout(op)
        _require_layouts(op, before, after)
        return super().axis_links(op)

    def output_layout(self, op):
        # a spatial gather with split taps: (batch, channel, tap, window); a tensor unfold replaces its axis by the
        # window count and appends the taps (extents in the language of `Reshape.run`'s physical shapes)
        config, taps = op.attrs["unfold"], op.output.dims[-1]
        layout = op.inputs[0].physical_layout
        if layout is None:
            return None
        if config["kind"] == "tensor":
            axis, size, step = config["dimension"], config["size"], config["step"]
            axis %= len(layout)
            if isinstance(layout[axis], Dim) or layout[axis] == "batch":
                raise DerivationError(f"{op.output.name}: unfold requires a fixed position axis")
            windows = ("add", ("floordiv", ("add", layout[axis], -size), step), 1)
            return (*layout[:axis], windows, *layout[axis + 1:], taps)
        if len(layout) != 4 or layout[0] != "batch" or tuple(expanded(layout)[1:2]) != op.inputs[0].dims:
            return None
        extents = [("conv", layout[2 + a], *(_pair(config.get(k, d))[a] for k, d in EXTENT_DEFAULTS.items()))
                   for a in range(2)]
        windows = ("mul", *extents)
        if config.get("split_taps"):
            return (layout[0], layout[1], taps, windows)
        return (layout[0], ("mul", layout[1], taps), windows)

    def keeps_entries(self, op):
        return False

    def dependence(self, op):
        # its input's entries gathered into windows; its moments are not predicted (`predict` raises)
        return Dependence()

    def invariance(self, op, out, copies):
        return [passes(out)]

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0])

    def lipschitz_layouts(self, op):
        return True                    # checks its axes

    def lipschitz(self, op, xs, weight, ctx):
        x, config = op.inputs[0], op.attrs["unfold"]
        fx = feature_axes(x)
        if config["kind"] == "spatial":
            expected = (-3, -2) if fx == (-3,) and config.get("split_taps") else None
        else:
            windowed = None if x.physical_layout is None else x.physical_layout[config["dimension"]]
            positions = windowed is not None and windowed != "batch" and not isinstance(windowed, Dim)
            expected = (*(f - 1 for f in fx), -1) if positions else None
        if expected is None or feature_axes(op.output) != expected:
            return no_rule(op, "no bound derived: no layout places its windows' (feature, tap) axes")
        # a window's slot gathers K input slots' features (or zero padding): l2^2 <= K C RMS(x)^2 over its K C
        # entries, so its RMS and largest entry are at most x's, linearly
        norm = xs[0].norm if xs[0].norm in ("rms", "max") else "rms"
        return OpBound((norm,), (const(1.0),), xs[0].size_in(norm), norm, also={"max": xs[0].size_in("max")})

    def defn(self, op):
        def execute(xs, w, ctx):
            import torch.nn.functional as F

            config = dict(op.attrs["unfold"])
            kind = config.pop("kind")
            if kind == "spatial":
                split = config.pop("split_taps", False)
                output = F.unfold(xs[0], **config)
                if split:
                    taps = _pair(config["kernel_size"])[0] * _pair(config["kernel_size"])[1]
                    return output.reshape(output.shape[0], output.shape[1] // taps, taps, output.shape[2])
                return output
            if kind == "tensor":
                return xs[0].unfold(**config)
            raise ValueError(f"{op.output.name}: unknown unfold kind {kind!r}")

        config = op.attrs["unfold"]
        x = op.inputs[0]
        tap = term.feature(op.output.dims[-1], ":tap")
        if config["kind"] == "tensor":
            labels = _axes(x.physical_layout or ("batch", "position", *x.dims))
            axis = labels[config["dimension"]]
            window = term.Label("window", term.POSITION)
            ix = term.Aff(axis, window, tap, stride=config["step"], kernel=config["size"])
            kept = tuple(window if l == axis else l for l in labels)
            out = term.move((*kept, tap), ix, term.Input(labels, 0))
        else:
            channel, = term.features(x.dims)
            value = term.Input((term.B, channel, term.P), 0)
            windows = term.Label("windows", term.POSITION)
            pad = _pair(config.get("padding", 0))
            ix = term.Aff(term.P, windows, tap, lo=pad, hi=pad, stride=_pair(config.get("stride", 1)),
                          dilation=_pair(config.get("dilation", 1)), kernel=_pair(config["kernel_size"]))
            patches = term.move((term.B, channel, tap, windows), ix, value)
            flat = term.Label("flat", term.POSITION)
            out = term.move((term.B, channel, tap, flat), term.Radix((windows,), (flat,), ("infer",)), patches)
            if not config.get("split_taps"):
                packed = term.Label("packed", term.FEATURE, packed=(channel, tap))
                out = term.move((term.B, packed, flat), term.Radix((channel, tap), (packed,), ("infer",)), out)
        return term.Defn(out, execute)

    def predict(self, op, xs, ctx):
        raise FirstStepRefused(f"{op.output.name}: unfold moment statistics are not implemented")

    def limit(self, op, model, xs, layer, name):
        _require_layouts(op, op.inputs[0].physical_layout, op.output.physical_layout, refusal=LimitRefusal)
        source = PhysicalLayout(op.inputs[0], model)
        target = PhysicalLayout(op.output, model)
        fn = lambda value: target.tape(self.run(op, [source.physical(value)], None, model.ctx))
        return model.linear_map(op, xs[0], fn, name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        raise LimitRefusal(
            f"{op.output.name}: unfold fluctuation requires sliding-window position covariance statistics")

    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES,
                               kwargs=(("base", {"in": 12, "width": 24, "taps": 4, "out": 8}),
                                                          ("seq", 16), ("batch", 2), ("seeds", 12)))


def conformance_graph():
    from ..exponents import ONE
    from ..graph import DENSE, Graph

    g = Graph()
    width = g.dim("width", width=1)
    taps = g.dim("taps")
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), width, "W_in")
    spatial = g.reshape(h, h.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", width, 4, 4), source_batch_axis=0)
    windows = g.unfold(spatial, (width, taps), "unfold", {
        "kind": "spatial", "kernel_size": (2, 2), "dilation": (1, 1),
        "padding": (0, 0), "stride": (1, 1), "split_taps": True})
    tokens = g.reshape(windows, windows.dims, "tokens", order=(0, 3, 1, 2))
    tokens.layout = ("batch", ONE, width, taps)
    averaged = g.position_reduce(tokens, "mean", keepdim=True)
    g.loss(g.linear(averaged, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g
