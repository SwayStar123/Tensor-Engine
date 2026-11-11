"""Fixed sliding-window gathers over physical position axes."""
from __future__ import annotations

from .. import provenance, rulelang
from ..exponents import ONE
from ..graph import Dim
from ..lipschitz import OpBound, const, feature_axes, no_rule
from .base import FULL, Dependence, PositionMap, Primitive, Reach, Sums, passes
from .reshape import Reshape, _linked
from .spatial_pool import _pair

EXTENT_DEFAULTS = {"kernel_size": 1, "stride": 1, "padding": 0, "dilation": 1}


class Unfold(Reshape):
    kind = "unfold"
    builders = ("unfold",)
    claims = ()
    rule_set = rulelang.identity("unfold")        # each output entry is an input entry
    lineage = Primitive.lineage             # taps gather channels across positions: spread, not a regrouping
    covers_inputs = False                  # strides, dilation and incomplete end windows can skip entries

    sums = Sums.NONE  # a gather: its backward adds a fixed window of overlapping copies, not a scaling axis

    def position_map(self, op):
        # not Reshape's True for a regrouping: windows over positions
        return PositionMap()

    def position_count(self, op, inputs, recorded=None):
        return inputs[0] if recorded is None else recorded      # fixed windows and strides keep the leading power

    def gradient_share(self, op, index, reach, inputs, output):
        config, layout = op.attrs["unfold"], op.inputs[index].physical_layout
        if config["kind"] == "tensor":
            extents = (config["size"], config["step"])
            axis = config["dimension"] % len(layout) if layout else None
            positions = axis is not None and axis > 0 and not isinstance(layout[axis], Dim)
            fixed = all(isinstance(v, int) and v > 0 for v in extents)
        elif config["kind"] == "spatial":
            positions = layout is not None and len(layout) == 4 and not any(isinstance(e, Dim) for e in layout[2:])
            fixed = all(isinstance(v, int) and (v >= 0 if k == "padding" else v > 0)
                        for k, default in EXTENT_DEFAULTS.items() for v in _pair(config.get(k, default)))
        else:
            raise ValueError(f"{op.output.name}: unfold gradient support not derived: unknown kind {config['kind']!r}")
        if reach != FULL or inputs[index] != output or not positions or not fixed:
            raise ValueError(f"{op.output.name}: unfold gradient support not derived: needs full output coverage "
                             "and recorded position axes with fixed windows preserving their power")
        # Fixed windows read Theta(input positions), but neither gaps nor the finite end remainder are counted.
        return Reach.of(ONE, base_full=False)

    @staticmethod
    def unfold(graph, x, dims, name, config):
        return graph._op(Unfold.kind, (x,), tuple(dims), name, unfold=dict(config))

    def axis_links(self, op):
        """From the executed map (`output_layout`): a tensor unfold keeps every axis but the unfolded one (now the window
        count) in place and appends the taps; a spatial one with split taps keeps batch and channel. Refused where the
        layouts are not recorded (a merged-taps spatial unfold)."""
        before, after = op.inputs[0].physical_layout, self.output_layout(op)
        if before is None or after is None:
            raise NotImplementedError(f"{op.output.name}: the unfold's executed layouts are not recorded")
        config = op.attrs["unfold"]
        kept = [p for p in range(len(before)) if p != config["dimension"] % len(before)] if config["kind"] == "tensor" \
            else [0, 1]
        return _linked(op, tuple(before), tuple(after), [(p, p) for p in kept])

    def output_layout(self, op):
        # a spatial gather with split taps: (batch, channel, tap, window); a tensor unfold replaces its axis by the
        # window count and appends the taps (extents in the language of `Reshape.run`'s physical shapes)
        layout, config, taps = op.inputs[0].physical_layout, op.attrs["unfold"], op.output.dims[-1]
        if layout is None:
            return None
        if config["kind"] == "tensor":
            axis, size, step = config["dimension"], config["size"], config["step"]
            windows = ("add", ("floordiv", ("add", layout[axis], -size), step), 1)
            return (*layout[:axis], windows, *layout[axis + 1:], taps)
        if not config.get("split_taps") or len(layout) != 4:
            return None
        extents = [("conv", layout[2 + a], *(_pair(config.get(k, d))[a] for k, d in EXTENT_DEFAULTS.items()))
                   for a in range(2)]
        return (layout[0], layout[1], taps, ("mul", *extents))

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

    def run(self, op, xs, w, ctx):
        import torch.nn.functional as F

        config = dict(op.attrs["unfold"])
        kind = config.pop("kind")
        if kind == "spatial":
            split = config.pop("split_taps", False)
            output = F.unfold(xs[0], **config)
            if split:
                taps = config["kernel_size"][0] * config["kernel_size"][1]
                return output.reshape(output.shape[0], output.shape[1] // taps, taps, output.shape[2])
            return output
        if kind == "tensor":
            return xs[0].unfold(**config)
        raise ValueError(f"{op.output.name}: unknown unfold kind {kind!r}")

    def predict(self, op, xs, ctx):
        raise NotImplementedError(f"{op.output.name}: unfold moment statistics are not implemented")

    def first_step(self, op, xs, y, sc):
        raise NotImplementedError(f"{op.output.name}: unfold requires first-step gradient statistics")

    def limit(self, op, model, xs, layer, name):
        raise NotImplementedError(f"{name}: unfold TP requires sliding-window position covariance statistics")

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        raise NotImplementedError(
            f"{op.output.name}: unfold fluctuation requires sliding-window position covariance statistics")

    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES,
                               kwargs=(("base", {"in": 12, "width": 24, "taps": 4, "out": 8}),
                                                          ("seq", 4), ("batch", 2), ("seeds", 12)))


def conformance_graph():
    from ..exponents import ONE
    from ..graph import DENSE, Graph

    g = Graph()
    width = g.dim("width", width=1)
    taps = g.dim("taps")
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), width, "W_in")
    spatial = g.reshape(h, h.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", width, 2, 2), source_batch_axis=0)
    windows = g.unfold(spatial, (width, taps), "unfold", {
        "kind": "spatial", "kernel_size": (2, 2), "dilation": (1, 1),
        "padding": (0, 0), "stride": (1, 1), "split_taps": True})
    tokens = g.reshape(windows, windows.dims, "tokens", order=(0, 3, 1, 2))
    tokens.layout = ("batch", ONE, width, taps)
    averaged = g.position_reduce(tokens, "mean", keepdim=True)
    g.loss(g.linear(averaged, g.dim("out"), "W_out"))
    return g
