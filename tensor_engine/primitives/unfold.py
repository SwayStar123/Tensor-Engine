"""Fixed sliding-window gathers over physical position axes."""
from __future__ import annotations

from .. import provenance, rules
from .base import passes
from .reshape import Reshape


class Unfold(Reshape):
    kind = "unfold"
    builders = ("unfold",)
    claims = ()

    def accumulations(self, op, d):
        return ()  # a gather over a fixed window: its backward adds O(1) overlapping copies

    @staticmethod
    def unfold(graph, x, dims, name, config):
        return graph._op(Unfold.kind, (x,), tuple(dims), name, unfold=dict(config))

    def keeps_entries(self, op):
        return False

    def forward(self, op, xs, p, ctx):
        return [xs[0]]

    def delta(self, op, xs, dxs, p, ctx):
        return rules._keep(dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        return [g]

    def invariance(self, op, out, copies):
        return [passes(out)]

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0])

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
        from ..validate import ConformanceCase
        return ConformanceCase(conformance_graph, kwargs=(("base", {"in": 12, "width": 24, "taps": 4, "out": 8}),
                                                          ("seq", 4), ("batch", 2)))


def conformance_graph():
    from ..exponents import ONE
    from ..graph import Graph

    g = Graph()
    width = g.dim("width", width=1)
    taps = g.dim("taps")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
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
