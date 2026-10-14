"""Fixed padding and nearest-neighbour resizing of physical spatial axes."""
from __future__ import annotations

from .. import provenance, rules
from ..exponents import ONE
from .base import Primitive, passes


class SpatialTransform(Primitive):
    kind = "spatial_transform"
    builders = ("spatial_transform",)

    @staticmethod
    def spatial_transform(graph, x, name, transform):
        return graph._op(SpatialTransform.kind, (x,), x.dims, name, transform=tuple(transform))

    def forward(self, op, xs, p, ctx):
        transform = op.attrs["transform"]
        if transform[0] == "pad" and transform[2] not in (None, 0):
            return [xs[0], ONE]
        return [xs[0]]

    def delta(self, op, xs, dxs, p, ctx):
        return rules._keep(dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        return [g]

    def homogeneous(self, op):
        transform = op.attrs["transform"]
        return (0,) if transform[0] == "interpolate" or transform[2] in (None, 0) else ()

    def coordinate_scale_input(self, op, dims):
        return 0 if self.homogeneous(op) else None

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]

    def forward_zero(self, op, z, pz):
        transform = op.attrs["transform"]
        return z[0] and (transform[0] == "interpolate" or transform[2] in (None, 0))

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def invariance(self, op, out, copies):
        return [passes(out)]

    def init_parity(self, op, xs, sweep):
        transform = op.attrs["transform"]
        if transform[0] == "interpolate" or transform[2] in (None, 0):
            return xs[0]
        return provenance.par_generic(xs[0])

    def run(self, op, xs, w, ctx):
        import torch.nn.functional as F

        transform = op.attrs["transform"]
        if transform[0] == "pad":
            _, pad, value = transform
            return F.pad(xs[0], pad, mode="constant", value=value)
        if transform[0] == "interpolate":
            return F.interpolate(xs[0], scale_factor=transform[1], mode="nearest")
        raise ValueError(f"{op.output.name}: unknown spatial transform {transform[0]!r}")

    def predict(self, op, xs, ctx):
        raise NotImplementedError(f"{op.output.name}: spatial-transform moment statistics are not implemented")

    def first_step(self, op, xs, y, sc):
        raise NotImplementedError(f"{op.output.name}: spatial transform requires first-step gradient statistics")

    def limit(self, op, model, xs, layer, name):
        raise NotImplementedError(f"{name}: spatial-transform tensor-program semantics are not implemented")

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        raise NotImplementedError(
            f"{op.output.name}: spatial-transform fluctuation requires position covariance statistics")

    def conformance_case(self):
        from ..validate import ConformanceCase
        return ConformanceCase(conformance_graph, kwargs=(("base", {"in": 16, "width": 32, "out": 8}),
                                                          ("seq", 4), ("batch", 2)))


def conformance_graph():
    from ..graph import Graph

    g = Graph()
    width = g.dim("width", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    spatial = g.reshape(h, h.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", width, 2, 2), source_batch_axis=0)
    transformed = g.spatial_transform(spatial, "nearest", ("interpolate", (2, 3)))
    transformed = g.spatial_transform(transformed, "crop_pad", ("pad", (-1, 1, -1, 2), 0.25))
    tokens = g.reshape(transformed, transformed.dims, "tokens")
    tokens.producer.attrs.update(physical_shape=("batch", 30, width), source_batch_axis=0)
    tokens.layout = ("batch", ONE, width)
    averaged = g.position_mean(tokens, "mean", keepdim=True)
    g.loss(g.linear(averaged, g.dim("out"), "W_out"))
    return g
