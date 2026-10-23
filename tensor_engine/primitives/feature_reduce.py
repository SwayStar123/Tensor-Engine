"""Fixed linear reductions over feature axes."""
from __future__ import annotations

import math

from .. import rules
from ..assumptions import Stated
from ..exponents import ONE
from ..graph import Graph, Tensor, as_dims, total_size
from ..lipschitz import OpBound, const
from .base import Primitive, passes


INDEPENDENT_COORDINATES = Stated(
    "feature-reduction coordinate independence",
    "the coordinates entering a fixed feature reduction are pairwise uncorrelated at initialization; trained "
    "changes may align and therefore add coherently")


class FeatureReduce(Primitive):
    kind = "feature_reduce"
    affine = True
    builders = ("feature_reduce",)
    output_factor = True
    assumes = (INDEPENDENT_COORDINATES,)

    @staticmethod
    def feature_reduce(graph: Graph, x: Tensor, over, out, name: str, operation: str,
                       axes: tuple[int, ...], keepdim: bool) -> Tensor:
        over = as_dims(over)
        if operation not in ("mean", "sum"):
            raise ValueError(f"{name}: unsupported feature reduction {operation}")
        if any(dim not in x.dims for dim in over):
            raise ValueError(f"{name}: reduced dimensions {over} are not all in {x.dims}")
        factor = -total_size(over) if operation == "mean" else ONE
        return graph._op(FeatureReduce.kind, (x,), as_dims(out), name, over=over, factor=factor,
                         operation=operation, reduce_axes=axes, keepdim=keepdim)

    def forward(self, op, xs, p, ctx):
        size = total_size(op.attrs["over"])
        return rules._prune([xs[0] + gain + ctx.factor(op) for gain in rules.sum_gains(size, "independent")])

    def delta(self, op, xs, dxs, p, ctx):
        if dxs[0] is None:
            return []
        size = total_size(op.attrs["over"])
        return rules._prune([dxs[0] + gain + ctx.factor(op) for gain in rules.sum_gains(size, "aligned")])

    def backward(self, op, xs, g, p, factor, a):
        return [g + factor]

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        from .. import copies, rules

        grads = rules.backward(op, xs, g, p, factor, a)
        centered = copies.centered(self, op, xs, grads, p, factor, a, sym)
        reduced = {dim.name for dim in op.attrs["over"]}
        for axis in sym.axes[0] - sym.out_axes:
            if axis in reduced:
                centered[0][axis] = None
        return grads, centered

    def homogeneous(self, op):
        return (0,)

    def carried(self, op):
        return ()

    def invariance(self, op, out, copies):
        return [passes(out)]

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def lipschitz(self, op, xs, weight, ctx):
        # |c sum_j x_j| <= c sqrt(m) ||x||_2 over the m reduced features (Cauchy-Schwarz; c = 1 / m for a mean), so
        # ms(y) <= c^2 m ms(x) n_in / n_out; an entry is at most c m max |x|
        x, m = xs[0], ctx.numel(op.attrs["over"])
        c = 1 / m if op.attrs["operation"] == "mean" else 1.0
        k = c * math.sqrt(m * ctx.numel(op.inputs[0].dims) / ctx.numel(op.output.dims))
        return OpBound(("rms",), (const(k),), k * x.size_in("rms"), also={"max": c * m * x.size_in("max")})

    def run(self, op, xs, w, ctx):
        fn = getattr(xs[0], op.attrs["operation"])
        return fn(op.attrs["reduce_axes"], keepdim=op.attrs["keepdim"])

    def predict(self, op, xs, ctx):
        n = ctx.numel(op.attrs["over"])
        return xs[0][0] * math.sqrt(n) * ctx.factor(op), xs[0][1]

    def first_step(self, op, xs, y, sc):
        raise NotImplementedError(f"{op.output.name}: feature reduction requires coordinate covariance statistics")

    def limit(self, op, model, xs, layer, name):
        return model.tape.linear_map(xs[0], model.fn(op), model.act_axes(op.output.dims), name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent + model.factor(op).exp, coef * abs(model.factor(op).coef)

    def conformance_case(self):
        from ..validate import ConformanceCase
        return ConformanceCase(conformance_graph, axes=("width",),
                               tol=0.3,
                               kwargs=(("ratios", (2, 8, 32)),
                                       ("base", {"in": 16, "width": 32, "groups": 2, "one": 1, "out": 8}),
                                       ("seq", 4), ("batch", 4), ("seeds", 4)),
                               expected=((('param', 'W_mean'),
                                          "the reduced input makes this fixed-output gradient's finite-width slope slow"),
                                         (('param', 'W_sum'),
                                          "the reduced input makes this fixed-output gradient's finite-width slope slow")))


def conformance_graph():
    g = Graph()
    width = g.dim("width", width=1)
    one = g.dim("one")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    mean = g.feature_reduce(h, width, one, "mean", "mean", (2,), True)
    total = g.feature_reduce(h, width, one, "sum", "sum", (2,), True)
    out = g.dim("out")
    g.loss(g.linear(mean, out, "W_mean"))
    g.loss(g.linear(total, out, "W_sum"))
    return g
