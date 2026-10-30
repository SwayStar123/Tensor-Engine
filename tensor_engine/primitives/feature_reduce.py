"""Fixed linear reductions over feature axes."""
from __future__ import annotations

from collections import Counter
import math

from .. import rules
from ..assumptions import TRAINED_GAIN_READING, Stated
from ..claims import EQUICORRELATED_SUM
from ..exponents import ONE
from ..graph import Dim, Graph, Tensor, as_dims, total_size
from ..lipschitz import OpBound, const
from .base import Accumulation, Primitive, Sums, derived_factor, passes


INDEPENDENT_COORDINATES = Stated(
    "feature-reduction coordinate independence",
    "the coordinates entering a fixed feature reduction are pairwise uncorrelated at initialization; trained "
    "changes may align and therefore add coherently")


def linear_reduction_forward(x, size, factor):
    return rules._prune([x + gain + factor for gain in rules.sum_gains(size, "independent")])


def linear_reduction_delta(dx, size, factor):
    if dx is None:
        return []
    return rules._prune([dx + gain + factor for gain in rules.sum_gains(size, "aligned")])


def reduction_sum(op, d, size, independence: Stated) -> Accumulation:
    """A linear reduction's sum over ``size`` terms (its gradient is broadcast: no backward sum), the gain read off the
    derived scales: terms independent at init (``independence``), aligned changes once its input changes (a trained
    reading)."""
    x, y = op.inputs[0].name, op.output.name
    trained = (TRAINED_GAIN_READING,) if d.delta.get(x) is not None else ()
    return Accumulation("reduction", size, d.trained(y) - derived_factor(op, d) - d.trained(x),
                        (independence,) + trained)


class FeatureReduce(Primitive):
    kind = "feature_reduce"
    claims = ("EQUICORRELATED_SUM",)
    affine = True
    builders = ("feature_reduce",)
    output_factor = True
    assumes = (INDEPENDENT_COORDINATES,)

    sums = Sums.DECLARED

    def local_along(self, op, dim, index):
        return dim not in op.attrs["over"]

    def output_layout(self, op):
        layout = op.inputs[0].physical_layout
        if layout is None:
            return None
        reduced = {axis % len(layout) for axis in op.attrs["reduce_axes"]}
        feature_slots = sum(isinstance(axis, Dim) and (op.attrs["keepdim"] or index not in reduced)
                            for index, axis in enumerate(layout))
        if feature_slots != len(op.output.dims):
            return None
        outputs = iter(op.output.dims)
        result = []
        for index, axis in enumerate(layout):
            if index in reduced and not op.attrs["keepdim"]:
                continue
            result.append(next(outputs) if isinstance(axis, Dim) else axis)
        return tuple(result)

    @staticmethod
    def feature_reduce(graph: Graph, x: Tensor, over, out, name: str, operation: str,
                       axes: tuple[int, ...], keepdim: bool) -> Tensor:
        over = as_dims(over)
        out = as_dims(out)
        if operation not in ("mean", "sum"):
            raise ValueError(f"{name}: unsupported feature reduction {operation}")
        if any(dim not in x.dims for dim in over):
            raise ValueError(f"{name}: reduced dimensions {over} are not all in {x.dims}")
        layout = x.physical_layout
        if layout is None:
            raise ValueError(f"{name}: feature reduction has no verified physical layout for {x.name}")
        if any(not -len(layout) <= axis < len(layout) for axis in axes):
            raise ValueError(f"{name}: feature reduction axis outside input rank {len(layout)} in {axes}")
        reduced = tuple(axis % len(layout) for axis in axes)
        if len(set(reduced)) != len(reduced):
            raise ValueError(f"{name}: duplicate feature reduction axes {axes}")
        selected = tuple(layout[index] for index in reduced)
        if any(not isinstance(dim, Dim) for dim in selected) or Counter(selected) != Counter(over):
            raise ValueError(
                f"{name}: feature reduction axes {reduced} select physical dimensions {selected}, "
                f"not declared feature dimensions {over} of {x.name}"
            )
        retained = tuple(dim for index, dim in enumerate(layout)
                         if isinstance(dim, Dim) and index not in reduced)
        if keepdim:
            expected_out = tuple((None if index in reduced else dim)
                                 for index, dim in enumerate(layout) if isinstance(dim, Dim))
            valid_out = len(out) == len(expected_out) and all(
                actual.extent == 1 if expected_dim is None else actual == expected_dim
                for actual, expected_dim in zip(out, expected_out)
            )
        else:
            valid_out = out == retained
        if not valid_out:
            raise ValueError(f"{name}: feature reduction output {out} does not describe retained dimensions {retained}")
        factor = -total_size(over) if operation == "mean" else ONE
        return graph._op(FeatureReduce.kind, (x,), out, name, over=over, factor=factor,
                         operation=operation, reduce_axes=axes, keepdim=keepdim)

    def sum_rule(self, op, d):
        return (reduction_sum(op, d, total_size(op.attrs["over"]), INDEPENDENT_COORDINATES),)

    def forward(self, op, xs, p, ctx):
        size = total_size(op.attrs["over"])
        return linear_reduction_forward(xs[0], size, ctx.factor(op))

    def delta(self, op, xs, dxs, p, ctx):
        size = total_size(op.attrs["over"])
        return linear_reduction_delta(dxs[0], size, ctx.factor(op))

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

    def constants(self, op, step):
        from .dependence import reduced_constants
        return reduced_constants(step, op.attrs["reduce_axes"], op.attrs["keepdim"])

    def demand(self, op, step, out):
        from .dependence import reduction
        return reduction(step, out, op.attrs["reduce_axes"], op.attrs["keepdim"]), None

    def run(self, op, xs, w, ctx):
        fn = getattr(xs[0], op.attrs["operation"])
        return fn(op.attrs["reduce_axes"], keepdim=op.attrs["keepdim"])

    def predict(self, op, xs, ctx):
        n = ctx.numel(op.attrs["over"])
        return xs[0][0] * math.sqrt(n) * ctx.factor(op), xs[0][1]

    def first_step(self, op, xs, y, sc):
        raise NotImplementedError(f"{op.output.name}: feature reduction requires coordinate covariance statistics")

    def limit(self, op, model, xs, layer, name):
        return model.linear_map(op, xs[0], model.fn(op), name)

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
    one = g.dim("one", base_size=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    mean = g.feature_reduce(h, width, one, "mean", "mean", (2,), True)
    total = g.feature_reduce(h, width, one, "sum", "sum", (2,), True)
    out = g.dim("out")
    g.loss(g.linear(mean, out, "W_mean"))
    g.loss(g.linear(total, out, "W_sum"))
    return g
