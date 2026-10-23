"""Fixed-count position means: scale-preserving linear reductions."""
from .. import rules
from ..capture import averaged
from ..lipschitz import OpBound, const, feature_axes, layout_of, no_rule
from .base import POSITION, Primitive, passes


class PositionMean(Primitive):
    kind = "position_mean"
    affine = True
    builders = ("position_mean",)

    @staticmethod
    def position_mean(graph, x, name, axes=(1,), keepdim=False, input_shape=None):
        from ..exponents import Mono

        pending = [x]
        seen = set()
        while pending:
            source = pending.pop()
            if source in seen or source.producer is None:
                continue
            seen.add(source)
            if source.producer.kind == PositionMean.kind:
                raise ValueError(f"{name}: position_mean chained reduction of {source.name} is unsupported")
            pending.extend(source.producer.inputs)
        recorded = x.physical_layout
        if recorded is None:
            raise ValueError(f"{name}: position_mean unverified reduction layout for {x.name}")
        if input_shape is not None and tuple(input_shape) != recorded:
            raise ValueError(f"{name}: position_mean unverified reduction layout for {x.name}")
        input_shape = reduction_shape(x, name, input_shape)
        reduced = fixed_reduction_dims(x, axes, name, input_shape)
        if any(dim in x.dims for dim in reduced):
            raise ValueError(f"{name}: position_mean feature-axis reduction is not represented in output dimensions")
        normalized = tuple(axis % len(input_shape) for axis in axes)
        if any(not isinstance(input_shape[axis], Mono) for axis in normalized):
            raise ValueError(f"{name}: position_mean unverified reduction layout for {x.name}; "
                             "reduced axes must be verified position axes")
        return graph._op(PositionMean.kind, (x,), x.dims, name, mean_axes=tuple(axes), keepdim=keepdim,
                         reduced_dims=reduced)

    def capture_law(self, op, laws, scales):
        return averaged(laws[0])

    def forward(self, op, xs, p, ctx):
        return [xs[0]]

    def delta(self, op, xs, dxs, p, ctx):
        return rules._keep(dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        return [g]

    def homogeneous(self, op):
        return (0,)

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]

    def invariance(self, op, out, copies):
        return [passes(out, {POSITION})]

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def lipschitz_layouts(self, op):
        return True                    # checks that it reduces no feature axis

    def lipschitz(self, op, xs, weight, ctx):
        # a mean over slots: a per-slot norm is at most the slots' largest ("keys_l1" is not per slot: a pairwise
        # input is read entrywise)
        rank = len(layout_of(op.inputs[0]) or ("batch", "seq", *op.inputs[0].dims))
        if {a % rank - rank for a in op.attrs["mean_axes"]} & set(feature_axes(op.inputs[0])):
            return no_rule(op, "no bound derived: it averages a feature axis")
        x = xs[0]
        norm = "max" if x.norm == "keys_l1" else x.norm
        also = {n: x.size_in(n) for n in ("rms", "max") if n != norm}
        return OpBound((norm,), (const(1.0),), x.size_in(norm), norm, keys=x.keys, also=also)

    def run(self, op, xs, w, ctx):
        return xs[0].mean(op.attrs["mean_axes"], keepdim=op.attrs["keepdim"])

    def predict(self, op, xs, ctx):
        raise NotImplementedError(f"{op.output.name}: position mean moments require position covariance statistics")

    def first_step(self, op, xs, y, sc):
        raise NotImplementedError(f"{op.output.name}: position mean requires first-step gradient statistics")

    def limit(self, op, model, xs, layer, name):
        if not op.attrs["keepdim"]:
            raise NotImplementedError(f"{name}: position_mean keepdim=False TP layout is not supported")
        return model.tape.linear_map(xs[0], model.fn(op), model.act_axes(op.output.dims), name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        raise NotImplementedError(
            f"{op.output.name}: position_mean fluctuation requires position covariance statistics"
        )

    def conformance_case(self):
        from ..validate import ConformanceCase
        return ConformanceCase(conformance_graph, optimizers=("adam",),
                               kwargs=(("base", {"in": 16, "width": 32, "out": 8}),
                                       ("seq", 3), ("batch", 2)))


def conformance_graph():
    from ..graph import Graph

    g = Graph()
    width = g.dim("width", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    averaged = g.position_mean(h, "mean", keepdim=True)
    g.loss(g.linear(averaged, g.dim("out"), "W_out"))
    return g


def reduction_shape(x, name, input_shape=None):
    """Resolve physical dimensions without guessing through layout-changing operations."""
    if input_shape is None:
        input_shape = x.physical_layout
    if input_shape is None:
        raise ValueError(f"{name}: unverified reduction layout for {x.name}")
    return tuple(input_shape)


def fixed_reduction_dims(x, axes, name, input_shape=None):
    """Validate the dimensions actually reduced, including physical reshape layouts."""
    from ..exponents import Mono
    from ..graph import Dim

    input_shape = reduction_shape(x, name, input_shape)
    if not axes:
        axes = tuple(range(len(input_shape)))
    normalized = tuple(axis % len(input_shape) for axis in axes)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name}: duplicate reduction axes {axes}")
    reduced = []
    for axis in axes:
        if not -len(input_shape) <= axis < len(input_shape):
            raise ValueError(f"{name}: reduction axis {axis} outside input rank {len(input_shape)}")
        dim = input_shape[axis]
        size = dim.size if isinstance(dim, Dim) else dim
        if not isinstance(size, (int, Mono)):
            raise ValueError(f"{name}: unverified reduction dimension {dim} on axis {axis}")
        if isinstance(size, Mono) and size.powers:
            raise ValueError(f"{name}: requires a fixed pooled count; growing dimension {dim} on axis {axis}")
        reduced.append(dim)
    return tuple(reduced)
