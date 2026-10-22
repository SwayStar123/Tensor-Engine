"""Linear reductions over position axes, including growing pooled counts."""
from ..assumptions import Stated
from ..capture import averaged
from ..exponents import Mono, ONE
from .base import POSITION, Primitive, passes
from .feature_reduce import linear_reduction_delta, linear_reduction_forward


INDEPENDENT_POSITIONS = Stated(
    "position-reduction initialization independence and trained-change coherence",
    "positions entering a reduction are pairwise orthogonal in uncentered second moment at initialization "
    "(in particular, zero-mean pairwise-uncorrelated fluctuations suffice); the relevant trained changes are "
    "coherently aligned across every growing reduced position axis and therefore add with the full reduced count")


def _reduction_size(reduced):
    size = ONE
    for dim in reduced:
        if isinstance(dim, Mono):
            size += dim
    return size


class PositionReduce(Primitive):
    kind = "position_reduce"
    builders = ("position_reduce",)
    output_factor = True
    assumes = (INDEPENDENT_POSITIONS,)

    def output_layout(self, op):
        layout = list(op.inputs[0].physical_layout)
        axes = sorted((axis % len(layout) for axis in op.attrs["reduce_axes"]), reverse=True)
        for axis in axes:
            if op.attrs["keepdim"]:
                layout[axis] = ONE
            else:
                layout.pop(axis)
        return tuple(layout)

    @staticmethod
    def position_reduce(graph, x, name, axes=(1,), keepdim=False, input_shape=None, operation="mean"):
        pending = [x]
        seen = set()
        while pending:
            source = pending.pop()
            if source in seen or source.producer is None:
                continue
            seen.add(source)
            if source.producer.kind == PositionReduce.kind:
                raise ValueError(f"{name}: position_reduce chained reduction of {source.name} is unsupported")
            pending.extend(source.producer.inputs)
        recorded = x.physical_layout
        if recorded is None:
            raise ValueError(f"{name}: position_reduce unverified reduction layout for {x.name}")
        if input_shape is not None and tuple(input_shape) != recorded:
            raise ValueError(f"{name}: position_reduce unverified reduction layout for {x.name}")
        input_shape = reduction_shape(x, name, input_shape)
        if operation not in ("mean", "sum"):
            raise ValueError(f"{name}: unsupported position reduction {operation}")
        reduced = fixed_reduction_dims(x, axes, name, input_shape, allow_growing=True)
        if any(power < 0 for dim in reduced if isinstance(dim, Mono) for _, power in dim.powers):
            raise ValueError(f"{name}: growing dimensions must have positive powers")
        if any(dim in x.dims for dim in reduced):
            raise ValueError(f"{name}: position_reduce feature-axis reduction is not represented in output dimensions")
        normalized = tuple(axis % len(input_shape) for axis in axes)
        if any(not isinstance(input_shape[axis], Mono) for axis in normalized):
            raise ValueError(f"{name}: position_reduce unverified reduction layout for {x.name}; "
                             "reduced axes must be verified position axes")
        size = _reduction_size(reduced)
        factor = -size if operation == "mean" else ONE
        return graph._op(PositionReduce.kind, (x,), x.dims, name, reduce_axes=tuple(axes), keepdim=keepdim,
                         reduced_dims=reduced, size=size, operation=operation, factor=factor)

    def capture_law(self, op, laws, scales):
        return averaged(laws[0])

    def forward(self, op, xs, p, ctx):
        return linear_reduction_forward(xs[0], op.attrs["size"], ctx.factor(op))

    def delta(self, op, xs, dxs, p, ctx):
        return linear_reduction_delta(dxs[0], op.attrs["size"], ctx.factor(op))

    def backward(self, op, xs, g, p, factor, a):
        return [g + factor]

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

    def run(self, op, xs, w, ctx):
        fn = getattr(xs[0], op.attrs["operation"])
        return fn(op.attrs["reduce_axes"], keepdim=op.attrs["keepdim"])

    def predict(self, op, xs, ctx):
        raise NotImplementedError(f"{op.output.name}: position reduction moments require position covariance statistics")

    def first_step(self, op, xs, y, sc):
        raise NotImplementedError(f"{op.output.name}: position reduction requires first-step gradient statistics")

    def limit(self, op, model, xs, layer, name):
        if not op.attrs["keepdim"]:
            raise NotImplementedError(f"{name}: position_reduce keepdim=False TP layout is not supported")
        return model.tape.linear_map(xs[0], model.fn(op), model.act_axes(op.output.dims), name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        raise NotImplementedError(
            f"{op.output.name}: position_reduce fluctuation requires position covariance statistics"
        )

    def conformance_case(self):
        from ..validate import ConformanceCase
        return ConformanceCase(conformance_graph, axes=("seq",), optimizers=("adam",), tol=0.25,
                               kwargs=(("ratios", (1, 2, 4, 8)),
                                       ("base", {"in": 16, "width": 32, "out": 8}),
                                       ("seq", 8), ("positions", Mono.of(seq=1)), ("batch", 4), ("seeds", 4)),
                               expected=((('param', 'b'), "finite-count bias-gradient convergence is slow"),
                                         (('param', 'W_mean'), "finite-count head-gradient convergence is slow"),
                                         (('param', 'W_sum'), "finite-count head-gradient convergence is slow"),
                                         (('delta', 'W_mean'), "finite-count head-update convergence is slow"),
                                         (('delta', 'W_sum'), "finite-count head-update convergence is slow")))


def conformance_graph():
    from ..graph import Graph

    positions = Mono.of(seq=1)
    g = Graph(seq=positions, positions=positions)
    width = g.dim("width", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    g.freeze("W_in")
    h = g.bias(h, "b")
    out = g.dim("out")
    for operation in ("mean", "sum"):
        reduced = g.position_reduce(h, operation, keepdim=True, operation=operation)
        g.loss(g.linear(reduced, out, f"W_{operation}"))
    return g


def reduction_shape(x, name, input_shape=None):
    """Resolve physical dimensions without guessing through layout-changing operations."""
    if input_shape is None:
        input_shape = x.physical_layout
    if input_shape is None:
        raise ValueError(f"{name}: unverified reduction layout for {x.name}")
    return tuple(input_shape)


def fixed_reduction_dims(x, axes, name, input_shape=None, allow_growing=False):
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
        if isinstance(size, Mono) and size.powers and not allow_growing:
            raise ValueError(f"{name}: requires a fixed pooled count; growing dimension {dim} on axis {axis}")
        reduced.append(dim)
    return tuple(reduced)
