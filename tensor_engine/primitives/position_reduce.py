"""Linear reductions over position axes, including growing pooled counts."""
import math

from ..assumptions import Stated
from ..capture import averaged
from ..exponents import Mono, ONE
from ..lipschitz import OpBound, const, no_rule
from .base import (POSITION, RELEASED, ZERO, Dependence, PositionMap, Primitive, Sums, own_first, passes, rescaled,
                   same_axes)
from ..rulelang import Attr, Need, linear_reduction
from ..rulelang import semantics
from .feature_reduce import per_count, reduction_sum

SIZE = Need(Attr("size"), "attrs[size]")       # the reduced positions


INDEPENDENT_POSITIONS = Stated(
    "position-reduction initialization independence and trained-change coherence",
    "positions entering a reduction are pairwise orthogonal in uncentered second moment at initialization "
    "(in particular, zero-mean pairwise-uncorrelated fluctuations suffice); the relevant trained changes are "
    "coherently aligned across every growing reduced position axis and therefore add with the full reduced count",
    consequence=("equicorrelated_sum",))


def _reduction_size(reduced):
    size = ONE
    for dim in reduced:
        if isinstance(dim, Mono):
            size += dim
    return size


class PositionReduce(Primitive):
    kind = "position_reduce"
    carries_copies = True                   # reduces over positions, alike for every slice of its dims
    affine = True
    claims = ("EQUICORRELATED_SUM",)
    builders = ("position_reduce",)
    output_factor = True
    assumes = (INDEPENDENT_POSITIONS,)

    def axis_links(self, op):
        return same_axes(op, [0])

    sums = Sums.DECLARED

    def position_map(self, op):
        return PositionMap(changes=True)

    def local_along(self, op, dim, index):
        return False      # every position gets the reduced output's gradient

    def hidden_after(self, op, hidden):
        # a pairwise (batch, queries, keys, *dims) input summed over its keys has no key axis left
        x = op.inputs[0]
        layout = x.physical_layout
        over_keys = layout is not None and len(layout) == 3 + len(x.dims) and \
            2 in {axis % len(layout) for axis in op.attrs["reduce_axes"]}
        return RELEASED if hidden == ZERO and over_keys else None

    def output_layout(self, op):
        layout = list(op.inputs[0].physical_layout)
        axes = sorted((axis % len(layout) for axis in op.attrs["reduce_axes"]), reverse=True)
        for axis in axes:
            if op.attrs["keepdim"]:
                layout[axis] = 1        # an exact extent, not an axis growing like the sequence
            else:
                layout.pop(axis)
        return tuple(layout)

    @staticmethod
    def position_reduce(graph, x, name, axes=(1,), keepdim=False, input_shape=None, operation="mean"):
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
        parameters = graph._upstream_trainable_parameters((x,)) if size.powers else ()
        if parameters:
            joined = ", ".join(parameters)
            raise ValueError(
                f"{name}: growing position reduction has reachable upstream trainable parameters {joined}; "
                "parameter-gradient position counts are not represented"
            )
        factor = -size if operation == "mean" else ONE
        return graph._op(PositionReduce.kind, (x,), x.dims, name, reduce_axes=tuple(axes), keepdim=keepdim,
                         reduced_dims=reduced, size=size, operation=operation, factor=factor,
                         untracked_position_count=size)

    def capture_law(self, op, laws, scales):
        return averaged(laws[0])

    def sum_rule(self, op, d):
        return (reduction_sum(op, d, semantics.quantity(SIZE, op), self.assumes),)

    rule_set = linear_reduction("position_reduce", SIZE)      # over the reduced positions

    def rescaling(self, op):
        return rescaled(op, {0: 1})        # a sum or a mean

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()     # positions read as orthogonal: covered by INDEPENDENT_POSITIONS

    def own_gains(self, op):
        return own_first("it mixes positions, which hold other tokens' rows")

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
        return True                    # the builder only reduces verified position axes

    def lipschitz(self, op, xs, weight, ctx):
        if op.attrs["operation"] == "sum":
            return no_rule(op, "no bound derived: a sum's constant is its reduced position count, which the "
                               "certificate's context does not carry")
        # a mean over slots: a per-slot norm is at most the slots' largest ("keys_l1" is not per slot: a pairwise
        # input is read entrywise)
        x = xs[0]
        norm = "max" if x.norm == "keys_l1" else x.norm
        also = {n: x.size_in(n) for n in ("rms", "max") if n != norm}
        return OpBound((norm,), (const(1.0),), x.size_in(norm), norm, keys=x.keys, also=also)

    def constants(self, op, step):
        from .dependence import reduced_constants
        return reduced_constants(step, op.attrs["reduce_axes"], op.attrs["keepdim"])

    def demand(self, op, step, out):
        from .dependence import reduction
        return reduction(step, out, op.attrs["reduce_axes"], op.attrs["keepdim"]), None

    def run(self, op, xs, w, ctx):
        x, axes = xs[0], op.attrs["reduce_axes"]
        count = math.prod(x.shape[axis] for axis in axes)
        return x.sum(axes, keepdim=op.attrs["keepdim"]) * ctx.factor(op) * per_count(
            op, op.attrs["size"].value(ctx.ratios), count)

    def predict(self, op, xs, ctx):
        raise NotImplementedError(f"{op.output.name}: position reduction moments require position covariance statistics")

    def first_step(self, op, xs, y, sc):
        raise NotImplementedError(f"{op.output.name}: position reduction requires first-step gradient statistics")

    def limit(self, op, model, xs, layer, name):
        return model.tape.scale(model.linear_map(op, xs[0], model.fn(op), name), model.factor(op), name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        raise NotImplementedError(
            f"{op.output.name}: position_reduce fluctuation requires position covariance statistics"
        )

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
