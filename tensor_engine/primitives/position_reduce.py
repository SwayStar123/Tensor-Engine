"""Linear reductions over position axes, including growing pooled counts; and a fixed table over one position axis
(``operation="table"``: output row i sums table[i, j] times input position j, e.g. a graph's segment sum or a dense
fixed adjacency), the reduction a one-row table is."""
import math
from typing import Literal, get_args

from .. import provenance
from ..assumptions import Stated
from ..capture import averaged
from ..errors import DerivationError, FirstStepRefused, LimitRefusal, UnsupportedMeasurementError
from ..exponents import ONE, is_mono
from ..graph import SUMMED, Dim, count_value
from ..lipschitz import OpBound, const, no_rule
from ..index_maps import IndexMap, Map
from .base import first_order, POSITION, RELEASED, ZERO, Dependence, Primitive, Sums, own_first, passes, rescaled, same_axes
from .base import ForwardSum
from ..rulelang import Attr, Need, linear_reduction
from ..rulelang import semantics
from .feature_reduce import per_count, reduction_sum
from .offset import runtime_leaf

SIZE = Need(Attr("size"), "attrs[size]")       # the reduced positions
Operation = Literal["mean", "sum", "table"]     # "table": rows of a fixed table over a fixed axis


INDEPENDENT_POSITIONS = Stated(
    "position-reduction initialization independence and trained-change coherence",
    "At init, positions entering a reduction over a growing count are pairwise orthogonal in uncentered second moment "
    "where their entries are odd under a sign-symmetric data input read position-wise (`provenance.position_mean`): "
    "zero-mean, and no upstream op mixes positions. Other entries are read coherent: exact for a mean of such data, an "
    "upper bound otherwise. Trained changes are aligned across every growing reduced position axis, adding with the "
    "full count",
    consequence=("equicorrelated_sum", "obl_position_reduce_orthogonal"))


def _reduction_size(reduced):
    size = ONE
    for dim in reduced:
        if is_mono(dim):
            size += dim
    return size


class PositionReduce(Primitive):
    kind = "position_reduce"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_excluded = "position reduction requires first-step gradient statistics"
    carries_copies = True                   # reduces over positions, alike for every slice of its dims
    affine = True
    claims = ("EQUICORRELATED_SUM",)
    builders = ("position_reduce",)
    output_factor = True
    assumes = (INDEPENDENT_POSITIONS,)

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        return same_axes(op, [0])

    sums = Sums.DECLARED

    def index_map(self, op):
        # the reduced axes read whole; the output keeps one position of each (keepdim), a table's rows, or none
        layout, attrs = op.inputs[0].physical_layout, op.attrs
        reduction = None if attrs["operation"] == "table" else (attrs["reduce_axes"], attrs["keepdim"])
        if 1 not in {axis % len(layout) for axis in attrs["reduce_axes"]}:
            return IndexMap((Map(keys="reduce"),), None, reduction=reduction)
        if attrs["operation"] == "table":     # row i reads the positions its nonzero entries weight
            return IndexMap((Map(("table", tuple(frozenset(j for j, entry in enumerate(row) if entry)
                                                 for row in attrs["table"])), "reduce"),), None)
        return IndexMap((Map(("reduce", 1 if attrs["keepdim"] else None), "reduce"),), None, reduction=reduction)

    def local_along(self, op, dim, index):
        return False      # every position gets the reduced output's gradient

    def hidden_after(self, op, hidden):
        # a pairwise (batch, queries, keys, *dims) input summed over its keys has no key axis left (a table keeps one)
        x = op.inputs[0]
        layout = x.physical_layout
        over_keys = layout is not None and len(layout) == 3 + len(x.dims) and op.attrs["operation"] != "table" and \
            2 in {axis % len(layout) for axis in op.attrs["reduce_axes"]}
        return RELEASED if hidden == ZERO and over_keys else None

    def output_layout(self, op):
        layout = list(op.inputs[0].physical_layout)
        axes = sorted((axis % len(layout) for axis in op.attrs["reduce_axes"]), reverse=True)
        for axis in axes:
            if op.attrs["operation"] == "table":
                layout[axis] = len(op.attrs["table"])
            elif op.attrs["keepdim"]:
                layout[axis] = 1        # an exact extent, not an axis growing like the sequence
            else:
                layout.pop(axis)
        return tuple(layout)

    @staticmethod
    def position_reduce(graph, x, name, axes=(1,), keepdim=False, input_shape=None, operation: Operation = "mean",
                        table=None):
        recorded = x.physical_layout
        if recorded is None:
            raise ValueError(f"{name}: position_reduce unverified reduction layout for {x.name}")
        if input_shape is not None and tuple(input_shape) != recorded:
            raise ValueError(f"{name}: position_reduce unverified reduction layout for {x.name}")
        input_shape = reduction_shape(x, name, input_shape)
        if operation not in get_args(Operation) or (operation == "table") != (table is not None):
            raise ValueError(f"{name}: unsupported position reduction {operation}")
        if table is not None:
            table = _checked_table(name, table, axes)
        reduced = fixed_reduction_dims(x, axes, name, input_shape, allow_growing=table is None)
        if any(power < 0 for dim in reduced if is_mono(dim) for _, power in dim.powers):
            raise ValueError(f"{name}: growing dimensions must have positive powers")
        if any(dim in x.dims for dim in reduced):
            raise DerivationError(f"{name}: position_reduce feature-axis reduction is not represented in output "
                                  "dimensions")
        normalized = tuple(axis % len(input_shape) for axis in axes)
        if any(not is_mono(input_shape[axis]) for axis in normalized):
            raise ValueError(f"{name}: position_reduce unverified reduction layout for {x.name}; "
                             "reduced axes must be verified position axes")
        size = _reduction_size(reduced)
        parameters = graph._upstream_trainable_parameters((x,)) if size.powers else ()
        if parameters:
            joined = ", ".join(parameters)
            raise DerivationError(
                f"{name}: growing position reduction has reachable upstream trainable parameters {joined}; "
                "parameter-gradient position counts are not represented"
            )
        factor = -size if operation == "mean" else ONE
        extra = {} if table is None else {"table": table}
        return graph._op(PositionReduce.kind, (x,), x.dims, name, reduce_axes=tuple(axes), keepdim=keepdim,
                         reduced_dims=reduced, size=size, operation=operation, factor=factor,
                         untracked_position_count=size, **extra)

    def capture_law(self, op, laws, scales):
        return averaged(laws[0])

    def forward_sums(self, op):
        return (ForwardSum("reduction", semantics.quantity(SIZE, op), False),)

    def sum_rule(self, op, d):
        return (reduction_sum(op, d, self.assumes),)

    # over the reduced positions; entries that may share a mean (`init_parity`) make a law-of-large-numbers sum
    rule_set = linear_reduction("position_reduce", SIZE, coherent=True)

    def rescaling(self, op):
        return rescaled(op, {0: 1})        # a sum or a mean

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()     # zero-mean positions read as orthogonal (INDEPENDENT_POSITIONS), the rest coherent

    def count_dims(self, op):
        return (Dim(SUMMED, op.attrs["size"]),)     # the reduced positions, its summed coordinates

    def own_gains(self, op):
        return own_first("it mixes positions, which hold other tokens' rows")

    def invariance(self, op, out, copies):
        # a shift the same at every position stays one where every output row sums its entries alike
        table = op.attrs.get("table")
        alike = table is None or len({sum(row) for row in table}) == 1
        return [passes(out, {POSITION} if alike else ())]

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        # over a growing count: coherent unless the entries' mean is derived zero (`provenance.position_mean`; an
        # undecided one too: no knob states it)
        if provenance.count_grows(op.attrs["size"]):
            mean = provenance.position_mean((op.inputs[0],), sweep.out)
            provenance.record_sum(op, sweep.out, self.count_dims(op), (mean[0] != provenance.ZERO,), ((),), mean)
        return xs[0]

    def odd_slots(self, op):
        return (0,)                         # linear in x

    def lipschitz_layouts(self, op):
        return True                    # the builder only reduces verified position axes

    def lipschitz(self, op, xs, weight, ctx):
        x = xs[0]
        if op.attrs["operation"] == "table":
            # entrywise, |y_i| <= sum_j |table_ij| max_j |x_j|
            mass = const(max(sum(row) for row in op.attrs["table"]))
            return OpBound(("max",), (mass,), mass * x.size_in("max"), "max", keys=x.keys)
        if op.attrs["operation"] == "sum":
            return no_rule(op, "no bound derived: a sum's constant is its reduced position count, which the "
                               "certificate's context does not carry")
        # a mean over slots: a per-slot norm is at most the slots' largest ("keys_l1" is not per slot: a pairwise
        # input is read entrywise)
        norm = "max" if x.norm == "keys_l1" else x.norm
        also = {n: x.size_in(n) for n in ("rms", "max") if n != norm}
        return OpBound((norm,), (const(1.0),), x.size_in(norm), norm, keys=x.keys, also=also)

    def constants(self, op, step):
        from .dependence import reduced_constants, zero_unless
        if op.attrs["operation"] == "table":     # an exact zero where no nonzero entry of its row reaches it, and no
            x = step.constants[0]                # infinite input does (a zero weight times it is NaN)
            axis = op.attrs["reduce_axes"][0] % x.dim()
            return zero_unless((_tabled(op, x != 0) > 0) | x.isinf().any(axis, keepdim=True), step.out_shape)
        return reduced_constants(step, op.attrs["reduce_axes"], op.attrs["keepdim"])

    def run(self, op, xs, w, ctx):
        if op.attrs["operation"] == "table":
            rows = op.attrs.get("rows_extent")      # a runtime extent the model sizes its output rows by
            if rows is not None and count_value(rows, runtime_leaf(ctx)) != len(op.attrs["table"]):
                raise UnsupportedMeasurementError(f"{op.output.name}: the model's output rows follow a runtime extent "
                                                  f"of {count_value(rows, runtime_leaf(ctx))}, but the fixed table has "
                                                  f"{len(op.attrs['table'])} rows (the traced count)")
            return _tabled(op, xs[0]) * ctx.factor(op)
        x, axes = xs[0], op.attrs["reduce_axes"]
        count = math.prod(x.shape[axis] for axis in axes)
        return x.sum(axes, keepdim=op.attrs["keepdim"]) * ctx.factor(op) * per_count(
            op, op.attrs["size"].value(ctx.ratios), count)

    def predict(self, op, xs, ctx):
        raise FirstStepRefused(f"{op.output.name}: position reduction moments require position covariance statistics")

    def limit(self, op, model, xs, layer, name):
        return model.tape.scale(model.linear_map(op, xs[0], model.fn(op), name), model.factor(op), name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        raise LimitRefusal(
            f"{op.output.name}: position_reduce fluctuation requires position covariance statistics"
        )


def _checked_table(name, table, axes):
    """A fixed table as rows of floats: finite, nonnegative (no row cancels a coherent change), not all zero."""
    rows = tuple(tuple(float(entry) for entry in row) for row in table)
    entries = [entry for row in rows for entry in row]
    if len(axes) != 1 or not rows or len({len(row) for row in rows}) != 1:
        raise ValueError(f"{name}: a position table maps one axis by a rectangular table")
    if not all(map(math.isfinite, entries)) or not any(entries):
        raise ValueError(f"{name}: a position table needs finite entries, not all zero")
    if min(entries) < 0:
        raise DerivationError(f"{name}: a position table needs nonnegative entries (a signed row may cancel a change "
                              "coherent across its positions, which no rule reads)")
    return rows


def _tabled(op, x, transpose: bool = False):
    """``x`` mapped along the op's axis by its table (by the table's support for a bool ``x``; transposed: from the
    output's rows back to the input's positions)."""
    import torch
    table = torch.tensor(op.attrs["table"], dtype=torch.float64 if x.dtype == torch.bool else x.dtype, device=x.device)
    if x.dtype == torch.bool:
        table, x = (table != 0).double(), x.double()
    axis = op.attrs["reduce_axes"][0] % x.dim()
    return torch.tensordot(table.T if transpose else table, x, dims=([1], [axis])).movedim(0, axis)


def reduction_shape(x, name, input_shape=None):
    """Resolve physical dimensions without guessing through layout-changing operations."""
    if input_shape is None:
        input_shape = x.physical_layout
    if input_shape is None:
        raise ValueError(f"{name}: unverified reduction layout for {x.name}")
    return tuple(input_shape)


def fixed_reduction_dims(x, axes, name, input_shape=None, allow_growing=False):
    """Validate the dimensions actually reduced, including physical reshape layouts."""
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
        if not (isinstance(size, int) or is_mono(size)):
            raise ValueError(f"{name}: unverified reduction dimension {dim} on axis {axis}")
        if is_mono(size) and size.powers and not allow_growing:
            raise DerivationError(f"{name}: requires a fixed pooled count; growing dimension {dim} on axis {axis}")
        reduced.append(dim)
    return tuple(reduced)
