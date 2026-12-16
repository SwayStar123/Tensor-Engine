"""Fixed linear reductions over feature axes."""
from __future__ import annotations

from collections import Counter
import math
from typing import Literal, get_args

from .. import measurable, provenance, rules
from ..assumptions import NONCANCELLING_SUM_TERMS, TRAINED_GAIN_READING, Stated
from ..errors import FirstStepRefused, UnlinkedAxes
from ..exponents import ONE
from ..graph import DENSE, Dim, Graph, Tensor, as_dims, total_size
from ..objectives import CROSS_ENTROPY
from ..lipschitz import OpBound, extent
from ..rulelang import Var, linear_reduction
from ..rulelang import semantics
from ..tp.claim_bridge import sum_power
from ..index_maps import position_wise
from .base import (first_order, NONNEGATIVE, NORMALISED, POSITIVE, SUBGAUSSIAN, Accumulation, Dependence, Primitive,
                   Sums, Tail, bounded, derived_factor, feature_sum_axis, independent_along, passes, rescaled, restricted,
                   scaled_tail, NONPOSITIVE)
from .base import ForwardSum, PhysicalSumAxis, forward_accumulation


ALIGNED_CHANGES = Stated(
    "feature-reduction trained-change coherence",
    "a feature reduction reads the trained changes of the coordinates it sums as aligned, adding coherently (an upper "
    "bound, not derived; `FeatureReduce.init_parity` checks its init sum's source sharing)")


INIT_MEAN_READING = Stated(
    "feature-reduction init mean",
    "the coherent init reading (entries that share a source or may share a mean) is a Cauchy-Schwarz upper bound; "
    "attaining it requires the coordinate mean's RMS to remain comparable to an entry's RMS, which neither a shared "
    "source nor the absence of an odd sign parity proves (a shared b times an independent zero-mean V sums as a CLT)")


def reduction_sum(op, d, assumes: tuple[Stated, ...]) -> Accumulation:
    """A linear reduction's declared sum (its gradient is broadcast: no backward sum), the gain read off the derived
    scales, resting on the op's readings ``assumes`` and, once its input changes, a trained reading."""
    x, y = op.inputs[0].name, op.output.name
    trained = (TRAINED_GAIN_READING,) if d.delta.get(x) is not None else ()
    return forward_accumulation(op, "reduction", d.trained(y) - derived_factor(op, d) - d.trained(x), assumes + trained)


SIZE = Var("over_size")


Operation = Literal["mean", "sum"]
OPERATIONS = get_args(Operation)


class FeatureReduce(Primitive):
    kind = "feature_reduce"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    claims = ("EQUICORRELATED_SUM",)
    affine = True
    equivariant = True                      # a fixed sum over its reduced dims, alike for every slice of the rest
    builders = ("feature_reduce",)
    output_factor = True
    assumes = (ALIGNED_CHANGES,)
    # `init_parity` reads a sum coherent (an upper bound) along dims its entries may share a source or a mean along
    rule_set = linear_reduction("feature_reduce", SIZE, coherent=True)

    def keeps_entries(self, op):
        return False

    def own_stated(self, op, assumptions=None):
        coherent = assumptions is None or rules.init_coherent(op, assumptions)
        return super().own_stated(op, assumptions) + ((INIT_MEAN_READING,) if coherent else ())

    def certificates(self, op):
        return {**super().certificates(op), NONCANCELLING_SUM_TERMS: measurable.uncorrelated_summands}

    def post_solve_premises(self, op, d, readers):
        # an input whose sums over a reduced axis are fixed (a layer norm's) is not a sum of fluctuating terms: refused,
        # the premise left stated for the other sums reading it (a decision is global by name)
        from ..solve import refute_premise      # cycle: solve imports the primitives
        from . import of
        x = op.inputs[0]
        fixed = set() if x.producer is None else of(x.producer).fixed_sums(x.producer)
        axes = [x.dims[axis].name for _, axis in self.dependence(op).along if axis in fixed]
        if not axes:
            return ()
        why = (f"its input's sums over {', '.join(axes)} are input-independent (`Primitive.fixed_sums`; a centred norm's "
               "are 0): its CLT term is not its size")
        return refute_premise(op, d, NONCANCELLING_SUM_TERMS, (why, None))[1:]

    def _layout_slots(self, op):
        x = op.inputs[0]
        if (layout := x.physical_layout) is None:
            return {}
        return {i: feature_sum_axis(0, layout, x.dims, i, d) for i, d in enumerate(layout) if isinstance(d, Dim)}

    def axis_links(self, op):
        slots = self._layout_slots(op)
        if not slots or any(isinstance(slot, PhysicalSumAxis) for slot in slots.values()):
            raise UnlinkedAxes(f"{op.output.name}: feature reduction has no unique logical slots for its layout")
        reduced = op.attrs["reduce_axes"]
        kept = ([(i, axis) for i, axis in enumerate(slots) if axis not in reduced] if op.attrs["keepdim"]
                else list(enumerate(axis for axis in slots if axis not in reduced)))
        return [[("out", i), slots[axis]] for i, axis in kept] + list(self.reduction_links(op))

    def reduction_links(self, op):
        slots = self._layout_slots(op)
        return tuple((slot, ("attr", "over", i)) for i, axis in enumerate(op.attrs["reduce_axes"])
                     if isinstance(slot := slots.get(axis), tuple))

    sums = Sums.DECLARED

    def index_map(self, op):
        return position_wise(op)  # sums feature entries of one position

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
    def feature_reduce(graph: Graph, x: Tensor, over, out, name: str, operation: Operation,
                       axes: tuple[int, ...], keepdim: bool) -> Tensor:
        over = as_dims(over)
        out = as_dims(out)
        if operation not in OPERATIONS:
            raise ValueError(f"{name}: unsupported feature reduction {operation}")
        if not over or not axes:
            raise ValueError(f"{name}: a feature reduction over no dimension (torch would reduce every axis)")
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
        free = list(zip(selected, reduced))
        ordered = tuple(free.pop(next(i for i, (dim, _) in enumerate(free) if dim == d))[1] for d in over)
        return graph._op(FeatureReduce.kind, (x,), out, name, over=over, factor=factor,
                         operation=operation, reduce_axes=ordered, keepdim=keepdim)

    def entry_tail(self, op, tails):
        # over a fixed count ||sum_j x_j||_psi2 <= sum_j ||x_j||_psi2 (kept up to the multiplier); over a growing one,
        # given their producer's inputs, entries independent along its growing dims (`Tail.along`) have centred parts
        # summing to a sub-Gaussian of proxy the sum of theirs (Hoeffding, at every size) and conditional means
        # adding coherently into a sub-Gaussian function of those inputs (`assumptions.subgaussian_input`'s
        # induction): the sum's proxy scales with its mean square. Entries not derived independent along them
        # (bounded data, a random parameter shared across them, a join of operands sharing a random source: `heavier`)
        # give none. A mean (multiplier O(1/count)) of bounded entries stays bounded; a freed multiplier keeps no
        # bound. Each output slice sums disjoint input slices: independent along the rest
        over = op.attrs["over"]
        if tails[0] is not None and tails[0].law == NORMALISED:
            return None                     # a mean-square bound per group, not per summed entry
        kept = restricted(tails[0], frozenset(op.output.dims) - frozenset(over))
        if not provenance.count_grows(total_size(over)):
            return scaled_tail(op, kept)
        if bounded(kept) and op.factor is not None and op.factor.le(-total_size(over)):
            return kept
        return Tail(SUBGAUSSIAN, kept.along) if independent_along(tails[0], over) else None

    def forward_sums(self, op):
        slots, reduced = self._layout_slots(op), op.attrs["reduce_axes"]
        axes = tuple(slots.get(a, PhysicalSumAxis(0, a, d)) for a, d in zip(reduced, op.attrs["over"]))
        return (ForwardSum("reduction", semantics.quantity(SIZE, op), False, axes),)

    def sum_rule(self, op, d):
        return (reduction_sum(op, d, self.assumes),)

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        from .. import copies, rules

        grads = rules.backward(op, xs, g, p, factor, a)
        centered = copies.centered(self, op, xs, grads, p, factor, a, sym)
        reduced = {dim.name for dim in op.attrs["over"]}
        for axis in sym.axes[0] - sym.out_axes:
            if axis in reduced:
                centered[0][axis] = None
        return grads, centered

    def entry_floor(self, op, floors):
        # c n^f sum_j x_j over n >= 1 entries each >= m > 0 is >= c n^(1+f) m, at least a constant while f >= -1 (a
        # mean, a sum); a fixed multiplier keeps nonnegativity; a free one (derived, possibly shrinking) or a fused
        # nonpositive constant keeps no floor
        if op.factor is None or floors[0] is None or op.attrs.get("base_factor", 1.0) <= 0:
            return None
        keeps = floors[0] == POSITIVE and (-total_size(op.attrs["over"])).le(op.factor)
        return POSITIVE if keeps else NONNEGATIVE

    def entry_ceiling(self, op, floors, ceilings):
        # a positive multiple of a sum of nonpositive entries
        positive = op.factor is not None and op.attrs.get("base_factor", 1.0) > 0
        return NONPOSITIVE if positive and ceilings[0] is not None else None

    def rescaling(self, op):
        return rescaled(op, {0: 1})        # a sum or a mean

    def carried(self, op):
        return ()

    def dependence(self, op):
        slots = self._layout_slots(op)
        return Dependence(along=tuple((0, s[2]) for a in op.attrs["reduce_axes"] if isinstance(s := slots.get(a), tuple)))

    def invariance(self, op, out, copies):
        return [passes(out)]

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        # per growing summed axis: coherent (an upper bound, `INIT_MEAN_READING`) where its entries may correlate along
        # it (`provenance.correlated`): read one source entry at several coordinates, or a mean not derived zero
        # (`provenance.feature_mean`); independent odd entries are a CLT sum
        x = op.inputs[0]
        reduced = tuple(a for a, d in zip(op.attrs["reduce_axes"], op.attrs["over"]) if provenance.grows((d,)))
        if reduced:
            slots = self._layout_slots(op)
            if any(not isinstance(slots.get(a), tuple) for a in reduced):
                return provenance.own_mixed(xs[0])  # no positional evidence to decide this sum (UNDECIDED_SUMS)
            axes = tuple(slots[a][2] for a in reduced)
            repeated = provenance.repeated_axes(sweep.out.lineage[x.name], x, axes)
            parity = provenance.summed_parity(xs[0], sweep.out)
            along = tuple(provenance.correlated(x, parity, shared, sweep.out) for shared in repeated)
            provenance.record_sum(op, sweep.out, tuple(x.dims[k] for k in axes), along, repeated,
                                  provenance.feature_mean(x, sweep.out))
            return provenance.own_mixed(xs[0])
        return xs[0]

    def lipschitz(self, op, xs, weight, ctx):
        # |c sum_j x_j| <= c sqrt(m) ||x||_2 over the m reduced features (Cauchy-Schwarz; c = 1 / m for a mean), so
        # ms(y) <= c^2 m ms(x) n_in / n_out; an entry is at most c m max |x|
        x, m = xs[0], extent(ctx, op.attrs["over"])
        c = 1 / m if op.attrs["operation"] == "mean" else 1.0
        k = c * (m * extent(ctx, op.inputs[0].dims) / extent(ctx, op.output.dims)) ** 0.5
        return OpBound(("rms",), (k,), k * x.size_in("rms"), also={"max": c * m * x.size_in("max")})

    def constants(self, op, step):
        from .dependence import reduced_constants
        return reduced_constants(step, op.attrs["reduce_axes"], op.attrs["keepdim"])

    def run(self, op, xs, w, ctx):
        over = op.attrs["over"]
        total = xs[0].sum(op.attrs["reduce_axes"], keepdim=op.attrs["keepdim"])
        return total * ctx.factor(op) * per_count(op, total_size(over).value(ctx.ratios), ctx.numel(over))

    def predict(self, op, xs, ctx):
        # a CLT sum of n entries (a coherent one is `unpredicted`)
        over = op.attrs["over"]
        if len(self.dependence(op).along) != len(over):
            raise FirstStepRefused(f"{op.output.name}: feature reduction has no logical slots for its CLT sum")
        n = ctx.numel(over)
        return xs[0][0] * math.sqrt(n) * ctx.factor(op) * per_count(op, total_size(over).value(ctx.ratios), n), xs[0][1]

    def first_step(self, op, xs, y, sc):
        raise FirstStepRefused(f"{op.output.name}: feature reduction requires coordinate covariance statistics")

    def limit(self, op, model, xs, layer, name):
        # the true sum over the reduced coordinates (`Tape.reduce`: LLN, or CLT where exactly zero) times `run`'s
        # multiplier
        import torch
        from ..tp.series import Series
        grows = tuple(d for d in op.attrs["over"] if model.layout.grows(d))

        def total(c):
            return c.sum(op.attrs["reduce_axes"], keepdim=op.attrs["keepdim"])
        node = model.tape.reduce(xs[0], op.attrs["reduce_axes"], model.map_axes(op, xs[0], name), name,
                                 op.attrs["keepdim"])
        s = multiplier(op, model)
        unit = Series.of(torch.ones((), dtype=model.tape.dtype))
        model.record_fluctuation(name, lambda a, _: total(a), xs[0].value, unit, grows, s)
        return model.tape.scale(node, s, name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        over = op.attrs["over"]
        model.read_independent(op.output.name)
        count = math.prod(model.layout.base[d.name] for d in over)
        s = multiplier(op, model)
        power = sum_power(sum(map(model.layout.grows, over)), zero_mean=True)
        return exponent + power + s.exp, coef * math.sqrt(count) * abs(s.coef)

    def conformance_case(self):
        from ..validate import ConformanceCase, Deviation
        slow = "the reduced input makes this fixed-output gradient's finite-width slope slow: measured below"
        return ConformanceCase(conformance_graph, allowance=REDUCED_SIZES, axes=("width",),
                               kwargs=(("ratios", (2, 8, 32)),
                                       ("base", {"in": 16, "width": 32, "groups": 2, "one": 1, "out": 8}),
                                       ("seq", 4), ("batch", 4), ("seeds", 10)),
                               deviations=lambda: tuple(Deviation("param", name, "upper", slow)
                                                        for name in ("W_mean", "W_sum")))


def per_count(op, scale: float, count: int) -> float:
    """A fixed reduction's multiplier on its sum over its fused factor: a mean's ``scale`` / ``count``, the executed
    count over the value of its declared 1 / count scale; 1 for a sum."""
    return scale / count if op.attrs["operation"] == "mean" else 1.0


def multiplier(op, model):
    """`run`'s multiplier on the true sum at width ratio r (base count, scale 1 at the base)."""
    from ..tp.series import Scalar
    f = model.factor(op)
    return Scalar(f.coef * per_count(op, 1.0, math.prod(model.layout.base[d.name] for d in op.attrs["over"])), f.exp)


# finite-size allowance (`validate.off`): widths 64-1024 through a reduction over two groups, whose subleading 1/n terms
# bend the fit more than a map's
REDUCED_SIZES = 0.3


def conformance_graph():
    g = Graph()
    width = g.dim("width", width=1)
    one = g.dim("one", base_size=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), width, "W_in")
    mean = g.feature_reduce(h, width, one, "mean", "mean", (2,), True)
    total = g.feature_reduce(h, width, one, "sum", "sum", (2,), True)
    out = g.dim("out")
    g.loss(g.linear(mean, out, "W_mean"), CROSS_ENTROPY)
    g.loss(g.linear(total, out, "W_sum"), CROSS_ENTROPY)
    return g
