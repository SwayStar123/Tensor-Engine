"""Concatenate feature axes, or concatenate a recorded physical batch, position, or spatial axis."""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Literal, NamedTuple, get_args

import numpy as np

from .. import lineage, provenance, rulelang
from ..assumptions import (CONCAT_PART_ENERGY, CONCAT_SCATTER_COUNTS, CONCAT_SLICE_COUNTS, INPUT_PROPORTIONAL_UPDATE,
                           GradientScale, Stated)
from ..capture import join_scaled, leading_indices
from ..errors import DerivationError, LimitRefusal
from ..counts import CountAnalysis
from ..exponents import ONE, Mono, leading
from ..graph import Dim, Graph, Op, Tensor, exact_count
from ..lipschitz import OpBound, const, extent, feature_axes, largest, layout_of, no_rule, trailing
from ..rulelang import G, NOTHING, Absent, Each, Flag, If, Item, MaxOf, Under, Var, claim, present
from ..index_maps import IndexMap, Map
from .base import (first_order, HELD, MAPS, MASKED, MOVES_COORDINATES, SHIFTS, ZERO, ConvexRead, Dependence, KeyRestriction,
                   Primitive, Sums, UnsupportedFirstStepError, attr_axes, contracted_pairs, equal, own_sum,
                   sign_symmetric_draw, pairwise_contractions, passes, rescaled, same_axes, union_restrictions, visible_counts, visible_keys)
from .dependence import Gather
from .keymask import Visibility
from .softmax import noted_visibility


def _share(part: str):
    """A part's scale + (size - total) / 2 (claims.CONCAT_FORWARD: the size-weighted mean square), the total being the
    largest part's size."""
    return present("CONCAT_FORWARD", a=Item(part), size_a=Item("size"), total=Var("dominant_input_size"))


FORWARD = Each(_share("input"))
SLICE = MaxOf(If(Flag("concat_slice_counts"),
                 Under((CONCAT_SLICE_COUNTS,), claim("CONCAT_BACKWARD_SLICE", x=G)),
                 Under((CONCAT_SCATTER_COUNTS,),
                       claim("CONCAT_BACKWARD_SCATTER", g=G, gain_count=Item("concat_gain_count")))))


CONCAT_PARTS = Stated(
    "concat parts as one law",
    "feature parts of one mean square are read as one law: their mean absolute values, kurtoses and use correlations "
    "are averaged over the features (exact for second moments; a sign step reads each column's own), and their use "
    "correlations' random parts are one draw (the parts derive from the same inputs)")


Along = Literal["features", "positions"]
ALONG = get_args(Along)


def _placed(prim, op: Op) -> list[tuple] | None:
    """Per part of a feature concat, ("place", the output's joined dim, its own, lo, hi): its share [lo, hi) of the
    joined dim (`run`'s axis), the same at every shape (every part growing as the joint does); None where not."""
    axis = attr_axes(prim, op, None, "axis")[0]
    joint, parts = op.output.dims[axis], [x.dims[axis] for x in op.inputs]
    if joint.base_size is None or any(d.base_size is None or d.size != joint.size for d in parts) or \
            sum(d.base_size for d in parts) != joint.base_size:
        return None
    found, lo = [], Fraction(0)
    for d in parts:
        hi = lo + Fraction(d.base_size, joint.base_size)
        found.append(("place", joint, d, lo, hi))
        lo = hi
    return found


def contracts_joined_axis(op: Op, readers: list[Op]) -> bool:
    """Whether every reader of the feature concat ``op`` contracts its joined axis against a weight (its axis links,
    `Primitive.axis_links`, tie that axis to a parameter's and to no output axis), whose random and grown parts mix the
    rows: a reader passing it through leaves each part's slice to the downstream rows' gradients."""
    from . import of
    (joined,) = attr_axes(of(op), op, None, "axis")
    for r in readers:
        try:
            groups = of(r).axis_links(r)
        except DerivationError:
            return False
        linked = [slot for i, t in enumerate(r.inputs) if t is op.output
                  for group in groups if ("in", i, joined) in group for slot in group]
        if not any(slot[0] == "param" for slot in linked) or any(slot[0] == "out" for slot in linked):
            return False
    return True


def alike_slices(op: Op, graph: Graph, zero: frozenset[str]) -> bool:
    """Whether a feature concat's parts get alike cotangent slices at init (`CONCAT_PART_ENERGY`'s structure): it has
    readers, all contracting the joined axis against a zero-mean random draw (``zero``: the parameters zero at init; a
    zero-init reader's grown rows follow each part's activation; the loss weighs the parts as its targets do). A
    positions concat's slices follow the readers' rows, which nothing here derives."""
    if op.attrs["along"] == "positions":
        return False
    readers = [r for r in graph.ops if op.output in r.inputs]
    return bool(readers) and op.output not in graph.loss_inputs and contracts_joined_axis(op, readers) and \
        all(r.param is not None and r.param.name not in zero and sign_symmetric_draw(r) for r in readers)


def _attained_scatter(op: Op, graph: Graph, zero: frozenset[str]) -> frozenset[int]:
    """The parts whose scatter reads g attained: at alike slices, neither diluted (gain count 1) nor broadcast (its
    copies' cotangents could cancel)."""
    if not alike_slices(op, graph, zero):
        return frozenset()
    geometry = concat_layout(op)        # none recorded: the executor refuses a broadcast (`run`)
    fibres = ((),) * len(op.inputs) if geometry is None else geometry.fibres
    return frozenset(i for i, (gain, fibre) in enumerate(zip(concat_counts(op).gain_counts, fibres))
                     if gain == ONE and not fibre)


class Concat(Gather, Primitive):
    kind = "concat"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_profile = MAPS  # `Stat.profile`: each part its coordinates
    carries_copies = True                   # the parts' slices along each kept axis are joined alike
    affine = True
    joins_operands = True

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        if op.attrs["along"] == "positions":
            return same_axes(op, list(range(len(op.inputs))))
        dims, joined = op.output.dims, op.attrs["joined"]     # the joined axis, resolved once by the builder
        return [[("out", joined), ("attr", "axis", 0)]] + [
            [("out", k), *(("in", i, k) for i in range(len(op.inputs)))] for k in range(len(dims)) if k != joined]

    rule_set = rulelang.RuleSet(
        "concat", forward=FORWARD,
        delta=Each(If(Absent(Item("change")), NOTHING, _share("change"))),      # no change adds nothing, and must not read the total (it can raise)
        backward=Each(SLICE), finite_rms_inputs=True)
    claims = rule_set.claims()
    assumes = (INPUT_PROPORTIONAL_UPDATE,)

    builders = ("concat",)

    sums = Sums.NONE  # joins operands

    def index_map(self, op):
        # joined on the position axis (1), part i's positions follow the previous parts' (`index_maps` places each read
        # one); on another lead axis (a pairwise tensor's keys, the batch), the parts' positions are the output's; on
        # the features, part i's joined dim lands at its fraction of the output's (`_placed`), the others shared
        n = len(op.inputs)
        if op.attrs["along"] == "positions":
            if _joined_axis(op, _rank(op.inputs[0])) == 1:
                return IndexMap(tuple(Map(("part", i)) for i in range(n)), None)
            return IndexMap((Map(keys="part"),) * n, None)
        placed = _placed(self, op)
        if placed is None:
            return IndexMap((Map(),) * n)
        return IndexMap(tuple(Map(features=(relation,), passes=True) for relation in placed))

    def output_layout(self, op):
        geometry = concat_layout(op)
        if geometry is None:
            return None
        if op.attrs["along"] == "features":
            return (*geometry.rows, *op.output.dims)
        layouts, axis = geometry
        first = layouts[0]
        lead = len(first) - len(op.output.dims)
        if axis >= lead or any(layout[lead:] != op.output.dims for layout in layouts):
            return None
        kept = first[:axis] + first[axis + 1:]
        if any(layout[:axis] + layout[axis + 1:] != kept for layout in layouts):
            return None
        return (*first[:axis], ("add", *(layout[axis] for layout in layouts)), *first[axis + 1:])

    @staticmethod
    def concat(graph: Graph, xs: list[Tensor], dims: tuple[Dim, ...], name: str, along: Along = "features",
               physical_axis: int | None = None) -> Tensor:
        """Concatenate features or a recorded physical axis; its mean square is the parts' size-weighted one."""
        if along not in ALONG:
            raise ValueError(f"unknown concat axis {along!r}")
        if along == "positions":
            if any(x.dims != dims for x in xs):
                raise ValueError(f"concat along positions of {name}: every part must have dims {dims}")
            attrs = {"along": along}
            if physical_axis is not None:
                attrs["physical_axis"] = physical_axis
            return graph._op(Concat.kind, tuple(xs), dims, name, **attrs)
        axes = [axis for axis in range(len(dims))
                if all(len(x.dims) == len(dims)
                       and all(i == axis or x.dims[i] == dims[i] for i in range(len(dims)))
                       and x.dims[axis] != dims[axis] for x in xs)]
        if len(axes) != 1:
            raise DerivationError(f"concat {name}: cannot identify one feature axis from the symbolic dimensions")
        # the joined extent is the parts' sum, whose leading order the axis must carry
        axis, parts = dims[axes[0]], [x.dims[axes[0]].size for x in xs]
        if axis.size != (lead := leading(parts, f"concat {name}")):
            raise ValueError(f"concat {name}: {axis.name} scales as {axis.size}, but the sum of the parts' extents "
                             f"({', '.join(map(str, parts))}) as {lead}")
        return graph._op(Concat.kind, tuple(xs), dims, name, along="features", axis=axis, joined=axes[0])

    def own_stated(self, op, assumptions=None):
        # the consumer-built slice diagnostic applies to feature concat in training
        if op.attrs["along"] != "features" or (assumptions is not None
                                               and assumptions.gradient_scale != GradientScale.TRAINING):
            return ()
        return self.assumes

    def upstream_stated(self, op, d, optimizer):
        # a scatter read attained (`unattained_inputs`) rests on its part's energy, carried by that part's parameters
        return (CONCAT_PART_ENERGY,) if self.premise_reach(op, d.graph) else ()

    def premise_reach(self, op, graph):
        if op.attrs["along"] != "features" or concat_counts(op).slice:
            return ()
        zero = frozenset(name for name, p in graph.params.items() if provenance.zero_at_init(p))   # derive's
        return tuple(op.inputs[i] for i in sorted(_attained_scatter(op, graph, zero)))

    def local_along(self, op, dim, index):
        return dim != op.attrs.get("axis")          # the parts sit side by side along the concatenated axis only

    def exchangeable_inputs(self, op):
        """Feature parts of equal dims: permuting them permutes the output's features, which its rules read alike."""
        alike = op.attrs["along"] == "features" and len({x.dims for x in op.inputs}) == 1
        return tuple(range(len(op.inputs))) if alike else ()

    def invariance(self, op, out, copies):
        # along features a shift of one part, the same at every position, is one of the output; along positions not
        return [passes(out, () if op.attrs.get("along") == "positions" else SHIFTS)] * len(op.inputs)

    def capture_law(self, op, laws, scales):
        # a part's energy share is its size times its squared scale
        return join_scaled(laws, [size + scales[t.name] * 2 for size, t in zip(concat_counts(op).parts, op.inputs)])

    def capture_inputs(self, op, laws, scales):
        return leading_indices([size + scales[t.name] * 2 for size, t in zip(concat_counts(op).parts, op.inputs)])

    def pair_inputs(self, op):
        return tuple(range(len(op.inputs))) if op.attrs.get("along") == "positions" else ()

    def convex_read(self, op, t, weights):
        if not weights and op.attrs["along"] == "positions" and op.attrs.get("physical_axis", 2) == 2:
            return ConvexRead(weights=False)
        return None

    def visible_keys(self, op):
        """Along positions, parts restricted to fewer keys alike (`Primitive.visible_keys`) show a query the sum of
        their visible keys (an unrestricted part joined with masked logits: its contractions', `base.contracted_pairs`)
        and a key its own part's queries: the largest part's counts to leading order; zero weights joined with an
        unrestricted part show every key. Anything else joined with a restricted part: not derived."""
        parts = [visible_keys(x) for x in op.inputs]
        restricted = [r for r in parts if r is not None]
        along = op.attrs.get("along")
        if not restricted:
            return None
        hidden = restricted[0].hidden
        if along == "positions" and all(r.hidden == hidden for r in restricted):
            plain = [contracted_pairs(x) for x, r in zip(op.inputs, parts) if r is None]
            if not plain or hidden == MASKED and None not in plain:
                parts = restricted + [KeyRestriction(pairs, MASKED) for pairs in plain]
                return union_restrictions(parts, hidden, same_rows=joins_keys(op))
            if hidden == ZERO:
                return None
        hidden = min((r.hidden for r in restricted), key=lambda held: held != MASKED)
        return KeyRestriction(None, hidden, f"concat {op.output.name} joins {HELD[hidden]} with other parts along "
                                            f"{along}", held=all(r.held for r in restricted))

    def unattained_inputs(self, op, claim, graph, zero):
        # the scatter attains g (`CONCAT_PART_ENERGY`) only at alike slices, for a part neither diluted nor broadcast
        every = super().unattained_inputs(op, claim, graph, zero)
        return every - _attained_scatter(op, graph, zero) if claim.name == "concat_backward_scatter" else every

    def reads_visible_entries(self, op):
        # joined along keys, a masked part's share is its visible keys' (`concat_counts`)
        return joins_keys(op)

    def rescaling(self, op):
        parts = range(len(op.inputs))
        return rescaled(op, {i: int(i == 0) for i in parts}, equal(*parts))

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()     # its inputs side by side: the mean of their second moments

    def lineage(self, op, ins, sweep):
        """Along features each part sits at its fraction of the axis (from the parts' traced extents); else spread."""
        if op.attrs["along"] != "features":
            return super().lineage(op, ins, sweep)
        (axis,) = attr_axes(self, op, None, "axis")
        extents = [t.dims[axis].base_size for t in op.inputs]
        if None in extents:
            return super().lineage(op, ins, sweep)
        starts = np.cumsum([0, *extents]).tolist()
        return lineage.merged(lineage.placed(l, axis, (Fraction(s, starts[-1]), Fraction(s + n, starts[-1])))
                              for l, s, n in zip(ins, starts, extents))

    def derived_extents(self, op, size):
        if op.attrs.get("along") == "positions":
            return {}
        (axis,) = attr_axes(self, op, None, "axis")
        return {op.attrs["axis"].name: sum(size(x.dims[axis]) for x in op.inputs)}

    def validate_shape(self, op, ctx) -> None:
        if op.attrs.get("along") == "positions":
            return
        output = op.attrs["axis"]
        input_extent = self.derived_extents(op, ctx.size)[output.name]
        if ctx.size(output) != input_extent:
            raise ValueError(
                f"concat {op.output.name}: output feature extent {ctx.size(output)} does not equal "
                f"the sum of input extents {input_extent}"
            )

    def own_gains(self, op):
        return own_sum(MOVES_COORDINATES)

    def forward_zero(self, op, z, pz):
        return all(z)

    def backward_zero(self, op, z, pz):
        return [False] * len(op.inputs), None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        out = xs[0]
        for p in xs[1:]:
            out = provenance.par_merge(out, p)
        return out

    # ----- execution -------------------------------------------------------------------------------------------------
    def lipschitz_layouts(self, op):
        return True                    # checks its axes

    def lipschitz(self, op, xs, weight, ctx):
        norms = {x.norm for x in xs}
        if op.attrs.get("along") == "positions":
            # the parts' slots side by side: a per-slot norm is the parts' largest (the change at most their sum);
            # along a pairwise tensor's keys its key sums add
            keys = None if any(x.keys is None for x in xs) else sum(x.keys for x in xs)
            if norms == {"keys_l1"}:
                return OpBound(("keys_l1",) * len(xs), (const(1.0),) * len(xs), sum(x.size for x in xs),
                               "keys_l1", keys=keys)
            norm = norms.pop() if len(norms) == 1 and "keys_l1" not in norms else "rms"
            return OpBound((norm,) * len(xs), (const(1.0),) * len(xs), largest(*(x.size_in(norm) for x in xs)), norm,
                           keys=keys, also={"max": largest(*(x.size_in("max") for x in xs))})
        if any(trailing(t) != feature_axes(t) for t in (*op.inputs, op.output)):
            return no_rule(op, "no bound derived: it joins the trailing axes, which a layout places elsewhere than "
                               "the features")
        # the parts' slots joined: ms = sum_i n_i ms_i / n, so RMS <= sum_i sqrt(n_i / n) RMS_i; entries are the parts'
        top = largest(*(x.size_in("max") for x in xs))
        if norms == {"max"}:
            return OpBound(("max",) * len(xs), (const(1.0),) * len(xs), top, "max", keys=xs[0].keys)
        n = extent(ctx, op.output.dims)
        share = [(extent(ctx, t.dims) / n) ** 0.5 for t in op.inputs]
        size = sum(s * x.size_in("rms") for s, x in zip(share, xs))
        return OpBound(("rms",) * len(xs), tuple(share), size, keys=xs[0].keys, also={"max": top})

    def run(self, op, xs, w, ctx):
        import torch
        if any(x.numel() == 0 for x in xs):
            raise ValueError(f"{op.output.name}: concat RMS requires nonempty parts")
        if op.attrs.get("along") == "positions":
            return torch.cat(xs, dim=_position_axis(op, ctx, [x.shape for x in xs]))
        geometry = concat_layout(op)
        joined = attr_axes(self, op, None, "axis")[0]
        features = len(op.output.dims)
        prefixes = [value.shape[:-features] for value in xs]
        rows = torch.broadcast_shapes(*prefixes)
        if ctx.guard_shape_counts:
            for tensor, value in zip(op.inputs, xs):
                if value.ndim < features or tuple(value.shape[-features:]) != tuple(ctx.size(d) for d in tensor.dims):
                    raise ValueError(f"{op.output.name}: concat feature extents differ from the build")
                dim = tensor.dims[joined]
                ctx.check_extent(op, dim.name, dim, value.shape[-features + joined])
            if geometry is not None:
                _check_broadcast(op, ctx, geometry, prefixes, rows)
            elif any(prefix != rows for prefix in prefixes):
                raise ValueError(f"{op.output.name}: concat broadcast requires recorded leading axes")
        xs = [x.expand(*rows, *x.shape[-features:]) for x in xs]
        return torch.cat(xs, dim=len(rows) + joined)

    def predict(self, op, xs, ctx):
        # key restrictions of pairwise parts join (`keymask.Visibility.join`), for the softmax over the whole
        notes = [noted_visibility(x, ctx) for x in op.inputs]
        if notes and None not in notes:
            ctx.notes[op.output] = Visibility.join(notes)
        # parts weighted alike (the executed position counts are not in the moments)
        power = sum(r * r for r, _ in xs) / len(xs)
        rho = sum(r * r * c for r, c in xs) / len(xs) / power if power > 0 else 0.0
        return power ** 0.5, rho

    def first_step(self, op, xs, y, sc):
        from ..step_constants import StepRule, restrict_gradient
        from ..use_kernels import Uses
        if op.attrs.get("along") != "positions":
            return self._features_first_step(op, xs, sc)
        extents = [x.positions for x in xs]
        if any(n is None for n in extents):
            raise UnsupportedFirstStepError(self.kind, op, "position concat needs every input's position extent")
        total = sum(extents)
        energy = [n * x.rms ** 2 for n, x in zip(extents, xs)]
        if sum(e > 1e-12 for e in energy) > 1:
            raise UnsupportedFirstStepError(
                self.kind, op, "position axis with several parts carrying signal: their uses' cross-part correlation is "
                               "a joint law of the parts that their statistics (`Stat`, one per tensor) do not carry")
        within = np.zeros((total, total))
        across = np.zeros_like(within)
        offset = 0
        for x, n, e in zip(xs, extents, energy):
            if e > 1e-12:
                u = sc.uses_of(x)
                factor = total / n
                within[offset:offset + n, offset:offset + n] = factor * u.within
                across[offset:offset + n, offset:offset + n] = factor * u.across_matrix
            offset += n
        uses = Uses(within, across)

        def backward(g):
            starts = np.cumsum([0, *extents[:-1]])
            return tuple(restrict_gradient(sc, g, lambda m, s=int(start), n=n: m[s:s + n, s:s + n], n)
                         for start, n in zip(starts, extents))
        rms = (sum(energy) / total) ** 0.5
        return StepRule(backward, uses=uses, positions=total, rms=rms)

    def _features_first_step(self, op, xs, sc):
        """Parts of one mean square side by side: their size-weighted mixture; the backward hands each part its
        coordinates of the gradient (`Stat.profile`)."""
        from ..step_constants import StepRule, with_profile
        from ..use_kernels import Uses
        dims, axis = op.output.dims, op.attrs["joined"]
        ms = [x.rms ** 2 for x in xs]
        if any(not math.isclose(m, ms[0], rel_tol=1e-9) for m in ms):
            raise UnsupportedFirstStepError(self.kind, op, f"feature parts of mean squares {ms}, not equal to rel_tol "
                                                           "1e-9: its features differ in scale at every use, a law per "
                                                           "feature (column) not derived")
        if len({x.positions for x in xs}) > 1 or any(x.score_classes is not None for x in xs):
            raise UnsupportedFirstStepError(self.kind, op, "feature parts with different position extents or score "
                                                           "classes")
        sizes = [sc.ctx.numel(t.dims) for t in op.inputs]
        w = [n / sum(sizes) for n in sizes]

        def mean(values):
            return sum(wi * v for wi, v in zip(w, values))
        uses = [sc.uses_of(x) for x in xs]
        spreads = [np.zeros_like(u.within) if u.spread_within is None else u.spread_within for u in uses]
        laws = [(x.abs, x.kurt, u.within, u.across_matrix, spread, u.spread_across_matrix)
                for x, u, spread in zip(xs, uses, spreads)]
        if any(not np.allclose(a, b) for law in laws[1:] for a, b in zip(law, laws[0])):
            sc.state(CONCAT_PARTS)
        # the parts' correlations are one draw of their inputs (`CONCAT_PARTS`): their spreads' roots add
        mixed = Uses(mean(u.within for u in uses), mean(u.across_matrix for u in uses),
                     None if all(u.spread_within is None for u in uses) else mean(map(np.sqrt, spreads)) ** 2,
                     mean(np.sqrt(u.spread_across_matrix) for u in uses) ** 2)
        grid = np.arange(sc.ctx.numel(dims)).reshape([sc.ctx.size(d) for d in dims])
        starts = np.cumsum([0, *(sc.ctx.size(t.dims[axis]) for t in op.inputs)])
        parts = [np.take(grid, np.arange(a, b), axis=axis).reshape(-1) for a, b in zip(starts[:-1], starts[1:])]

        def backward(g):
            if g.score_rows is not None:
                raise UnsupportedFirstStepError(self.kind, op, "a score gradient's row moments split over feature parts")
            coordinates = np.ones(grid.size) if g.profile is None else g.profile
            return tuple(with_profile(g, coordinates[part]) for part in parts)
        # the size-weighted mean square (claims.CONCAT_FORWARD), and so of every per-coordinate moment
        return StepRule(backward, abs_mean=mean(x.abs for x in xs), kurt=mean(x.kurt for x in xs), uses=mixed,
                        positions=xs[0].positions, rms=math.sqrt(mean(ms)))

    limit_masked = True

    def limit(self, op, model, xs, layer, name):
        """The parts placed side by side along the axis the finite run joins (`_position_axis`), a linear sum of the
        parts' series; their key masks are concatenated too (a part without a mask is fully visible)."""
        if op.attrs.get("along") != "positions":
            raise LimitRefusal(f"concat {op.output.name} along features is not executed")
        import torch
        if any(x.axes != xs[0].axes for x in xs):
            raise LimitRefusal(f"concat {op.output.name}: parts on different tape axes {[x.axes for x in xs]}")
        dim = _position_axis(op, model.ctx, [x.shape for x in xs])
        out = model.tape.concat(xs, dim, xs[0].axes, name)
        if any(x.mask is not None for x in xs):
            out.mask = torch.cat([torch.zeros(x.shape, dtype=torch.bool) if x.mask is None else x.mask for x in xs],
                                 dim)
        return out


class ConcatCounts(NamedTuple):
    parts: tuple[Mono, ...]
    whole: Mono
    gain_counts: tuple[Mono, ...]
    slice: bool


def _exact_extent(op, axis):
    return exact_count(axis, None if op.graph is None else op.graph.position_extents)


class FeatureLayout(NamedTuple):
    prefixes: tuple[tuple, ...]
    rows: tuple
    fibres: tuple[tuple, ...]


def _check_broadcast(op, ctx, layout, prefixes, rows):
    if tuple(map(len, prefixes)) != tuple(map(len, layout.prefixes)) or any(
            actual != (1 if _exact_extent(op, entry) == 1 and _exact_extent(op, axis) != 1 else full)
            for prefix, declared in zip(prefixes, layout.prefixes)
            for actual, entry, axis, full in zip(reversed(prefix), reversed(declared), reversed(layout.rows),
                                                  reversed(rows))):
        raise ValueError(f"{op.output.name}: executed concat broadcast differs from its recorded layout")
    copied = {axis for fibre in layout.fibres for axis in fibre}
    for axis, full in zip(layout.rows, rows):
        if axis in copied:
            ctx.check_extent(op, "executed concat broadcast axis", axis, full)


def concat_layout(op):
    """Resolve one layout for the output, the count rule and execution."""
    from .. import rule_memo

    return rule_memo.once(("concat layout", op), op, lambda: _concat_layout(op))


def _concat_layout(op):
    """Recorded leading axes and their broadcast, where every axis is common or singleton."""
    layouts = tuple(layout_of(t) for t in op.inputs)
    if op.attrs["along"] == "positions":
        if any(layout is None for layout in layouts) or len({len(layout) for layout in layouts}) != 1:
            return None
        return layouts, _joined_axis(op, len(layouts[0]))
    if any(layout is None or len(layout) < len(t.dims) or layout[len(layout) - len(t.dims):] != t.dims
           for layout, t in zip(layouts, op.inputs)):
        return None
    prefixes = tuple(layout[:len(layout) - len(t.dims)] for layout, t in zip(layouts, op.inputs))
    rank = max(map(len, prefixes))
    aligned = tuple((1,) * (rank - len(prefix)) + prefix for prefix in prefixes)
    rows = []
    for column in zip(*aligned):
        active = [axis for axis in column if _exact_extent(op, axis) != 1]
        lead = active[0] if active else 1
        fixed = _exact_extent(op, lead)
        if any(axis != lead and (fixed is None or _exact_extent(op, axis) != fixed) for axis in active[1:]):
            return None
        rows.append(lead)
    fibres = tuple(tuple(row for axis, row in zip(prefix, rows) if _exact_extent(op, axis) == 1
                         and _exact_extent(op, row) != 1) for prefix in aligned)
    return FeatureLayout(prefixes, tuple(rows), fibres)


def concat_counts(op) -> ConcatCounts:
    """Use one executed count analysis per derivation's graph snapshot."""
    from .. import rule_memo

    return rule_memo.once(("concat counts", op), op, lambda: _concat_counts(op))


def _concat_counts(op) -> ConcatCounts:
    """Executed part sizes, with common axes cancelled, and the powers of rM/P."""
    graph = op.graph
    analysis = None if graph is None else CountAnalysis(graph)
    label = f"concat {op.output.name}"

    def scale(axis):
        if (fixed := _exact_extent(op, axis)) is not None and fixed > 0:
            return ONE
        terms = None if analysis is None else analysis.positive(axis)
        dominant = next((term for term in terms or () if all(t.le(term) for t in terms)), None)
        if dominant is None and isinstance(axis, tuple) and axis[0] == "floordiv":
            # At nonempty executions floor(u/v) is within a factor of two of u/v.
            quotient = scale(axis[1]) - scale(axis[2])
            if ONE.le(quotient):
                return quotient
        if dominant is None:
            raise DerivationError(f"{label}: executed concat axis count {axis!r} is undetermined")
        return dominant

    copies = [ONE] * len(op.inputs)
    broadcast = False
    geometry = concat_layout(op)
    if op.attrs["along"] == "positions":
        if geometry is None:
            raise DerivationError(f"{label}: executed position concat layouts are undetermined")
        layouts, joined = geometry
        axes = [layout[joined] for layout in layouts]
        if any(isinstance(axis, Dim) for axis in axes):
            raise DerivationError(f"{label}: position concat joins a recorded feature axis")
        parts = tuple(map(scale, axes))
        if joins_keys(op):      # rows alike: a masked part's entries read are its visible keys per row
            parts = tuple(part if (shown := visible_counts(x, MASKED)) is None else shown.keys
                          for part, x in zip(parts, op.inputs))
    else:
        # Broadcast puts every part on the same rows, so only the original counts need a correction.
        parts = tuple(sum(map(scale, t.dims), ONE) for t in op.inputs)
        if geometry is not None:
            fibres = geometry.fibres
            broadcast = any(fibres)
            copies = [sum(map(scale, fibre), ONE) for fibre in fibres]
    whole = leading(list(parts), label)
    return ConcatCounts(parts, whole, tuple(whole - part + 2 * r for part, r in zip(parts, copies)),
                        not broadcast and all(part == whole for part in parts))


def joins_keys(op) -> bool:
    """Whether a positions concat joins its pairwise parts' keys (axis 2 of (batch, queries, keys, *dims))."""
    geometry = concat_layout(op) if op.attrs["along"] == "positions" else None
    return geometry is not None and len(geometry[0][0]) == 3 + len(op.output.dims) and geometry[1] == 2


def _joined_axis(op, rank: int) -> int:
    """The lead axis a positions concat joins, its parts of ``rank`` axes: recorded (a negative one counted from the
    rank), else a pairwise part's keys (2: (batch, queries, keys, *dims)) or the positions (1)."""
    axis = op.attrs.get("physical_axis")
    if axis is None:
        return 2 if rank == 3 + len(op.output.dims) else 1
    return axis % rank


def _position_axis(op, ctx, shapes) -> int:
    """The axis a positions concat joins its executed parts (of ``shapes``) along: the recorded layout's, the parts'
    ranks and joined extents checked against it; none recorded, `_joined_axis` (the count rule refuses it)."""
    geometry = concat_layout(op)
    if geometry is None:
        return _joined_axis(op, len(shapes[0]))
    layouts, axis = geometry
    rank = len(layouts[0])
    if any(len(shape) != rank for shape in shapes):
        raise ValueError(f"{op.output.name}: position concat requires rank {rank} inputs")
    for layout, shape in zip(layouts, shapes):
        ctx.check_extent(op, f"concat axis {axis}", layout[axis], shape[axis])
    return axis


def _rank(t) -> int:
    """``t``'s executed rank: its recorded layout's, else `GraphModel`'s (batch, positions, *dims), a pairwise
    tensor's keys after its queries."""
    layout = t.physical_layout
    return len(layout) if layout is not None else (3 if pairwise_contractions(t) else 2) + len(t.dims)
