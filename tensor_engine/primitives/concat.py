"""Concatenate feature axes, or concatenate a recorded physical batch, position, or spatial axis."""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Literal, NamedTuple, get_args

import numpy as np

from .. import lineage, provenance, rulelang
from ..assumptions import (CONCAT_SCATTER_COUNTS, CONCAT_SLICE_COUNTS, CONTRACTED_CONCAT_AXIS,
                           INPUT_PROPORTIONAL_UPDATE, GradientScale, Stated)
from ..capture import join_scaled, leading_indices
from ..errors import DerivationError, LimitRefusal
from ..counts import CountAnalysis
from ..exponents import ONE, Mono, leading
from ..graph import Dim, Graph, Op, Tensor, exact_count, total_size
from ..lipschitz import OpBound, const, extent, feature_axes, largest, layout_of, no_rule, trailing
from ..rulelang import G, NOTHING, TRAINING, Absent, Cat, Each, Flag, If, Item, MaxOf, Sub, Sum, Under, Var, claim, present
from ..index_maps import IndexMap, Map
from .base import (first_order, HELD, MAPS, MASKED, MOVES_COORDINATES, SHIFTS, ZERO, ConvexRead, Dependence, KeyRestriction,
                   Primitive, Sums, UnsupportedFirstStepError, attr_axes, contracted_pairs, equal, own_sum,
                   pairwise_contractions, passes, rescaled, same_axes, union_restrictions, unmasked, visible_keys)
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
        backward=Each(If(TRAINING,
                         MaxOf(Cat(SLICE, Sub(Sum(SLICE, Item("input")), MaxOf(FORWARD)))), SLICE)))
    claims = rule_set.claims()
    assumes = (INPUT_PROPORTIONAL_UPDATE,)

    def _require_finite_parts(self, op):
        if any(not unmasked(x) for x in op.inputs):
            raise DerivationError(f"concat {op.output.name}: masked logits have no finite whole-tensor RMS reading")

    def forward(self, op, xs, p, ctx):
        self._require_finite_parts(op)
        return super().forward(op, xs, p, ctx)

    def delta(self, op, xs, dxs, p, ctx):
        if any(dx is not None for dx in dxs):
            self._require_finite_parts(op)
        return super().delta(op, xs, dxs, p, ctx)

    def backward(self, op, xs, g, p, factor, a):
        if a.gradient_scale == GradientScale.TRAINING:
            self._require_finite_parts(op)
        return super().backward(op, xs, g, p, factor, a)

    def upstream_stated(self, op, d, optimizer):
        """`CONTRACTED_CONCAT_AXIS` where a reader does not contract the joined axis (`contracts_joined_axis`); a concat
        only on the loss has unit, alike slices (`UNIT_LOSS_GRADIENT`)."""
        if INPUT_PROPORTIONAL_UPDATE not in self.stated(op):        # a positions concat has no joined feature axis
            return ()
        readers = [r for r in d.graph.ops if op.output in r.inputs]
        return () if contracts_joined_axis(op, readers) else (CONTRACTED_CONCAT_AXIS,)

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
        if op.attrs["along"] == "features":
            layouts = _feature_layouts(op)
            if layouts is None:
                return None
            _, rows = layouts
            return (*rows, *op.output.dims)
        geometry = _position_geometry(op)
        if geometry is None:
            return None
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
        # the training backward's feature-slice term (`backward`); an init reading or a positions concat has none
        if op.attrs["along"] != "features" or (assumptions is not None
                                               and assumptions.gradient_scale != GradientScale.TRAINING):
            return ()
        return self.assumes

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
                return union_restrictions(restricted + [KeyRestriction(pairs, MASKED) for pairs in plain], hidden)
            if hidden == ZERO:
                return None
        hidden = min((r.hidden for r in restricted), key=lambda held: held != MASKED)
        return KeyRestriction(None, hidden, f"concat {op.output.name} joins {HELD[hidden]} with other parts along "
                                            f"{along}")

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
            geometry = _position_geometry(op)
            if geometry is None:
                return torch.cat(xs, dim=_joined_axis(op, xs[0].dim()))
            layouts, axis = geometry
            rank = len(layouts[0])
            if any(value.ndim != rank for value in xs):
                raise ValueError(f"{op.output.name}: position concat requires rank {rank} inputs")
            for layout, value in zip(layouts, xs):
                expected = ctx.declared_extent(op.graph, layout[axis]) if ctx.guard_shape_counts else None
                if expected is not None and value.shape[axis] != expected:
                    raise ValueError(f"{op.output.name}: concat axis {axis} has extent {value.shape[axis]}, "
                                     f"expected {expected}")
            return torch.cat(xs, dim=axis)
        lead = xs[0].dim() - len(op.inputs[0].dims)
        if any(tuple(value.shape[lead:]) != tuple(ctx.size(dim) for dim in tensor.dims)
               for tensor, value in zip(op.inputs, xs)):
            raise ValueError(f"{op.output.name}: concat feature extents differ from the build")
        rows = torch.broadcast_shapes(*(x.shape[:lead] for x in xs))      # a part copied along positions
        if (layouts := _feature_layouts(op)) is not None:
            prefixes, broadcast = layouts
            if len(rows) != len(broadcast) or any(
                    actual != (full if (fixed := _exact_extent(op, declared)) is None else fixed)
                    for x, prefix in zip(xs, prefixes)
                    for actual, declared, full in zip(x.shape[:lead], prefix, rows)):
                raise ValueError(f"{op.output.name}: executed concat broadcast differs from its recorded layout")
            if ctx.guard_shape_counts:
                fibres = {axis for fibre in _broadcast_fibres(op, layouts) for axis in fibre}
                for declared, full in zip(broadcast, rows):
                    if declared not in fibres:
                        continue
                    expected = ctx.declared_extent(op.graph, declared)
                    if expected is not None and full != expected:
                        raise ValueError(f"{op.output.name}: executed concat broadcast extent {full}, expected {expected}")
        elif any(x.shape[:lead] != rows for x in xs):
            raise ValueError(f"{op.output.name}: concat broadcast requires recorded leading axes")
        xs = [x.expand(*rows, *x.shape[lead:]) for x in xs]
        return torch.cat(xs, dim=lead + attr_axes(self, op, None, "axis")[0])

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
        """The parts placed side by side along the positions (or the keys of a pairwise tensor), a linear sum of the
        parts' series; their key masks are concatenated too (a part without a mask is fully visible)."""
        if op.attrs.get("along") != "positions":
            raise LimitRefusal(f"concat {op.output.name} along features is not executed")
        import torch
        pairwise = len(xs[0].shape) == 3 + len(op.output.dims)
        dim = 2 if pairwise else 1
        axes = (("B", "P", "K") if pairwise else ("B", "P")) + tuple(op.output.dims)
        out = model.tape.concat(xs, dim, axes, name)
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


def _feature_layouts(op):
    """Recorded leading axes and their broadcast, where every axis is common or singleton."""
    layouts = [layout_of(t) for t in op.inputs]
    if any(layout is None or len(layout) < len(t.dims) or layout[len(layout) - len(t.dims):] != t.dims
           for layout, t in zip(layouts, op.inputs)):
        return None
    prefixes = [layout[:len(layout) - len(t.dims)] for layout, t in zip(layouts, op.inputs)]
    if len({len(prefix) for prefix in prefixes}) != 1:
        return None
    rows = []
    for column in zip(*prefixes):
        active = [axis for axis in column if _exact_extent(op, axis) != 1]
        if active and any(axis != active[0] for axis in active):
            return None
        rows.append(active[0] if active else 1)
    return prefixes, tuple(rows)


def _broadcast_fibres(op, layouts):
    prefixes, rows = layouts
    return [tuple(row for axis, row in zip(prefix, rows) if _exact_extent(op, axis) == 1
                  and _exact_extent(op, row) != 1) for prefix in prefixes]


def _position_geometry(op):
    layouts = [layout_of(t) for t in op.inputs]
    if any(layout is None for layout in layouts) or len({len(layout) for layout in layouts}) != 1:
        return None
    return layouts, _joined_axis(op, len(layouts[0]))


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
    if op.attrs["along"] == "positions":
        geometry = _position_geometry(op)
        if geometry is None:
            raise DerivationError(f"{label}: executed position concat layouts are undetermined")
        layouts, joined = geometry
        axes = [layout[joined] for layout in layouts]
        if any(isinstance(axis, Dim) for axis in axes):
            raise DerivationError(f"{label}: position concat joins a recorded feature axis")
        parts = tuple(map(scale, axes))
    else:
        # Broadcast puts every part on the same rows, so only the original counts need a correction.
        parts = tuple(sum(map(scale, t.dims), ONE) for t in op.inputs)
        if (layouts := _feature_layouts(op)) is not None:
            fibres = _broadcast_fibres(op, layouts)
            broadcast = any(fibres)
            copies = [sum(map(scale, fibre), ONE) for fibre in fibres]
    whole = leading(list(parts), label)
    return ConcatCounts(parts, whole, tuple(whole - part + 2 * r for part, r in zip(parts, copies)),
                        not broadcast and all(part == whole for part in parts))


def _joined_axis(op, rank: int) -> int:
    """The lead axis a positions concat joins, its parts of ``rank`` axes: recorded (a negative one counted from the
    rank), else a pairwise part's keys (2: (batch, queries, keys, *dims)) or the positions (1)."""
    axis = op.attrs.get("physical_axis")
    if axis is None:
        return 2 if rank == 3 + len(op.output.dims) else 1
    return axis % rank


def _rank(t) -> int:
    """``t``'s executed rank: its recorded layout's, else `GraphModel`'s (batch, positions, *dims), a pairwise
    tensor's keys after its queries."""
    layout = t.physical_layout
    return len(layout) if layout is not None else (3 if pairwise_contractions(t) else 2) + len(t.dims)
