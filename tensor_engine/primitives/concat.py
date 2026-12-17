"""Concatenate feature axes, or concatenate a recorded physical batch, position, or spatial axis."""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Literal, get_args

import numpy as np

from ..defn import movement, term
from ..defn.memo import term_for
from .. import lineage, provenance, rulelang
from ..assumptions import (CONTRACTED_CONCAT_AXIS, INPUT_PROPORTIONAL_UPDATE, REPRESENTATIVE_SELECTION, GradientScale,
                           Stated)
from ..capture import join_scaled, leading_indices
from ..errors import DerivationError, LimitRefusal
from ..exponents import leading
from ..graph import Dim, Graph, Op, Tensor
from ..lipschitz import OpBound, const, extent, feature_axes, largest, no_rule, trailing
from ..rulelang import G, NOTHING, TRAINING, Absent, Cat, Each, If, Item, MaxOf, Sub, Sum, Var, claim, present
from ..index_maps import IndexMap, Map
from .base import (HELD, MAPS, MASKED, MOVES_COORDINATES, SHIFTS, ZERO, ConvexRead, Dependence, KeyRestriction,
                   Primitive, Sums, UnsupportedFirstStepError, attr_axes, contracted_pairs, equal, own_sum,
                   pairwise_contractions, passes, rescaled, union_restrictions, visible_keys)
from .dependence import FINITE, Gather, Known, copies, gather_constants
from .keymask import Visibility
from .softmax import noted_visibility


def _share(part: str):
    """A part's scale + (size - total) / 2 (claims.CONCAT_FORWARD: the size-weighted mean square), the total being the
    largest part's size."""
    return present("CONCAT_FORWARD", a=Item(part), size_a=Item("size"), total=Var("dominant_input_size"))


FORWARD = Each(_share("input"))
# Each input gets its slice of g (a selection, claims.SELECT_FORWARD): g's scale if g's entries are alike over the parts
# (`REPRESENTATIVE_SELECTION`, stated). The size-weighted identity ms(g) = sum size_i ms(g_i) / total fixes only the
# slices' weighted mean. In training a downstream grown weight adds a part of g proportional to the forward activation
# cat(xs), whose slice i has relative scale x_i - x_cat, if the consumer's update is proportional to its input (an upper
# bound where its columns are alike; `solve._concat_built` decides which, or states it).
SLICE = MaxOf(claim("SELECT_FORWARD", x=G))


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


def _exact_lead(x, n):
    """Equal extent expressions identify the same length; equal scaling exponents do not."""
    def recorded(value):
        if isinstance(value, tuple):
            return value[0] == "input" or all(map(recorded, value[1:]))
        return value == "batch" or isinstance(value, (int, Dim))

    layout = x.physical_layout
    if layout is None or len(layout) != n + len(x.dims) or layout[n:] != x.dims:
        return None
    return layout[:n] if all(map(recorded, layout[:n])) else None


def _lead_source(t):
    """Trace a trailing-feature map to the tensor supplying its leading axes."""
    from . import of
    while (op := t.producer) is not None and len(op.inputs) == 1:
        defn = term_for(of(op), op)
        if defn is None:
            break
        nodes = term.walk(defn.out)
        inputs = [n for n in nodes if isinstance(n, term.Input)]
        if len(inputs) != 1:
            break
        before, after = inputs[0].labels, defn.out.labels
        lead = before[:len(before) - len(op.inputs[0].dims)]
        if not lead or any(l.sort == term.FEATURE for l in lead) or lead != after[:len(after) - len(t.dims)]:
            break
        if any(isinstance(n, term.Move) and isinstance(n.ix, term.Cat) for n in nodes):
            break
        t = op.inputs[0]
    return t


def _broadcast(inputs, lead, args):
    """Unrelated operands can have singleton leading axes, each copied to the common length."""
    extents = {_exact_lead(x, len(lead)) for x in inputs}
    if None not in extents and len(extents) == 1:
        return args
    if len(inputs) < 2 or len({_lead_source(x) for x in inputs}) == 1:
        return args
    parts = [tuple(term.Label(f"{lab.name}:part{i}", lab.sort) for lab in lead) for i in range(len(inputs))]
    for i, source in enumerate(parts):
        value = term.Input((*source, *args[i].labels[len(lead):]), i)
        for j, lab in enumerate(lead):
            size = ("broadcast", *(part[j] for part in parts))
            labels = (*lead[:j + 1], *value.labels[j + 1:])
            value = term.move(labels, term.Mod(source[j], lab, extent=size), value)
        args[i] = value
    return args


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
    carries_copies = True                   # the parts' slices along each kept axis are joined alike
    joins_operands = True

    def first_step_profile(self, op):
        return MAPS     # `Stat.profile`: each part its coordinates

    def copy_flow(self, op, copies, shared):
        keep = super().copy_flow(op, copies, shared)
        if (j := op.attrs.get("joined")) is not None and len(set(op.inputs)) == 1:
            if j in copies[0] or op.inputs[0].dims[j].extent == 1:
                return keep | {j}
        return keep

    rule_set = rulelang.RuleSet(
        "concat", forward=FORWARD,
        delta=Each(If(Absent(Item("change")), NOTHING, _share("change"))),      # no change adds nothing, and must not read the total (it can raise)
        backward=Each(If(TRAINING,
                         MaxOf(Cat(SLICE, Sub(Sum(SLICE, Item("input")), MaxOf(FORWARD)))), SLICE)))
    claims = rule_set.claims()
    assumes = (INPUT_PROPORTIONAL_UPDATE,)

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
            axis = _joined_axis(op, _rank(op.inputs[0]))
            if axis == 1:
                return IndexMap(tuple(Map(("part", i), passes=True) for i in range(n)), None)
            return IndexMap((Map(keys="part", passes=True, row_use="partition" if axis == 2 else ""),) * n, None)
        placed = _placed(self, op)
        if placed is None:
            return IndexMap((Map(unsure=True),) * n)      # where each part sits is not known: no read is certain
        return IndexMap(tuple(Map(features=(relation,), passes=True) for relation in placed), uniform=True,
                        origins=tuple(range(n)))

    def output_layout(self, op):
        # the parts' layouts agree off the joined axis (the executor's, `run`), whose extent is their sum
        if op.attrs["along"] != "positions":
            return None
        layouts = [x.physical_layout for x in op.inputs]
        if any(layout is None for layout in layouts):
            return None
        lead, axis = len(layouts[0]) - len(op.output.dims), _joined_axis(op, len(layouts[0]))
        if axis >= lead or any(len(layout) != len(layouts[0]) or layout[lead:] != op.output.dims for layout in layouts):
            return None
        rest = [layout[:axis] + layout[axis + 1:] for layout in layouts]
        if any(r != rest[0] for r in rest):
            return None
        return (*layouts[0][:axis], ("add", *(layout[axis] for layout in layouts)), *layouts[0][axis + 1:])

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
        # every part reads its slice of g (`SLICE`); the training backward's feature-slice term (`backward`) adds the
        # proportional update, which an init reading or a positions concat has not
        if op.attrs["along"] != "features" or (assumptions is not None
                                               and assumptions.gradient_scale != GradientScale.TRAINING):
            return (REPRESENTATIVE_SELECTION,)
        return (REPRESENTATIVE_SELECTION, *self.assumes)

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
        return join_scaled(laws, [t.size + scales[t.name] * 2 for t in op.inputs])

    def capture_inputs(self, op, laws, scales):
        return leading_indices([t.size + scales[t.name] * 2 for t in op.inputs])

    def pair_inputs(self, op):
        return tuple(range(len(op.inputs))) if op.attrs.get("along") == "positions" else ()

    def convex_read(self, op, t, weights):
        if not weights and op.attrs["along"] == "positions" and op.attrs.get("physical_axis", 2) == 2:
            return ConvexRead(weights=False)
        return None

    def visible_keys(self, op):
        """Along positions, parts restricted to fewer keys alike (`Primitive.visible_keys`) show a query the sum of
        their visible keys (an unrestricted part joined with masked logits: its contractions', `base.contracted_pairs`)
        and a key its own part's queries: the largest part's counts to leading order, rows empty as `union_restrictions`
        joins them; zero weights joined with an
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
                return union_restrictions(restricted + [KeyRestriction(pairs, MASKED) for pairs in plain], hidden,
                                          _joined_axis(op, _rank(op.output)) == 2)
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

    def constants(self, op, step):
        import torch
        # the term does not interpret a part laid out over two physical axes (two unplaced position labels)
        index, inserted = copies(lambda xs: step.run(xs, None), step.shapes)
        kinds = [step.kind_of(i) for i in range(len(step.shapes))]
        return Known(gather_constants(index, inserted, step.constants),
                     gather_constants(index, torch.full(inserted.shape, FINITE), kinds))

    def defn(self, op):
        def execute(xs, w, ctx):
            import torch
            if op.attrs.get("along") == "positions":
                return torch.cat(xs, dim=_joined_axis(op, xs[0].dim()))
            lead = xs[0].dim() - len(op.inputs[0].dims)
            rows = torch.broadcast_shapes(*(x.shape[:lead] for x in xs))      # a part copied along positions
            xs = [x.expand(*rows, *x.shape[lead:]) for x in xs]
            return torch.cat(xs, dim=lead + attr_axes(self, op, None, "axis")[0])

        rank = _rank(op.inputs[0])
        features = tuple(term.Label(f"feature{k}", term.FEATURE, dim) for k, dim in enumerate(op.output.dims))
        n = rank - len(features)
        pairwise = n == 3 and pairwise_contractions(op.inputs[0])
        lead = (term.B, *(term.Label(f"p{k}", term.KEY if k == 2 and pairwise else term.POSITION)
                          for k in range(1, n)))
        if op.attrs["along"] == "positions":
            layout = term.placement(op.inputs[0])
            j = _joined_axis(op, rank)
            if layout is not None:
                labels = (movement.axes(layout[:n], pairwise) + features if layout[n:] == op.output.dims
                          else movement.axes(layout, pairwise))
            else:
                labels = lead + features
            j %= len(labels)
            joined = labels[j]
            parts = tuple(term.Label(f"part{i}", joined.sort) for i in range(len(op.inputs)))
        else:
            k = op.attrs["joined"]
            j = n + k
            joined = term.feature(op.attrs["axis"], ":joined", attr=("axis", 0))
            labels = (*lead, *features[:k], joined, *features[k + 1:])
            parts = tuple(term.feature(x.dims[k], f":part{i}") for i, x in enumerate(op.inputs))
        args = [term.Input((*labels[:j], part, *labels[j + 1:]), i) for i, part in enumerate(parts)]
        if op.attrs["along"] == "features":
            args = _broadcast(op.inputs, lead, args)
        out = term.move(labels, term.Cat(joined, parts), *args)
        return term.Defn(out, execute)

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
