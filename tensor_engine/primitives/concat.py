"""Concatenate feature axes, or concatenate a recorded physical batch, position, or spatial axis."""
from __future__ import annotations

from fractions import Fraction
from typing import Literal, get_args

import numpy as np

from .. import lineage, provenance, rulelang
from ..assumptions import CONTRACTED_CONCAT_AXIS, INPUT_PROPORTIONAL_UPDATE, GradientScale
from ..capture import join_scaled, leading_indices
from ..errors import DerivationError, LimitRefusal
from ..exponents import leading
from ..graph import Dim, Graph, Op, Tensor
from ..lipschitz import OpBound, const, extent, feature_axes, largest, no_rule, trailing
from ..position_cov import PositionCov, combine
from ..rulelang import G, NOTHING, TRAINING, Absent, Cat, Each, If, Item, MaxOf, Sub, Sum, Var, claim, present
from .base import (HELD, MASKED, MOVES_COORDINATES, POSITION_WISE, SHIFTS, ZERO, Dependence, KeyRestriction,
                   PositionMap, Primitive, Sums, UnsupportedFirstStepError, attr_axes, contracted_pairs, equal, own_sum,
                   pairwise_contractions, passes, rescaled, union_restrictions, visible_keys, same_axes)
from .dependence import Gather
from .keymask import Visibility
from .softmax import noted_visibility


def _share(part: str):
    """A part's scale + (size - total) / 2 (claims.CONCAT_FORWARD: the size-weighted mean square), the total being the
    largest part's size."""
    return present("CONCAT_FORWARD", a=Item(part), size_a=Item("size"), total=Var("dominant_input_size"))


FORWARD = Each(_share("input"))
# Each input gets its slice of g (a gather, claims.RESHAPE_FORWARD): g's scale if g's entries are alike over the parts
# (at init: g = W^T delta with W random). The size-weighted identity ms(g) = sum size_i ms(g_i) / total fixes only the
# slices' weighted mean. In training a downstream grown weight adds a part of g proportional to the forward activation
# cat(xs), whose slice i has relative scale x_i - x_cat, if the consumer's update is proportional to its input (an upper
# bound where its columns are alike; `solve._concat_built` decides which, or states it).
SLICE = MaxOf(claim("RESHAPE_FORWARD", x=G))


Along = Literal["features", "positions"]
ALONG = get_args(Along)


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
    carries_copies = True                   # the parts' slices along each kept axis are joined alike
    affine = True
    joins_operands = True
    first_step_excluded = (
        "feature axis: needs size-weighted forward marginal statistics and sliced backward statistics; "
        "position axis with several parts carrying signal: needs the joint cross-part-use law and the changed position count"
    )

    def axis_links(self, op):
        if op.attrs["along"] == "positions":
            return same_axes(op, list(range(len(op.inputs))))
        dims = op.output.dims                             # every part has the output's dims but the joined axis
        joined = next(k for k in range(len(dims)) if any(t.dims[k] != dims[k] for t in op.inputs))
        return [[("out", joined), ("attr", "axis", 0)]] + [
            [("out", k), *(("in", i, k) for i in range(len(op.inputs)))] for k in range(len(dims)) if k != joined]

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

    def position_map(self, op):
        # a positions concat places each part's positions after the previous part's
        return POSITION_WISE if op.attrs["along"] == "features" else PositionMap(gathers=True, changes=True)

    def output_layout(self, op):
        # the parts' layouts agree off the joined axis (the executor's, `run`), whose extent is their sum
        if op.attrs["along"] != "positions":
            return None
        layouts = [x.physical_layout for x in op.inputs]
        if any(layout is None for layout in layouts):
            return None
        lead = len(layouts[0]) - len(op.output.dims)
        axis = op.attrs.get("physical_axis", {2: 1, 3: 2}.get(lead))
        if (axis is None or any(len(layout) != len(layouts[0]) or layout[lead:] != op.output.dims
                                for layout in layouts)):
            return None
        rest = [layout[:axis] + layout[axis + 1:] for layout in layouts]
        if any(r != rest[0] for r in rest):
            return None
        return (*layouts[0][:axis], ("add", *(layout[axis] for layout in layouts)), *layouts[0][axis + 1:])

    @staticmethod
    def concat(graph: Graph, xs: list[Tensor], dims: tuple[Dim, ...], name: str, along: Along = "features",
               physical_axis: int | None = None, source_extent=None) -> Tensor:
        """Concatenate features or a recorded physical axis; its mean square is the parts' size-weighted one."""
        if along not in ALONG:
            raise ValueError(f"unknown concat axis {along!r}")
        if along == "positions":
            if any(x.dims != dims for x in xs):
                raise ValueError(f"concat along positions of {name}: every part must have dims {dims}")
            attrs = {"along": along}
            if physical_axis is not None:
                attrs["physical_axis"] = physical_axis
            if source_extent is not None:
                attrs["source_extent"] = source_extent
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
        return graph._op(Concat.kind, tuple(xs), dims, name, along="features", axis=axis)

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
        return join_scaled(laws, [t.size + scales[t.name] * 2 for t in op.inputs])

    def capture_inputs(self, op, laws, scales):
        return leading_indices([t.size + scales[t.name] * 2 for t in op.inputs])

    def pair_inputs(self, op):
        return tuple(range(len(op.inputs))) if op.attrs.get("along") == "positions" else ()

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
        if op.attrs.get("along") == "positions":
            if "physical_axis" in op.attrs:
                return torch.cat(xs, dim=op.attrs["physical_axis"])
            # an activation is (batch, positions, *dims), a pairwise tensor (batch, queries, keys, *dims): its keys
            return torch.cat(xs, dim=2 if _pairwise(op, xs[0]) else 1)
        lead = xs[0].dim() - len(op.inputs[0].dims)
        return torch.cat(xs, dim=lead + attr_axes(self, op, None, "axis")[0])

    def predict(self, op, xs, ctx):
        # key restrictions of pairwise parts join (`keymask.Visibility.join`), for the softmax over the whole
        notes = [noted_visibility(x, ctx) for x in op.inputs]
        if notes and None not in notes:
            ctx.notes[op.output] = Visibility.join(notes)
        if op.attrs["along"] == "features":         # the mean over the joined features: each part by its size
            sizes = [ctx.numel(t.dims) for t in op.inputs]
            return combine([(n / sum(sizes), x) for n, x in zip(sizes, xs)])
        pairwise = [bool(pairwise_contractions(t)) for t in op.inputs]
        if any(pairwise):           # (query, key) parts joined along the keys: each part by its key count
            if not all(pairwise):
                raise DerivationError(f"{op.output.name}: pairwise parts joined with activations along positions")
            keys = [note.keys(xs[0].positions) if note is not None else
                    ctx.position_count(pairwise_contractions(t)[0].attrs.get("position_count"))
                    for t, note in zip(op.inputs, notes)]
            return combine([(n / sum(keys), x) for n, x in zip(keys, xs)])
        # activations joined along the positions: parts that covary across each other (both with energy, their
        # product not odd under a flip) need a covariance their own covariances do not hold
        live = [t.name for t, x in zip(op.inputs, xs) if np.any(x.power)]
        if len(live) > 1 and (ctx.uncorrelated is None
                              or any(not ctx.uncorrelated(a, b) for i, a in enumerate(live) for b in live[i + 1:])):
            raise DerivationError(f"{op.output.name}: a position concat of parts that covary across each other")
        part = np.repeat(np.arange(len(xs)), [x.positions for x in xs])
        groups = np.concatenate([x.groups for x in xs])
        matrix = np.zeros((len(part), len(part)))
        for i, x in enumerate(xs):
            matrix[np.ix_(part == i, part == i)] = x.matrix()
        return PositionCov.from_matrix(matrix, np.stack([part, groups], axis=1))

    def first_step(self, op, xs, y, sc):
        if op.attrs.get("along") != "positions":
            return super().first_step(op, xs, y, sc)
        if sum(bool(pairwise_contractions(t)) and x.rms > 0 for t, x in zip(op.inputs, xs)) > 1:
            raise UnsupportedFirstStepError(self.kind, op, "score blocks joined along the keys need their joint law: "
                                                           "their uses share every query")
        from ..step_constants import StepRule, restrict_gradient
        from ..use_kernels import Uses
        extents = [x.positions for x in xs]
        if any(n is None for n in extents):
            raise UnsupportedFirstStepError(self.kind, op, "position concat needs every input's position extent")
        total = sum(extents)
        energy = [n * x.rms ** 2 for n, x in zip(extents, xs)]
        mean = sum(energy) / total
        # the parts' blocks at their energies; across parts nothing (`predict` refuses parts that covary)
        within = np.zeros((total, total))
        across = np.zeros_like(within)
        offset = 0
        for x, n, e in zip(xs, extents, energy):
            if e > 1e-12:
                u = sc.uses_of(x)
                within[offset:offset + n, offset:offset + n] = x.rms ** 2 / mean * u.within
                across[offset:offset + n, offset:offset + n] = x.rms ** 2 / mean * u.across_matrix
            offset += n
        uses = Uses(within, across)

        def backward(g):
            starts = np.cumsum([0, *extents[:-1]])
            return tuple(restrict_gradient(sc, g, lambda m, s=int(start), n=n: m[s:s + n, s:s + n], n)
                         for start, n in zip(starts, extents))
        return StepRule(backward, uses=uses, positions=total, rms=mean ** 0.5)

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


def _pairwise(op, x) -> bool:
    """Whether an executed tensor is pairwise (batch, queries, keys, *dims) rather than (batch, positions, *dims)."""
    return x.dim() == 3 + len(op.output.dims)
