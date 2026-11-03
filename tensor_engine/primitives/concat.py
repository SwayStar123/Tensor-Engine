"""Concatenate feature axes, or concatenate a recorded physical batch, position, or spatial axis."""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from .. import lineage, provenance, rules
from ..assumptions import INPUT_PROPORTIONAL_UPDATE, GradientScale
from ..capture import join_scaled, leading_indices
from ..claims import CONCAT_FORWARD, RESHAPE_FORWARD
from ..exponents import Mono, mono_max
from ..graph import Dim, Graph, Tensor
from ..lipschitz import OpBound, const, extent, feature_axes, largest, no_rule, trailing
from .base import (HELD, MASKED, MOVES_COORDINATES, SHIFTS, ZERO, Dependence, KeyRestriction, Primitive, Sums,
                   UnsupportedFirstStepError, equal, own_sum, passes, rescaled, union_restrictions, visible_keys)
from .dependence import Gather
from .keymask import Visibility
from .softmax import noted_visibility


class Concat(Gather, Primitive):
    kind = "concat"
    affine = True
    joins_operands = True
    first_step_excluded = (
        "feature axis: needs size-weighted forward marginal statistics and sliced backward statistics; "
        "position axis with several parts carrying signal: needs the joint cross-part-use law and the changed position count"
    )

    claims = ("CONCAT_FORWARD", "RESHAPE_FORWARD")
    assumes = (INPUT_PROPORTIONAL_UPDATE,)

    builders = ("concat",)

    sums = Sums.NONE  # joins operands

    @staticmethod
    def concat(graph: Graph, xs: list[Tensor], dims: tuple[Dim, ...], name: str, along: str = "features",
               physical_axis: int | None = None, source_extent=None) -> Tensor:
        """Concatenate features or a recorded physical axis; its mean square is the parts' size-weighted one."""
        if along not in ("features", "positions"):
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
            raise ValueError(f"concat {name}: cannot identify one feature axis from the symbolic dimensions")
        # the joined extent is the parts' sum, whose leading order the axis must carry
        axis, parts = dims[axes[0]], [x.dims[axes[0]].size for x in xs]
        if axis.size != (lead := leading(parts, name)):
            raise ValueError(f"concat {name}: {axis.name} scales as {axis.size}, but the sum of the parts' extents "
                             f"({', '.join(map(str, parts))}) as {lead}")
        return graph._op(Concat.kind, tuple(xs), dims, name, along="features", axis=axis)

    def stated(self, op, assumptions=None):
        # the training backward's feature-slice term (`backward`); an init reading or a positions concat has none
        if op.attrs["along"] != "features" or (assumptions is not None
                                               and assumptions.gradient_scale != GradientScale.TRAINING):
            return ()
        return self.assumes

    def local_along(self, op, dim, index):
        return dim != op.attrs.get("axis")          # the parts sit side by side along the concatenated axis only

    def invariance(self, op, out, copies):
        # along features a shift of one part, the same at every position, is one of the output; along positions not
        return [passes(out, () if op.attrs.get("along") == "positions" else SHIFTS)] * len(op.inputs)

    def capture_law(self, op, laws, scales):
        # a part's energy share is its size times its squared scale
        return join_scaled(laws, [t.size + scales[t.name] * 2 for t in op.inputs])

    def capture_inputs(self, op, laws, scales):
        return leading_indices([t.size + scales[t.name] * 2 for t in op.inputs])

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        return _scale(op, xs)

    def delta(self, op, xs, dxs, p, ctx):
        return _scale(op, dxs)

    def backward(self, op, xs, g, p, factor, a):
        # each input gets its slice of g (a gather, claims.RESHAPE_FORWARD): g's scale if g's entries are alike over
        # the parts (at init: g = W^T delta with W random). The size-weighted identity ms(g) = sum size_i ms(g_i) /
        # total fixes only the slices' weighted mean. In training a downstream grown weight adds a part of g
        # proportional to the forward activation cat(xs), whose slice i has relative scale x_i - x_cat
        # (claims.CONCAT_FORWARD), if the consumer's update is proportional to its input (stated).
        slices = [mono_max(RESHAPE_FORWARD.exponent(x=g)) for _ in op.inputs]
        if a.gradient_scale != GradientScale.TRAINING:
            return slices
        cat = mono_max(_scale(op, xs))
        return [s.max(s + x - cat) for s, x in zip(slices, xs)]

    def visible_keys(self, op):
        """Along positions, parts restricted to fewer keys alike (`Primitive.visible_keys`) show a query the sum of
        their visible keys: the largest part's count to leading order; zero weights joined with an unrestricted part
        show every key. Anything else joined with a restricted part: not derived."""
        parts = [visible_keys(x) for x in op.inputs]
        restricted = [r for r in parts if r is not None]
        along = op.attrs.get("along")
        if not restricted:
            return None
        hidden = restricted[0].hidden
        if along == "positions" and all(r.hidden == hidden for r in restricted):
            if len(restricted) == len(parts):
                return union_restrictions(restricted, hidden)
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
        dims = op.output.dims
        axes = [a for a, d in enumerate(dims) if d == op.attrs.get("axis")] if op.attrs["along"] == "features" else []
        extents = [t.dims[axes[0]].base_size for t in op.inputs] if len(axes) == 1 else [None]
        if None in extents:
            return super().lineage(op, ins, sweep)
        starts = np.cumsum([0, *extents]).tolist()
        return lineage.merged(lineage.placed(l, axes[0], (Fraction(s, starts[-1]), Fraction(s + n, starts[-1])))
                              for l, s, n in zip(ins, starts, extents))

    def validate_shape(self, op, ctx) -> None:
        if op.attrs.get("along") == "positions":
            return
        axis = op.output.dims.index(op.attrs["axis"])
        output_extent = ctx.size(op.output.dims[axis])
        input_extent = sum(ctx.size(x.dims[axis]) for x in op.inputs)
        if output_extent != input_extent:
            raise ValueError(
                f"concat {op.output.name}: output feature extent {output_extent} does not equal "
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
        return torch.cat(xs, dim=lead + op.output.dims.index(op.attrs["axis"]))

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
        if op.attrs.get("along") != "positions":
            return super().first_step(op, xs, y, sc)
        from ..step_constants import StepRule, restrict_gradient
        from ..use_kernels import Uses
        extents = [x.positions for x in xs]
        if any(n is None for n in extents):
            raise UnsupportedFirstStepError(self.kind, op, "position concat needs every input's position extent")
        total = sum(extents)
        energy = [n * x.rms ** 2 for n, x in zip(extents, xs)]
        if sum(e > 1e-12 for e in energy) > 1:
            raise UnsupportedFirstStepError(
                self.kind, op, "position axis needs the joint cross-part-use law and the changed position count")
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

    limit_masked = True

    def limit(self, op, model, xs, layer, name):
        """The parts placed side by side along the positions (or the keys of a pairwise tensor), a linear sum of the
        parts' series; their key masks are concatenated too (a part without a mask is fully visible)."""
        if op.attrs.get("along") != "positions":
            raise NotImplementedError(f"concat {op.output.name} along features is not executed")
        import torch
        pairwise = len(xs[0].shape) == 3 + len(op.output.dims)
        dim = 2 if pairwise else 1
        axes = (("B", "P", "K") if pairwise else ("B", "P")) + tuple(op.output.dims)
        out = model.tape.concat(xs, dim, axes, name)
        if any(x.mask is not None for x in xs):
            out.mask = torch.cat([torch.zeros(x.shape, dtype=torch.bool) if x.mask is None else x.mask for x in xs],
                                 dim)
        return out


def _scale(op, parts: list) -> list:
    """Scale of a concatenation (or of its change): the size-weighted mean square, ms = sum_i size_i ms_i / total
    (claims.CONCAT_FORWARD), so each part contributes scale_i + (size_i - total) / 2. A part without a change
    (None) contributes nothing."""
    return [term for part, x in zip(parts, op.inputs) if part is not None
            for term in rules._present(CONCAT_FORWARD, a=part, size_a=x.size, total=total(op))]


def _pairwise(op, x) -> bool:
    """Whether an executed tensor is pairwise (batch, queries, keys, *dims) rather than (batch, positions, *dims)."""
    return x.dim() == 3 + len(op.output.dims)


def total(op) -> Mono:
    """Leading order of a concatenation's size (`leading`)."""
    return leading([x.size for x in op.inputs], op.output.name)


def leading(sizes: list[Mono], name: str) -> Mono:
    """Leading order of sum_i N^size_i: the largest size on every ray, which must be one of them (sizes growing along
    different axes have no single leading one: their sum is an envelope, which one dim cannot carry)."""
    largest = mono_max(sizes)
    if largest not in sizes:
        raise ValueError(f"concat {name}: no part dominates the size ({', '.join(map(str, sizes))})")
    return largest
