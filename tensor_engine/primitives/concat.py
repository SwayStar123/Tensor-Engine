"""Concatenate feature axes, or concatenate a recorded physical batch, position, or spatial axis."""
from __future__ import annotations

from .. import provenance, rules
from ..assumptions import GradientScale
from ..capture import join_scaled
from ..claims import CONCAT_FORWARD, RESHAPE_FORWARD
from ..exponents import Mono, mono_max
from ..graph import Dim, Graph, Tensor
from .base import SHIFTS, Primitive, passes, visible_keys


class Concat(Primitive):
    kind = "concat"
    affine = True
    first_step_excluded = (
        "feature axis: needs size-weighted forward marginal statistics and sliced backward statistics; "
        "position axis: needs the joint cross-part-use law and the changed position count"
    )

    claims = ("CONCAT_FORWARD", "RESHAPE_FORWARD")

    builders = ("concat",)

    @staticmethod
    def concat(graph: Graph, xs: list[Tensor], dims: tuple[Dim, ...], name: str, along: str = "features",
               physical_axis: int | None = None, source_extent=None) -> Tensor:
        """Concatenate features or a recorded physical axis; the output scale is the maximum part scale."""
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
        return graph._op(Concat.kind, tuple(xs), dims, name)

    def invariance(self, op, out, copies):
        # along features a shift of one part, the same at every position, is one of the output; along positions not
        return [passes(out, () if op.attrs.get("along") == "positions" else SHIFTS)] * len(op.inputs)

    def capture_law(self, op, laws, scales):
        # a part's share of the energy: its size times its squared scale (an envelope scale stays unordered)
        return join_scaled(laws, [t.size + scales[t.name] * 2 if isinstance(scales[t.name], Mono) else scales[t.name]
                                  for t in op.inputs])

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
        # (claims.CONCAT_FORWARD).
        slices = [mono_max(RESHAPE_FORWARD.exponent(x=g)) for _ in op.inputs]
        if a.gradient_scale != GradientScale.TRAINING:
            return slices
        cat = mono_max(_scale(op, xs))
        return [s.max(s + x - cat) for s, x in zip(slices, xs)]

    def visible_keys(self, op):
        """Along positions, parts restricted to fewer keys (`Primitive.visible_keys`) show a query the sum of their
        visible keys: the largest part's count to leading order. None if some part says nothing about it."""
        if op.attrs.get("along") != "positions":
            return None
        parts = [visible_keys(x) for x in op.inputs]
        return None if any(k is None for k in parts) else mono_max(parts)

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return mono_max([v for v in ins if v is not None])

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
    def run(self, op, xs, w, ctx):
        import torch
        if op.attrs.get("along") == "positions":
            if "physical_axis" in op.attrs:
                return torch.cat(xs, dim=op.attrs["physical_axis"])
            # an activation is (batch, positions, *dims), a pairwise tensor (batch, queries, keys, *dims): its keys
            return torch.cat(xs, dim=2 if _pairwise(op, xs[0]) else 1)
        lead = xs[0].dim() - len(op.inputs[0].dims)
        candidates = [i for i, out_dim in enumerate(op.output.dims)
                      if ctx.size(out_dim) == sum(ctx.size(inp.dims[i]) for inp in op.inputs)]
        if len(candidates) != 1:
            raise ValueError(f"concat {op.output.name} cannot identify its feature axis")
        return torch.cat(xs, dim=lead + candidates[0])

    def predict(self, op, xs, ctx):
        # key restrictions of pairwise parts join (`keymask.Visibility.join`), for the softmax over the whole
        notes = [ctx.notes.get(x) for x in op.inputs]
        if notes and all(hasattr(n, "join") for n in notes):
            ctx.notes[op.output] = type(notes[0]).join(notes)
        # parts weighted alike (the executed position counts are not in the moments)
        power = sum(r * r for r, _ in xs) / len(xs)
        rho = sum(r * r * c for r, c in xs) / len(xs) / power if power > 0 else 0.0
        return power ** 0.5, rho

    def first_step(self, op, xs, y, sc):
        if op is None or op.attrs.get("along") != "positions":
            return super().first_step(op, xs, y, sc)
        from dataclasses import replace
        import numpy as np
        from ..step_constants import StepRule
        from ..use_kernels import Uses, mean_offdiagonal
        extents = [x.positions for x in xs]
        if any(n is None for n in extents):
            raise ValueError(f"{op.output.name}: position concat needs every input extent")
        total = sum(extents)
        energy = [n * x.rms ** 2 for n, x in zip(extents, xs)]
        if sum(e > 1e-12 for e in energy) > 1:
            raise NotImplementedError(
                f"concat {op.output.name}: position axis needs the joint cross-part-use law and the changed position count")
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

        def sliced(g, start, n):
            u = sc.uses_of(g)
            block = u.within[start:start + n, start:start + n]
            factor = float(np.diag(block).mean())
            if factor <= 1e-12:
                return replace(g, rms=0.0, uses=None, gram=None, loss_kernel=None, positions=n)
            part = Uses(block / factor, u.across_matrix[start:start + n, start:start + n] / factor)
            gram = None
            if g.gram is not None:
                gram_block = g.gram.within[start:start + n, start:start + n]
                gram_factor = float(np.diag(gram_block).mean())
                gram = Uses(gram_block / gram_factor,
                            g.gram.across_matrix[start:start + n, start:start + n] / gram_factor)
            loss_kernel = None
            if g.loss_kernel is not None:
                kernel_block = g.loss_kernel.within[start:start + n, start:start + n]
                loss_kernel = Uses(kernel_block / factor,
                                   g.loss_kernel.across_matrix[start:start + n, start:start + n] / factor)
            return replace(g, rms=g.rms * factor ** 0.5, rho=mean_offdiagonal(part.within),
                           rho_across=float(part.across_matrix.mean()), uses=part, gram=gram,
                           loss_kernel=loss_kernel, positions=n)

        def backward(g):
            starts = np.cumsum([0, *extents[:-1]])
            return tuple(sliced(g, int(start), n) for start, n in zip(starts, extents))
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
    """Leading order of a concatenation's size, sum_i N^size_i: the largest part's size on every ray. It must be one of
    the parts' sizes (parts growing along different axes have no single leading part: their sum is an envelope)."""
    sizes = [x.size for x in op.inputs]
    largest = mono_max(sizes)
    if largest not in sizes:
        raise NotImplementedError(f"concat {op.output.name}: no part dominates the size ({sizes})")
    return largest
