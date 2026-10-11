"""concat: concatenate tensors along features, or along the implicit positions (``along="positions"``). Executed
along positions only: an activation's positions, or a pairwise (query, key) tensor's keys (e.g. attention scores over
two key sets, softmax-normalised jointly)."""
from __future__ import annotations

import math

from .. import provenance, rules
from ..assumptions import GradientScale
from ..claims import CONCAT_FORWARD, RESHAPE_FORWARD
from ..exponents import Mono, mono_max
from ..graph import Dim, Graph, Tensor
from .base import Primitive, visible_keys


class Concat(Primitive):
    kind = "concat"

    claims = ("CONCAT_FORWARD", "RESHAPE_FORWARD")

    builders = ("concat",)

    @staticmethod
    def concat(graph: Graph, xs: list[Tensor], dims: tuple[Dim, ...], name: str, along: str = "features") -> Tensor:
        """Concatenate tensors along features (e.g. the two halves in rotary embeddings), or with
        ``along="positions"`` along the implicit positions (e.g. a CLS token before the patches): every part
        then has the output's dims, and a fixed fraction of the positions comes from each. Either way the
        output's scale is the max of the parts' and each part's gradient is its slice of the output's."""
        if along not in ("features", "positions"):
            raise ValueError(f"unknown concat axis {along!r}")
        if along == "positions":
            if any(x.dims != dims for x in xs):
                raise ValueError(f"concat along positions of {name}: every part must have dims {dims}")
            return graph._op(Concat.kind, tuple(xs), dims, name, along=along)
        return graph._op(Concat.kind, tuple(xs), dims, name)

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

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from dataclasses import replace

        from ..step_constants import StepRule
        if op.attrs.get("along") != "positions":
            # A feature concat is a regrouping: its slices have their original entry laws and position count.
            return StepRule(lambda g: tuple(g for _ in xs), inherit=True)
        counts = [sc.seq_len if x.positions is None else x.positions for x in xs]
        total = sum(counts)
        if total <= 0:
            raise ValueError(f"concat {op.output.name} has no positions")

        def backward(g):
            # The derivative is a slice (RESHAPE_FORWARD); record the slice's own number of uses.
            return tuple(replace(g, positions=n) for n in counts)

        weights = [n / total for n in counts]
        rms = math.sqrt(sum(w * x.rms ** 2 for w, x in zip(weights, xs)))
        abs_mean = sum(w * x.abs for w, x in zip(weights, xs))
        fourth = sum(w * x.kurt * x.rms ** 4 for w, x in zip(weights, xs))
        kurt = fourth / rms ** 4 if rms else 3.0
        return StepRule(backward, abs_mean=abs_mean, kurt=kurt, positions=total, rms=rms)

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
    """Leading order of a concatenation's size, sum_i N^size_i: the largest part's size. Every axis grows, so that
    is the componentwise max; it must be one of the parts' sizes (parts growing along different axes have no
    single leading part, and their sum is not a power law)."""
    sizes = [x.size for x in op.inputs]
    largest = mono_max(sizes)
    if largest not in sizes:
        raise NotImplementedError(f"concat {op.output.name}: no part dominates the size ({sizes})")
    return largest
