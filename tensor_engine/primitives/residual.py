"""residual: ``stream + factor * branch``, repeated in every block of the stream that is its input 0.

With ``normalized=True`` (nGPT) it is ``Norm(stream + factor * a * (branch - stream))`` with a learned per-channel
step ``a`` (its parameter, "eigen learning rate"), for a stream kept at unit RMS. Kept as a variant of the residual
rather than norm o lerp: the per-block renormalisation removes the residual's depth bound at init, and the
stream / block structure would need a stream norm op.
"""
from __future__ import annotations

from .. import provenance
from ..exponents import mono_max
from .base import Primitive, mix


def _normalized(op) -> bool:
    return bool(op.attrs.get("normalized"))


class Residual(Primitive):
    kind = "residual"
    stream_role = "update"

    def carried(self, op):
        return op.inputs

    def param_is_multiplier(self, op):
        return op.param is not None         # a normalised residual's step is the branch multiplier

    def own_through(self, op, ins, fwd, scales, ctx):
        stream, branch = ins
        return mono_max([v for v in (stream, None if branch is None else branch + ctx.factor(op)) if v is not None])

    # ----- structural zeros: s + f b, or Norm(s + a (b - s)) -------------------------------------------------------
    def forward_zero(self, op, z, pz):
        if _normalized(op):
            return z[0] and (z[1] or pz)
        return z[0] and z[1]

    def backward_zero(self, op, z, pz):
        if _normalized(op):                 # d b = a J^T g, d a = J^T g (b - s)
            return [False, bool(pz)], z[0] and z[1]
        return [False, False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        if _normalized(op):
            return d[0] or (dp and not (z1[0] and z1[1])) or (not pz0 and d[1])
        return any(d)

    def init_parity(self, op, xs, sweep):
        y = provenance.par_merge(xs[0], xs[1])
        return provenance.par_merge(y, xs[0]) if _normalized(op) else y

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        if _normalized(op):
            return torch_ops.normalized_residual(xs[0], xs[1], w, ctx.factor(op), n_over=len(op.output.dims))
        return torch_ops.residual(xs[0], xs[1], ctx.factor(op))

    def predict(self, op, xs, ctx):
        out = mix(xs[0], (ctx.factor(op) * xs[1][0], xs[1][1]))
        return (1.0, out[1]) if _normalized(op) else out

    def init(self, op, shape, scale, ctx):
        """A normalised residual's step (nGPT's alpha, its only parameter). Its base value is a convention for the
        base constant, not derived: at the base shape the steps of all the residual ops along the stream sum to
        ~1, as for nGPT's alpha ~ 1/n_layers."""
        import torch
        base = ctx.base_std.get(op.param.name, 1 / ctx.base_residuals(op))
        return torch.ones(shape) * base * scale

    def limit(self, op, model, xs, layer, name):
        """x + f branch, or nGPT's h = x + f step (branch - x) renormalised as the executor does (its
        `normalized_residual` with a zero step leaves h unchanged before renormalising)."""
        from ..tp.series import Scalar
        x, branch = xs
        f = model.factor(op)
        tape = model.tape
        if not _normalized(op):
            return tape.add(x, tape.scale(branch, f), name)
        import torch

        from .. import torch_ops
        axes = model.act_axes(op.output.dims)
        diff = tape.add(branch, tape.scale(x, Scalar(-1.0)))
        moved = tape.scale(tape.bilinear(torch_ops.gain, diff, model.param(op, layer), axes), f)
        h = tape.add(x, moved)
        zero, n_over = torch.zeros((), dtype=model.dtype), len(op.output.dims)
        return model.smooth(lambda a: torch_ops.normalized_residual(a, a, zero, n_over=n_over), op, h, axes, name)
