"""norm: RMSNorm / unit-L2 norm over ``over`` (``norm_kind``), optionally times a learned gain."""
from __future__ import annotations

import math
from fractions import Fraction

from .base import Primitive


class Norm(Primitive):
    kind = "norm"

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0] - fwd[op.inputs[0]] + fwd[op.output]          # divides by its input's scale

    # ----- structural zeros: eps > 0, so a zero input gives a zero output and a finite Jacobian -------------------
    def forward_zero(self, op, z, pz):
        return z[0] or bool(pz)

    def backward_zero(self, op, z, pz):
        return [bool(pz)], (z[0] if op.param is not None else None)   # dx: the gain times a Jacobian nonzero at 0

    def changes(self, op, d, z0, z1, dp, pz0):
        if op.param is None:                # a fixed map of its input
            return d[0]
        return (dp and not z1[0]) or (not pz0 and d[0])

    def eps_dominated(self, op, z):
        return z[0]

    def init_parity(self, op, xs, sweep):
        return xs[0]                        # x / rms(x) is odd; gains are deterministic

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        _feature_statistics(op)
        return torch_ops.norm(xs[0], len(op.attrs["over"]), w, kind=op.attrs.get("norm_kind", "rms"))

    def predict(self, op, xs, ctx):
        _feature_statistics(op)
        return (ctx.init_scale(op) if op.param is not None else 1.0), xs[0][1]

    def init(self, op, shape, scale, ctx):
        import torch
        return torch.ones(shape) * scale        # gains start at their scale

    def limit(self, op, model, xs, layer, name):
        """The normalisation (the executor's, without its gain), then the gain as a product. An L2 norm over growing
        dims divides by a sum over them: true sum = r^power x coef x the particles' sum."""
        axes = model.act_axes(op.output.dims)

        def normalise(a):
            return self.run(op, [a], None, model.ctx)
        grows = [d for d in op.attrs["over"] if model.layout.grows(d)]
        if op.attrs.get("norm_kind", "rms") == "l2" and grows:
            coef, power = model.layout.sum_factor(grows)
            out = model.smooth(lambda a: normalise(a) / math.sqrt(coef), op, xs[0], axes, name,
                               shift=Fraction(-power, 2))
        else:
            out = model.smooth(normalise, op, xs[0], axes, name)
        if op.param is not None:
            from .. import torch_ops
            out = model.tape.bilinear(torch_ops.gain, out, model.param(op, layer), axes, name=name)
        return out


def _feature_statistics(op) -> None:
    """The executor normalises each position over features; a norm with other statistics (BatchNorm's batch x
    positions, `Graph.norm(stats=...)`) is not executed rather than run as the wrong normalisation."""
    if op.attrs.get("stats", "features") != "features":
        raise NotImplementedError(f"norm {op.output.name} with {op.attrs['stats']} statistics")
