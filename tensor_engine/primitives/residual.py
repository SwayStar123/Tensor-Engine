"""residual: ``stream + factor * branch``, repeated in every block of the stream that is its input 0.

With ``normalized=True`` (nGPT) it is ``Norm(stream + factor * a * (branch - stream))`` with a learned per-channel
step ``a`` (its parameter, "eigen learning rate"), for a stream kept at unit RMS. Kept as a variant of the residual
rather than norm o lerp: the per-block renormalisation removes the residual's depth bound at init, and the
stream / block structure would need a stream norm op.
"""
from __future__ import annotations

from .. import provenance, rules
from ..assumptions import NORM_EPS_DOMINANCE, Coherence, Stated
from ..claims import (ADD_BACKWARD, GAIN_PARAM_GRADIENT, NORMALIZED_RESIDUAL_BACKWARD, NORMALIZED_RESIDUAL_FORWARD,
                      RESIDUAL_BACKWARD, RESIDUAL_DEPTH_BOUND, RESIDUAL_FORWARD)
from ..exponents import ONE, Mono, mono_max
from ..graph import Graph, Op, Tensor
from .base import POSITION, Primitive, mix, passes


def _tied(op, a) -> bool:
    """Whether the op's block has the same weights at every layer (`Assumptions.depth_tied`)."""
    return a.depth_tied is not None and op.output.name in a.depth_tied


def _normalized(op) -> bool:
    return bool(op.attrs.get("normalized"))


class Residual(Primitive):
    kind = "residual"
    equivariant = True
    constant_param = True                   # starts at ones
    stream_role = "update"

    claims = ("RESIDUAL_FORWARD", "RESIDUAL_DEPTH_BOUND", "RESIDUAL_BACKWARD", "NORMALIZED_RESIDUAL_FORWARD",
              "NORMALIZED_RESIDUAL_BACKWARD", "ADD_BACKWARD", "GAIN_PARAM_GRADIENT")

    builders = ("residual",)

    def copy_backward(self, op, xs, g, p, factor, a, sym):
        """An ordinary residual has a constant linear VJP; normalized residuals need their own Jacobian rule."""
        if _normalized(op):
            return super().copy_backward(op, xs, g, p, factor, a, sym)
        grads = self.backward(op, xs, g, p, factor, a)
        centered = [{} for _ in op.inputs]
        for axis in sym.out_axes:
            part = sym.centered.get(axis)
            passed = None if part is None else self.backward(op, xs, part, p, factor, a)
            for i in range(len(op.inputs)):
                if axis in sym.axes[i]:
                    centered[i][axis] = None if passed is None else passed[i]
        for i in range(len(op.inputs)):
            for axis in sym.axes[i] - sym.out_axes:
                centered[i][axis] = grads[i]
        return grads, centered

    @staticmethod
    def residual(graph: Graph, stream: Tensor, branch: Tensor, name: str, scale: Mono | None = None,
                 free_axes: tuple[str, ...] | None = None, normalized: str | None = None,
                 dilution: Mono | None = None) -> Tensor:
        """``stream + scale * branch``, repeated in every block. ``scale=None`` lets the engine derive it.

        ``normalized=<param name>``: the nGPT update ``Norm(stream + a * (branch - stream))`` with a
        learned per-channel step ``a`` ("eigen learning rate"; shared if the name is reused), for a
        stream kept at unit RMS. The engine derives a's scale like a residual multiplier; ``scale``
        is then an extra fixed factor.
        ``dilution``: K, where K^-1/2 is the relative size of the direction the blocks' updates share
        (default: the graph's ``depth_dilution``).
        """
        from . import of
        graph._same(stream, branch)
        start = graph.stream_of(stream)
        param = None
        if normalized is not None:
            param = graph.params.get(normalized) or graph._param(normalized, stream.dims)
            scale = ONE if scale is None else scale
        return graph._op(Residual.kind, (stream, branch), stream.dims, name, param=param, factor=scale,
                         free_axes=free_axes, stream=start.name, depth=of(start.producer).stream_depth(start.producer),
                         dilution=graph.depth_dilution if dilution is None else dilution,
                         normalized=normalized is not None)

    def stated(self, op: Op, assumptions=None) -> tuple[Stated, ...]:
        # the renormalisation divides by sqrt(ms + eps)
        return self.assumes + ((NORM_EPS_DOMINANCE,) if _normalized(op) else ())

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        if _normalized(op):
            return NORMALIZED_RESIDUAL_FORWARD.exponent()     # renormalised to unit RMS after every block
        # At init the L branches are independent, so they add like a random sum (CLT: claims.RESIDUAL_FORWARD).
        # The stream at a typical layer must not be dominated by them.
        stream, branch = xs
        kept, _ = RESIDUAL_FORWARD.exponent(stream=stream, factor=ctx.factor(op), depth=op.attrs["depth"],
                                            branch=branch)
        # claims.RESIDUAL_DEPTH_BOUND: the stream stays bounded over depth iff factor + depth/2 + branch - stream <= 0
        if _tied(op, ctx.assumptions):
            # the layers share their weights and read near-identical inputs: the L branch outputs are the same vector, a
            # coherent sum (L), not the random one (sqrt L) the claim reads
            gaps = [ctx.factor(op) + gain + branch - stream
                    for gain in rules.sum_gains(op.attrs["depth"], Coherence.ALIGNED, op.attrs.get("dilution", ONE))]
        else:
            gaps = RESIDUAL_DEPTH_BOUND.exponent(stream=stream, factor=ctx.factor(op), depth=op.attrs["depth"],
                                                 branch=branch)
        for gap in gaps:
            ctx.require_le(gap, ONE,
                           f"branches of {op.output.name} summed over depth stay within the stream's scale at init")
        return [kept]

    def delta(self, op, xs, dxs, p, ctx):
        # Summed over the L blocks: updates of different blocks share a direction (backward signals are correlated
        # across layers), diluted (the op's ``dilution``); stream changes pushed through each block's independent
        # random Jacobian add like a random sum (CLT) by default (``prop_depth_alignment``: an assumption; the worst case,
        # true for any trained stack, is aligned: claims.RESIDUAL_DEPTH_SUMS).
        # A normalised residual (nGPT) divides by the stream's unit scale, so the same terms are its relative change;
        # its learned step a adds its own update times (branch - stream).
        a = ctx.assumptions
        mu = p.mu if p else None
        stream_change, branch_change = dxs
        tied = _tied(op, a)         # the layers' Jacobians coincide: what they rotate and propagate adds coherently
        how = rules.depth_coherence(ctx.channel, a, {
            rules.Channel.LOCAL: Coherence.ALIGNED if tied else a.local_depth_alignment,
            rules.Channel.PROP: Coherence.ALIGNED if tied else rules.prop_depth_alignment(a)})
        over_depth = rules.sum_gains(op.attrs["depth"], how, op.attrs.get("dilution", ONE))
        k = _branch_factor(op, p, ctx.factor(op))
        own = [] if mu is None else [rules._sum(mu, gain, x) for gain in over_depth for x in xs]
        return rules._keep(stream_change, *(rules._sum(k, gain, branch_change) for gain in over_depth), *own)

    def backward(self, op, xs, g, p, factor, a):
        claim = NORMALIZED_RESIDUAL_BACKWARD if _normalized(op) else RESIDUAL_BACKWARD
        return [*ADD_BACKWARD.exponent(g=g), *claim.exponent(g=g, factor=_branch_factor(op, p, factor))]

    def param_activation(self, op, xs, a, factor=ONE):          # the learned step of a normalised residual
        return rules._pick(GAIN_PARAM_GRADIENT.exponent(copies=rules._broadcast(op), x=xs[0].max(xs[1]), mean=ONE,
                                                        noise=ONE), a)

    def carried(self, op):
        return op.inputs

    def param_is_multiplier(self, op):
        return op.param is not None         # a normalised residual's step is the branch multiplier

    def own_through(self, op, ins, fwd, scales, ctx):
        stream, branch = ins
        return mono_max([v for v in (stream, None if branch is None else branch + ctx.factor(op)) if v is not None])

    # ----- structural zeros: s + f b, or Norm(s + a (b - s)) -------------------------------------------------------
    def invariance(self, op, out, copies):
        shift = () if _normalized(op) else {POSITION}        # s + f (b + c) = s + f b + f c
        return [passes(out, shift)] * 2 + [passes(out)] * (op.param is not None)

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

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..step_constants import StepRule, mix_uses, scaled, sum_kurtosis
        if _normalized(op):
            raise NotImplementedError(f"first-step coefficients of {op.output.name}: a normalised residual")
        a = sc.ctx.factor(op)
        energies = [xs[0].rms ** 2, (a * xs[1].rms) ** 2]
        uses = mix_uses(sc, list(zip(xs, energies))) if sum(energies) > 0 else None
        return StepRule(lambda g: (g, scaled(g, abs(a))), kurt=sum_kurtosis(xs[0], scaled(xs[1], a)), uses=uses)                  # claims.RESIDUAL_BACKWARD: the branch gets factor * dy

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


def _branch_factor(op, p, factor):
    """Multiplier of a residual branch: the fixed / free factor, times the learned step of a normalised (nGPT)
    residual."""
    return factor + p.sigma if _normalized(op) else factor
