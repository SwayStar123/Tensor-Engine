"""residual: ``stream + factor * branch``, repeated in every block of the stream that is its input 0.

With ``normalized=True`` (nGPT) it is ``Norm(stream + factor * a * (branch - stream))`` with a learned per-channel
step ``a`` (its parameter, "eigen learning rate"), for a stream kept at unit RMS. Kept as a variant of the residual
rather than norm o lerp: the per-block renormalisation removes the residual's depth bound at init, and the
stream / block structure would need a stream norm op.
"""
from __future__ import annotations

from .. import provenance, rules
from ..assumptions import DEPTH_COHERENCE, NORMALIZED_STREAM_TRANSPORT, NORM_EPS_DOMINANCE, Coherence, Stated
from ..capture import factor_scale, join, join_scaled, leading_indices, renormalized
from ..claims import (ADD_BACKWARD, GAIN_PARAM_GRADIENT, NORMALIZED_RESIDUAL_BACKWARD, NORMALIZED_RESIDUAL_FORWARD,
                      RESIDUAL_BACKWARD, RESIDUAL_DEPTH_BOUND, RESIDUAL_FORWARD)
from ..exponents import ONE, Mono, mono_max
from ..graph import Graph, Op, Tensor
from ..lipschitz import OpBound, const, normaliser
from .base import (POSITION, Accumulation, Primitive, Sums, backward_sum, derived_factor, mix, passes,
                   stream_depth_sums, undeclared, weight_gradient)


UNCORRELATED_WRITES = Stated(
    "normalised-stream writes uncorrelated",
    "a normalised (nGPT) stream's writes b are uncorrelated with the stream x they are interpolated with (independent "
    "random branches at init), so renormalising (1 - c) x + c b restores the -c x shrink to first order and the stream "
    "forgets its past over 1/c^2 blocks (at most the depth); writes aligned with the stream forget over 1/c, so the "
    "declared length is then an upper bound")


def _normalized(op) -> bool:
    return bool(op.attrs.get("normalized"))


class Residual(Primitive):
    kind = "residual"
    sums = Sums.DECLARED
    layout_preserving = True
    equivariant = True
    constant_param = True                   # starts at ones
    stream_role = "update"

    claims = ("RESIDUAL_FORWARD", "RESIDUAL_DEPTH_BOUND", "RESIDUAL_BACKWARD", "NORMALIZED_RESIDUAL_FORWARD",
              "NORMALIZED_RESIDUAL_BACKWARD", "ADD_BACKWARD", "GAIN_PARAM_GRADIENT")

    builders = ("residual",)

    def sum_rule(self, op, d):
        """Over the depth (`stream_depth_sums`). A normalised stream h = (1 - c) x + c b (c = factor x step): with
        writes uncorrelated with the stream (`UNCORRELATED_WRITES`) the renormalisation undoes the -c x shrink to
        first order, so it forgets its past over M = min(depth, 1/c^2) blocks, each write c (b - x) adding to a stream
        x / (c max(x, b)) times its size (the carried gradient alike, under `NORMALIZED_STREAM_TRANSPORT`); its
        renormalisation sums squares over the features (aligned), its backward the radial projection
        (`backward_sum`), and the step's weight gradient its uses."""
        if not _normalized(op):
            return stream_depth_sums(op, d, op.inputs[1].name)
        depth, size = op.attrs["depth"], op.output.size
        x, branch = (d.trained(t.name) for t in op.inputs)
        inverse = -(derived_factor(op, d) + d.scales[op.param.name].trained)       # 1 / c
        forgets = inverse * 2
        memory = depth if depth.le(forgets) else forgets if forgets.le(depth) else None
        gain = inverse + x - mono_max([x, branch])
        if memory is None or not (ONE.le(inverse) and (memory / 2).le(gain) and gain.le(memory)):
            undeclared(self.kind, f"a normalised stream with interpolation weight {-inverse} over {depth} blocks, "
                                  f"its writes {gain} times smaller than it: no sum of comparable terms")
        stated = (UNCORRELATED_WRITES, NORMALIZED_STREAM_TRANSPORT)
        sums = (Accumulation("depth", memory, gain, stated),
                Accumulation("mean square", size, rules.aligned_gain(size, Coherence.ALIGNED)))
        if d.grad.get(op.output.name) is not None:
            sums += (Accumulation("depth gradient", memory, gain, stated), backward_sum("radial gradient", size, d))
        if op.param.trainable:
            sums += (weight_gradient(op, d, d.graph.positions),)
        return sums

    def local_along(self, op, dim, index):
        return not _normalized(op)              # nGPT's normalisation mixes the features

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """An ordinary residual has a constant linear VJP; normalized residuals need their own Jacobian rule."""
        if _normalized(op):
            return super().copy_backward(op, xs, g, p, factor, a, numeric_scales, sym)
        grads = rules.backward(op, xs, g, p, factor, a)
        centered = [{} for _ in op.inputs]
        for axis in sym.out_axes:
            part = sym.centered.get(axis)
            passed = None if part is None else rules.backward(op, xs, part, p, factor, a)
            for i in range(len(op.inputs)):
                if axis in sym.axes[i]:
                    centered[i][axis] = None if passed is None else passed[i]
        for i in range(len(op.inputs)):
            for axis in sym.axes[i] - sym.out_axes:
                centered[i][axis] = grads[i]
        return grads, centered

    @staticmethod
    def residual(graph: Graph, stream: Tensor, branch: Tensor, name: str, scale: Mono | None = None,
                 free_axes: tuple[str, ...] | None = None, normalized: str | None = None) -> Tensor:
        """``stream + scale * branch``, repeated in every block. ``scale=None`` lets the engine derive it.

        ``normalized=<param name>``: the nGPT update ``Norm(stream + a * (branch - stream))`` with a
        learned per-channel step ``a`` ("eigen learning rate"; shared if the name is reused), for a
        stream kept at unit RMS. The engine derives a's scale like a residual multiplier; ``scale``
        is then an extra fixed factor.
        """
        from . import of
        graph._same(stream, branch)
        start = graph.stream_of(stream)
        param = None
        if normalized is not None:
            param = graph.params.get(normalized) or graph._param(normalized, stream.dims)
            scale = ONE if scale is None else scale
        uses = graph._parameter_uses(stream, stream.dims, name=name) if param is not None else None
        imposed = {"imposed_scale_inputs": (1,)} if scale is not None and scale != ONE else {}
        return graph._op(Residual.kind, (stream, branch), stream.dims, name, param=param, factor=scale, uses=uses,
                         **imposed, free_axes=free_axes, stream=start.name, depth=of(start.producer).stream_depth(start.producer),
                         normalized=normalized is not None)

    def stated(self, op: Op, assumptions=None) -> tuple[Stated, ...]:
        depth = (DEPTH_COHERENCE,) if rules.sum_grows(op.attrs["depth"]) else ()
        return depth + ((NORM_EPS_DOMINANCE, NORMALIZED_STREAM_TRANSPORT) if _normalized(op) else ())

    def param_stated(self, op: Op) -> tuple[Stated, ...]:
        return (NORMALIZED_STREAM_TRANSPORT,) if _normalized(op) else ()

    def capture_law(self, op, laws, scales):
        if _normalized(op):
            difference = join(laws[1], laws[0])
            write = self.capture_write_scale(op, scales)
            before_norm = join_scaled([laws[0], difference], [scales[op.inputs[0].name], write])
            return renormalized(before_norm)
        exponents = [scales[op.inputs[0].name], scales[op.inputs[1].name] + factor_scale(scales, op)]
        return join_scaled(laws, exponents)

    def capture_write_scale(self, op, scales):
        if _normalized(op):
            params = getattr(scales, "params", None)
            if params is None or op.param.name not in params:
                raise ValueError(f"{op.output.name}: capture-law propagation needs the derived scale of {op.param.name}")
            difference = scales[op.inputs[0].name].max(scales[op.inputs[1].name])
            return difference + factor_scale(scales, op) + params[op.param.name]
        return scales[op.inputs[1].name] + factor_scale(scales, op)

    def capture_inputs(self, op, laws, scales):
        if _normalized(op):
            return (0, 1)
        exponents = [scales[op.inputs[0].name], scales[op.inputs[1].name] + factor_scale(scales, op)]
        return leading_indices(exponents)

    def capture_write_law(self, op, laws, scales):
        return join(laws[1], laws[0]) if _normalized(op) else laws[1]

    def capture_write_inputs(self, op, laws, scales):
        return (0, 1) if _normalized(op) else (1,)

    def eps_moment(self, op, ins):
        return ins[0] * 2 if _normalized(op) else None      # the renormalisation divides by sqrt(ms + eps)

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
        if rules.stream_depth_tied(op, ctx.assumptions):
            # the layers share their weights and read near-identical inputs: the L branch outputs are the same vector, a
            # coherent sum (L), not the random one (sqrt L) the claim reads
            gaps = [ctx.factor(op) + gain + branch - stream
                    for gain in rules.sum_gains(op.attrs["depth"], Coherence.ALIGNED)]
        else:
            gaps = RESIDUAL_DEPTH_BOUND.exponent(stream=stream, factor=ctx.factor(op), depth=op.attrs["depth"],
                                                 branch=branch)
        for gap in gaps:
            ctx.require_le(gap, ONE,
                           f"branches of {op.output.name} summed over depth stay within the stream's scale at init")
        return [kept]

    def delta(self, op, xs, dxs, p, ctx):
        # Summed over the L blocks with each channel's depth coherence (`rules.depth_coherence`): the blocks' own
        # updates coherently, stream changes pushed through each block's independent init Jacobian as a random sum
        # (aligned, the worst case true for any trained stack, for tied blocks: claims.RESIDUAL_DEPTH_SUMS).
        # A normalised residual (nGPT) divides by the stream's unit scale, so the same terms are its relative change;
        # its learned step a adds its own update times (branch - stream).
        a = ctx.assumptions
        mu = p.mu if p else None
        stream_change, branch_change = dxs
        over_depth = rules.sum_gains(
            op.attrs["depth"], rules.depth_coherence(ctx.channel, rules.stream_depth_tied(op, a)))
        k = _branch_factor(op, p, ctx.factor(op))
        own = [] if mu is None else [rules._sum(ctx.factor(op), mu, gain, x)
                                     for gain in over_depth for x in xs]
        return rules._keep(stream_change, *(rules._sum(k, gain, branch_change) for gain in over_depth), *own)

    def backward(self, op, xs, g, p, factor, a):
        claim = NORMALIZED_RESIDUAL_BACKWARD if _normalized(op) else RESIDUAL_BACKWARD
        return [*ADD_BACKWARD.exponent(g=g), *claim.exponent(g=g, factor=_branch_factor(op, p, factor))]

    def param_activation(self, op, xs, a, factor=ONE):          # the learned step of a normalised residual
        activation = rules._pick(GAIN_PARAM_GRADIENT.exponent(
            copies=rules._broadcast(op), x=xs[0].max(xs[1]), mean=ONE, noise=ONE), a, op)
        return rules._sum(factor, activation)

    def param_roles(self, op):
        return ("diag",) * len(op.param.shape)              # the step a multiplies (branch - stream) entrywise

    def carried(self, op):
        return op.inputs

    def param_is_multiplier(self, op):
        return op.param is not None         # a normalised residual's step is the branch multiplier

    def parameter_scaled_inputs(self, op):
        return (1,) if _normalized(op) else ()

    def parameter_multiplied_inputs(self, op):
        return (1,) if _normalized(op) else ()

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

    def constants(self, op, step):
        x, branch = step.constants
        return None if _normalized(op) else x.where((x == 0) & (branch == 0), float("nan"))

    def demand(self, op, step, out):
        from .dependence import pointwise, reduce_to
        if not _normalized(op):
            return pointwise(step, out), None
        # the renormalisation over the stream's features makes each output read the whole position
        features = tuple(range(-len(op.output.dims), 0))
        position = out.any(features, keepdim=True).expand(out.shape)
        moved = (step.constants[1] - step.constants[0] != 0) & (not step.same(0, 1))   # the step multiplies branch - x
        return pointwise(step, position), reduce_to(position & moved, step.w_shape)

    # ----- execution -----------------------------------------------------------------------------------------------
    def lipschitz_layouts(self, op):
        return not _normalized(op)     # entrywise; the normalised variant normalises the trailing axes

    def lipschitz(self, op, xs, weight, ctx):
        x, b = (t.size_in("rms") for t in xs)
        k = abs(ctx.factor(op))
        if not _normalized(op):
            return OpBound(("rms", "rms"), (const(1.0), const(k)), x + k * b)
        # h = x + k a (b - x), then h / sqrt(ms(h) + eps) (`torch_ops.normalized_residual`, `lipschitz.normaliser`),
        # whose output has RMS at most 1
        from ..torch_ops import NORMALIZED_EPS
        renorm = normaliser(op, NORMALIZED_EPS)
        return OpBound(("rms", "rms"), ((1 + k * weight) * renorm, k * weight * renorm), const(1.0),
                       weight=k * (x + b) * renorm)

    def normalised_rms(self, op, xs, w, ctx):
        x, b = xs
        return (x + ctx.factor(op) * w * (b - x)).pow(2).mean(tuple(range(-len(op.output.dims), 0))).sqrt()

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
        axes = model.act_axes(op.output)
        diff = tape.add(branch, tape.scale(x, Scalar(-1.0)))
        moved = tape.scale(tape.bilinear(torch_ops.gain, diff, model.param(op, layer), axes), f)
        h = tape.add(x, moved)
        zero, n_over = torch.zeros((), dtype=model.dtype), len(op.output.dims)
        return model.smooth(lambda a: torch_ops.normalized_residual(a, a, zero, n_over=n_over), op, h, axes, name)


def _branch_factor(op, p, factor):
    """Multiplier of a residual branch: the fixed / free factor, times the learned step of a normalised (nGPT)
    residual."""
    return factor + p.sigma if _normalized(op) else factor
