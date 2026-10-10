"""gain: x * w with a learned parameter w broadcast over x (e.g. a per-head temperature)."""
from __future__ import annotations

from .. import rules
from ..claims import GAIN_BACKWARD, GAIN_DELTA, GAIN_FORWARD, GAIN_PARAM_GRADIENT
from ..exponents import ONE
from ..graph import Dim, Graph, Tensor
from .base import POSITION, Primitive, mapped_parameter, passes


def aligned(op, w):
    """The parameter ``w`` (its dims in order) laid out against the trailing feature dims of the op's output, size 1
    where it does not vary: a per-head gain of a (heads, features) tensor is not a suffix of it."""
    own = list(op.param.out_dims) + list(op.param.in_dims)
    dims = list(op.output.dims)
    if own == dims[len(dims) - len(own):]:
        return w
    varying = [d for d in dims if d in own]
    w = w.permute([own.index(d) for d in varying])
    sizes = iter(w.shape)
    return w.reshape([next(sizes) if d in own else 1 for d in dims])


class Gain(Primitive):
    kind = "gain"
    equivariant = True

    claims = ("GAIN_FORWARD", "GAIN_DELTA", "GAIN_BACKWARD", "GAIN_PARAM_GRADIENT")

    builders = ("gain",)

    def equal_at_init(self, op, other, ctx=None):
        if (other.kind != self.kind or op.inputs != other.inputs or op.param.shape != other.param.shape
                or op.param.zero_init or other.param.zero_init):
            return False
        left = self._initial_value(op, ctx)
        right = self._initial_value(other, ctx)
        return None if left is None or right is None else left == right

    @staticmethod
    def _initial_value(op, ctx):
        if ctx is None:
            # A retained map is applied to the engine-scaled parameter, whose
            # value is unavailable until a concrete execution context exists.
            return 1.0 if "parameter_map" not in op.attrs else None
        value = ctx.init_scale(op)
        if value is None:
            return None
        value *= ctx.multiplier(op)
        if "parameter_map" in op.attrs:
            value, _ = mapped_parameter(op.attrs["parameter_map"], value)
        return value

    @staticmethod
    def gain(graph: Graph, x: Tensor, name: str, dims: tuple[Dim, ...], param_name: str | None = None) -> Tensor:
        """Multiply by a learned parameter broadcast over x (e.g. a per-head temperature); ``dims``
        are the dims of x the parameter varies along (any subset, possibly empty for a scalar)."""
        p = graph.params.get(param_name) if param_name else None
        if p is None:
            p = graph._param(param_name or name, dims)
        return graph._op(Gain.kind, (x,), x.dims, name, param=p)

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        return GAIN_FORWARD.exponent(sigma=p.sigma, x=xs[0])

    def delta(self, op, xs, dxs, p, ctx):
        return rules._present(GAIN_DELTA, sigma=p.sigma, dx=dxs[0], mu=p.mu, x=xs[0], grown=p.grown)

    def backward(self, op, xs, g, p, factor, a):
        return GAIN_BACKWARD.exponent(g=g, sigma=p.sigma)

    def param_activation(self, op, xs, a, factor=ONE):
        return rules._pick(GAIN_PARAM_GRADIENT.exponent(copies=rules._broadcast(op), x=xs[0], mean=ONE, noise=ONE), a)

    def homogeneous(self, op):
        return (0, "param")  # x * w

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        sigma = scales[op.param.name].sigma
        return None if sigma is None else ins[0] + sigma

    # ----- structural zeros: x * w ---------------------------------------------------------------------------------
    def invariance(self, op, out, copies):
        return [passes(out, {POSITION})] + [passes(out)] * (op.param is not None)

    def forward_zero(self, op, z, pz):
        return z[0] or bool(pz)

    def backward_zero(self, op, z, pz):
        return [bool(pz)], z[0]

    def changes(self, op, d, z0, z1, dp, pz0):
        return (dp and not z1[0]) or (not pz0 and d[0])        # dw x1 + w0 dx

    def init_parity(self, op, xs, sweep):
        return xs[0]                        # w is deterministic at init

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.gain(xs[0], aligned(op, w))

    def predict(self, op, xs, ctx):
        value = ctx.init_scale(op)
        value = None if value is None else value * ctx.multiplier(op)
        if "parameter_map" in op.attrs:
            value, _ = mapped_parameter(op.attrs["parameter_map"], value)
        value = 0.0 if value is None else value
        return xs[0][0] * abs(value), xs[0][1]

    def init(self, op, shape, scale, ctx):
        import torch
        return torch.ones(shape) * scale        # gains start at their scale

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..step_constants import GradientLaw, StepRule, dense_columns, scaled
        ctx, x = sc.ctx, xs[0]
        w = y[0] / x.rms if x.rms else 0.0                           # the gain's init value (`predict`)

        def gradient(g):
            rows = ctx.numel(op.param.shape)
            uses = sc.uses(op) * ctx.numel(op.output.dims) / rows     # claims.GAIN_PARAM_GRADIENT
            effective_init = ctx.init_scale(op)
            effective_init = None if effective_init is None else effective_init * ctx.multiplier(op)
            derivative = (mapped_parameter(op.attrs["parameter_map"], effective_init)[1]
                          if "parameter_map" in op.attrs else 1.0)
            return GradientLaw(rows, dense_columns(1, uses, x), ctx.multiplier(op) * derivative, g, uses, False, x,
                               corr=sc.pair_correlation(x), coherence=sc.coherence(x, g))
        return StepRule(lambda g: (scaled(g, abs(w)),), gradient=gradient, kurt=x.kurt, inherit=True)    # claims.GAIN_BACKWARD

    def limit(self, op, model, xs, layer, name):
        return model.tape.bilinear(model.fn(op), xs[0], model.param(op, layer), model.act_axes(op.output.dims),
                                   name=name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        w = model.param(op, layer).value
        if w.is_zero:
            return None
        return exponent + w.lead, coef * w.terms[w.lead].coef.abs().mean().item()
