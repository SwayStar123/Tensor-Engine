"""gain: x * w with a learned parameter w broadcast over x (e.g. a per-head temperature)."""
from __future__ import annotations

from .. import rules
from ..claims import GAIN_BACKWARD, GAIN_DELTA, GAIN_FORWARD, GAIN_PARAM_GRADIENT
from ..exponents import ONE
from ..graph import Dim, Graph, Tensor
from .base import Primitive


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

    claims = ("GAIN_FORWARD", "GAIN_DELTA", "GAIN_BACKWARD", "GAIN_PARAM_GRADIENT")

    builders = ("gain",)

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
        return rules._present(GAIN_DELTA, sigma=p.sigma, dx=dxs[0], mu=p.mu if p else None, x=xs[0], grown=p.grown)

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
        return xs[0][0] * ctx.init_scale(op), xs[0][1]

    def init(self, op, shape, scale, ctx):
        import torch
        return torch.ones(shape) * scale        # gains start at their scale

    def limit(self, op, model, xs, layer, name):
        return model.tape.bilinear(model.fn(op), xs[0], model.param(op, layer), model.act_axes(op.output.dims),
                                   name=name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        w = model.param(op, layer).value
        if w.is_zero:
            return None
        return exponent + w.lead, coef * w.terms[w.lead].coef.abs().mean().item()
