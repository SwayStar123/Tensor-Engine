"""bias: x + b with a learned vector b, shared across the dims of x it does not vary along."""
from __future__ import annotations

from fractions import Fraction

from .. import rules
from ..capture import shifted
from ..claims import ADD_BACKWARD, ADD_BOUND, ADD_FORWARD, BROADCAST_BACKWARD_SUM
from ..exponents import ONE
from ..graph import Dim, Graph, Tensor
from .base import ALL, POSITION, SHIFTS, Primitive, passes


class Bias(Primitive):
    kind = "bias"
    equivariant = True

    claims = ("ADD_FORWARD", "ADD_BOUND", "ADD_BACKWARD", "BROADCAST_BACKWARD_SUM")

    builders = ("bias",)

    @staticmethod
    def bias(graph: Graph, x: Tensor, name: str, dims: tuple[Dim, ...] | None = None, zero_init: bool = True,
             param_name: str | None = None, param_slice: tuple[Fraction, Fraction] | None = None,
             param_dims: tuple[Dim, ...] | None = None) -> Tensor:
        """Add a learned vector; ``dims`` shares it across the other dims. ``param_slice`` selects a fractional
        interval from a one-dimensional stored parameter."""
        p = graph.params.get(param_name) if param_name else None
        expected = graph._suffix(x, dims)
        stored = expected if param_dims is None else param_dims
        if p is not None and p.out_dims != stored:
            raise ValueError(f"bias {name}: shared parameter {p.name!r} has shape {p.out_dims}, expected {stored}")
        if p is None:
            p = graph._param(param_name or name, stored, zero_init=zero_init)
        if param_slice is not None:
            start, end = param_slice
            if len(expected) != 1 or len(stored) != 1 or not Fraction(0) <= start < end <= Fraction(1):
                raise ValueError(f"bias {name}: invalid parameter slice {param_slice}")
        return graph._op(Bias.kind, (x,), x.dims, name, param=p, param_slice=param_slice,
                         uses=graph._parameter_uses(x, expected, name=name))

    def capture_law(self, op, laws, scales):
        return shifted(laws[0])

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):          # claims.ADD_FORWARD; zero init: downstream sees its grown size
        return ADD_FORWARD.exponent(a=xs[0], b=p.grown if p.sigma is None else p.sigma)

    def delta(self, op, xs, dxs, p, ctx):
        return rules._present(ADD_BOUND, a=dxs[0], b=p.mu if p else None)

    def backward(self, op, xs, g, p, factor, a):
        return ADD_BACKWARD.exponent(g=g)

    def param_activation(self, op, xs, a, factor=ONE):      # claims.BROADCAST_BACKWARD_SUM over its copies
        return rules._pick(BROADCAST_BACKWARD_SUM.exponent(copies=rules._broadcast(op), mean=ONE, noise=ONE), a)

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]

    # ----- structural zeros: x + b ---------------------------------------------------------------------------------
    def invariance(self, op, out, copies):
        # a shift of x is a shift of x + b of the same kind; a change of b is a shift the same at every position
        return [passes(out, SHIFTS), ALL if POSITION in out else passes(out)]

    def forward_zero(self, op, z, pz):
        return z[0] and pz

    def backward_zero(self, op, z, pz):
        return [False], False

    def changes(self, op, d, z0, z1, dp, pz0):
        return d[0] or dp

    def init_parity(self, op, xs, sweep):
        return xs[0]                        # b is deterministic at init

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        if op.attrs.get("param_slice") is not None:
            start, end = op.attrs["param_slice"]
            w = w[len(w) * start.numerator // start.denominator:
                  len(w) * end.numerator // end.denominator]
        return torch_ops.bias(xs[0], w, op.attrs.get("channel_axis"))

    def predict(self, op, xs, ctx):
        return xs[0]

    def init(self, op, shape, scale, ctx):
        """Zero, as in practice, unless the graph declares the bias randomly initialised (zero_init=False)."""
        import torch
        return torch.zeros(shape) if op.param.zero_init else super().init(op, shape, scale, ctx)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..step_constants import Column, GradientLaw, Stat, StepRule
        ctx, p = sc.ctx, op.param
        ones = Stat(1.0, 1.0, 1.0, 1.0, 1.0, sc.constant_uses())
        rows = ctx.numel(p.shape)
        uses = sc.uses(op) * ctx.numel(op.output.dims) / rows       # the bias sums its gradient over its copies too

        def gradient(g):                                            # claims.BROADCAST_BACKWARD_SUM, x = 1
            return GradientLaw(rows, (Column(1, uses, uses ** 0.5),), ctx.multiplier(op), g, uses, False, ones,
                               coherence=sc.coherence(ones, g))
        return StepRule(lambda g: (g,), abs_mean=xs[0].abs, gradient=gradient, kurt=xs[0].kurt, inherit=True)  # claims.ADD_BACKWARD

    def limit(self, op, model, xs, layer, name):
        parameter = model.param(op, layer)
        if op.attrs.get("param_slice") is not None:
            start, end = op.attrs["param_slice"]
            size = model.shape.size(model.graph, op.param.out_dims[0].name)
            parameter = parameter[size * start.numerator // start.denominator:
                                  size * end.numerator // end.denominator]
        return model.tape.add(xs[0], parameter, name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef
