"""scale: x times a constant ``factor`` (fixed, or None: a free multiplier the engine derives)."""
from __future__ import annotations

from .. import rules
from ..claims import GAIN_BACKWARD, GAIN_FORWARD
from ..exponents import Mono
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, const, no_rule
from .base import POSITION, Primitive, passes


class Scale(Primitive):
    kind = "scale"
    equivariant = True
    affine = True
    output_factor = True

    claims = ("GAIN_FORWARD", "GAIN_BACKWARD")

    builders = ("scale",)

    @staticmethod
    def scale(graph: Graph, x: Tensor, factor: Mono | None = None, name: str | None = None,
              free_axes: tuple[str, ...] | None = None) -> Tensor:
        """Multiply by a constant. ``factor=None`` declares a free multiplier for the engine to
        derive, varying only along ``free_axes`` (default: all axes)."""
        name = name or (f"{factor}*{x.name}" if factor is not None else f"scale({x.name})")
        return graph._op(Scale.kind, (x,), x.dims, name, factor=factor, free_axes=free_axes)

    def capture_law(self, op, laws, scales):
        return laws[0]

    # ----- theory: a fixed (or free) multiplier --------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        return GAIN_FORWARD.exponent(sigma=ctx.factor(op), x=xs[0])

    def delta(self, op, xs, dxs, p, ctx):
        return rules._present(GAIN_FORWARD, sigma=ctx.factor(op), x=dxs[0])     # linear: the change is scaled alike

    def backward(self, op, xs, g, p, factor, a):
        return GAIN_BACKWARD.exponent(g=g, sigma=factor)

    def keeps_entries(self, op):
        return True

    def homogeneous(self, op):
        return (0,)

    def noncancelling(self, op):
        from . import of
        producer = op.inputs[0].producer
        return producer is not None and of(producer).noncancelling(producer)

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0] + ctx.factor(op)

    def invariance(self, op, out, copies):
        return [passes(out, {POSITION})] + [passes(out)] * (op.param is not None)

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def lipschitz(self, op, xs, weight, ctx):
        if "buffer" in op.attrs or "table_value" in op.attrs:
            return no_rule(op, "a fixed-table scale")
        (x,) = xs
        k = abs(ctx.factor(op))
        return OpBound((x.norm,), (const(k),), k * x.size, x.norm, keys=x.keys,
                       also={n: k * b for n, b in x.also.items()})

    def run(self, op, xs, w, ctx):
        if "buffer" in op.attrs:
            from .offset import _constant
            table = _constant(op, xs[0], ctx)
            if "buffer_rsqrt_shift" in op.attrs:
                table = (table + op.attrs["buffer_rsqrt_shift"]).rsqrt()
            return xs[0] * table * ctx.factor(op)
        if "table_value" in op.attrs:
            from .offset import _constant
            table = _constant(op, xs[0])
            value = xs[0] / table if op.attrs.get("table_divide") else xs[0] * table
            return value * ctx.factor(op)
        return xs[0] * ctx.factor(op)

    def predict(self, op, xs, ctx):
        if "table_value" in op.attrs:
            raise NotImplementedError(f"scale {op.output.name}: fixed table statistics are not implemented")
        return xs[0][0] * ctx.factor(op), xs[0][1]

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        if "table_value" in op.attrs:
            raise NotImplementedError(f"scale {op.output.name}: fixed table statistics are not implemented")
        from ..step_constants import StepRule, scaled
        f = sc.ctx.factor(op)
        return StepRule(lambda g: (scaled(g, abs(f)),), abs_mean=abs(f) * xs[0].abs, kurt=xs[0].kurt, inherit=True)

    def limit(self, op, model, xs, layer, name):
        if "table_value" in op.attrs:
            raise NotImplementedError(f"scale {op.output.name}: fixed table statistics are not implemented")
        return model.tape.scale(xs[0], model.factor(op), name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        if "table_value" in op.attrs:
            raise NotImplementedError(f"scale {op.output.name}: fixed table statistics are not implemented")
        f = model.factor(op)
        return exponent + f.exp, coef * abs(f.coef)
