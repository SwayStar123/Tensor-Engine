"""scale: x times a constant ``factor`` (fixed, or None: a free multiplier the engine derives)."""
from __future__ import annotations

import math

import numpy as np

from .. import rules
from ..claims import GAIN_BACKWARD, GAIN_FORWARD
from ..exponents import Mono
from ..graph import Graph, Tensor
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
            table = _table(op, ctx)
            power = float(np.mean(table ** 2))
            covariance = float(np.mean(table[:, None, :] * table[None, :, :], axis=2).sum()
                               - np.sum(table ** 2) / table.shape[1])
            pairs = table.shape[0] * (table.shape[0] - 1)
            table_rho = covariance / (pairs * power) if pairs and power else 0.0
            return xs[0][0] * math.sqrt(power), xs[0][1] * table_rho
        return xs[0][0] * ctx.factor(op), xs[0][1]

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        if "table_value" in op.attrs:
            from ..coordinate_moments import table_scaled
            from ..step_constants import StepRule
            table = _table(op, sc.ctx, sc.seq_len)
            x = xs[0]
            out = table_scaled(sc, x, table)
            return StepRule(lambda g: (table_scaled(sc, g, table),), abs_mean=out.abs,
                            kurt=out.kurt, uses=out.uses, rms=out.rms,
                            lineage=out.lineage,
                            table=out.table, table_base=out.table_base)
        from ..step_constants import StepRule, scaled
        f = sc.ctx.factor(op)
        x = xs[0]
        table_base = None if x.table_base is None else scaled(x.table_base, abs(f))
        return StepRule(lambda g: (scaled(g, abs(f)),), abs_mean=abs(f) * x.abs, kurt=x.kurt, inherit=True,
                        preserve_lineage=True, table=x.table, table_base=table_base)

    def limit(self, op, model, xs, layer, name):
        if "table_value" in op.attrs:
            return model.tape.linear_map(xs[0], model.fn(op), model.act_axes(op.output.dims), name)
        return model.tape.scale(xs[0], model.factor(op), name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        if "table_value" in op.attrs:
            return exponent, coef * math.sqrt(float(np.mean(_table(op, model.ctx) ** 2)))
        f = model.factor(op)
        return exponent + f.exp, coef * abs(f.coef)


def _table(op, ctx, positions=None):
    """The recorded multiplier broadcast over canonical (position, feature) entries."""
    value = np.asarray(op.attrs["table_value"], dtype=float)
    if op.attrs.get("table_divide"):
        value = 1.0 / value
    feature_shape = tuple(ctx.size(dim) for dim in op.output.dims)
    features = math.prod(feature_shape)
    if positions is None:
        end = value.ndim - len(feature_shape)
        positions = math.prod(value.shape[1:end]) if end > 1 else 1
    try:
        target = (1, positions, *feature_shape)
        feature_rank = len(feature_shape)
        tail = value.shape[-feature_rank:] if feature_rank else ()
        collapsed = value.reshape(1, -1, *tail) if value.ndim else value
        return np.broadcast_to(collapsed, target).reshape(positions, features)
    except ValueError as exc:
        raise ValueError(f"scale {op.output.name}: fixed table shape {value.shape} does not broadcast to "
                         f"({positions}, {features})") from exc
