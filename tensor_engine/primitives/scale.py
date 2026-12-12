"""scale: x times a constant ``factor`` (fixed, or None: a free multiplier the engine derives)."""
from __future__ import annotations

import math

from ..errors import FirstStepRefused
from ..assumptions import MULTIPLIER_SCALE_BOUNDS, Decided, Decision
from ..exponents import Mono
from ..graph import Graph, Tensor
from ..defn import rules as exponents
from ..index_maps import position_map
from ..defn import pointwise, term
from .base import (KEYS, POSITION, BaseValue, Dependence, InitRows, OwnGains, Primitive, RowMultiple, Sums,
                   every_entry, fixed_alike, passes)
from .offset import _constant, fixed_table


def _nonzero_finite(c: float) -> bool:
    return c != 0 and math.isfinite(c)


def known_scale(op) -> bool:
    """Whether the multipliers' scale holds by construction: a constant or derived factor times a recorded table of
    nonzero finite entries; not a loaded table or a zero entry. A recorded table is the same at every build
    (`frontend.fixed_table_values` refuses one whose shape or values change with a scaling axis) and a runtime
    selection reads only its entries (`frontend.table_source`), so its bounds hold at every size."""
    return "buffer" not in op.attrs and all(every_entry(op.attrs.get(key, 1.0), _nonzero_finite)
                                            for key in ("base_factor", "table_value"))


def _expression(x, table=None, divide=False):
    if table is not None:
        x = term.co("div" if divide else "mul", x, table)
    return term.co("mul", x, term.Fac())


class Scale(BaseValue, InitRows, RowMultiple, Primitive):
    kind = "scale"
    rule_set, assumes, own_stated = exponents.declare(kind, exponents.summary(exponents.fixed, 1))
    claims = rule_set.claims()
    output_factor = True

    builders = ("scale",)

    def defn(self, op):
        x, = pointwise.inputs(op)
        table = None
        if "buffer" in op.attrs or "table_value" in op.attrs:
            table = fixed_table(op, x)
            if "buffer_rsqrt_shift" in op.attrs:
                shift = term.Const((), op.attrs["buffer_rsqrt_shift"])
                table = term.co("rsqrt", term.co("add", table, shift))
        elif {"table_selection", "table_dtype", "table_divide"} & op.attrs.keys():
            # A table awaiting its source executes at unit gain.
            def unit(ctx):
                import torch
                return torch.ones((), dtype=ctx.dtype)
            table = term.Buf(x.labels, unit)
        out = _expression(x, table, op.attrs.get("table_divide"))

        def execute(xs, w, ctx):
            if "buffer" in op.attrs or "table_value" in op.attrs:
                table = _table(op, xs[0], ctx)
                value = xs[0] / table if op.attrs.get("table_divide") else xs[0] * table
                return value * ctx.factor(op)
            return xs[0] * ctx.factor(op)

        return term.Defn(out, execute)

    sums = Sums.NONE  # a multiplier

    def equivariant_at(self, op, axis):
        return fixed_alike(op, axis)

    @staticmethod
    def scale(graph: Graph, x: Tensor, factor: Mono | None = None, name: str | None = None,
              free_axes: tuple[str, ...] | None = None, base_factor: float | None = None) -> Tensor:
        """Multiply by a constant. ``factor=None`` declares a free multiplier for the engine to
        derive, varying only along ``free_axes`` (default: all axes); ``base_factor``: the executed multiplier's value
        at the base size (`Primitive.base_factor`; None: 1)."""
        name = name or (f"{factor}*{x.name}" if factor is not None else f"scale({x.name})")
        given = {} if base_factor is None else {"base_factor": base_factor}
        return graph._op(Scale.kind, (x,), x.dims, name, factor=factor, free_axes=free_axes, **given)

    def decided(self, op, assumptions=None):
        if not known_scale(op):
            return ()
        return (Decided(MULTIPLIER_SCALE_BOUNDS.name, Decision.DERIVED,
                        f"{op.output.name}: a fixed nonzero finite multiplier per entry"),)

    def noncancelling(self, op):
        from . import of
        producer = op.inputs[0].producer
        return producer is not None and of(producer).noncancelling(producer)

    def dependence(self, op):
        return Dependence()     # its input times a fixed factor

    def own_gains(self, op):
        return OwnGains(lambda xs, y, a: (a.factor(op),),
                        "a fixed table's entries scale it" if "table_value" in op.attrs else None)

    def invariance(self, op, out, copies):
        # a shift s becomes s * c: the same at every position where c is, constant along the keys where c is one scalar
        kinds = {POSITION} if position_map(op).rows == 1 else set()
        kinds |= {KEYS} if self.scalar_function(op) == () else set()
        return [passes(out, kinds)] + [passes(out)] * (op.param is not None)

    def scalar_function(self, op):
        return None if "buffer" in op.attrs or "table_value" in op.attrs else ()

    def predict(self, op, xs, ctx):
        if "table_value" in op.attrs:
            raise FirstStepRefused(f"scale {op.output.name}: fixed table statistics are not implemented")
        return xs[0][0] * ctx.factor(op), xs[0][1]


def _table(op, like, ctx, whole=False):
    """The fixed table the op multiplies by (a buffer, after its rsqrt shift) or, with ``table_divide``, divides by;
    ``whole``: a runtime-selected table's whole source table, which holds every entry a selection reads."""
    table = _constant(op, like, ctx, whole)
    return (table + op.attrs["buffer_rsqrt_shift"]).rsqrt() if "buffer_rsqrt_shift" in op.attrs else table
