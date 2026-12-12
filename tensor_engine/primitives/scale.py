"""scale: x times a constant ``factor`` (fixed, or None: a free multiplier the engine derives)."""
from __future__ import annotations

import math
from fractions import Fraction

from .. import rulelang
from ..errors import FirstStepRefused, LimitRefusal
from ..assumptions import MULTIPLIER_SCALE_BOUNDS, Decided, Decision
from ..exponents import Mono
from ..graph import Graph, Tensor
from ..lipschitz import const, factor, scaled
from ..netsor import Combine, Outside
from ..rulelang import DX, G, K, X, claim, present
from ..index_maps import position_map
from ..defn import pointwise, term
from .base import (first_order, CARRIES, KEPT, KEYS, MASKED, NARROWED, NONNEGATIVE, POSITION, BaseValue, Dependence,
                   InitRows, OwnGains, Primitive, RowMultiple, Sums, every_entry, fixed_alike, loaded_table_stated,
                   loaded_table_tail, multiplied_ceiling, passes, rescaled)
from .offset import _constant, fixed_table


def _multiplier(primitive, op, step):
    """The fixed multiplier of every input entry (the factor times a recorded table's entry), broadcast to the output."""
    import torch
    return primitive.run(op, [torch.ones(step.shapes[0], dtype=torch.float64)], None, step.ctx).expand(step.out_shape)


def _nonzero_finite(c: float) -> bool:
    return c != 0 and math.isfinite(c)


def _known_scale(op) -> bool:
    """Whether the multipliers' scale holds by construction: a constant or derived factor times a recorded table of
    nonzero finite entries; not a loaded table or a zero entry. A recorded table is the same at every build
    (`frontend.fixed_table_values` refuses one whose shape or values change with a scaling axis) and a runtime
    selection reads only its entries (`frontend.table_source`), so its bounds hold at every size."""
    return "buffer" not in op.attrs and all(every_entry(op.attrs.get(key, 1.0), _nonzero_finite)
                                            for key in ("base_factor", "table_value"))


def _one_signed(table) -> int | None:
    """+1 / -1 when every entry of a recorded constant is >= 0 / <= 0, else None."""
    return next((sign for sign in (1, -1) if every_entry(table, lambda c: c * sign >= 0)), None)


def _multiplier_sign(op) -> int | None:
    """The sign of every multiplier entry (the base factor times a recorded table's entry; a derived factor is
    positive), None for a loaded buffer or entries of both signs."""
    signs = [_one_signed(op.attrs.get(key, 1.0)) for key in ("base_factor", "table_value")]
    return None if "buffer" in op.attrs or None in signs else signs[0] * signs[1]


class Scale(BaseValue, InitRows, RowMultiple, Primitive):
    kind = "scale"
    assumes = ()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_profile = CARRIES  # `Stat.profile`: a constant factor
    equivariant = True
    affine = True
    output_factor = True

    builders = ("scale",)

    def defn(self, op):
        x, = pointwise.inputs(op)
        if "buffer" in op.attrs or "table_value" in op.attrs:
            table = fixed_table(op, x)
            if "buffer_rsqrt_shift" in op.attrs:
                shift = term.Const((), op.attrs["buffer_rsqrt_shift"])
                table = term.co("rsqrt", term.co("add", table, shift))
            x = term.co("div" if op.attrs.get("table_divide") else "mul", x, table)
        elif {"table_selection", "table_dtype", "table_divide"} & op.attrs.keys():
            # A table awaiting its source executes at unit gain.
            def unit(ctx):
                import torch
                return torch.ones((), dtype=ctx.dtype)
            x = term.co("mul", x, term.Buf(x.labels, unit))
        out = term.co("mul", x, term.Fac())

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

    def capture_law(self, op, laws, scales):
        return laws[0]

    def own_stated(self, op, assumptions=None):
        return loaded_table_stated(self, op, assumptions) + (() if _known_scale(op) else (MULTIPLIER_SCALE_BOUNDS,))

    def decided(self, op, assumptions=None):
        if not _known_scale(op):
            return ()
        return (Decided(MULTIPLIER_SCALE_BOUNDS.name, Decision.DERIVED,
                        f"{op.output.name}: a fixed nonzero finite multiplier per entry"),)

    entry_tail = loaded_table_tail

    # ----- theory: a fixed (or free) multiplier --------------------------------------------------------------------
    # linear: the change is scaled alike
    rule_set = rulelang.RuleSet(
        "scale", forward=claim("GAIN_FORWARD", sigma=K, x=X), delta=present("GAIN_FORWARD", sigma=K, x=DX),
        backward=(claim("GAIN_BACKWARD", g=G, sigma=K),))
    claims = rule_set.claims()

    def entry_floor(self, op, floors):
        # c x >= 0 for a nonnegative multiplier of a nonnegative x (a positive floor may shrink with a derived c)
        return NONNEGATIVE if _multiplier_sign(op) == 1 and floors[0] is not None else None

    def entry_ceiling(self, op, floors, ceilings):
        return multiplied_ceiling(_multiplier_sign(op), floors[0], ceilings[0])

    def row_multiple(self, op, over):
        # one nonzero multiplier for every entry (no table)
        return set(op.attrs) <= {"factor", "free_axes", "base_factor"} and _known_scale(op)

    def init_rows(self, op, over, rows):
        return rows.of(op.inputs[0], over) if self.row_multiple(op, over) else None

    def base_value(self, op, bases, graph):
        return bases[0] if self.row_multiple(op, ()) else None      # its input's, times its `base_factor`

    def hidden_after(self, op, hidden):
        # a finite recorded multiplier keeps 0 (a derived factor is positive), a zero one narrows it; -inf only a
        # positive one (a negative or zero one makes +inf or NaN); a buffer's entries are not recorded
        def every(test):
            return "buffer" not in op.attrs and all(every_entry(op.attrs.get(a, 1.0), test)
                                                     for a in ("base_factor", "table_value"))
        if hidden == MASKED:
            return KEPT if every(lambda c: c > 0) else None
        return KEPT if every(lambda c: math.isfinite(c) and c != 0) else NARROWED if every(math.isfinite) else None

    def rescaling(self, op):
        return rescaled(op, {0: 1})        # times (or over) fixed values

    def netsor(self, op, ctx):
        if op.factor is None:
            return Outside(f"scale {op.output.name!r}: a factor the engine derives, with no stated width law")
        return Combine((ctx.factor(op),))

    def noncancelling(self, op):
        from . import of
        producer = op.inputs[0].producer
        return producer is not None and of(producer).noncancelling(producer)

    def carried(self, op):
        return op.inputs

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

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def odd_slots(self, op):
        return (0,)                         # linear in x

    def lipschitz_layouts(self, op):
        return True                    # entrywise

    def lipschitz(self, op, xs, weight, ctx):
        k = factor(ctx, op)
        if "buffer" in op.attrs or "table_value" in op.attrs:
            # a fixed table multiplies entrywise: by at most max |t| (dividing: 1 / min |t|)
            import torch
            table = _table(op, torch.zeros((), dtype=torch.float64), ctx, whole=True).abs()
            k *= const((1 / table.min() if op.attrs.get("table_divide") else table.max()).item(),
                       f"{op.output.name}: a fixed table's entries")
        return scaled(xs[0], k)

    def constants(self, op, step):
        c = step.constants[0]
        out = self.run(op, [c.nan_to_num(0.0)], None, step.ctx).where(c.isfinite(), float("nan"))
        return out.where(_multiplier(self, op, step) != 0, 0.0)

    def scalar_function(self, op):
        return None if "buffer" in op.attrs or "table_value" in op.attrs else ()

    def scalar_multiplier(self, op):
        coef = op.attrs.get("base_factor", 1.0)
        if self.scalar_function(op) != () or not math.isfinite(coef):
            return None
        if not coef:
            return Fraction(0), Mono()     # zero at every shape, regardless of the free multiplier's power
        return None if op.factor is None else (Fraction(coef), op.factor)

    def jet(self, op, xs):
        # a fixed factor of no growth times its executed base value, exactly; a derived or growing one has none
        return xs[0].scaled(op.attrs.get("base_factor", 1.0)) if op.attrs.get("factor") == Mono() else None

    def predict(self, op, xs, ctx):
        if "table_value" in op.attrs:
            raise FirstStepRefused(f"scale {op.output.name}: fixed table statistics are not implemented")
        return xs[0][0] * ctx.factor(op), xs[0][1]

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        if "table_value" in op.attrs:
            raise FirstStepRefused(f"scale {op.output.name}: fixed table statistics are not implemented")
        from dataclasses import replace

        from ..step_constants import StepRule, scaled
        f = sc.ctx.factor(op)
        along = xs[0].along
        if f < 0 and along is not None and along.mean:
            along = replace(along, mean=-along.mean)
        return StepRule(lambda g: (scaled(g, abs(f)),), abs_mean=abs(f) * xs[0].abs, kurt=xs[0].kurt, inherit=True,
                        structured=True, along=along)

    limit_masked = True

    def limit(self, op, model, xs, layer, name):
        import torch
        x = xs[0]
        if "table_value" in op.attrs or "buffer" in op.attrs:
            table = _table(op, x.zeros(model.dtype), model.context(op))
            model.check_table(op, table, x.axes, x.shape)
            fn = (lambda value: value / table) if op.attrs.get("table_divide") else (lambda value: value * table)
            if x.mask is not None and not bool((torch.isfinite(table) & (table > 0)).all()):
                raise LimitRefusal(f"{name}: masked scores require a finite positive table")
            mask = x.mask
            if x.pairwise:
                x = model.fixed_map(x, fn, x.axes, name + ".table")
            else:
                x = model.linear_map(op, x, fn, name + ".table")
            if mask is not None:
                x.mask = mask.expand(x.shape)
        return model.tape.scale(x, model.factor(op), name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        if "table_value" in op.attrs or "buffer" in op.attrs:
            raise LimitRefusal(f"scale {op.output.name}: a scalar fluctuation RMS does not specify its "
                               "joint law with the fixed table")
        f = model.factor(op)
        return exponent + f.exp, coef * abs(f.coef)


def _table(op, like, ctx, whole=False):
    """The fixed table the op multiplies by (a buffer, after its rsqrt shift) or, with ``table_divide``, divides by;
    ``whole``: a runtime-selected table's whole source table, which holds every entry a selection reads."""
    table = _constant(op, like, ctx, whole)
    return (table + op.attrs["buffer_rsqrt_shift"]).rsqrt() if "buffer_rsqrt_shift" in op.attrs else table
