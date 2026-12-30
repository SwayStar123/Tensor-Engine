"""scale: x times a constant ``factor`` (fixed, or None: a free multiplier the engine derives)."""
from __future__ import annotations

from ..errors import DerivationError, LimitRefusal
from ..exponents import Mono
from ..graph import Graph, Tensor
from ..defn import rules as exponents
from ..index_maps import position_map
from ..defn import bounds, pointwise, rows, term
from ..defn.memo import dependent, table, term_for
from .base import (ANY, NONNEGATIVE, POSITION, POSITIVE,
                   Dependence, Primitive, Sums,
                   _upstream, additive_shifts, broadcasts, loaded_table_tail, passes, rescaled)
from .offset import _constant, fixed_table


def _expression(x, table=None, divide=False):
    if table is not None:
        x = term.co("div" if divide else "mul", x, table)
    return term.co("mul", x, term.Fac())


class Scale(Primitive):
    kind = "scale"
    rule_set, assumes, own_stated = exponents.arithmetic(kind, _expression, term.Input((), 0))
    claims = rule_set.claims()
    sums_operands = False
    unit_constant = False
    equivariant = True

    builders = ("scale",)

    def defn(self, op):
        x, = pointwise.inputs(op)
        table = None
        if "buffer" in op.attrs or "table_value" in op.attrs:
            root = "buffer_rsqrt_shift" in op.attrs     # a running variance (`LOADED_TABLE_ENTRIES`)
            table = fixed_table(op, x, NONNEGATIVE if root else None)
            if root:
                shift = term.Const((), op.attrs["buffer_rsqrt_shift"])
                table = term.co("rsqrt", term.co("add", table, shift))
        elif {"table_selection", "table_dtype", "table_divide"} & op.attrs.keys():
            # A table awaiting its source executes at unit gain.
            def unit(ctx):
                import torch
                return torch.ones((), dtype=ctx.dtype)
            table = term.Buf(x.labels, term.FixedRead(unit), POSITIVE)
        out = _expression(x, table, op.attrs.get("table_divide"))

        def execute(xs, w, ctx):
            if "buffer" in op.attrs or "table_value" in op.attrs:
                table = _table(op, xs[0], ctx)
                value = xs[0] / table if op.attrs.get("table_divide") else xs[0] * table
                return value * ctx.factor(op)
            return xs[0] * ctx.factor(op)

        return term.Defn(out, execute, origins=(0,) if bounds.known_scale(op, out) else ())

    sums = Sums.NONE  # a multiplier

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

    entry_tail = loaded_table_tail

    def rescaling(self, op):
        return rescaled(op, {0: 1})        # times (or over) fixed values

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()     # its input times a fixed factor

    def invariance(self, op, out, copies):
        # a shift s becomes s * c: the same at every position where c is, constant along the keys where c is one scalar
        kinds = {POSITION} if position_map(op).rows == 1 else set()
        shifts = additive_shifts(out) if self.scalar_function(op) == () else passes(out, kinds)
        if ANY not in out and broadcasts(out) and not bounds.known_scale(op, term_for(self, op).out):
            raise DerivationError(f"{op.output.name}: broadcast transport needs a certified nonzero multiplier")
        if ANY not in out and broadcasts(out) and not broadcasts(shifts):
            # A multiplier reading only permitted coordinates takes every admitted shift to another.
            support = _table_support(op, term_for(self, op))
            _, admitted = rows.broadcast((out,), support)
            if admitted:
                shifts |= broadcasts(out)
            elif any(s.through_sum for s in broadcasts(out)) or not _plain_prefix(op):
                raise DerivationError(f"{op.output.name}: need joint broadcast incidence for varying tables "
                                      "in a sum or composition")
        return [shifts] + [passes(out)] * (op.param is not None)

    def init_parity(self, op, xs, sweep):
        return xs[0]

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


def _plain_prefix(op):
    """The multiplier alone cannot witness variation if another table may undo it upstream."""
    from . import of
    known = table("plain input Jacobian paths")
    x, = op.inputs
    for step in _upstream(x, known):
        known[step] = (of(step).parameter_jacobian(step)
                       and all(known.get(t.producer, True) for t in step.inputs))
    return known.get(x.producer, True)


@dependent
def _table_support(op, definition):
    """The right-aligned coordinates the recorded table actually varies on."""
    x, = op.inputs
    layout = x.physical_layout
    support = []
    for t in term.walk(definition.out):
        if not isinstance(t, (term.Buf, term.Const)):
            continue
        if not isinstance(t, term.Const) or callable(t.value) or layout is None:
            raise DerivationError(f"{op.output.name}: need fixed table incidence to transport a broadcast shift")
        labels = term.laid_out(x, term.features(x.dims), layout=layout)
        prior = None
        for entries in bounds.precisions(t.value):
            table = entries.detach().cpu()
            if not table.numel() or not table.isfinite().all():
                raise DerivationError(f"{op.output.name}: need a finite, nonempty multiplier table")
            if not table.ndim:
                break
            if (labels != t.labels or len(labels) != len(layout) or table.ndim > len(labels)
                    or any(l.packed for l in labels)):
                raise DerivationError(f"{op.output.name}: unverified table axes for a broadcast shift")
            varying = []
            for i, lab in enumerate(labels[-table.ndim:]):
                lines = table.movedim(i, -1).reshape(-1, table.shape[i])
                if not rows.fixed_slices(lines):
                    varying.append(lab)
            if prior is not None and prior != varying:
                raise DerivationError(f"{op.output.name}: table incidence changes with execution precision")
            prior = varying
        support.extend(prior or ())
    if any(l.sort != term.FEATURE for l in support):
        raise DerivationError(f"{op.output.name}: a broadcast shift needs the table's position incidence law")
    return tuple(support)


def _table(op, like, ctx, whole=False):
    """The fixed table the op multiplies by (a buffer, after its rsqrt shift) or, with ``table_divide``, divides by;
    ``whole``: a runtime-selected table's whole source table, which holds every entry a selection reads."""
    table = _constant(op, like, ctx, whole)
    return (table + op.attrs["buffer_rsqrt_shift"]).rsqrt() if "buffer_rsqrt_shift" in op.attrs else table
