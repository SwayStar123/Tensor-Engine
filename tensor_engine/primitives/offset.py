"""Scalar and recorded fixed-table offsets."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from .. import provenance, rulelang
from ..buffers import BufferFamily
from ..capture import shifted
from ..assumptions import LOADED_TABLE_ENTRIES, TABLE_WITHIN_INPUT, Stated
from ..errors import DerivationError, FirstStepRefused, LimitRefusal, UnsupportedMeasurementError
from ..graph import Dim, Graph, Tensor, count_value, exact_count
from ..lipschitz import OpBound, const, no_rule
from ..uniform_value import ZERO_VALUE
from ..rulelang import DX, G, ONE_, X, claim, present
from ..index_maps import position_wise
from .base import (first_order, CARRIES, ConditionalMean, conditional_mean, KEPT, MASKED, POSITIVE, RELEASED, SHIFTS,
                   Dependence, Primitive, Sums, every_entry, loaded_table_tail, own_first, passes, same_axes,
                   NONPOSITIVE)


def recorded_shape(op) -> tuple | None:
    """The executed shape of the op's fixed table as far as the graph records it: a scalar's (), a recorded table's,
    a buffer's declared axes (None: an extent only a run gives); None where its rank is not recorded (a runtime
    selection, a buffer or table only named)."""
    if "table_selection" in op.attrs:
        return None
    if "buffer" in op.attrs:
        rank = op.attrs.get("physical_rank")
        return None if rank is None else (None,) * rank
    if "table_value" in op.attrs:
        return np.shape(op.attrs["table_value"])
    return None if "table" in op.attrs else ()


def table_within(op) -> bool:
    """Whether the graph proves the op's fixed table within its input: a scalar, or a recorded table whose every axis
    has one entry or its input axis's fixed dim's extent, on axes the graph proves the input's (`counts.proved_axes`).
    False: not proved (`TABLE_WITHIN_INPUT` is stated, and the executor refuses a table beyond its input, `within`).
    A table the graph proves beyond its input is refused (more axes than all of the input's, or a recorded extent
    that is neither one nor its axis's exact one, `graph.exact_count`): no run executes it with the output laid out
    as the input, which every rule and extent reads."""
    from .. import rule_memo                   # cycle: rule_memo reads the rules, which read the primitives
    from ..counts import proved_axes
    shape = recorded_shape(op)
    if not shape:
        return shape is not None
    # one key-axis memo for a derivation's table checks (`rule_memo.once`: no op changes inside a scope)
    proved = proved_axes(op.inputs[0], rule_memo.once(("fixed tables' key axes",), (), dict))
    if proved is None:
        return False
    axes, whole = proved
    on = tuple(zip(shape[::-1], axes[::-1]))        # the table's trailing axes on the input's
    if whole and len(shape) > len(axes) or any(None not in (size, exact_count(axis)) and
                                               size not in (1, exact_count(axis)) for size, axis in on):
        shown = ", ".join(map(str, axes if whole else ("...", *axes)))
        raise DerivationError(f"{op.kind} {op.output.name}: its fixed table of shape "
                              f"({', '.join('?' if size is None else str(size) for size in shape)}) is beyond its "
                              f"input {op.inputs[0].name}'s axes ({shown}): the output's layout and positions are read "
                              "as the input's")
    # a bare number in a layout may be a size the trace saw (`index_maps._recorded_axis`): it refutes, proves nothing
    return len(shape) <= len(axes) and all(size is not None and (size == 1 or isinstance(axis, Dim) and
                                                                 size == axis.extent) for size, axis in on)


def fixed_table_stated(self, op, assumptions=None) -> tuple[Stated, ...]:
    """`Primitive.stated` of an op with a fixed table: a module buffer loaded at each scale has Theta(1) entries; a
    table not proved within its input lies within it."""
    loaded = (LOADED_TABLE_ENTRIES,) if "buffer" in op.attrs else ()
    return loaded if table_within(op) else (*loaded, TABLE_WITHIN_INPUT)


class Offset(ConditionalMean, Primitive):
    kind = "offset"
    assumes = ()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_profile = CARRIES  # `Stat.profile`: elementwise
    elementwise = True
    layout_preserving = True
    equivariant = True
    affine = True

    def axis_links(self, op):
        return same_axes(op, [0])

    builders = ("offset",)

    def conditional_mean(self, op, given):
        """Its input's plus its constant (a table's entries differ: none)."""
        found = conditional_mean(op.inputs[0], *given) if "value" in op.attrs else None
        return None if found is None else found + op.attrs["value"]

    sums = Sums.NONE  # adds a fixed table elementwise

    def index_map(self, op):
        return position_wise(op, 1 if "value" in op.attrs else table_rows(op))

    @staticmethod
    def offset(graph: Graph, x: Tensor, name: str, value: float | None = None, table: str | None = None,
               buffer: str | None = None, family: BufferFamily | None = None,
               physical_rank: int | None = None) -> Tensor:
        """``x + c`` with a fixed nonzero constant c (e.g. the 1 in AdaNorm's ``1 + scale``, an eps). At the
        level of exponents any fixed nonzero constant is O(1), whatever its magnitude (a constant factor, like
        a fixed multiplier, is below the engine's resolution): the output is max(x, 1), the constant
        dominating once x is smaller. ``value`` records c, or ``table`` names a fixed table of O(1) entries
        added instead (e.g. a buffer), for an executor (not used by the derivation). ``buffer`` names a fixed buffer
        of the executor's ``physical_rank`` axes, its trailing ones in x's executed order, whose values the executor
        samples from the declared width ``family`` (`BufferFamily`). The output keeps x's layout: a table not within x
        is refused (`table_within`, `within`)."""
        if (buffer is None) != (family is None) or (buffer is None) != (physical_rank is None):
            raise ValueError(f"{name}: a buffer needs its name, family and physical rank together")
        # a buffer is a table: `table` marks entries that may differ between slices (`equivariant_at`, `added_table`)
        attrs = {k: v for k, v in (("value", value), ("table", table or buffer), ("buffer", buffer),
                                   ("buffer_family", family), ("physical_rank", physical_rank)) if v is not None}
        if buffer is not None:
            attrs["buffer_order"] = list(range(physical_rank))
        return graph._op(Offset.kind, (x,), x.dims, name, **attrs)

    def capture_law(self, op, laws, scales):
        return shifted(laws[0])

    # ----- theory: x + c, c a fixed O(1) constant ------------------------------------------------------------------
    rule_set = rulelang.RuleSet(
        "offset", forward=claim("ADD_FORWARD", a=X, b=ONE_), delta=present("ADD_BOUND", a=DX),
        backward=(claim("ADD_BACKWARD", g=G),))
    claims = rule_set.claims()

    stated = fixed_table_stated
    entry_tail = loaded_table_tail

    def entry_floor(self, op, floors):
        # x + c >= c > 0 for a nonnegative x and a recorded positive constant c (var + eps)
        value = op.attrs.get("value")
        positive = isinstance(value, (int, float)) and value > 0 and not op.has_factor
        return POSITIVE if positive and floors[0] is not None else None

    def entry_ceiling(self, op, floors, ceilings):
        # x + c <= 0 for a nonpositive x and a recorded constant c <= 0
        value = op.attrs.get("value")
        nonpositive = isinstance(value, (int, float)) and value <= 0 and not op.has_factor
        return NONPOSITIVE if nonpositive and ceilings[0] is not None else None

    def equivariant_at(self, op):
        return "table" not in op.attrs      # a table may differ between slices

    def keeps_entries(self, op):
        return True

    def hidden_after(self, op, hidden):
        value = self.recorded(op)
        if every_entry(value, lambda c: c == 0):
            return KEPT                     # the identity
        if hidden == MASKED:
            return KEPT if every_entry(value, math.isfinite) else None      # -inf + c = -inf (an infinite c: NaN)
        return RELEASED if every_entry(value, lambda c: math.isfinite(c) and c != 0) else None   # 0 + c = c

    @staticmethod
    def recorded(op):
        """The offset's recorded constant (NaN when it is a buffer's: its entries are not recorded)."""
        return op.attrs.get("value", op.attrs.get("table_value", math.nan))

    def exact_quantities(self, op):
        return ("grad", "delta")        # x + c: the same change and gradient, not the same value

    def added_table(self, op):
        return op.attrs.get("table")

    def scalar_function(self, op):
        return () if "value" in op.attrs else None        # a scalar c, not a table

    def jet(self, op, xs):
        from ..jets import Jet
        return xs[0] + Jet.constant(op.attrs["value"])     # the executed float, exactly

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()     # its input plus a constant

    def own_gains(self, op):
        return own_first()                  # a fixed table added

    def invariance(self, op, out, copies):
        return [passes(out, SHIFTS)]        # (x + s) + c = (x + c) + s: the identity Jacobian passes every shift

    def forward_zero(self, op, z, pz):
        return z[0] and every_entry(self.recorded(op), lambda c: c == 0)        # 0 + 0

    def forward_value(self, op, values, pz):
        x, c = values[0], op.attrs.get("value")
        if self.forward_zero(op, [x is not None and x.zero], pz):
            return ZERO_VALUE
        if x is None or c is None or op.has_factor or not math.isfinite(float(c)):
            return None
        return x.through(lambda t: self.run(op, [t], None, None), x.exact + Fraction(float(c)))      # as `_constant`

    def backward_zero(self, op, z, pz):
        return [False] * len(op.inputs), None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return provenance.par_merge(xs[0], {})

    def constants(self, op, step):
        c = step.constants[0]
        return self.run(op, [c.nan_to_num(0.0)], None, step.ctx).where(c.isfinite(), float("nan"))

    # ----- execution -------------------------------------------------------------------------------------------------
    def lipschitz_layouts(self, op):
        return True                    # entrywise

    def lipschitz(self, op, xs, weight, ctx):
        # x + c: a shift, 1-Lipschitz in every norm; a slot of c has RMS and largest entry at most max |c|
        import torch
        if not {"value", "table_value", "buffer"} & set(op.attrs):
            return no_rule(op, "no bound derived: its fixed table is not recorded")
        x = xs[0]
        norm = x.norm if x.norm in ("rms", "max") else "rms"
        c = torch.as_tensor(_constant(op, torch.zeros((), dtype=torch.float64), ctx, whole=True)).abs().max().item()
        c = const(c) if "value" in op.attrs else const(c, f"{op.output.name}: a fixed table's entries")
        return OpBound((norm,), (const(1.0),), x.size_in(norm) + c, norm, keys=x.keys,
                       also={"max": x.size_in("max") + c})

    def run(self, op, xs, w, ctx):
        return xs[0] + within(op, xs[0], _constant(op, xs[0], ctx))

    def predict(self, op, xs, ctx):
        """x + c with x of mean zero: the second moment adds c^2, and the constant is shared by every position."""
        (rms, rho), c = xs[0], _constant(op)
        power = rms * rms + c * c
        return math.sqrt(power), (rho * rms * rms + c * c) / power

    def first_step(self, op, xs, y, sc):
        from ..along import Along, elementwise_size, sum_rms, summand_cosines, summed
        from ..step_constants import Stat, StepRule, mix_uses, raised, summand_gradient
        x, c = xs[0], _constant(op)
        ms = x.rms ** 2
        positions = x.positions
        const = Stat(abs(c), 1.0, abs(c), 1.0, uses=sc.constant_uses(positions), positions=positions)
        uses = mix_uses(sc, [(x, ms), (const, c * c)]) if ms + c * c > 0 else None
        # y = x + c for a Gaussian x (claim ADD_BACKWARD for the gradient: it passes unchanged): E|y| is the folded normal's,
        # E y^4 = kurt ms^2 + 6 ms c^2 + c^4 (x symmetric)
        if ms > 0:
            abs_mean = (x.rms * math.sqrt(2 / math.pi) * math.exp(-c * c / (2 * ms))
                        + abs(c) * math.erf(abs(c) / (x.rms * math.sqrt(2))))
        else:
            abs_mean = abs(c)
        kurt = (x.kurt * ms ** 2 + 6 * ms * c * c + c ** 4) / (ms + c * c) ** 2 if ms + c * c > 0 else 3.0
        # x and a deterministic constant (mean sign(c), no fluctuation): second moments along fixed axes add
        parts = [(x.along, x.rms), (Along(math.copysign(1.0, c)), abs(c))]
        along = summed(parts, elementwise_size(op, (x.along,), sc.ctx))
        # a derived mean of x adds its cross term 2 c E x to the mean square
        rms = None if x.along is None or x.along.mean is None else sum_rms(parts)
        cosine = summand_cosines(parts)[0]

        def backward(g):                    # x is one summand of the output, along which g's radial share is
            return (summand_gradient(g, cosine),)
        # a shift keeps a gated statistic's per-use factors (`Stat.gated`) and raises an atom's floor by c^2
        return StepRule(backward, abs_mean=abs_mean, kurt=kurt, uses=uses, structured=True, along=along, rms=rms,
                        **raised(x, c * c))

    limit_masked = True

    def limit(self, op, model, xs, layer, name):
        import torch
        from ..tp.series import Series
        from ..tp.tape import Node
        if "table_value" in op.attrs or "buffer" in op.attrs:
            value = _constant(op, torch.zeros((), dtype=model.dtype), model.context(op))
            model.check_table(op, value, xs[0].axes, xs[0].shape)
            axes = xs[0].axes[-value.ndim:] if value.ndim else ()
            constant = Node.leaf(Series.of(value), axes, tuple(value.shape))
        else:
            shape = (1,) * len(xs[0].shape)
            constant = Node.leaf(Series.of(torch.full(shape, _constant(op), dtype=model.dtype)), xs[0].axes, shape)
        finite = all(bool(torch.isfinite(c).all()) for t in constant.value.terms.values() for c, _, _ in t.parts())
        if xs[0].mask is not None and not finite:
            raise LimitRefusal(f"{name}: masked scores require a finite offset")
        return model.tape.add(xs[0], constant, name)


def table_rows(op) -> int | None:
    """The rows of the op's fixed table over its input's slot (batch, position) axes: the frontend's count
    (``table_rows``) of a table loaded per scale or selected at runtime extents, else the distinct rows of a recorded
    one laid out like its input; None otherwise."""
    if "table_rows" in op.attrs:
        return op.attrs["table_rows"]
    if "table_value" not in op.attrs or {"buffer", "table_selection"} & set(op.attrs):
        return None
    import torch
    table, layout = torch.as_tensor(op.attrs["table_value"], dtype=torch.float64), op.inputs[0].physical_layout
    if table.ndim == 0:
        return 1
    if layout is None or len(layout) != table.ndim:
        return None
    return slot_rows(table.shape, [k for k, axis in enumerate(layout) if isinstance(axis, Dim)], table)


def slot_rows(shape, features: list[int], values=None) -> int:
    """A table's rows over its axes not in ``features`` (sorted): the distinct ones of ``values``, else their number."""
    slots = [k for k in range(len(shape)) if k not in features]
    count = math.prod(shape[k] for k in slots)
    if values is None:
        return count
    import torch
    return len(torch.unique(values.permute(*slots, *features).reshape(count, -1), dim=0))


def table_axes(rank: int, steps) -> list[int | None] | None:
    """Per axis of a table of ``rank`` after views and selections ``steps`` (`selected_table`'s), the source axis it
    indexes (None: an inserted one); None where a step regroups entries (a reshape)."""
    axes: list[int | None] = list(range(rank))
    for method, args in steps:
        if method == "getitem":
            items = list(args)
            if Ellipsis in items:
                k = items.index(Ellipsis)
                items[k:k + 1] = [slice(None)] * (len(axes) - sum(item is not None for item in items) + 1)
            kept, k = [], 0
            for item in items:
                if item is None:
                    kept.append(None)
                    continue
                if isinstance(item, slice):
                    kept.append(axes[k])
                k += 1                      # an integer index drops the axis
            axes = kept + axes[k:]
        elif method == "unsqueeze":
            (k,) = args
            axes.insert(k if k >= 0 else len(axes) + 1 + k, None)
        elif method == "permute":
            axes = [axes[k] for k in args]
        elif method == "expand":
            axes = [None] * (len(args) - len(axes)) + axes
        else:
            return None
    return axes


def selected_table(table, steps, leaf):
    """``table`` after the recorded views and selections (method, integer arguments) of `_Builder.select_table`,
    their count expressions evaluated by `count_value` with ``leaf``."""
    def evaluate(arg):
        if isinstance(arg, slice):
            return slice(evaluate(arg.start), evaluate(arg.stop), evaluate(arg.step))
        return arg if arg is None or arg is Ellipsis else count_value(arg, leaf)

    for method, args in steps:
        values = [evaluate(arg) for arg in args]
        table = table[tuple(values)] if method == "getitem" else getattr(table, method)(*values)
    return table


def _constant(op, like=None, ctx=None, whole=False):
    """Return the scalar or recorded table offset; a runtime-selected table selected at ``ctx``'s runtime extents, or
    with ``whole`` its whole source table (which holds every entry a selection reads)."""
    if "value" in op.attrs:
        return float(op.attrs["value"])
    if "table_value" in op.attrs and like is not None:
        import torch
        table = torch.as_tensor(op.attrs["table_value"], dtype=like.dtype, device=like.device)
        if whole or "table_selection" not in op.attrs:
            return table
        if ctx is None or ctx.runtime_size is None:
            raise ValueError(f"offset {op.output.name}: a runtime-selected table needs the runtime extents")
        return selected_table(table, op.attrs["table_selection"], runtime_leaf(ctx))
    if "buffer" in op.attrs and like is not None and ctx is not None and ctx.buffer is not None:
        value = ctx.buffer(op.attrs["buffer"]).to(dtype=like.dtype, device=like.device)
        if whole:
            return value
        if "table_selection" in op.attrs:   # selected at the runtime extents and the current feature sizes
            return selected_table(value, op.attrs["table_selection"], runtime_leaf(ctx))
        if "buffer_order" in op.attrs:      # a table broadcast from the trailing axes, in executor order
            value = value.reshape((1,) * (op.attrs["physical_rank"] - value.ndim) + tuple(value.shape))
            value = value.permute(op.attrs["buffer_order"])
        else:                               # a vector along one axis
            shape = [1] * op.attrs["physical_rank"]
            shape[op.attrs["buffer_axis"]] = value.numel()
            value = value.reshape(shape)
        return -value if op.attrs.get("buffer_negate") else value
    error = FirstStepRefused if like is None else UnsupportedMeasurementError
    raise error(f"offset {op.output.name}: a fixed table (a buffer) is not executed")


def within(op, x, table):
    """The op's fixed ``table`` at the executed sizes, refused where an axis of it has neither one entry nor ``x``'s
    extent: the output would outgrow ``x``, whose layout and position extents the engine reads as the output's."""
    shape = () if isinstance(table, float) else tuple(table.shape)
    if len(shape) > x.ndim or any(size not in (1, extent) for size, extent in zip(shape[::-1], x.shape[::-1])):
        raise UnsupportedMeasurementError(
            f"{op.kind} {op.output.name}: its fixed table of shape {shape} is broadcast beyond its input's "
            f"{tuple(x.shape)}: the output's layout and positions are read as the input's")
    return table


def runtime_leaf(ctx):
    """The value of a selection's leaf at ``ctx``: a feature `Dim`'s size or a graph input's runtime extent."""
    return lambda extent: ctx.size(extent) if isinstance(extent, Dim) else ctx.runtime_size(*extent[1:])
