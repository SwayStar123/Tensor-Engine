"""Scalar and recorded fixed-table offsets."""
from __future__ import annotations

import math
from fractions import Fraction

from .. import provenance, rulelang
from ..buffers import BufferFamily
from ..capture import shifted
from ..errors import FirstStepRefused, LimitRefusal, UnsupportedMeasurementError
from ..graph import Dim, Graph, Tensor, count_value
from ..lipschitz import OpBound, const, no_rule
from ..uniform_value import ZERO_VALUE
from ..rulelang import DX, G, ONE_, X, claim, present
from ..defn import pointwise, term
from .base import (first_order, CARRIES, ConditionalMean, conditional_mean, KEPT, MASKED, POSITIVE, RELEASED, SHIFTS,
                   Dependence, Primitive, Sums, every_entry, fixed_alike, loaded_table_stated, loaded_table_tail,
                   own_first, passes, NONPOSITIVE, entry_ceiling, entry_floor)


class Offset(ConditionalMean, Primitive):
    kind = "offset"
    assumes = ()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_profile = CARRIES  # `Stat.profile`: elementwise
    equivariant = True
    affine = True

    builders = ("offset",)

    def defn(self, op):
        x, = pointwise.inputs(op)
        c = term.Const((), float(op.attrs["value"])) if "value" in op.attrs else fixed_table(op, x)
        out = term.co("add", x, c)
        return term.Defn(out, lambda xs, w, ctx: xs[0] + _constant(op, xs[0], ctx))

    def conditional_mean(self, op, given):
        """Its input's plus its constant (a table's entries differ: none)."""
        found = conditional_mean(op.inputs[0], *given) if "value" in op.attrs else None
        return None if found is None else found + op.attrs["value"]

    sums = Sums.NONE  # adds a fixed table elementwise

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
        samples from the declared width ``family`` (`BufferFamily`)."""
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

    stated = loaded_table_stated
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

    def equivariant_at(self, op, axis):
        return fixed_alike(op, axis)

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

    def predict(self, op, xs, ctx):
        """x + c with x of mean zero: the second moment adds c^2, and the constant is shared by every position."""
        (rms, rho), c = xs[0], _constant(op)
        power = rms * rms + c * c
        return math.sqrt(power), (rho * rms * rms + c * c) / power

    def first_step(self, op, xs, y, sc):
        from ..along import Along, elementwise_size, sum_rms, summand_cosines, summed
        from ..step_constants import Stat, StepRule, affine_gaussian_moments, enclosed_midpoint, folded_mean, mix_uses
        from ..step_constants import raised, summand_gradient
        x, c = xs[0], _constant(op)
        ms = x.rms ** 2
        positions = x.positions
        const = Stat(abs(c), 1.0, abs(c), 1.0, uses=sc.constant_uses(positions), positions=positions)
        uses = mix_uses(sc, [(x, ms), (const, c * c)]) if ms + c * c > 0 else None
        # x's mean (`Along.mean`, per RMS; else +-E|x| for a sign-definite x) shifts its law; a Gaussian Stat
        # (abs_mean None) without one is N(0, ms) by `Stat`'s convention; else E x is only bounded by E|x|
        floor, ceiling = entry_floor(op.inputs[0]), entry_ceiling(op.inputs[0])
        signed = x.along.mean * x.rms if x.along is not None and x.along.mean is not None else \
            x.abs if floor else -x.abs if ceiling else None
        derived = signed is not None
        m = min(max(signed / x.rms, -1.0), 1.0) if derived and x.rms else 0.0
        mu, sd = m * x.rms, x.rms * math.sqrt((1 - m) * (1 + m))
        gaussian = x.abs_mean is None and math.isclose(x.kurt, affine_gaussian_moments(m, 1.0, sd / x.rms)[2]
                                                       if x.rms else 1.0)
        # y = x + c (claim ADD_BACKWARD for the gradient: it passes unchanged): E|y| exact under x's carried law
        if c == 0:
            abs_mean = x.abs
        elif ms == 0:
            abs_mean = abs(c)
        elif gaussian:
            abs_mean = folded_mean(c + mu, sd)
        elif floor if c > 0 else ceiling:    # x on c's side: |x + c| = |x| + |c|
            abs_mean = x.abs + abs(c)
        else:   # ||x| - |c|| <= |x + c| <= |x| + |c| for any law of x; E|x + c| >= |E x + c| (Jensen) where E x is derived
            low = max(abs(x.abs - abs(c)), abs(mu + c) if derived else 0.0)
            abs_mean = enclosed_midpoint(f"{op.output.name}: E|x + c| of an input whose law is carried only by its RMS, "
                                         f"E|x| and kurtosis ({x.kurt:g})", low, x.abs + abs(c))
        # E y^2 = ms + c^2 + 2 c E x; E y^4 = E x^4 + 4 c E x^3 + 6 c^2 ms + 4 c^3 E x + c^4, E x^3 enclosed by
        # Cauchy-Schwarz: Cov(x, x^2)^2 <= Var x Var x^2 around E x ms (|E x x^2| <= sqrt(ms E x^4) without E x)
        fourth = x.kurt * ms ** 2
        spread = 0.0 if derived or gaussian else 2 * abs(c) * x.abs
        power = ms + c * c + 2 * c * mu
        if c == 0:
            kurt = x.kurt
        elif power - spread <= 0:
            raise FirstStepRefused(f"{op.output.name}: x + c may vanish (E y^2 down to {power - spread:g}): its "
                                   "kurtosis is undefined")
        elif gaussian:
            kurt = affine_gaussian_moments(c + mu, 1.0, sd)[2] / power ** 2
        else:
            centre = fourth + 4 * c * mu * ms + 6 * c * c * ms + 4 * c ** 3 * mu + c ** 4
            third = sd * sd * max(fourth - ms * ms, 0.0) if derived else ms * fourth
            reach = 4 * abs(c) * math.sqrt(third) + 2 * c * c * spread
            kurt = enclosed_midpoint(f"{op.output.name}: the kurtosis of x + c for an input whose law is carried only "
                                     f"by its moments to order 4", (centre - reach) / (power + spread) ** 2,
                                     (centre + reach) / (power - spread) ** 2)
        # x and a deterministic constant (mean sign(c), no fluctuation): second moments along fixed axes add
        parts = [(x.along, x.rms), (Along(math.copysign(1.0, c)), abs(c))]
        along = summed(parts, elementwise_size(op, (x.along,), sc.ctx))
        # a derived mean of x adds its cross term 2 c E x to the mean square
        rms = sum_rms(parts) if x.along is not None and x.along.mean is not None else None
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


def fixed_table(op, x):
    """An input-layout table: recorded values, or a buffer read at runtime extents."""
    if "table_value" in op.attrs and not {"table_selection", "buffer"} & op.attrs.keys():
        table = op.attrs["table_value"]
        return term.Const(() if isinstance(table, (int, float)) else x.labels, table)

    def value(ctx):
        import torch
        return _constant(op, torch.empty((), dtype=ctx.dtype), ctx)

    return term.Buf(x.labels, value)


def table_rows(op) -> int | None:
    """The rows of the op's fixed table over its input's slot (batch, position) axes: the frontend's count
    (``table_rows``) of a table loaded per scale or selected at runtime extents, else the distinct rows of a recorded
    one laid out like its input; None otherwise."""
    if "table_rows" in op.attrs:
        return op.attrs["table_rows"]
    if "table_value" not in op.attrs or {"buffer", "table_selection"} & set(op.attrs):
        return None
    import torch
    # its recorded entries, on the CPU whatever the default device (a meta one builds models without values)
    table = torch.as_tensor(op.attrs["table_value"], dtype=torch.float64, device="cpu")
    layout = op.inputs[0].physical_layout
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


def runtime_leaf(ctx):
    """The value of a selection's leaf at ``ctx``: a feature `Dim`'s size or a graph input's runtime extent."""
    return lambda extent: ctx.size(extent) if isinstance(extent, Dim) else ctx.runtime_size(*extent[1:])
