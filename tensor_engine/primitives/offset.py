"""Scalar and recorded fixed-table offsets."""
from __future__ import annotations

import math

from .. import provenance
from ..buffers import BufferFamily
from ..capture import shifted
from ..errors import DerivationError, FirstStepRefused, LimitRefusal, UnsupportedMeasurementError
from ..graph import Dim, Graph, Tensor, count_value
from ..defn import rules as exponents
from ..defn import pointwise, term
from .base import SHIFTS, Dependence, Primitive, Sums, loaded_table_tail, passes


def _entries(value):
    """Own mutable arrays and spell real scalar leaves exactly, before graph edit tracking."""
    import numpy as np
    if callable(value):
        return value
    if isinstance(value, np.ndarray):
        value = np.asarray(value)
        return list(map(_entries, value)) if value.ndim else _entries(value[()])
    if type(value) in (tuple, list):
        return type(value)(map(_entries, value))
    if isinstance(value, np.floating):
        number = float(value)
        return number if number == value else value
    if isinstance(value, np.generic) and value.dtype.kind in "biu":
        return value.item()
    return value


def _expression(x, c):
    return term.co("add", x, c)


class Offset(Primitive):
    kind = "offset"
    rule_set, assumes, _ = exponents.arithmetic(kind, _expression, term.Input((), 0), term.Const((), 1.))
    claims = rule_set.claims()
    sums_operands = False
    unit_constant = False
    equivariant = True

    builders = ("offset",)

    def defn(self, op):
        if len(op.inputs) != 1:
            return None
        x, = pointwise.inputs(op)
        c = term.Const((), float(op.attrs["value"])) if "value" in op.attrs else fixed_table(op, x)
        out = _expression(x, c)
        return term.Defn(out, lambda xs, w, ctx: xs[0] + _constant(op, xs[0], ctx), origins=(0,))

    sums = Sums.NONE  # adds a fixed table elementwise

    @staticmethod
    def offset(graph: Graph, x: Tensor, name: str, value: float | None = None, table: str | None = None,
               buffer: str | None = None, family: BufferFamily | None = None,
               physical_rank: int | None = None, table_value: list | None = None) -> Tensor:
        """``x + c`` with a fixed nonzero constant c (e.g. the 1 in AdaNorm's ``1 + scale``, an eps). At the
        level of exponents any fixed nonzero constant is O(1), whatever its magnitude (a constant factor, like
        a fixed multiplier, is below the engine's resolution): the output is max(x, 1), the constant
        dominating once x is smaller. ``value`` records c, or ``table`` names a fixed table of O(1) entries
        added instead (e.g. a buffer), for an executor (not used by the derivation). ``buffer`` names a fixed buffer
        of the executor's ``physical_rank`` axes, its trailing ones in x's executed order, whose values the executor
        samples from the declared width ``family`` (`BufferFamily`). ``table_value``: the table's entries over x's
        dims (a trace records them in x's executed layout)."""
        if (buffer is None) != (family is None) or (buffer is None) != (physical_rank is None):
            raise ValueError(f"{name}: a buffer needs its name, family and physical rank together")
        if table_value is not None:
            if table is None:
                raise ValueError(f"{name}: table values need the table's name")
            table_value = _entries(table_value)
        if value is not None and (table or buffer) is not None:
            raise ValueError(f"{name}: an offset adds a scalar or a table, not both")
        # a buffer is a table: `table` marks entries that may differ between slices (`equivariant_at`, `added_table`)
        attrs = {k: v for k, v in (("value", value), ("table", table or buffer), ("buffer", buffer),
                                   ("buffer_family", family), ("physical_rank", physical_rank),
                                   ("table_value", table_value)) if v is not None}
        if buffer is not None:
            attrs["buffer_order"] = list(range(physical_rank))
        return graph._op(Offset.kind, (x,), x.dims, name, **attrs)

    def capture_law(self, op, laws, scales):
        return shifted(laws[0])

    entry_tail = loaded_table_tail

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()     # its input plus a constant

    def invariance(self, op, out, copies):
        return [passes(out, SHIFTS)]        # (x + s) + c = (x + c) + s: the identity Jacobian passes every shift

    def init_parity(self, op, xs, sweep):
        return provenance.par_merge(xs[0], {})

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

    def conformance_case(self):
        from functools import partial
        from ..validate import SMALL_SIZES, ConformanceCase, powered_seeds
        from .hyper_residual import conformance_graph
        # an identity table as a stream mixing (hyper-connections' I + D), D's logits scaled by an O(1) 0.1: at D =
        # Theta(1) the sizes cross from D to I inside the ratios. Below width 128 delta head is short of its head
        # update. Depth over 8..32 blocks: from 8 the depth-summed disagreement separates from one block's; at 64
        # float32 leaves S_pre's gradient (the projected disagreement) a ~1e-3 residue of the mean's cancellation,
        # unread as damped
        return ConformanceCase(graph=partial(conformance_graph, near_identity=True, streams=4, logit_scale=0.1),
                               allowance=SMALL_SIZES, axes=("width", "depth"), optimizers=("adam", "muon"),
                               kwargs=(("base", {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}),
                                       ("ratios", (4, 8, 16, 32)),
                                       ("base_depth", {"stream": 2}), ("batch", 2), ("seq", 4),
                                       ("seeds", powered_seeds(63)), ("gradient_scale", "init"),
                                       ("init_independent_of", ())),
                               axis_ratios=(("depth", (4, 8, 16)),))


def fixed_table(op, x, floor=None):
    """An input-layout table: recorded values, or a buffer or runtime selection read at runtime extents (``floor``: a
    buffer's stated one; a selection's recorded source holds every entry it reads)."""
    source = term.Table(op.attrs.get("table"))
    if "table_value" in op.attrs and not {"table_selection", "buffer"} & op.attrs.keys():
        import numpy as np
        table = op.attrs["table_value"]
        try:
            rank = np.ndim(table)
        except ValueError as e:
            raise DerivationError(f"{op.output.name}: a recorded table must be rectangular") from e
        return term.Const(x.labels[len(x.labels) - rank:], table, table=source)   # broadcast over the rest

    def value(ctx, whole=False):
        import torch
        return _constant(op, torch.empty((), dtype=ctx.dtype), ctx, whole)

    return term.Buf(x.labels, term.FixedRead(value), floor, None if "buffer" in op.attrs else op.attrs.get("table_value"),
                    whole=lambda ctx: value(ctx, True), table=source)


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
