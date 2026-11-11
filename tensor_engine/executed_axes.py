"""Executed axes: the one map from the axes an op records (torch's: nonnegative from the start, negative from the end; a
select's feature keys; an index) to the axes and index sets of the tensor it executes on. Execution resolves them at
the executed tensor's rank (`at`, `select_index`); certification names them from the end (`from_end`, `select_region`,
`index_region`) and only where that name is exact at every executed rank, else refuses (None).

The graph does not fix a tensor's executed rank: `GraphModel.forward` takes each graph input at whatever leading shape
it is given (dense ``inputs`` unchecked; token encodings built on ``tokens``' shape, with or without a position axis),
and a feature op executes its tensor's dims at the trailing axes, after ``dim() - len(dims)`` leading ones (`features`).
So a negative axis names one executed axis at every rank, a nonnegative one another axis per rank. An op's recorded axes
count in one rank of its input (`recorded_rank`: the traced rank recorded with them, else its recorded layout's).
Certification reads them on the recorded layout of that rank only (`on_input`, `on_layout`: axis links, layouts,
copies); execution resolves every one through `at_input` (`at_rank`, `permutation`, `batch_axis`), which refuses a
nonnegative one at any other rank, so that reading is exact for every execution that runs. `AXIS_ATTRS` lists every op
attribute holding a recorded axis."""
from __future__ import annotations

from fractions import Fraction


def features(n: int) -> tuple[int, ...]:
    """The recorded axes of a tensor's ``n`` feature dims: its trailing ones."""
    return tuple(range(-n, 0))


def at(axes, rank: int) -> tuple[int, ...]:
    """The executed axes of a rank-``rank`` tensor that ``axes`` name (refused: an axis out of range or named twice)."""
    resolved = tuple(a if a >= 0 else rank + a for a in _ints(axes))
    if any(not 0 <= a < rank for a in resolved) or len(set(resolved)) != len(resolved):
        raise ValueError(f"axes {tuple(axes)} name no distinct axes of a rank-{rank} tensor")
    return resolved


def recorded_layout(t) -> tuple:
    """``t``'s recorded executed layout, else the canonical (batch, position, *dims) certification reads in its place."""
    return ("batch", "position", *t.dims) if t.physical_layout is None else tuple(t.physical_layout)


def on_layout(axes, layout) -> tuple[int, ...]:
    """The axes of the recorded ``layout`` that ``axes`` name: exact at every execution (`at_rank`)."""
    return at(axes, len(layout))


def at_rank(axes, recorded: int, rank: int) -> tuple[int, ...]:
    """`at` for axes recorded on a rank-``recorded`` tensor: a nonnegative one names an axis of that rank only, so it is
    refused at another executed rank."""
    if rank != recorded and any(a >= 0 for a in _ints(axes)):
        raise ValueError(f"axes {tuple(axes)} count from the start of the recorded rank-{recorded} layout: another "
                         f"axis of the executed rank-{rank} tensor, refused")
    return at(axes, rank)


def recorded_rank(op) -> int:
    """The executed rank of the op's input its recorded axes count in: the traced rank recorded with them
    (``physical_rank``), else that of the input's recorded layout (`recorded_layout`)."""
    return op.attrs.get("physical_rank", len(recorded_layout(op.inputs[0])))


def on_input(op, axes) -> tuple[int, ...] | None:
    """`on_layout` on the recorded layout of the op's input, what certification reads; None where the op's axes count
    in another rank (`recorded_rank`: a traced rank the layout does not have)."""
    layout = recorded_layout(op.inputs[0])
    return on_layout(axes, layout) if recorded_rank(op) == len(layout) else None


def at_input(op, axes, rank: int) -> tuple[int, ...]:
    """`at_rank` of axes the op records on its input (`recorded_rank`), executed at ``rank``: what execution reads."""
    return at_rank(axes, recorded_rank(op), rank)


def batch_axis(op, axis: int, rank: int) -> int:
    """The executed batch axis ``axis`` the op records on its input: 0, the leading axis, at every rank (the executor's
    tensors lead with their batch); another only at the recorded rank (`at_input`)."""
    return 0 if axis == 0 else at_input(op, (axis,), rank)[0]


def permutation(order, rank: int) -> tuple[int, ...]:
    """A recorded permutation of every axis of a rank-len(``order``) tensor, executed at ``rank``: that rank only."""
    return at_rank(order, len(order), rank)


def from_end(axes) -> frozenset[int] | None:
    """``axes`` as executed axes counted from the end (-1 the last), the same at every executed rank; None where one
    counts from the start (it names another executed axis at another rank)."""
    return frozenset(axes) if all(a < 0 for a in _ints(axes)) else None


def checked_select(select: dict, n: int, name: str) -> dict[int, tuple[Fraction, Fraction]]:
    """A slice's ``select`` (feature dim index -> kept fraction [lo, hi)) with int keys indexing one of ``n`` feature
    dims and exact bounds 0 <= lo <= hi <= 1; refused otherwise."""
    if bad := [k for k in select if type(k) is not int or not 0 <= k < n]:
        raise ValueError(f"{name}: select keys {bad} index no feature dim (an int in [0, {n}))")
    kept = {k: (Fraction(lo), Fraction(hi)) for k, (lo, hi) in select.items()}
    if bad := [k for k, (lo, hi) in kept.items() if not 0 <= lo <= hi <= 1]:
        raise ValueError(f"{name}: select keys {bad} keep no fraction [lo, hi) of [0, 1]")
    return kept


def select_region(select: dict, n: int, name: str) -> dict[int, tuple[Fraction, Fraction]]:
    """The fraction of each executed axis (from the end) a select of the ``n`` trailing feature axes reads."""
    return {features(n)[k]: bounds for k, bounds in checked_select(select, n, name).items()}


def select_index(select: dict, n: int, shape: tuple[int, ...], name: str) -> tuple[slice, ...]:
    """`select_region` at an executed ``shape``: the kept entries [round(lo m), round(hi m)) of each extent m (the
    exact bounds rounded half to even, monotone, so disjoint fractions keep disjoint entries)."""
    index = [slice(None)] * len(shape)
    for axis, (lo, hi) in select_region(select, n, name).items():
        (a,) = at((axis,), len(shape))
        index[a] = slice(round(lo * shape[a]), round(hi * shape[a]))
    return tuple(index)


def index_region(layout, dims: tuple, axis, index) -> dict[int, tuple[Fraction, Fraction]] | None:
    """``x.select(axis, index)``'s read as {axis from the end: [i/n, (i+1)/n)}: only for a negative axis among the
    recorded ``layout``'s trailing feature dims (``dims``, whose extent n is exact), the same executed axis and extent at
    every rank; None otherwise (an unrecorded layout: a permutation upstream moves which dim executes last)."""
    if layout is None or type(axis) is not int or type(index) is not int or not dims:
        return None
    if tuple(layout[len(layout) - len(dims):]) != tuple(dims) or not -len(dims) <= axis < 0:
        return None
    n = dims[axis].extent
    if n is None or not -n <= index < n:
        return None
    i = index % n
    return {axis: (Fraction(i, n), Fraction(i + 1, n))}


def _ints(axes) -> tuple[int, ...]:
    if any(type(a) is not int for a in axes):
        raise ValueError(f"axes {tuple(axes)} are not all ints")
    return tuple(axes)


# every op attribute holding a recorded executed axis (or axes, a permutation, an (axis, index) pair, a `Reduction`),
# by op kind: each is read through this module (tests/test_executed_axes.py executes each at another rank)
AXIS_ATTRS = {
    "bias": ("channel_axis",),
    "concat": ("physical_axis",),
    "feature_reduce": ("reduce_axes",),
    "feature_softmax": ("axis",),
    "gain": ("channel_axis",),
    "mix": ("values_order",),
    "norm": ("over", "channel_axis"),
    "offset": ("buffer_axis", "buffer_order"),
    "position_reduce": ("reduce_axes",),
    "reshape": ("order", "physical_index", "position_index", "source_batch_axis"),
    "rope": ("position_axis",),
    "scale": ("buffer_axis", "buffer_order"),
    "scan": ("axis",),
}
