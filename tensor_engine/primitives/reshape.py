"""reshape: regroup feature dims (same entries, new dims); also a slice of the features (``slice=True``)."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from numbers import Integral

import numpy as np

from .. import core, rulelang
from ..assumptions import SCALED_REGROUP_DIVISIBLE
from ..capture import Law
from ..defn import movement, term
from ..defn.memo import dependent
from ..errors import LimitRefusal, UnlinkedAxes, UnsupportedMeasurementError
from ..graph import Dim, Graph, Tensor, exact_count, position_pick, total_size
from ..lipschitz import UNIT_BOUND, Bound, OpBound, const, extent, feature_axes, least, scaled, trailing
from ..physical_layout import PhysicalLayout, expanded, factors, holds_features
from ..rulelang import DX, G, X, Fail, If, Le, Var, claim, present
from ..index_maps import IndexMap, Map
from .base import (MAPS, NORMALISED, POSITION, SELECTS_ENTRIES,
                   Dependence, Primitive, Sums, Tail, laid_out_pairwise,
                   passes, rescaled)
from .dependence import Gather

OUTPUT_SIZE, INPUT_SIZE = Var("output_size"), Var("input_size")


def _single(axis) -> bool:
    """Whether a physical axis has one entry (an inserted axis: it holds no position)."""
    return isinstance(axis, Integral) and axis == 1


_CHANGED = object()     # an extent `row_major_kept` matches with nothing (a selected axis)


def row_major_kept(before: tuple, after: tuple) -> list[tuple[int, int]]:
    """(input, output) executed axes a row-major regroup of ``before`` into ``after`` keeps: the leading and trailing
    axes of identical extent (the same entry; never "infer", whose extent each side infers), up to the first that
    differs from either end; single-entry axes (`_single`) aside, as they move no entry."""
    def same(a, b) -> bool:
        return a is not _CHANGED and a != "infer" and a == b
    xs, ys = ([k for k, axis in enumerate(layout) if not _single(axis)] for layout in (before, after))
    pairs, left = [], 0
    while left < min(len(xs), len(ys)) and same(before[xs[left]], after[ys[left]]):
        pairs.append((xs[left], ys[left]))
        left += 1
    right = 1
    while right <= min(len(xs), len(ys)) - left and same(before[xs[-right]], after[ys[-right]]):
        pairs.append((xs[-right], ys[-right]))
        right += 1
    return pairs


def _linked(op, before: tuple, after: tuple, pairs) -> list[list]:
    """The links of the executed axis pairs (input, output) that are features on both sides; refused where a pair
    places a feature on a non-feature axis or another dim."""
    def spans(layout):
        offsets, start = [], 0
        for axis in layout:
            count = len(factors(axis))
            offsets.append(range(start, start + count))
            start += count
        return offsets

    left, right = spans(before), spans(after)
    for p, q in pairs:
        if len(left[p]) != len(right[q]):
            raise UnlinkedAxes(f"{op.output.name}: executed axis {p} of {before} becomes axis {q} of {after}, "
                               "packed on one side only")
    pairs = [(i, j) for p, q in pairs for i, j in zip(left[p], right[q])]
    before, after = expanded(before), expanded(after)
    x_at = _features(op.inputs[0], before)
    y_at = _features(op.output, after)
    links = []
    for p, q in pairs:
        if (p in x_at) != (q in y_at) or (p in x_at and before[p] != after[q]):
            raise UnlinkedAxes(f"{op.output.name}: executed axis {p} ({before[p]}) becomes {q} ({after[q]}), "
                               "which the layouts do not record as one feature")
        if p in x_at:
            links.append([("out", y_at[q]), ("in", 0, x_at[p])])
    return links


def _features(t, layout: tuple) -> dict[int, int]:
    """Executed axis -> feature axis of ``t``: the layout's feature entries are its dims in order (else refused)."""
    at = [i for i, a in enumerate(layout) if isinstance(a, Dim)]
    if tuple(layout[i] for i in at) != t.dims:
        raise UnlinkedAxes(f"{t.name}: layout {layout} does not hold its dims {t.dims} in order")
    return {i: k for k, i in enumerate(at)}


@dataclass(frozen=True)
class _Cuts:
    intervals: dict | None
    direct: bool
    eligible: bool


def _selection(op, *, executing=False):
    """Lower coordinate directives once. None is a plain regroup; even
    an empty selection (no recorded intervals) is not a plain regroup."""
    attrs = op.attrs
    if "select" in attrs and "feature_select" in attrs:
        raise ValueError(f"{op.output.name}: multiple feature cut specifications")
    explicit = {"select", "feature_select"} & attrs.keys()
    physical = {"order", "physical_shape", "physical_index"} & attrs.keys()
    actions = len(physical) + int(bool(attrs.get("physical_identity")))
    if actions > 1 or actions and (explicit or "position_index" in attrs):
        raise ValueError(f"{op.output.name}: separate the cut and each physical coordinate change")
    picked = "position_index" in attrs or "physical_index" in attrs
    if not executing and not explicit and not picked and attrs.get("slice"):
        return {}, False
    x, = op.inputs
    layouts = (x.physical_layout, term.placement(x))
    if "batch" in attrs.get("physical_shape", ()):
        axis = attrs.get("source_batch_axis")
        # No recorded roles: the canonical input is (batch, position, *features).
        frames = [layout for layout in layouts if layout is not None] or [("batch", None, *x.dims)]
        if type(axis) is not int or any(not -len(layout) <= axis < len(layout) or layout[axis] != "batch"
                                        for layout in frames):
            raise UnlinkedAxes(f"{op.output.name}: the reshape must read its declared batch coordinate")
    if "position_index" in attrs:
        for rank in {len(layout) for layout in layouts if layout is not None} or {
                len(x.dims) + len(term.leading(x, laid_out_pairwise(x)))}:
            _require_lead(op, rank)
    if not explicit:
        requested = picked or attrs.get("slice")
        return ({} if requested else None), picked or not requested
    raw = attrs.get("select", attrs.get("feature_select"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{op.output.name}: a recorded feature cut needs an interval map")
    selected = dict(raw)
    for k, cut in selected.items():
        if (type(k) is not int or not 0 <= k < len(op.inputs[0].dims)
                or not isinstance(cut, (tuple, list)) or len(cut) != 2
                or not all(isinstance(v, (int, float, Fraction)) and not isinstance(v, bool) for v in cut)
                or not 0 <= cut[0] <= cut[1] <= 1):
            raise ValueError(f"{op.output.name}: invalid feature interval {k!r}: {cut!r}")
        selected[k] = tuple(map(Fraction, cut))
    if selected:
        for t in (x, op.output):
            if t.dims and any(layout is not None and tuple(layout[-len(t.dims):]) != t.dims
                              for layout in (t.physical_layout, term.placement(t))):
                raise UnlinkedAxes(f"{op.output.name}: the feature cut needs trailing feature axes in slot order")
    if executing and "feature_select" in attrs and not core.available():
        raise UnsupportedMeasurementError(f"{op.output.name}: {core.UNAVAILABLE.name}: cannot execute the cut")
    # Eligibility for stronger reads never changes the coordinate instruction.
    eligible = bool(selected) and (core.available() or "select" in attrs and bool(attrs.get("slice")))
    return selected, eligible


def _require_lead(op, rank):
    """The executor applies a position pick after cropping the trailing features."""
    axis, index = position_pick(op.attrs)
    x, = op.inputs
    end = rank - len(x.dims)
    trailing = all(not x.dims or layout is None or tuple(layout[-len(x.dims):]) == x.dims
                   for layout in (x.physical_layout, term.placement(x)))
    if not trailing or not -rank <= axis < rank or axis % rank >= end + int(index is None):
        raise UnlinkedAxes(f"{op.output.name}: position selection must address a lead coordinate, not a feature")


def _cuts(op, *, executing=False):
    """Physical crop intervals (None: not a selection, {}: no known cut).
    A following radix change invalidates independent per-axis relations."""
    selected, eligible = _selection(op, executing=executing)
    if not selected:
        return _Cuts(selected, True, eligible)
    bounds, direct = _intervals(op, tuple(selected.items()))
    return _Cuts(bounds, direct, eligible)


@dependent
def _intervals(op, items):
    from ..defn.reads import interval
    selected = dict(items)
    slots = {lab: i for i, lab in enumerate(term.features(op.inputs[0].dims))}
    moves = [t.ix for t in term.walk(_reshape(op, selected)) if isinstance(t, term.Move)]
    cuts = {slots[ix.axis]: bounds for ix in moves if isinstance(ix, term.Aff)
            and (bounds := interval(ix)) is not None}
    return cuts, not any(isinstance(ix, term.Radix) for ix in moves)


def _channel_block(op):
    """A refactoring identity acts on one physical channel, with digits
    in storage order. Separate axes need a real reshape, not a packed view."""
    x, = op.inputs
    if not op.attrs.get("physical_identity"):
        return True
    changing = x.dims != op.output.dims
    if changing and term.placement(x) is None:
        return False
    frames = set()
    for t in (x, op.output):
        for layout in (t.physical_layout, term.placement(t)):
            if layout is None:
                continue
            if changing:
                axes = [i for i, a in enumerate(layout) if holds_features(a)]
                if len(axes) != 1 or factors(layout[axes[0]]) != t.dims:
                    return False
            # A view may refactor a channel, never a spatial digit.
            frames.add(tuple(None if holds_features(a) else a for a in layout))
    return len(frames) <= 1


def _copied_extents(op):
    """Match the spatial prefix actually copied through a view. An axis
    permutation copies its extents in the same order as its storage axes."""
    x, = op.inputs
    attrs = op.attrs
    if {"position_index", "physical_index", "physical_shape"} & attrs.keys():
        return True
    # Placement names slots; only the physical layout declares lengths.
    before, after = x.physical_layout, op.output.physical_layout
    if before is None or after is None:
        return True
    if "order" in attrs:
        if len(attrs["order"]) != len(before):
            return False
        before = tuple(before[j] for j in attrs["order"])
    return (tuple(a for a in before if not holds_features(a))
            == tuple(a for a in after if not holds_features(a)))


def _bound_frames(op):
    """No row, independence or locality claim may survive a change of
    physical roles between a coordinate action and its declared tensors."""
    from ..defn.reads import frame_matches
    if not _channel_block(op) or not _copied_extents(op):
        return False
    selected, eligible = _selection(op)
    if selected == {} and not eligible:
        return False
    out = _reshape(op, selected)
    return frame_matches(op.output, out.labels) and all(
        frame_matches(op.inputs[t.index], t.labels) for t in term.walk(out) if isinstance(t, term.Input))


def _coordinates(rule, op):
    """One reader over the same coordinate program as the kernel."""
    from ..defn import reads
    from ..defn.memo import term_for
    if not core.available():
        return reads.Coordinates()
    return reads.coordinates(op, term_for(rule, op))


def _same_features(op) -> bool:
    """Whether input and output dims provably hold as many features."""
    x, y = op.inputs[0].dims, op.output.dims
    if x == y:
        return True
    known = all(d.base_size is not None for d in (*x, *y))
    return known and total_size(x) == total_size(y) and math.prod(d.base_size for d in x) == math.prod(
        d.base_size for d in y)


def _pick(x, axis, index):
    src = x.labels[axis]
    if isinstance(index, Integral):
        dst, index = None, int(index)
    else:
        dst = replace(src, name=src.name + ":gather")
        if not isinstance(index, slice):
            index = tuple(index)
    labels = tuple(dst if lab == src else lab for lab in x.labels if lab != src or dst is not None)
    return term.move(labels, term.Gat(src, dst, index), x)


def _digits(x, before, after, targets, extents):
    """Reuse the coordinates that do not enter the changed radix."""
    kept = {q: p for p, q in row_major_kept(before, after)}
    start = len(x.labels) - len(before)
    source = x.labels[start:]
    result = tuple(source[kept[j]] if j in kept else dst for j, dst in enumerate(targets))
    ix = term.Radix(tuple(lab for k, lab in enumerate(source) if k not in kept.values()),
                    tuple(lab for j, lab in enumerate(result) if j not in kept),
                    tuple(n for j, n in enumerate(extents) if j not in kept))
    return term.move(x.labels[:start] + result, ix, x)


def _folded(value, lead, features, dims):
    """The innermost position axis and the features regrouped into a position axis and the output's features (a slice
    without coordinates that may change the feature count: which positions it folds in is not recorded, `_run` refuses
    it); every other prefix axis is kept, as `_run` keeps it where the count is kept."""
    positions = [l for l in lead if l.sort == term.POSITION]
    targets = tuple(replace(l, name=l.name + ":out") for l in term.features(dims))
    if not positions:
        return term.move(lead + targets, term.Radix(features, targets, dims), value)
    inner = positions[-1]
    folded = replace(inner, name=inner.name + ":fold")
    labels = tuple(folded if l == inner else l for l in lead)
    return term.move((*labels, *targets), term.Radix((inner, *features), (folded, *targets), ("infer", *dims)), value)


def _storage(attrs):
    """Without a placement only the permutation's rank or the selected axis is known."""
    if "order" in attrs:
        return tuple(term.Label(f"axis{i}", term.STORAGE) for i in range(len(attrs["order"])))
    if "physical_index" in attrs:
        return movement.at(attrs["physical_index"][0])
    if "source_batch_axis" in attrs:
        return movement.at(attrs["source_batch_axis"])
    return (term.UNPLACED,)


def _physical(op, before):
    attrs = op.attrs
    if "order" in attrs and before is not None and len(before) != len(attrs["order"]):
        before = None
    labels = movement.axes(before, counted=True) if before is not None else _storage(attrs)
    if "order" in attrs:
        return term.move(tuple(labels[j] for j in attrs["order"]), term.Radix((), ()), term.Input(labels, 0))
    if "physical_index" in attrs:
        return _pick(term.Input(labels, 0), *attrs["physical_index"])
    shape = tuple(attrs["physical_shape"])
    batch = labels[attrs["source_batch_axis"]] if "source_batch_axis" in attrs else term.B
    extents = tuple(batch if a == "batch" else a for a in shape)
    targets = tuple(replace(l, attr=("physical_shape", j)) if l.dim else l
                    for j, l in enumerate(movement.axes(shape, tag=":out", counted=True)))
    if before is None:
        return term.move(targets, term.Radix(labels, targets, extents), term.Input(labels, 0))
    shared = {i: targets[j] for i, j in row_major_kept(before, shape) if targets[j].dim}
    x = term.Input(tuple(shared.get(i, lab) for i, lab in enumerate(labels)), 0)
    return _digits(x, before, shape, targets, extents)


def _view(op):
    """An unchanged physical channel with a different factorization."""
    x, y = op.inputs[0], op.output
    if (layout := term.placement(x)) is not None:
        labels = movement.axes(layout)
    else:
        packed = term.Label("storage", term.FEATURE, packed=term.features(x.dims))
        labels = (term.B, packed, term.UNPLACED)
    value = term.Input(labels, 0)
    channels = tuple(l for l in labels if l.sort == term.FEATURE)
    if x.dims == y.dims:
        return value
    features = term.features(y.dims)
    channel = features[0] if len(features) == 1 else term.Label("channels", term.FEATURE, packed=features)
    out = tuple(channel if l == channels[0] else l for l in labels if l not in channels[1:])
    return term.move(out, term.Radix(channels, (channel,), ("infer",)), value)


def _reshape(op, selection):
    x, dims, attrs = op.inputs[0], op.output.dims, op.attrs
    selected = selection or {}
    if attrs.get("physical_identity"):
        return _view(op)
    if {"order", "physical_shape", "physical_index"} & attrs.keys():
        # A placement carries roles, not lengths. Bind from the actual
        # extent expressions when present; both frames are checked below.
        return _physical(op, x.physical_layout if x.physical_layout is not None else term.placement(x))
    pairwise = "position_index" in attrs and laid_out_pairwise(x)
    lead = term.leading(x, pairwise)
    axis, index = position_pick(attrs) or (None, None)
    if axis is not None and term.UNPLACED in lead:
        lead = movement.at(axis if axis >= 0 else axis + len(x.dims))
    features = term.features(x.dims)
    value = term.Input(lead + features, 0)
    if selection == {} and "position_index" not in attrs and not _same_features(op):
        return _folded(value, lead, features, dims)
    # A single cut with every other axis unchanged already has the requested feature shape.
    direct = len(selected) == 1 and len(x.dims) == len(dims) and all(
        j in selected or d == dims[j] for j, d in enumerate(x.dims))
    for k, (lo, hi) in selected.items():
        src = features[k]
        dst = term.Label(f"range{k}", term.FEATURE, dims[k] if direct else None)
        bounds = term.Aff(src, dst, lo=("mul", -1, ("round", src, lo)),
                          hi=("add", ("round", src, hi), ("mul", -1, src)))
        value = term.move(tuple(dst if l == src else l for l in value.labels), bounds, value)
    if axis is not None and index is None:
        # The executor inserts before the addressed slot; the old axis is still present.
        at = axis % len(value.labels)
        unit = term.Label("insert", term.POSITION, extent=1, width=1)
        value = term.move((*value.labels[:at], unit, *value.labels[at:]), term.Bc(unit, 1), value)
    elif index is not None:
        value = _pick(value, axis, index)
    if direct:
        return value
    before = tuple(_CHANGED if k in selected else d for k, d in enumerate(x.dims))
    targets = tuple(replace(l, name=l.name + ":out") for l in term.features(dims))
    return _digits(value, before, dims, targets, dims)


def _view_value(op, value, ctx):
    """A physical identity that changes logical factors must discharge the
    same digit-volume equation as a reshape, even though torch sees no move."""
    x, = op.inputs
    before = math.prod(ctx.size(d) for d in x.dims)
    after = math.prod(ctx.size(d) for d in op.output.dims)
    # The unchanged tensor has to realize each storage axis, not
    # only the product of all channel extents.
    def agrees(n, axis):
        extent = math.prod(ctx.size(d) for d in factors(axis)) if holds_features(axis) else exact_count(axis)
        return extent is None or n == extent

    matches = all(
        len(layout) == value.ndim and all(agrees(n, axis) for n, axis in zip(value.shape, layout))
        for t in (x, op.output) for layout in (t.physical_layout, term.placement(t)) if layout is not None)
    if before != after or not matches:
        raise ValueError(f"{op.output.name}: feature volume {before} cannot become {after} on storage {value.shape}")
    return value


def _run(op, xs, ctx):
    select = _cuts(op, executing=True).intervals
    if op.attrs.get("physical_identity"):
        return _view_value(op, xs[0], ctx)
    sizes = [ctx.size(d) for d in op.output.dims]
    if "order" in op.attrs:
        return xs[0].permute(op.attrs["order"])
    if "physical_shape" in op.attrs:
        from ..defn.run import executed_extent
        shape = [-1 if value == "infer" else value if value == "batch" else executed_extent(value, ctx)
                 for value in op.attrs["physical_shape"]]
        if "batch" in shape:
            batch = shape.index("batch")
            shape[batch] = xs[0].shape[op.attrs["source_batch_axis"]]
        known_size = math.prod(value for value in shape if value != -1)
        if -1 not in shape and known_size != xs[0].numel():
            raise ValueError(
                f"{op.output.name}: input has {xs[0].numel()} elements, but traced reshape requires {known_size}")
        return xs[0].reshape(*shape)
    value = xs[0]
    if "physical_index" in op.attrs:
        axis, index = op.attrs["physical_index"]
        return value.select(axis, index)
    if select:
        # Feature indices are recorded in the original executor layout; slice them before an integer
        # position selector can remove an axis and shift those indices.
        from ..defn.extents import crop_grid
        lead = value.dim() - len(op.inputs[0].dims)
        for k, cut in select.items():
            crop_grid(op.inputs[0].dims[k], cut, value.shape[lead + k])
        kept = [slice(round(select[k][0] * n), round(select[k][1] * n)) if k in select else slice(None)
                for k, n in enumerate(value.shape[lead:])]
        value = value[(*[slice(None)] * lead, *kept)]
    if "position_index" in op.attrs:
        _require_lead(op, value.ndim)
        axis, index = position_pick(op.attrs)
        kept = [slice(None)] * value.ndim
        kept[axis] = index
        value = value[tuple(kept)]
    if "position_index" in op.attrs or select:
        shape = (*value.shape[:value.ndim - len(op.inputs[0].dims)], *sizes)
        if math.prod(shape) != value.numel():
            raise ValueError(f"{op.output.name}: sliced feature reshape requires {shape}, "
                             f"but the input has {value.numel()} elements")
        return value.reshape(*shape)
    prefix_rank = xs[0].dim() - len(op.inputs[0].dims)
    features = math.prod(xs[0].shape[prefix_rank:])
    if select is not None and math.prod(sizes) != features:
        # which features it keeps (or which positions it folds in) is not recorded
        raise UnsupportedMeasurementError(f"slice {op.output.name} changes the number of features "
                                          f"({features} -> {math.prod(sizes)}): not executed")
    return xs[0].reshape(*xs[0].shape[:prefix_rank], *sizes)


def _execute(op, xs, ctx):
    """Verify every declared fixed spatial extent, including copied
    coordinates. Dynamic coordinates use their runtime shape equations."""
    from ..defn.run import grid_matches
    value = _run(op, xs, ctx)
    # A pick can remove a batch axis; unlike a broadcast the two
    # layouts need not use the same batch digit.
    for t, actual in ((op.inputs[0], xs[0]), (op.output, value)):
        if not grid_matches(t, actual, ctx, {}):
            raise ValueError(f"{op.output.name}: feature or spatial extents disagree with the executed layout of {t.name}")
    return value


class Reshape(Gather, Primitive):
    kind = "reshape"
    assumes = ()
    sums_operands = False
    unit_constant = False

    def first_step_profile(self, op):
        return MAPS     # `Stat.profile`: a selection pads it; a regroup keeps its order

    def axis_links(self, op):
        """From the executed index map (`run`). A permutation, a select or a traced ``physical_shape`` (row-major,
        keeping its end axes of identical extent) reads the recorded layout. A permutation needs only placement.
        With neither, try canonical (batch, position, *dims) only where that keeps every distinct feature.
        The feature reshape regroups the trailing len(dims) axes (refused if a recorded layout does not end in them);
        a ``physical_identity`` view relates two row-major views of one storage."""
        x, y = op.inputs[0], op.output
        if op.attrs.get("physical_identity"):
            if not _bound_frames(op):
                return []
            return [[("out", q), ("in", 0, p)] for p, q in row_major_kept(x.dims, y.dims)]
        if not {"order", "physical_shape", "physical_index"} & set(op.attrs):
            # `run`'s feature reshape: the trailing len(dims) axes regrouped, row-major, a selected axis changed
            layout = x.physical_layout
            if layout is not None and tuple(layout[len(layout) - len(x.dims):]) != x.dims:
                raise UnlinkedAxes(f"{y.name}: {x.name}'s features are not its trailing axes in {layout}")
            if not _bound_frames(op):
                return []
            selected = _cuts(op).intervals or {}
            features = tuple(_CHANGED if k in selected else d for k, d in enumerate(x.dims))
            return [[("out", q), ("in", 0, p)] for p, q in row_major_kept(features, y.dims)]
        before = x.physical_layout if x.physical_layout is not None else x.placement
        if before is not None and (x.physical_layout is not None or "order" in op.attrs):
            links = self._executed_links(op, tuple(before))
            if (y.physical_layout is not None or y.placement is not None) and not _bound_frames(op):
                return []
            return links
        why = f"{y.name}: {x.name}'s executed layout is not recorded, and the canonical one "
        if len(set(x.dims)) < len(x.dims):      # which of two same dims is which is the layout's alone
            raise UnlinkedAxes(f"{why}cannot tell its repeated dims apart")
        try:
            links = self._executed_links(op, ("batch", "position", *x.dims))
        except UnlinkedAxes as error:
            raise UnlinkedAxes(f"{why}contradicts it ({error})") from error
        if {s[2] for group in links for s in group if s[0] == "in"} != set(range(len(x.dims))):
            raise UnlinkedAxes(f"{why}would not keep every feature (a conv's output, e.g., is not canonical)")
        return links

    def _executed_links(self, op, before: tuple) -> list[list]:
        """`axis_links` of a permutation, a select or a traced regroup, on the executed input layout ``before``."""
        y = op.output
        if "order" in op.attrs:
            order = op.attrs["order"]
            if len(order) != len(before):
                raise UnlinkedAxes(f"{y.name}: order {order} does not permute {before}")
            after = tuple(before[i] for i in order)
            return _linked(op, before, after, [(order[m], m) for m in range(len(after))])
        if "physical_shape" in op.attrs:       # the output's executed layout: its feature entries are its axes
            after = tuple(op.attrs["physical_shape"])
            placed = [[("out", k), ("attr", "physical_shape", q)] for q, k in _features(y, after).items()]
            return _linked(op, before, after, row_major_kept(before, after)) + placed
        removed = op.attrs["physical_index"][0] % len(before)        # a select
        after = before[:removed] + before[removed + 1:]
        return _linked(op, before, after, [(p if p < removed else p + 1, p) for p in range(len(after))])

    builders = ("reshape", "slice")

    sums = Sums.NONE  # regroups entries

    def index_map(self, op):
        x, = op.inputs
        selection = _cuts(op)
        if not selection.direct or not selection.eligible or not _bound_frames(op):
            return IndexMap((Map("top", "top", unsure=True),), None)
        facts = _coordinates(self, op)
        # A recorded interval is still part of the declaration without the core;
        # it cannot then support a positive read.
        features = tuple(("take", op.output.dims[j], x.dims[j], lo, hi)
                         for j, (lo, hi) in (selection.intervals or {}).items())
        rows = None
        if not core.available():
            relation = Map("top", "top", unsure=True)
        elif facts.selection is not None:
            relation = facts.selection
            if laid_out_pairwise(x):
                relation = replace(relation, unsure=True)
        elif facts.same_rows and facts.independent and selection.intervals != {}:
            relation = Map()
            rows = 1
        elif facts.view:
            relation = Map("regroup", "gather", moves=not facts.same_rows)
        elif facts.bijective:
            keys = "top" if laid_out_pairwise(x) else "identity"
            relation = Map(("window", True), keys, moves=True, covers=keys == "identity" and facts.single)
        else:
            relation = Map("top", "top", unsure=True)
        view = facts.view and facts.independent and selection.intervals != {}
        premises = (SCALED_REGROUP_DIVISIBLE,) if any(g.scaled for g in facts.regroups) else ()
        return IndexMap((replace(relation, passes=facts.passes, features=features, regroups=facts.regroups,
                                 assumes=premises),), rows, uniform=view, origins=(0,) if view else ())

    @staticmethod
    def reshape(graph: Graph, x: Tensor, dims: tuple[Dim, ...], name: str, order=None) -> Tensor:
        """Regroup feature dims, e.g. ``(heads, head_dim) -> (d_model,)``; sizes must match."""
        if total_size(dims) != x.size:
            raise ValueError(f"reshape of {x.name}: size {total_size(dims)} != {x.size}")
        order = None if order is None else tuple(order)
        if order is not None and sorted(order) != list(range(len(order))):
            raise ValueError(f"reshape of {x.name}: order {order} is not a permutation")
        # A feature-only order is relative to the trailing feature block.
        # Expand it before lowering so execution and analysis see the same permutation.
        layout = term.placement(x)
        if order is not None and layout is not None and len(order) == len(x.dims) < len(layout):
            start = len(layout) - len(order)
            if layout[start:] == x.dims:
                order = (*range(start), *(start + i for i in order))
        attrs = {} if order is None else {"order": order}
        output = graph._op(Reshape.kind, (x,), dims, name, **attrs)
        if x.placement is not None and order is not None and len(order) == len(x.placement):
            output.placement = tuple(x.placement[k] for k in order)
        return output

    @staticmethod
    def slice(graph: Graph, x: Tensor, dims: tuple[Dim, ...], name: str, select: dict | None = None,
              position_index=None) -> Tensor:
        """Select fractional feature ranges or positions, then regroup into the output dimensions."""
        attrs = {} if select is None else {"select": dict(select)}
        if position_index is not None:
            if not (isinstance(position_index, tuple) and len(position_index) == 2
                    and isinstance(position_index[0], int)):
                raise ValueError(f"{name}: position_index must be (axis, index), got {position_index!r}")
            index = position_index[1]
            if not isinstance(index, slice) and (np.asarray(index).dtype == bool or isinstance(index, (list, tuple))
                                                 and any(isinstance(k, (bool, np.bool_)) for k in index)):
                raise ValueError(f"{name}: a boolean position index; a mask enters as the table of the positions it "
                                 "keeps, checked against the axis extent (`frontend._mask_positions`)")
            attrs["position_index"] = position_index
        return graph._op(Reshape.kind, (x,), dims, name, slice=True, **attrs)

    # ----- theory: a bijection of the entries (`reshape`), or a selection (`slice`) ------------------------------------
    # the backward scatters the output gradient (adds it, at a repeated index)
    rule_set = rulelang.RuleSet(
        "reshape",
        forward=If(SELECTS_ENTRIES, claim("SELECT_FORWARD", x=X), claim("RESHAPE_FORWARD", x=X)),
        delta=If(SELECTS_ENTRIES, present("SELECT_FORWARD", x=DX), present("RESHAPE_FORWARD", x=DX)),
        backward=(If(Le(OUTPUT_SIZE, INPUT_SIZE),
                     If(SELECTS_ENTRIES,
                        claim("SELECT_BACKWARD_SCATTER", g=G, output_size=OUTPUT_SIZE, input_size=INPUT_SIZE),
                        claim("RESHAPE_BACKWARD_SCATTER", g=G, output_size=OUTPUT_SIZE, input_size=INPUT_SIZE)),
                     Fail("{name}: the scatter backward needs an injective selection, but the output outgrows "
                          "the input")),))
    claims = rule_set.claims()

    def local_along(self, op, dim, index):
        facts = _coordinates(self, op)
        if not facts.view:
            return None
        if dim in facts.kept:
            return True
        if facts.bijective and dim not in op.output.dims:
            return False
        return None

    def keeps_entries(self, op):
        return _coordinates(self, op).bijective

    def entry_tail(self, op, tails):
        facts = _coordinates(self, op)
        x, = op.inputs
        if (facts.selection is not None and facts.independent and x.dims == op.output.dims
                and all(d in facts.kept for d in x.dims)):
            return tails[0]
        kept = super().entry_tail(op, tails)
        if kept is None:
            return None
        if kept.law == NORMALISED:
            return kept if facts.view and set(kept.over) <= facts.kept else None
        if facts.same_rows and facts.independent and frozenset(x.dims) <= kept.along:
            return Tail(kept.law, frozenset(op.output.dims))
        return Tail(kept.law, kept.along & facts.kept if facts.view else frozenset())

    def rescaling(self, op):
        return rescaled(op, {0: 1})        # moves, selects or windows entries (a pool: an average or a max)


    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()     # its input's entries regrouped, selected or rearranged

    def capture_law(self, op, laws, scales):
        return Law.UNKNOWN if "position_index" in op.attrs else laws[0]

    def invariance(self, op, out, copies):
        return [passes(out, {POSITION} if _coordinates(self, op).independent else ())]

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def lipschitz_layouts(self, op):
        return True                    # reads its layouts

    def lipschitz(self, op, xs, weight, ctx):
        x = xs[0]
        n_in, n_out = extent(ctx, op.inputs[0].dims), extent(ctx, op.output.dims)
        touched = _touched(op, n_in, n_out)
        order = op.attrs.get("order")
        if x.norm == "keys_l1" and order is not None and any(
                order[i] != i for i in range(len(order)) if i - len(order) not in feature_axes(op.output)):
            touched = None                            # the key axis may move: its row sums are not kept
        if touched is None:
            # entries moved across slots (or selected), or the slots permuted: each is one of the example's, so the
            # largest is kept
            return OpBound(("max",), (const(1.0),), x.size_in("max"), "max", keys=x.keys)
        same = (n_in.value, n_in.scale) == (n_out.value, n_out.scale)
        if same and (touched.value, touched.scale) == (UNIT_BOUND.value, UNIT_BOUND.scale):
            return scaled(x)                          # a slot's entries regrouped
        # an output slot holds entries of at most `touched` input slots: ms(y) <= touched n_in ms(x) / n_out
        k = (touched * n_in / n_out) ** 0.5
        return OpBound(("rms",), (k,), least(k * x.size_in("rms"), x.size_in("max")), keys=x.keys,
                       also={"max": x.size_in("max")})

    def defn(self, op):
        selection, eligible = _selection(op)
        # A physical shape, permutation or bare identity cannot establish
        # that a separately requested, unrecorded selection kept all entries.
        recorded = eligible and _channel_block(op) and _copied_extents(op) and (
            not op.attrs.get("physical_identity") or _same_features(op))
        return term.Defn(_reshape(op, selection), lambda xs, w, ctx: _execute(op, xs, ctx),
                         coordinates_recorded=recorded)

    limit_masked = True

    def limit(self, op, model, xs, layer, name):
        from ..tp.tape import regroup
        layouts = [t.physical_layout for t in (op.inputs[0], op.output)]
        if any(layout is not None and any(len(factors(axis)) > 1 for axis in layout) for layout in layouts):
            if xs[0].mask is not None:
                raise LimitRefusal(f"{name}: a masked tensor through a packed physical layout has no limit rule")
            source, target = (PhysicalLayout(t, model) for t in (op.inputs[0], op.output))
            return model.linear_map(op, xs[0], lambda value: target.tape(_run(op, [source.physical(value)], model.ctx)),
                                    name)
        fn = model.fn(op)
        if op.inputs[0].physical_layout is None and xs[0].pairwise:
            if "physical_index" in op.attrs:
                raise LimitRefusal(f"{name}: a pairwise tensor's physical index requires a physical layout")
            if tuple(op.attrs.get("order", (0, 1, 2))[:3]) != (0, 1, 2):
                raise LimitRefusal(f"{name}: moving pairwise position axes requires a physical layout")
            selected = position_pick(op.attrs)      # an integer index removes its axis
            removed = {selected[0] % len(xs[0].axes)} if selected and _is_integer(selected[1]) else set()
            axes = (*(a for i, a in enumerate(("B", "P", "K")) if i not in removed), *op.output.dims)
            model_axes = ("B", "P", "K", *op.inputs[0].dims)
            out = model.fixed_map(xs[0], fn, axes, name, expected_axes=model_axes,
                                  segments=regroup(op, model.layout.base))
            if out.shape[:3 - len(removed)] != tuple(n for i, n in enumerate(xs[0].shape[:3]) if i not in removed):
                raise LimitRefusal(f"{name}: a physical_shape must keep the leading (B, P, K) axes")
        else:
            out = model.linear_map(op, xs[0], fn, name)
        if xs[0].mask is not None:
            out.mask = fn(xs[0].mask)
        return out

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef


def _is_integer(index) -> bool:
    return isinstance(index, Integral) and not isinstance(index, bool)


def _touched(op, n_in: Bound, n_out: Bound) -> Bound | None:
    """The most input slots one output slot takes entries from (in `Reshape.run`'s order of variants), or None where
    entries may cross slots untracked; ``n_in`` / ``n_out``: the slots' entries (`lipschitz.extent`)."""
    x, y, attrs = op.inputs[0], op.output, op.attrs
    fx, fy = feature_axes(x), feature_axes(y)
    if attrs.get("physical_identity"):
        return UNIT_BOUND if fx == fy else None           # the same executed tensor
    if "order" in attrs:                              # a permutation of the axes
        rank = len(attrs["order"])
        return UNIT_BOUND if sorted(attrs["order"].index(rank + f) for f in fx) == [rank + f for f in fy] else None
    if fx != trailing(x) or fy != trailing(y) or {"position_index", "physical_index"} & set(attrs):
        return None
    if "physical_shape" in attrs:
        if attrs.get("source_batch_axis") != 0 or attrs["physical_shape"][0] != "batch":
            return None
        # per example the slots are consecutive blocks of n_in (n_out) entries: a block of n_out starting at a
        # multiple of gcd(n_in, n_out) meets at most ceil((n_in - gcd + n_out) / n_in) blocks of n_in, Theta(1) where
        # n_out grows no faster than n_in, Theta(n_out / n_in) where n_in grows no faster than n_out
        a, b = int(n_in.value), int(n_out.value)
        count = -(-(a - math.gcd(a, b) + b) // a)
        if a == b and n_in.scale == n_out.scale:
            return UNIT_BOUND                             # equal slots at every shape: one each
        if n_out.scale.le(n_in.scale):
            return const(count)
        if n_in.scale.le(n_out.scale):
            return const(count, n_out.scale - n_in.scale)
        return const(count, f"{op.output.name}: slots of incomparable growth regrouped")
    if _cuts(op).intervals is not None and len(y.dims) > len(x.dims):
        return None                                   # the regroup may fold positions in
    return UNIT_BOUND                                     # a regroup (or a feature selection) within the slot
