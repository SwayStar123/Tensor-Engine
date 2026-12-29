"""reshape: regroup feature dims (same entries, new dims); also a slice of the features (``slice=True``)."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from numbers import Integral

import numpy as np

from .. import rulelang
from ..assumptions import SCALED_REGROUP_DIVISIBLE
from ..capture import Law
from ..defn import movement, term
from ..defn.memo import dependent
from ..errors import LimitRefusal, UnlinkedAxes, UnsupportedMeasurementError
from ..exponents import ONE
from ..graph import Dim, Graph, Tensor, count_value, exact_count, position_pick, total_size
from ..lipschitz import UNIT_BOUND, Bound, OpBound, const, extent, feature_axes, least, scaled, trailing
from ..physical_layout import PhysicalLayout, expanded, factors, holds_features
from ..rulelang import DX, G, X, Fail, If, Le, Var, claim, present
from ..index_maps import IndexMap, Map, Regroup
from .base import (MAPS, NORMALISED, POSITION, SELECTS_ENTRIES,
                   Dependence, Primitive, Sums, Tail, laid_out_pairwise,
                   passes, rescaled)
from .dependence import Gather

OUTPUT_SIZE, INPUT_SIZE = Var("output_size"), Var("input_size")


def _single(axis) -> bool:
    """Whether a physical axis has one entry (an inserted axis: it holds no position)."""
    return isinstance(axis, Integral) and axis == 1


def _positions_kept(before, after) -> bool:
    """Whether two physical layouts are one prefix of position axes (no feature `Dim`; single entries aside) followed
    by feature dims only."""
    if before is None or after is None:
        return False
    starts = [next((k for k, axis in enumerate(layout) if isinstance(axis, Dim)), len(layout))
              for layout in (before, after)]
    prefixes = [[axis for axis in layout[:start] if not _single(axis)] for layout, start in zip((before, after), starts)]
    return "infer" not in prefixes[0] and prefixes[0] == prefixes[1] and all(
        isinstance(axis, Dim) for layout, start in zip((before, after), starts) for axis in layout[start:])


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


def _selected(op) -> tuple:
    """A position selection's (axis, index); (None, None) for none."""
    return position_pick(op.attrs) or (None, None)


@dataclass(frozen=True)
class _Cuts:
    intervals: dict | None
    direct: bool
    eligible: bool
    position_only: bool

    @property
    def reading(self):
        return self.intervals if self.eligible else {}


def _selection(op, *, executing=False):
    """Lower coordinate directives once. None is a plain regroup; even
    an empty selection (no recorded intervals) is not a plain regroup."""
    from .. import core
    attrs = op.attrs
    if "select" in attrs and "feature_select" in attrs:
        raise ValueError(f"{op.output.name}: multiple feature cut specifications")
    explicit = {"select", "feature_select"} & attrs.keys()
    physical = {"order", "physical_shape", "physical_index"} & attrs.keys()
    actions = len(physical) + int(bool(attrs.get("physical_identity")))
    if actions > 1 or actions and (explicit or "position_index" in attrs):
        raise ValueError(f"{op.output.name}: separate the cut and each physical coordinate change")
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
        picked = "position_index" in attrs or "physical_index" in attrs
        requested = picked or attrs.get("slice")
        return ({} if requested else None), picked or not requested, "position_index" in attrs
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
    return selected, eligible, False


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
    selected, eligible, pure = _selection(op, executing=executing)
    if not selected:
        return _Cuts(selected, True, eligible, pure)
    bounds, direct = _intervals(op, tuple(selected.items()))
    return _Cuts(bounds, direct, eligible, pure)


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
    selected, eligible, _ = _selection(op)
    if selected == {} and not eligible:
        return False
    out = _reshape(op, selected)
    return frame_matches(op.output, out.labels) and all(
        frame_matches(op.inputs[t.index], t.labels) for t in term.walk(out) if isinstance(t, term.Input))


def _keeps_positions(op) -> bool:
    """Whether the output at each position regroups the input's entries at that position only."""
    x, attrs = op.inputs[0], op.attrs
    if not _bound_frames(op):
        return False
    if attrs.get("physical_identity"):
        return True
    if {"position_index", "physical_index"} & set(attrs) or _cuts(op).reading == {}:
        return False                        # may select positions
    layout = x.physical_layout
    if "order" in attrs and (layout is None or len(attrs["order"]) != len(layout) or _moves_positions(
            attrs["order"], layout)):
        return False                        # moves a position axis
    return "physical_shape" not in attrs or _positions_kept(layout, op.output.physical_layout) or _is_view(op)


def _same_stride(before, after, dim):
    """Cancel common factors in the exact physical suffix, never just
    coincident base sizes or equal scaling powers."""
    left, right = (Counter(layout[layout.index(dim) + 1:]) for layout in (before, after))
    # "infer" is a fresh variable at each occurrence, never an identity.
    if any(not isinstance(e, (Dim, int)) for tail in (left, right) for e in tail):
        return None
    residual = (left - right, right - left)
    if len({sum((e.size for e in t.elements() if isinstance(e, Dim)), ONE) for t in residual}) > 1:
        return False
    if any(isinstance(e, Dim) and e.extent is None for t in residual for e in t):
        return None
    return len({math.prod(e if isinstance(e, int) else e.extent for e in t.elements()) for t in residual}) == 1


def _coordinates_kept(op) -> bool:
    """Each shared, unambiguous feature keeps its exact stride."""
    x, y = op.inputs[0].dims, op.output.dims
    if "physical_shape" in op.attrs and set(x).intersection(y):
        # The physical radix, not the logical shape, decides whether the
        # shared feature labels are point reads (Term.passes_shared).
        from ..defn import reads
        body = term.Defn(_reshape(op, _selection(op)[0]))
        if not reads.reads(op, body).index_map.inputs[0].passes:
            return False
    return all(_same_stride(x, y, d) is True and all(e.base_size is not None for e in x[x.index(d) + 1:])
               for d in x if d in y and x.count(d) == y.count(d) == 1)


def _same_features(op) -> bool:
    """Whether input and output dims provably hold as many features."""
    x, y = op.inputs[0].dims, op.output.dims
    if x == y:
        return True
    known = all(d.base_size is not None for d in (*x, *y))
    return known and total_size(x) == total_size(y) and math.prod(d.base_size for d in x) == math.prod(
        d.base_size for d in y)


def _is_view(op) -> bool:
    """Whether the regroup only inserts or drops single-entry axes: every other executed axis pairs with its own."""
    before, after = op.inputs[0].physical_layout, op.output.physical_layout
    if after is None:
        return False
    if before is None:      # an unrecorded layout is (batch, one position axis, the dims)
        before = ("batch", next((a for a in after if not isinstance(a, Dim) and a != "batch" and not _single(a)), 0),
                  *op.inputs[0].dims)
    kept = len(row_major_kept(before, after))
    return kept == sum(not _single(a) for a in before) == sum(not _single(a) for a in after)


def _swaps_positions(order, layout) -> bool:
    """Whether an axis order permutes the position axes (no feature `Dim`, the batch axis aside) among themselves."""
    positional = [k for k in order
                  if not isinstance(layout[k], Dim) and layout[k] != "batch" and not _single(layout[k])]
    return positional != sorted(positional)


def _regroups(op) -> tuple[Regroup, ...]:
    """The row-major merge or split of adjacent feature dims a plain regroup makes (its input and output dims differ
    in one run of dims between identical ones), with the major dim's exact extent; none where that is not fixed."""
    if {"order", "position_index", "physical_index"} & set(op.attrs) or _cuts(op).reading is not None:
        return ()
    # A logical feature partition is row-local. A physical radix that
    # consumes or emits a spatial digit only supplies whole-seed evidence.
    action = _reshape(op, None)
    if isinstance(action, term.Move) and isinstance(action.ix, term.Radix) and any(
            lab.sort != term.FEATURE for lab in (*action.ix.axes, *action.ix.outs)):
        return ()
    for t in (op.inputs[0], op.output):         # the dims are the layout's feature axes in order
        layout = t.physical_layout
        if layout is not None and t.dims and tuple(layout[-len(t.dims):]) != t.dims:
            return ()
    x, y = op.inputs[0].dims, op.output.dims
    shorter = min(len(x), len(y))
    head = next((k for k in range(shorter) if x[k] is not y[k]), shorter)
    tail = next((k for k in range(shorter - head) if x[-1 - k] is not y[-1 - k]), shorter - head)
    a, b = x[head:len(x) - tail], y[head:len(y) - tail]
    if any(x.count(d) + y.count(d) != 1 for d in (*a, *b)):
        return ()       # a dim named twice has no one coordinate
    if len(a) == 1 and len(b) == 2 and a[0].size == b[0].size + b[1].size and _product(a[0], *b):
        return _regroup(a[0], *b, True)
    if len(a) == 2 and len(b) == 1 and b[0].size == a[0].size + a[1].size and _product(b[0], *a):
        return _regroup(b[0], *a, False)
    return ()


def _product(joint: Dim, major: Dim, minor: Dim) -> bool:
    """Whether the joint's base extent is the major's times the minor's (a regroup of every entry)."""
    sizes = (joint.base_size, major.base_size, minor.base_size)
    return None not in sizes and sizes[0] == sizes[1] * sizes[2]


def _regroup(joint: Dim, major: Dim, minor: Dim, split: bool) -> tuple[Regroup, ...]:
    """The regroup with the major's exact extent as its cells, or a growing major's gcd over the traced builds."""
    if major.extent is not None:
        return (Regroup(joint, major, minor, major.extent, split),)
    return (Regroup(joint, major, minor, major.built_gcd, split, True),) if major.built_gcd else ()


def _keeps_batch(op) -> bool:
    """Whether a fold keeps the batch axis as it is and makes no key or slot axis (an executed shape that states one
    starts with the batch and has at most one other axis that is no feature)."""
    shape = op.attrs["physical_shape"] if "physical_shape" in op.attrs else None
    if shape is None:
        return True
    x, = op.inputs
    layouts = (x.physical_layout, term.placement(x))
    return (shape[0] == "batch" and all(not layout or layout[0] == "batch" for layout in layouts)
            and sum(not isinstance(a, Dim) and not _single(a) for a in shape[1:]) <= 1)


def _fold_keys(op) -> str:
    """The key relation of a regroup of positions and features: the identity, also of scores laid out (batch, queries,
    keys) whose output keeps three lead axes (a view); else, with the key axis regrouped, not known."""
    if not laid_out_pairwise(op.inputs[0]):
        return "identity"
    shape = op.attrs["physical_shape"] if "physical_shape" in op.attrs else ()
    return "identity" if sum(not isinstance(a, Dim) and not _single(a) for a in shape) == 3 else "top"


def _moves_positions(order, layout) -> bool:
    """Whether an axis order moves a position axis (no feature `Dim`) among the axes of more than one entry."""
    kept = [k for k in range(len(layout)) if not _single(layout[k])]
    moved = [k for k in order if not _single(layout[k])]
    return any(moved[j] != k for j, k in enumerate(kept) if not isinstance(layout[k], Dim))


def _positions_from_positions(op) -> bool:
    """Whether each output position axis (no feature `Dim`) reads input position axes only: `_keeps_positions`, but an
    axis order moves whole axes, keeping every entry's features, recorded layout or not (refused where its length is
    not the recorded layout's)."""
    attrs, layout = op.attrs, op.inputs[0].physical_layout
    if "order" not in attrs or {"physical_identity", "position_index", "physical_index", "physical_shape"} & set(attrs):
        return _keeps_positions(op)
    return layout is None or len(attrs["order"]) == len(layout)


def _slot_view(op):
    """Preserve each position's features, also when singleton axes surround a position."""
    if {"position_index", "physical_index"} & set(op.attrs):
        return False
    if _positions_from_positions(op):
        return True
    if "physical_shape" not in op.attrs:
        return False
    before, after = op.inputs[0].physical_layout, op.output.physical_layout
    kept = tuple(axis for axis in after if not _single(axis))
    if before is not None:
        old = tuple(axis for axis in before if not _single(axis))
        # With batch and every feature fixed, a single remaining extent is forced by element count,
        # even if one layout names it by a traced size and the other by an input axis.
        if len(old) != len(kept):
            return False
        changed = [(a, b) for a, b in zip(old, kept) if a != b or a == "infer"]
        return not changed or len(changed) == 1 and all(
            t != "batch" and not holds_features(t) for t in changed[0])
    # No recorded layout: the canonical batch, position, features.
    return len(kept) == 2 + len(op.inputs[0].dims) and kept[0] == "batch" and kept[2:] == op.inputs[0].dims


def _one_position(layout):
    """Moving feature or singleton axes around a single position axis keeps its row indices."""
    return (bool(layout) and layout[0] == "batch"
            and sum(not holds_features(a) and not _single(a) for a in layout[1:]) == 1)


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
    labels = movement.axes(before) if before is not None else _storage(attrs)
    if "order" in attrs:
        return term.move(tuple(labels[j] for j in attrs["order"]), term.Radix((), ()), term.Input(labels, 0))
    if "physical_index" in attrs:
        return _pick(term.Input(labels, 0), *attrs["physical_index"])
    shape = tuple(attrs["physical_shape"])
    batch = labels[attrs["source_batch_axis"]] if "source_batch_axis" in attrs else term.B
    extents = tuple(batch if a == "batch" else a for a in shape)
    targets = tuple(replace(l, attr=("physical_shape", j)) if l.dim else l
                    for j, l in enumerate(movement.axes(shape, tag=":out")))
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
        return _physical(op, term.placement(x))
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
        def runtime_extent(value):
            if isinstance(value, Dim):
                return ctx.size(value)
            if not isinstance(value, tuple):
                raise ValueError(f"{op.output.name}: no runtime extent for {value!r}")
            return ctx.runtime_size(value[1], value[2])

        shape = [-1 if value == "infer" else value if value == "batch" else ctx.size(value)
                 if isinstance(value, Dim) else count_value(value, runtime_extent)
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
    sizes = {}
    for t, actual in ((op.inputs[0], xs[0]), (op.output, value)):
        if not grid_matches(t, actual, ctx, sizes):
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
        if (y.physical_layout is not None or y.placement is not None) and not _bound_frames(op):
            return []
        if x.physical_layout is not None:
            return self._executed_links(op, tuple(x.physical_layout))
        if "order" in op.attrs and x.placement is not None:
            return self._executed_links(op, x.placement)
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
        # a selection on the position axis (1): an integer removes the axis, a slice keeps the positions it picks; on
        # another lead axis, an unbind or an axis order over a known layout (its slot axes stay the input's slot axes):
        # each output slot holds entries of one input slot; any other regroup keeps every entry somewhere; a feature
        # select reads each selected dim's kept fraction
        attrs, x = op.attrs, op.inputs[0]
        axis, index = _selected(op)
        ordered = "order" in attrs and x.physical_layout is not None and len(attrs["order"]) == len(x.physical_layout)
        if axis == 1:       # an integer picks one, a slice keeps the positions it picks, a list gathers
            relation = Map(("pick", index) if isinstance(index, Integral) else ("slice", index)
                           if isinstance(index, slice) else "gather")
        elif _keeps_positions(op):
            relation = Map()
        elif isinstance(axis, int) and axis >= 2:       # a key picked: a masked entry reads none
            relation = Map(keys="gather", unsure=laid_out_pairwise(x))
        elif "position_index" in attrs:
            relation = Map("gather", "gather")
        elif "physical_index" in attrs or ordered:      # a feature unbind, an axis order
            relation = Map("regroup", "gather", moves=ordered and _swaps_positions(attrs["order"], x.physical_layout))
        else:       # a fold or unfold between positions and features: an entry's position depends on its feature
            keys = _fold_keys(op)
            relation = Map(("window", True), keys, moves=True, covers=keys == "identity" and _keeps_batch(op))
        selection = _cuts(op)
        if not selection.direct or not selection.eligible or not _bound_frames(op):
            # A permutation of the declared feature slots still preserves
            # their digits. It supplies no placement or row certificate.
            order = attrs.get("order")
            axes = (order is not None and selection.intervals is None and len(order) == len(x.dims)
                    and term.placement(op.output) is None and tuple(x.dims[i] for i in order) == op.output.dims)
            return IndexMap((Map("top", "top", passes=axes, unsure=True),), None)
        if select := selection.intervals:
            relation = replace(relation, features=tuple(
                ("take", op.output.dims[j], x.dims[j], Fraction(lo), Fraction(hi)) for j, (lo, hi) in select.items()))
        view = _slot_view(op)
        rows = 1 if relation.kind == "identity" and relation.keys == "identity" else None
        if view and _one_position(x.physical_layout) and _one_position(op.output.physical_layout):
            relation = replace(relation, positions="identity", keys="identity")
        # a feature select slices axis by axis (every other dim keeps its coordinate), a permute keeps all of them
        kept = "order" in attrs or bool(relation.features) or _coordinates_kept(op)
        regroups = _regroups(op)
        premises = (SCALED_REGROUP_DIVISIBLE,) if any(g.scaled for g in regroups) else ()
        return IndexMap((replace(relation, passes=kept, regroups=regroups, assumes=premises),), rows, uniform=view,
                        origins=(0,) if view else ())

    @staticmethod
    def reshape(graph: Graph, x: Tensor, dims: tuple[Dim, ...], name: str, order=None) -> Tensor:
        """Regroup feature dims, e.g. ``(heads, head_dim) -> (d_model,)``; sizes must match."""
        if total_size(dims) != x.size:
            raise ValueError(f"reshape of {x.name}: size {total_size(dims)} != {x.size}")
        order = None if order is None else tuple(order)
        if order is not None and sorted(order) != list(range(len(order))):
            raise ValueError(f"reshape of {x.name}: order {order} is not a permutation")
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
        if not _bound_frames(op):
            return None
        x = op.inputs[0]
        if x.dims.count(dim) > 1 or op.output.dims.count(dim) > 1:
            return None
        if "order" in op.attrs:
            return dim in x.dims and dim in op.output.dims                  # whole executed axes permuted
        if _cuts(op).reading and "position_index" not in op.attrs:
            return super().local_along(op, dim, index)
        if _cuts(op).reading is not None or "physical_index" in op.attrs:
            return None
        before, after = ((x.physical_layout, op.attrs["physical_shape"]) if "physical_shape" in op.attrs
                         else (x.dims, op.output.dims))
        if before is None or dim not in before or dim not in after:
            return None if before is None else False
        if "physical_shape" in op.attrs:
            from ..defn import reads
            if reads.reads(op, self.defn(op)).local_along(op, dim, index) is not True:
                return None
        return _same_stride(before, after, dim)

    def keeps_entries(self, op):
        return _cuts(op).reading is None and _bound_frames(op)

    def entry_tail(self, op, tails):
        # a position selection (a gather of rows, no feature selected): each output row is an input row, its tails
        # kept. A regroup keeps the entries, independent along a dim whose coordinate it keeps (`local_along`: the
        # same slices), and along every output dim if they were along every input dim at one position each
        x, tail = op.inputs[0], tails[0]
        if not _bound_frames(op):
            return None
        if _cuts(op).position_only and op.output.dims == x.dims:
            return tail
        kept = super().entry_tail(op, tails)
        if kept is None:
            return None
        if kept.law == NORMALISED:          # its groups' mean squares, kept where each group keeps its slices
            return kept if all(d in op.output.dims and self.local_along(op, d, 0) is True for d in kept.over) else None
        if frozenset(x.dims) <= kept.along and _keeps_positions(op):
            return Tail(kept.law, frozenset(op.output.dims))
        return Tail(kept.law, frozenset(d for d in kept.along
                                        if d in op.output.dims and self.local_along(op, d, 0) is True))


    def rescaling(self, op):
        return rescaled(op, {0: 1})        # moves, selects or windows entries (a pool: an average or a max)


    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()     # its input's entries regrouped, selected or rearranged

    def _feature_order(self, op, before: tuple | None = None) -> tuple[int, ...] | None:
        """A complete feature permutation declared by the executed axis links (on the executed input layout ``before``
        where given), or no exact map."""
        if not _bound_frames(op):
            return None
        moved = {}
        try:
            links = self.axis_links(op) if before is None else self._executed_links(op, before)
        except UnlinkedAxes:
            return None                     # an executed layout the links cannot read (`axis_links`'s reason)
        for group in links:
            outs, ins = ([s[k] for s in group if s[0] == side] for side, k in (("out", 1), ("in", 2)))
            if len(outs) == 1 and len(ins) == 1:
                moved[outs[0]] = ins[0]
        rank = len(op.inputs[0].dims)
        if (len(op.output.dims) != rank or set(moved) != set(range(rank))
                or set(moved.values()) != set(range(rank))):
            return None
        return tuple(moved[q] for q in range(rank))

    def _executed_order(self, op) -> tuple[int, ...] | None:
        """`_feature_order` of an axis order or a physical regroup (which needs the layout it read: the op's
        ``source_shape``, else its input's recorded one), else None."""
        if not {"order", "physical_shape"} & set(op.attrs):
            return None
        if "source_shape" in op.attrs:
            return self._feature_order(op, tuple(op.attrs["source_shape"]))
        if "physical_shape" in op.attrs and op.inputs[0].physical_layout is None:
            return None
        return self._feature_order(op)

    def capture_law(self, op, laws, scales):
        return Law.UNKNOWN if "position_index" in op.attrs else laws[0]

    def invariance(self, op, out, copies):
        # exact shift invariance (not a scale's): a shift the same at every position stays one under a selection of
        # features alone: an unbound feature axis (`physical_index`), or `select` ranges regrouped into as many feature
        # axes (the executor's batch and position axes kept); another slice's selection is not recorded: no claim. A
        # regroup passes it where each output entry has its input entry's features: every output position axis reading
        # input position axes only
        # (`_positions_from_positions`), or permuted or merged with every feature axis carried whole (`_executed_order`:
        # a flatten of positions), not one laying features over positions
        features_only = "physical_index" in op.attrs or (
            bool(_cuts(op).reading) and "position_index" not in op.attrs and len(op.output.dims) == len(op.inputs[0].dims))
        regroup = _cuts(op).reading is None and "position_index" not in op.attrs
        kept = features_only or (regroup and (_positions_from_positions(op) or self._executed_order(op) is not None))
        return [passes(out, {POSITION} if kept and _bound_frames(op) else ())]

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
        selection, eligible, _ = _selection(op)
        # A physical shape, permutation or bare identity cannot establish
        # that a separately requested, unrecorded selection kept all entries.
        recorded = eligible and selection != {} and _channel_block(op) and _copied_extents(op) and (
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
