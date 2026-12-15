"""reshape: regroup feature dims (same entries, new dims); also a slice of the features (``slice=True``)."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from numbers import Integral

import numpy as np

from .. import coordinates, lineage, rulelang
from ..assumptions import SCALED_REGROUP_DIVISIBLE
from ..capture import Law
from ..defn import movement, term
from ..errors import LimitRefusal, UnlinkedAxes, UnsupportedMeasurementError
from ..exponents import ONE
from ..graph import Dim, Graph, Tensor, count_value, position_pick, total_size
from ..lipschitz import UNIT_BOUND, Bound, OpBound, const, extent, feature_axes, least, scaled, trailing
from ..overlap import Carry, Role
from ..physical_layout import PhysicalLayout, expanded, factors, holds_features
from ..rulelang import DX, G, X, Fail, If, Le, Var, claim, present
from ..index_maps import IndexMap, Map, Regroup
from .base import (first_order, KEPT, MAPS, MOVES_COORDINATES, NORMALISED, POSITION, SELECTS_ENTRIES, BaseValue,
                   Dependence, InitRows, Primitive, Sums, Tail, UnsupportedFirstStepError, laid_out_pairwise, own_first,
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
    return prefixes[0] == prefixes[1] and all(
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


def _keeps_positions(op) -> bool:
    """Whether the output at each position regroups the input's entries at that position only."""
    x, attrs = op.inputs[0], op.attrs
    if attrs.get("physical_identity"):
        return True
    if {"position_index", "physical_index"} & set(attrs) or (attrs.get("slice") and not attrs.get("select")):
        return False                        # may select positions
    layout = x.physical_layout
    if "order" in attrs and (layout is None or len(attrs["order"]) != len(layout) or _moves_positions(
            attrs["order"], layout)):
        return False                        # moves a position axis
    return "physical_shape" not in attrs or _positions_kept(layout, op.output.physical_layout) or _is_view(op)


def _coordinates_kept(op) -> bool:
    """Whether each feature dim the regroup keeps keeps its coordinate: the entries after it are as many (its stride);
    an unknown extent keeps none."""
    x, y = op.inputs[0].dims, op.output.dims

    def after(dims, d):         # the entries after d: their growth and the product of their base extents
        rest = dims[dims.index(d) + 1:]
        known = all(e.base_size is not None for e in rest)
        return sum((e.size for e in rest), ONE), math.prod(e.base_size for e in rest) if known else None
    return all(after(x, d) == after(y, d) and after(x, d)[1] is not None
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
    if {"order", "position_index", "physical_index", "select"} & set(op.attrs):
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
    return shape is None or shape[0] == "batch" and sum(
        not isinstance(a, Dim) and not _single(a) for a in shape[1:]) <= 1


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
        changed = [(a, b) for a, b in zip(old, kept) if a != b]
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


def _reshape(op):
    x, dims, attrs = op.inputs[0], op.output.dims, op.attrs
    if attrs.get("physical_identity"):
        return _view(op)
    if {"order", "physical_shape", "physical_index"} & attrs.keys():
        return _physical(op, term.placement(x))
    selected = attrs["select"] if "select" in attrs else {}
    pairwise = "position_index" in attrs and laid_out_pairwise(x)
    lead = term.leading(x, pairwise)
    axis, index = position_pick(attrs) or (None, None)
    if axis is not None and term.UNPLACED in lead:
        lead = movement.at(axis if axis >= 0 else axis + len(x.dims))
    features = term.features(x.dims)
    value = term.Input(lead + features, 0)
    if attrs.get("slice") and not selected and "position_index" not in attrs and not _same_features(op):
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
    if index is not None:       # a None index inserts a singleton axis the regroup drops: every entry, once
        value = _pick(value, axis, index)
    if direct:
        return value
    before = tuple(_CHANGED if k in selected else d for k, d in enumerate(x.dims))
    targets = tuple(replace(l, name=l.name + ":out") for l in term.features(dims))
    return _digits(value, before, dims, targets, dims)


def _run(op, xs, ctx):
    if op.attrs.get("physical_identity"):
        return xs[0]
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
    select = op.attrs.get("select")
    if select:
        # Feature indices are recorded in the original executor layout; slice them before an integer
        # position selector can remove an axis and shift those indices.
        lead = value.dim() - len(op.inputs[0].dims)       # batch and position axes in front of the features
        kept = [slice(round(select[k][0] * n), round(select[k][1] * n)) if k in select else slice(None)
                for k, n in enumerate(value.shape[lead:])]
        value = value[(*[slice(None)] * lead, *kept)]
    if "position_index" in op.attrs:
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
    if op.attrs.get("slice") and math.prod(sizes) != features:
        # which features it keeps (or which positions it folds in) is not recorded
        raise UnsupportedMeasurementError(f"slice {op.output.name} changes the number of features "
                                          f"({features} -> {math.prod(sizes)}): not executed")
    return xs[0].reshape(*xs[0].shape[:prefix_rank], *sizes)


class Reshape(BaseValue, InitRows, Gather, Primitive):
    kind = "reshape"
    assumes = ()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_profile = MAPS  # `Stat.profile`: a selection pads it; a regroup keeps its order
    carries_copies = True                   # a kept axis moves its slices whole
    affine = True

    def odd_slots(self, op):
        return (0,)                         # moves, selects or pads entries: -x maps to minus the same map

    def base_value(self, op, bases, graph):
        """Its input's where it keeps every entry once (a regroup, permutation or view); a selection: not derived."""
        if bases[0] is None or {"select", "slice", "position_index", "physical_index"} & set(op.attrs):
            return None
        return bases[0]._replace(centred=frozenset(), mean_over=frozenset())      # a regroup may merge a copy axis

    def vanishing_order(self, op, orders, n):
        """A plain feature reshape: S is n of the input's entries; a permutation, select or physical view: not
        derived."""
        plain = not {"order", "physical_shape", "physical_index", "physical_identity", "position_index", "select",
                     "slice"} & set(op.attrs)
        return orders.of(op.inputs[0], n) if plain else None

    def axis_links(self, op):
        """From the executed index map (`run`). A permutation, a select or a traced ``physical_shape`` (row-major,
        keeping its end axes of identical extent) reads the recorded layout. A permutation needs only placement.
        With neither, try canonical (batch, position, *dims) only where that keeps every distinct feature.
        The feature reshape regroups the trailing len(dims) axes (refused if a recorded layout does not end in them);
        a ``physical_identity`` view relates two row-major views of one storage."""
        x, y = op.inputs[0], op.output
        if op.attrs.get("physical_identity"):
            return [[("out", q), ("in", 0, p)] for p, q in row_major_kept(x.dims, y.dims)]
        if not {"order", "physical_shape", "physical_index"} & set(op.attrs):
            # `run`'s feature reshape: the trailing len(dims) axes regrouped, row-major, a selected axis changed
            layout = x.physical_layout
            if layout is not None and tuple(layout[len(layout) - len(x.dims):]) != x.dims:
                raise UnlinkedAxes(f"{y.name}: {x.name}'s features are not its trailing axes in {layout}")
            selected = set(op.attrs.get("select") or ())
            features = tuple(_CHANGED if k in selected else d for k, d in enumerate(x.dims))
            return [[("out", q), ("in", 0, p)] for p, q in row_major_kept(features, y.dims)]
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

    def pairwise_key_inputs(self, op):
        # of scores laid out (batch, queries, keys, ...), a selection along the queries (axis 1) or a slice of the
        # keys (axis 2) keeps the key axis (`key_axis`)
        axis, index = _selected(op)
        return (0,) if axis == 1 or axis == 2 and not isinstance(index, Integral) else super().key_inputs(op)

    def key_inputs(self, op):
        return self.pairwise_key_inputs(op) if laid_out_pairwise(op.inputs[0]) else super().key_inputs(op)

    def key_consumed(self, op):
        axis, index = _selected(op)      # one key picked of scores laid out (batch, queries, keys, ...)
        return (0,) if axis == 2 and isinstance(index, Integral) and laid_out_pairwise(op.inputs[0]) else ()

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
        select = attrs.get("select") if attrs.get("slice") else None
        if select and len(x.dims) == len(op.output.dims) and all(
                x.dims[j] is op.output.dims[j] for j in range(len(x.dims)) if j not in select):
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

    def output_layout(self, op):
        x = op.inputs[0]
        layout = x.physical_layout
        if layout is None:
            return None
        if op.attrs.get("physical_identity"):
            return layout
        if "physical_shape" in op.attrs:
            return tuple(op.attrs["physical_shape"])
        if "order" in op.attrs:
            if len(op.attrs["order"]) != len(layout):
                return None
            return tuple(layout[index] for index in op.attrs["order"])
        if not _keeps_positions(op):        # a position selection, or a slice not recorded as a feature selection
            return None
        # `run`'s feature reshape, a selected feature range included: the trailing len(dims) axes regrouped
        if len(layout) < len(x.dims):
            return None
        if x.dims and layout[-len(x.dims):] != x.dims:
            return None
        prefix = layout[:-len(x.dims)] if x.dims else layout
        return (*prefix, *op.output.dims)

    def layout_map(self, op, layout):
        attrs = op.attrs
        if "order" in attrs:
            return tuple(layout[index] for index in attrs["order"]) if len(attrs["order"]) == len(layout) else None
        pick = position_pick(attrs)
        strided = pick is not None and isinstance(pick[1], slice) and pick[1].step not in (None, 1)
        return None if strided else super().layout_map(op, layout)     # a stride's count is a rounded quotient

    @staticmethod
    def reshape(graph: Graph, x: Tensor, dims: tuple[Dim, ...], name: str, order=None) -> Tensor:
        """Regroup feature dims, e.g. ``(heads, head_dim) -> (d_model,)``; sizes must match."""
        if total_size(dims) != x.size:
            raise ValueError(f"reshape of {x.name}: size {total_size(dims)} != {x.size}")
        if order is not None and sorted(order) != list(range(len(order))):
            raise ValueError(f"reshape of {x.name}: order {order} is not a permutation")
        attrs = {} if order is None else {"order": tuple(order)}
        output = graph._op(Reshape.kind, (x,), dims, name, **attrs)
        if x.placement is not None and "order" in attrs and len(attrs["order"]) == len(x.placement):
            output.placement = tuple(x.placement[k] for k in attrs["order"])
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

    def init_rows(self, op, over, rows):
        x = op.inputs[0]            # a plain regroup of every feature: a row holds the same entries
        return rows.of(x, x.dims) if not op.attrs and over == op.output.dims else None

    def local_along(self, op, dim, index):
        x = op.inputs[0]
        if op.attrs.get("physical_identity") or "order" in op.attrs:
            return dim in x.dims and dim in op.output.dims                  # same entries, axes permuted
        if op.attrs.get("slice") and op.attrs.get("select") and "position_index" not in op.attrs:
            return self.slice_local_along(op, dim)
        if op.attrs.get("slice") or "physical_index" in op.attrs:
            return None
        before, after = ((x.physical_layout, op.attrs["physical_shape"]) if "physical_shape" in op.attrs
                         else (x.dims, op.output.dims))
        if before is None or dim not in before or dim not in after:
            return None if before is None else False
        # a row-major regroup keeps dim's coordinate iff the extents following it have the same product
        tails = [Counter(layout[layout.index(dim) + 1:]) for layout in (before, after)]
        tails = [tails[0] - tails[1], tails[1] - tails[0]]              # shared dims cancel
        if not all(isinstance(e, (Dim, int)) for t in tails for e in t):
            return None
        if len({sum((e.size for e in t.elements() if isinstance(e, Dim)), ONE) for t in tails}) > 1:
            return False                                                # different growth
        if any(isinstance(e, Dim) and e.base_size is None for t in tails for e in t):
            return None
        return len({math.prod(e if isinstance(e, int) else e.base_size for e in t.elements()) for t in tails}) == 1

    @staticmethod
    def slice_local_along(op, dim) -> bool | None:
        """A feature slice (``select``: kept fractions of feature dims, by index) keeps an unselected dim's coordinate
        iff the extents following it, after the selection and after the regroup, have the same product."""
        x, select = op.inputs[0], op.attrs["select"]
        if dim not in x.dims or dim not in op.output.dims:
            return False
        k = x.dims.index(dim)
        if k in select:
            return None
        before = [(d, Fraction(select[j][1] - select[j][0]) if j in select else 1)
                  for j, d in enumerate(x.dims) if j > k]
        after = [(d, 1) for d in op.output.dims[op.output.dims.index(dim) + 1:]]
        if any(d.base_size is None for d, _ in before + after):
            return None
        growth = {sum((d.size for d, _ in tail), ONE) for tail in (before, after)}
        return len(growth) == 1 and math.prod(d.base_size * kept for d, kept in before) == \
            math.prod(d.base_size for d, _ in after)

    def keeps_entries(self, op):
        return not op.attrs.get("slice")

    def entry_tail(self, op, tails):
        # a position selection (a gather of rows, no feature selected): each output row is an input row, its tails
        # kept. A regroup keeps the entries, independent along a dim whose coordinate it keeps (`local_along`: the
        # same slices), and along every output dim if they were along every input dim at one position each
        x, tail = op.inputs[0], tails[0]
        if "position_index" in op.attrs and "select" not in op.attrs and op.output.dims == x.dims:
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

    def exact_quantities(self, op):
        return ("forward", "grad", "delta") if self.keeps_entries(op) else ()

    def value_preserving_inputs(self, op):
        return (0,) if self.keeps_entries(op) else ()

    def channel_law(self, op, inner):
        return inner() if self.keeps_entries(op) else None

    def held_coordinates(self, op, held):
        # the executed index map, positions kept: an axis order moves whole axes (`axis_links`); a regroup is row-major
        # over the features, keeping its end axes of identical dims (`row_major_kept`); a slice is not mapped
        x, y = op.inputs[0], op.output
        if op.attrs.get("slice") or not _keeps_positions(op):
            return None
        if "order" in op.attrs:
            order = self._feature_order(op)
            return tuple(held[p] for p in order) if order is not None else None
        try:
            if "physical_shape" in op.attrs:
                self.axis_links(op)         # an unrecorded layout reads as canonical where `axis_links` allows it
        except UnlinkedAxes:
            return None                     # an executed layout the links cannot read: no exact map
        pairs = row_major_kept(x.dims, y.dims)
        lead = next((k for k, pair in enumerate(pairs) if pair != (k, k)), len(pairs))
        tail = len(pairs) - lead
        return coordinates.regrouped(held, lead, tail, y.dims[lead:len(y.dims) - tail])

    def overlap_carry(self, op, i):
        # only the identity map: every entry kept (not a pool or unfold), at its own position and coordinate
        held = coordinates.source(op.inputs[0].name, op.inputs[0].dims)
        identity = (self.keeps_entries(op) and op.output.dims == op.inputs[0].dims
                    and self.held_coordinates(op, held) == held)
        return Carry(Role.SAME) if identity else None

    def rescaling(self, op):
        return rescaled(op, {0: 1})        # moves, selects or windows entries (a pool: an average or a max)

    def coordinate_scale_input(self, op, dims):
        return 0 if not op.attrs else None

    def hidden_after(self, op, hidden):
        # a regrouping or feature slice moves feature entries only: each (query, key) keeps its entries; a position
        # index, an axis order or a physical shape may move them across pairs
        return None if {"position_index", "physical_index", "order", "physical_shape"} & set(op.attrs) else KEPT

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()     # its input's entries regrouped, selected or rearranged

    def _feature_order(self, op, before: tuple | None = None) -> tuple[int, ...] | None:
        """A complete feature permutation declared by the executed axis links (on the executed input layout ``before``
        where given), or no exact map."""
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

    def lineage(self, op, ins, sweep):
        x, y = op.inputs[0], op.output
        if {"order", "physical_shape"} & set(op.attrs):
            order = self._executed_order(op)
            return lineage.spread(ins[0], y.dims) if order is None else lineage.copied(ins[0], order)
        if self.keeps_entries(op):
            if y.dims == x.dims:
                return ins[0]       # features kept (a position selection: positions are not tracked)
            # the same features regrouped row-major
            regroup = y.size == x.size and _base_count(y.dims) == _base_count(x.dims)
            return lineage.regrouped(ins[0], x.dims, y.dims) if regroup else lineage.spread(ins[0], y.dims)
        kept = _kept(op)
        cut = ins[0] if kept is None else lineage.sliced(ins[0], kept)
        same_axes = len(y.dims) == len(x.dims) and all(y.dims[a] == x.dims[a] for a in range(len(x.dims))
                                                       if a not in (kept or {}))
        if kept is not None and same_axes:
            return cut
        # one entry of a fixed axis selected and dropped (an unbind): the cut's entries, regrouped row-major
        single = {a for a, (k0, k1) in (kept or {}).items()
                  if x.dims[a].size == ONE and (k1 - k0) * x.dims[a].base_size == 1}
        if single and y.dims == tuple(d for a, d in enumerate(x.dims) if a not in single):
            return lineage.regrouped(cut, x.dims, y.dims)
        return lineage.spread(cut, y.dims)

    def own_gains(self, op):
        return own_first(MOVES_COORDINATES)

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
            "select" in op.attrs and "position_index" not in op.attrs and len(op.output.dims) == len(op.inputs[0].dims))
        regroup = not op.attrs.get("slice") and "position_index" not in op.attrs
        kept = features_only or (regroup and (_positions_from_positions(op) or self._executed_order(op) is not None))
        return [passes(out, {POSITION} if kept else ())]

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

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
        return term.Defn(_reshape(op), lambda xs, w, ctx: _run(op, xs, ctx))

    def predict(self, op, xs, ctx):
        return xs[0]

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def _unsupported(self, op, reason: str) -> UnsupportedFirstStepError:
        return UnsupportedFirstStepError(self.kind, op, f"{op.output.name}: {reason}")

    def first_step(self, op, xs, y, sc):
        """A regroup keeps its entries in order; a feature selection keeps its features' laws and pads the gradient
        with zeros (`Stat.profile`); a position selection restricts the uses and scatters the signals back."""
        from dataclasses import replace

        from ..along import INDEPENDENT, structured
        from ..step_constants import GAUSSIAN_ROWS, restrict_gradient, with_profile
        from ..use_kernels import Uses
        source = xs[0]
        moved = {"order", "physical_shape", "physical_identity"} & set(op.attrs)     # `run` reads these first
        kept = None if moved else self._kept_features(op, sc)

        def features(g):
            if kept is None:
                if moved and g.profile is not None:
                    raise self._unsupported(op, f"a gradient's coordinate profile through {sorted(moved)}: its map of "
                                                "features is not derived")
                return g                    # a row-major regroup: the profile's order is the output's
            if g.score_rows is not None:
                raise self._unsupported(op, "a score gradient's row moments under a feature selection")
            ms = np.zeros(kept.size)        # the scatter: n ms(input) = m ms(output) (claims.SELECT_BACKWARD_SCATTER)
            ms[kept] = 1.0 if g.profile is None else g.profile
            return with_profile(g, ms)
        if "position_index" not in op.attrs:
            # independent entries of one mean stay so, selected or regrouped (their order along fixed axes is not
            # composed: a covariance is not derived); g . x = g_out . y keeps the radial share; a regroup or selection
            # of i.i.d. Gaussian entries keeps them so, a fixed statistic's groups are not kept
            def backward(g):
                return (replace(features(g), along=None if structured(g.along) else INDEPENDENT),)
            # a row's atom is not a regrouped or selected row's: its mean-square floor need not hold on the new rows
            return replace(source.pass_entries(), backward=backward,
                           along=None if structured(source.along) else source.along,
                           row=GAUSSIAN_ROWS if source.row == GAUSSIAN_ROWS else None, row_atom=None)
        axis, index = position_pick(op.attrs)
        if axis != 1:
            raise self._unsupported(op, f"selection on axis {axis}, not the position axis")
        if np.asarray(index).dtype == bool:
            raise self._unsupported(op, "boolean position masks have no first-step law")
        if source.positions is None:
            raise self._unsupported(op, "position selection needs first-step statistics with a concrete extent")
        selected = np.atleast_1d(np.arange(source.positions)[index])
        selection = np.zeros((len(selected), source.positions))
        selection[np.arange(len(selected)), selected] = 1.0
        uses = sc.uses_of(source)
        within = uses.within[np.ix_(selected, selected)]
        scale = float(np.diag(within).mean())       # the selected positions' mean variance: renormalised to unit
        if scale <= 0:
            raise self._unsupported(op, "selected positions carry no variance")
        out_uses = Uses(within / scale, uses.across_matrix[np.ix_(selected, selected)] / scale)

        def backward(g):
            # a scatter of the selected positions' signals onto the source axis (repeated indices accumulate)
            return (restrict_gradient(sc, features(g), lambda m: selection.T @ m @ selection, source.positions),)
        part = source.select_entries(selected)
        return replace(part.pass_entries(), backward=backward, inherit=False, uses=out_uses,
                       positions=len(selected), rms=part.rms)

    def _kept_features(self, op, sc) -> np.ndarray | None:
        """Which input features (row-major) a selection keeps, as `run` selects them; None: every one, in order."""
        x = op.inputs[0]
        shape = [sc.ctx.size(d) for d in x.dims]
        kept = np.ones(shape, dtype=bool)
        if "physical_index" in op.attrs:
            axis, index = op.attrs["physical_index"]
            k = _feature_axis(x, axis)
            if k is None:
                raise self._unsupported(op, f"an index on executed axis {axis}, which is not one of its features")
            mask = np.zeros(shape[k], dtype=bool)
            mask[index] = True
            kept &= mask.reshape([-1 if a == k else 1 for a in range(len(shape))])
        elif op.attrs.get("select"):
            layout = x.physical_layout
            if layout is not None and tuple(layout[len(layout) - len(x.dims):]) != x.dims:
                raise self._unsupported(op, f"{x.name}'s features are not its trailing axes in {layout}")
            for k, (start, stop) in op.attrs["select"].items():
                mask = np.zeros(shape[k], dtype=bool)
                mask[round(start * shape[k]):round(stop * shape[k])] = True        # `run`'s rounding
                kept &= mask.reshape([-1 if a == k else 1 for a in range(len(shape))])
        elif sc.ctx.numel(op.output.dims) != kept.size:
            raise self._unsupported(op, f"{sc.ctx.numel(op.output.dims)} output features for {kept.size} input ones "
                                        "without a recorded selection (`select`): `run` does not execute it")
        if kept.all():
            return None
        if np.count_nonzero(kept) != sc.ctx.numel(op.output.dims):
            raise self._unsupported(op, f"keeps {np.count_nonzero(kept)} features for an output of "
                                        f"{sc.ctx.numel(op.output.dims)}")
        return kept.reshape(-1)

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


def _feature_axis(x, axis: int) -> int | None:
    """The feature axis of ``x`` at executed axis ``axis`` (its recorded layout, else the canonical (batch, position,
    *dims)), or None where that axis is not a feature dim placed once."""
    layout = x.physical_layout or ("batch", "position", *x.dims)
    entry = layout[axis] if -len(layout) <= axis < len(layout) else None
    return x.dims.index(entry) if isinstance(entry, Dim) and x.dims.count(entry) == 1 else None


def _is_integer(index) -> bool:
    return isinstance(index, Integral) and not isinstance(index, bool)


def _base_count(dims) -> int | None:
    """The number of feature entries at the traced base shape (None: a dim without a base size)."""
    sizes = [d.base_size for d in dims]
    return None if None in sizes else math.prod(sizes)


def _kept(op) -> dict | None:
    """The fraction of each feature axis a slice keeps (``feature_select``; `Reshape.run`'s feature selection or physical
    index, in the input's executed layout), or None where the selected executed axis is not a feature dim placed once."""
    x = op.inputs[0]
    kept = dict(op.attrs.get("feature_select", {}))
    for k, interval in op.attrs.get("select", {}).items():
        axis = _feature_axis(x, 2 + k)
        if axis is None:
            return None
        kept[axis] = tuple(interval)
    if "physical_index" in op.attrs:
        position, index = op.attrs["physical_index"]
        axis = _feature_axis(x, position)
        n = None if axis is None else x.dims[axis].base_size
        if n is None or not isinstance(index, int):
            return None
        kept[axis] = (Fraction(index % n, n), Fraction(index % n + 1, n))
    return kept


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
    if "select" in attrs and len(y.dims) > len(x.dims):
        return None                                   # the regroup may fold positions in
    return UNIT_BOUND                                     # a regroup (or a feature selection) within the slot
