"""reshape: regroup feature dims (same entries, new dims); also a slice of the features (``slice=True``)."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from itertools import groupby
from numbers import Integral

import numpy as np

from .. import coordinates, lineage, rulelang
from ..assumptions import REPEATED_SELECTION
from ..capture import Law
from ..errors import LimitRefusal, UnlinkedAxes, UnsupportedMeasurementError
from ..exponents import ONE
from ..graph import Dim, Graph, Tensor, count_value, total_size
from ..lipschitz import UNIT_BOUND, Bound, OpBound, const, extent, feature_axes, least, scaled, trailing
from ..overlap import Carry, Role
from ..physical_layout import PhysicalLayout, expanded, factors
from ..rulelang import DX, G, X, Fail, If, Le, Var, claim, present
from ..index_maps import IndexMap, Map
from .base import (first_order, KEPT, MAPS, MOVES_COORDINATES, NORMALISED, POSITION, BaseValue, Dependence, InitRows,
                   Primitive, Sums, Tail, UnsupportedFirstStepError, laid_out_pairwise, own_first, passes, rescaled)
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


def _feature_runs(dims, ctx):
    """Contiguous fixed or growing feature spans, ignoring singleton fixed axes."""
    dims = (d for d in dims if d.size.powers or ctx.size(d) != 1)
    spans = []
    for growing, group in groupby(dims, key=lambda d: bool(d.size.powers)):
        group = tuple(group)
        spans.append((growing, ctx.numel(group), total_size(group)))
    return spans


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
    """A position selection's (axis, index); (None, None) for none, or a slice of every axis."""
    selected = op.attrs.get("position_index")
    return selected if isinstance(selected, tuple) and len(selected) == 2 else (None, None)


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
    return "physical_shape" not in attrs or _positions_kept(layout, op.output.physical_layout)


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


class Reshape(BaseValue, InitRows, Gather, Primitive):
    kind = "reshape"
    reads_moments = True
    assumes = ()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_profile = MAPS  # `Stat.profile`: a selection pads it; a regroup keeps its order
    carries_copies = True                   # a kept axis moves its slices whole
    affine = True

    def linear_inputs(self, op):
        return (0,)                         # moves, selects or pads entries with zeros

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
        keeping its end axes of identical extent) reads the recorded layout, or, unrecorded, the canonical (batch,
        position, *dims) only where that keeps every distinct feature (an unrecorded conv output executes otherwise).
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
        elif isinstance(axis, int) and axis >= 2:
            relation = Map(keys="gather")
        elif "position_index" in attrs:
            relation = Map("gather", "gather")
        elif "physical_index" in attrs or ordered:      # a feature unbind, an axis order
            relation = Map("regroup", "gather")
        else:       # a regroup keeping every entry
            relation = Map(("window", True), "top")
        select = attrs.get("select") if attrs.get("slice") else None
        if select and len(x.dims) == len(op.output.dims) and all(
                x.dims[j] is op.output.dims[j] for j in range(len(x.dims)) if j not in select):
            relation = replace(relation, features=tuple(
                ("take", op.output.dims[j], x.dims[j], Fraction(lo), Fraction(hi)) for j, (lo, hi) in select.items()))
        return IndexMap((relation,), 1 if relation.kind == "identity" and relation.keys == "identity" else None)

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
        index = attrs.get("position_index")
        strided = any(isinstance(part, slice) and part.step not in (None, 1) for part in
                      (index if isinstance(index, tuple) else (index,)))
        return None if strided else super().layout_map(op, layout)     # a stride's count is a rounded quotient

    @staticmethod
    def reshape(graph: Graph, x: Tensor, dims: tuple[Dim, ...], name: str, order=None) -> Tensor:
        """Regroup feature dims, e.g. ``(heads, head_dim) -> (d_model,)``; sizes must match."""
        if total_size(dims) != x.size:
            raise ValueError(f"reshape of {x.name}: size {total_size(dims)} != {x.size}")
        attrs = {} if order is None else {"order": tuple(order)}
        return graph._op(Reshape.kind, (x,), dims, name, **attrs)

    @staticmethod
    def slice(graph: Graph, x: Tensor, dims: tuple[Dim, ...], name: str, select: dict | None = None,
              position_index=None) -> Tensor:
        """Select fractional feature ranges or positions, then regroup into the output dimensions."""
        attrs = {} if select is None else {"select": dict(select)}
        if position_index is not None:
            attrs["position_index"] = position_index
        return graph._op(Reshape.kind, (x,), dims, name, slice=True, **attrs)

    # ----- theory: the same entries, regrouped -----------------------------------------------------------------------
    # an injective selection (a slice, a permutation, a regrouping): the backward scatters the output gradient
    rule_set = rulelang.RuleSet(
        "reshape", forward=claim("RESHAPE_FORWARD", x=X), delta=present("RESHAPE_FORWARD", x=DX),
        backward=(If(Le(OUTPUT_SIZE, INPUT_SIZE),
                     claim("RESHAPE_BACKWARD_SCATTER", g=G, output_size=OUTPUT_SIZE, input_size=INPUT_SIZE),
                     Fail("{name}: the scatter backward needs an injective selection, but the output outgrows "
                          "the input")),))
    claims = rule_set.claims()

    def own_stated(self, op, assumptions=None):
        return super().own_stated(op, assumptions) + ((REPEATED_SELECTION,) if repeats_positions(op) else ())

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
                _features(x, x.physical_layout)
                _features(y, op.attrs["physical_shape"])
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

    def run(self, op, xs, w, ctx):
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
            axis, index = op.attrs["position_index"]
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

    def predict(self, op, xs, ctx):
        return xs[0]

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def _unsupported(self, op, reason: str) -> UnsupportedFirstStepError:
        return UnsupportedFirstStepError(self.kind, op, f"{op.output.name}: {reason}")

    def first_step(self, op, xs, y, sc):
        """A regroup keeps its entries in order; a feature selection keeps its features' laws and pads the gradient
        with zeros (`Stat.profile`); a position selection restricts the uses and scatters the signals back."""
        from dataclasses import replace

        from .. import lost
        from ..along import rounded, structured
        from ..step_constants import StepRule, gaussian_factors, restrict_gradient, with_profile
        from ..use_kernels import Uses
        source = xs[0]
        moved = {"order", "physical_shape", "physical_identity"} & set(op.attrs)     # `run` reads these first
        kept = None if moved else self._kept_features(op, sc)
        before, after = op.inputs[0].dims, op.output.dims
        same_layout = (not moved and kept is None and len(before) == len(after)
                       and all(sc.ctx.size(a) == sc.ctx.size(b) and bool(a.size.powers) == bool(b.size.powers)
                               for a, b in zip(before, after)))
        axis_map = tuple((i, i) for i, d in enumerate(after) if not d.size.powers)
        order = self._lost_order(op, sc.ctx) if kept is None else None
        identity = order is not None and np.array_equal(order, np.arange(len(order)))
        blocks = self._row_blocks(op, sc.ctx) if kept is None and order is None else None

        def along(a, permutation):
            if permutation is None:
                return None if structured(a) else a
            if identity or a is None or a.cov is None:
                return a
            return replace(a, cov=a.cov[np.ix_(permutation, permutation)])

        forward_order = order if identity or order is None else np.argsort(order)
        value = None if source.value is None or forward_order is None else source.value[forward_order]
        forward_along = along(source.along, forward_order)
        if blocks is not None:
            fine, coarse, folding, row_order = blocks
            width = sc.ctx.numel(before) // fine
            factor = fine // coarse
            root = math.sqrt(factor)
            eye = np.eye(factor)
            grouped = np.argsort(row_order)
            first = grouped[::factor]

            def lift(a):
                return np.kron(a, eye)[..., row_order[:, None], row_order]

            def lower(a):
                block = a[..., first[:, None], first]
                return block if np.array_equal(a, lift(block)) else None

            def regroup_along(a, expand):
                if a is None or a.cov is None:
                    return a
                # Fluctuations along growing coordinates are independent in Along.
                cov = lift(a.cov) if expand else lower(a.cov)
                return None if cov is None else replace(a, cov=cov)

            def pool(a):
                a = a[np.ix_(grouped, grouped)]
                return a.reshape(coarse, factor, coarse, factor).diagonal(axis1=1, axis2=3).mean(axis=-1)

            def regroup_lost(moments, base):
                if moments is None or moments.empty:
                    return moments
                rows = coarse if folding else fine
                if moments.stored or moments.flat or moments.own_only or moments.psi.shape[1:] != (rows, rows):
                    return None
                # Probes divide by RMS and square-root row width.
                if not folding:
                    psi, chi = lower(moments.psi), lower(moments.chi)
                    if psi is None or chi is None or base is None:
                        return None
                    deficit = None if moments.deficit is None else pool(moments.deficit)
                    return replace(moments, psi=root * psi, chi=root * chi, deficit=deficit)
                if source.along is None or source.along.mean is None:
                    return None
                out = lost.transformed(moments, lambda a: lift(a) / root)
                gram = source.along.second(fine)
                cross, square = lost.row_terms(out, gram)
                deficit = (cross + cross.T - square) / width
                old = 0.0 if moments.deficit is None else moments.deficit
                bound_cross, bound_square = lost.row_terms(out, gram, absolute=True)
                bound = pool((bound_cross + bound_cross.T + bound_square) / width) + np.abs(old)
                # Fixed roundings: lift scaling, two deficit additions, two divisions (width and pool), subtract.
                fixed_roundings = 6
                depth = (fine + 1) * (len(out.keys) + 1) + factor + fixed_roundings
                if not np.all(rounded(np.abs(pool(deficit) - old), bound, depth)):
                    return None
                return replace(out, deficit=deficit)

            forward_along = regroup_along(source.along, not folding)

        def features(g):
            if kept is None:
                if moved and g.profile is not None:
                    raise self._unsupported(op, f"a gradient's coordinate profile through {sorted(moved)}: its map of "
                                                "features is not derived")
                if blocks is None:
                    base = along(g.along, order)
                    moments = g.lost if same_layout or order is not None else lost.only_if_empty(g.lost)
                else:
                    base = regroup_along(g.along, folding)
                    moments = regroup_lost(g.lost, base)
                if (order is not None and not identity and moments is not None and not moments.empty
                        and (moments.stored or moments.psi.shape[1] == len(order))):
                    moments = lost.permuted(moments, order)
                out = replace(g, along=base,
                              shared_scale=tuple(s.remap(axis_map) for s in g.shared_scale) if same_layout else ())
                return out.with_lost(moments, "the reshape does not map the fixed rows of lost directions")
            if g.score_rows is not None:
                raise self._unsupported(op, "a score gradient's row moments under a feature selection")
            ms = np.zeros(kept.size)        # the scatter: n ms(input) = m ms(output) (claims.RESHAPE_BACKWARD_SCATTER)
            ms[kept] = 1.0 if g.profile is None else g.profile
            out = replace(g, along=along(g.along, None), shared_scale=())
            out = out.with_lost(lost.only_if_empty(g.lost), "feature selection changes the row probes")
            return with_profile(out, ms)
        if "position_index" not in op.attrs:
            # Selection and regrouping preserve i.i.d. rows, but do not carry a fixed statistic's groups.
            return StepRule(lambda g: (features(g),), abs_mean=source.abs, kurt=source.kurt, inherit=True,
                            structured=True, fixed_directions=same_layout or order is not None,
                            along=forward_along, value=value, energy_scale=1.0 if kept is None and not moved else None,
                            row=source.row if gaussian_factors(source) is not None
                            and (blocks is None or forward_along is not None) else None)
        axis, index = op.attrs["position_index"]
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
        repeated = len(set(selected)) != len(selected)

        def backward(g):
            # a scatter of the selected positions' signals onto the source axis (repeated indices accumulate)
            out = restrict_gradient(sc, features(g), lambda m: selection.T @ m @ selection, source.positions)
            if repeated:
                out = replace(out, shared_scale=()).with_lost(
                    lost.only_if_empty(out.lost), "repeated positions accumulate gradients into the same use")
            return (out,)
        return StepRule(backward, abs_mean=source.abs * math.sqrt(scale), kurt=source.kurt, uses=out_uses,
                        positions=len(selected), rms=source.rms * math.sqrt(scale), structured=True,
                        along=along(source.along, forward_order))

    def _row_blocks(self, op, ctx):
        """Recognise a row-major regroup that concatenates whole growing rows."""
        from ..along import fixed_size
        from ..lost import supported

        attrs, x, y = op.attrs, op.inputs[0], op.output
        if {"order", "physical_identity", "position_index", "physical_index", "select", "slice"} & attrs.keys():
            return None
        if "physical_shape" in attrs and not _positions_kept(x.physical_layout, attrs["physical_shape"]):
            return None

        def split_prefix(dims):
            spans = _feature_runs(dims, ctx)
            return (spans[0][1], spans[1:]) if spans and not spans[0][0] else (1, spans)

        for t in (x, y):
            layout, dims = t.physical_layout, t.dims
            if layout is not None and tuple(layout[len(layout) - len(dims):]) != dims:
                return None
        left, before_spans = split_prefix(x.dims)
        right, after_spans = split_prefix(y.dims)
        # A moved fixed axis must precede the first growing span, or it interleaves the growing rows.
        if not before_spans or not after_spans or before_spans[1:] != after_spans[1:]:
            return None
        _, in_width, in_growth = before_spans[0]
        _, out_width, out_growth = after_spans[0]
        if left * in_width != right * out_width or in_growth != out_growth:
            return None
        before, after = (fixed_size(t.dims, ctx) for t in (x, y))
        fine, coarse = max(before, after), min(before, after)
        if fine != coarse and fine % coarse == 0 and supported(fine):
            # Fine row order: (kept prefix, folded index, kept suffix).
            prefix = min(left, right)
            order = np.arange(fine).reshape(prefix, coarse // prefix, fine // coarse).swapaxes(1, 2).ravel()
            return fine, coarse, before > after, order

    def _lost_order(self, op, ctx):
        """Output row indices in input order, for a regroup or axis permutation preserving row spans."""
        from ..lost import supported
        before, after = op.inputs[0].dims, op.output.dims
        fixed = [i for i, d in enumerate(before) if not d.size.powers]
        shape = tuple(ctx.size(before[i]) for i in fixed)
        rows = math.prod(shape)
        if not supported(rows):
            return None
        if op.attrs.get("physical_identity"):
            return np.arange(rows) if before == after else None
        if "order" in op.attrs:
            permutation = self._feature_order(op)
            if permutation is None or any(bool(before[i].size.powers) != bool(d.size.powers)
                                          for i, d in zip(permutation, after)):
                return None
            axes = tuple(fixed.index(i) for i in permutation if i in fixed)
            return np.argsort(np.arange(rows).reshape(shape).transpose(axes).ravel())
        if {"physical_shape", "physical_index", "slice"} & set(op.attrs):
            return None

        return np.arange(rows) if _feature_runs(before, ctx) == _feature_runs(after, ctx) else None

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
            return model.linear_map(op, xs[0], lambda value: target.tape(self.run(op, [source.physical(value)], None,
                                                                                    model.ctx)), name)
        fn = model.fn(op)
        if op.inputs[0].physical_layout is None and xs[0].pairwise:
            if "physical_index" in op.attrs:
                raise LimitRefusal(f"{name}: a pairwise tensor's physical index requires a physical layout")
            if tuple(op.attrs.get("order", (0, 1, 2))[:3]) != (0, 1, 2):
                raise LimitRefusal(f"{name}: moving pairwise position axes requires a physical layout")
            selected = op.attrs.get("position_index")      # an integer index removes its axis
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


def repeats_positions(op) -> bool:
    """Whether a position selection's fixed table may name a position twice: a repeat, or negative and nonnegative
    indices (which may coincide; the extent is not read)."""
    index = op.attrs.get("position_index")
    index = index[1] if isinstance(index, tuple) else index
    if index is None or isinstance(index, (Integral, slice)):
        return False
    table = np.asarray(index)
    return table.dtype != bool and (len(np.unique(table)) < table.size or bool((table < 0).any() and (table >= 0).any()))
