"""reshape: regroup feature dims (same entries, new dims); also a slice of the features (``slice=True``)."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from numbers import Integral
from typing import NamedTuple

import numpy as np

from .. import coordinates, lineage, rulelang
from ..along import fixed_dims, structured
from ..assumptions import NONEMPTY_SELECTION
from ..capture import Law
from ..errors import DerivationError, LimitRefusal, UnsupportedMeasurementError
from ..exponents import ONE, Mono
from ..graph import Dim, Graph, Tensor, count_value, exact_count, total_size
from ..lipschitz import UNIT_BOUND, Bound, OpBound, const, extent, feature_axes, layout_of, least, scaled, trailing
from ..overlap import Carry, Role
from ..physical_layout import PhysicalLayout, expanded, factors
from ..rulelang import DX, G, X, Absent, Fail, Flag, If, Or, Var, claim, present
from ..counts import position_axis
from ..index_maps import IndexMap, Map
from .base import (first_order, KEPT, MAPS, MOVES_COORDINATES, NORMALISED, POSITION, BaseValue, Dependence, InitRows,
                   Moments, Primitive, Sums, Tail, UnsupportedFirstStepError, laid_out_pairwise, own_first, passes,
                   rescaled)
from .dependence import Gather

SCATTER_OUTPUT, SCATTER_INPUT = Var("scatter_output_size"), Var("scatter_input_size")
REPEATS = Flag("repeated_selection")       # `repeats_positions`
SELECTS = Flag("reshape_selection")
UNKNOWN_COUNTS = Or(Absent(SCATTER_OUTPUT), Absent(SCATTER_INPUT))


def _selection_rule(read, value):
    return If(UNKNOWN_COUNTS, Fail("{name}: the executed selection cardinality ratio is undetermined"),
              read("RESHAPE_SELECTION", x=value, input_size=SCATTER_INPUT, output_size=SCATTER_OUTPUT))


def _crops(attrs) -> dict:
    """The feature crops {axis: (lo, hi)}: none where the builder recorded no ``select`` (`Reshape.slice`)."""
    return attrs["select"] if "select" in attrs else {}


def _literal(index) -> bool:
    """Whether a position index is a nonempty list of integer positions (its length the gathered extent)."""
    return isinstance(index, (list, tuple)) and bool(index) and all(type(i) is int for i in index)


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
    differs from either end."""
    def same(a, b) -> bool:
        return a is not _CHANGED and a != "infer" and a == b
    pairs, left = [], 0
    while left < min(len(before), len(after)) and same(before[left], after[left]):
        pairs.append((left, left))
        left += 1
    right = 1
    while right <= min(len(before), len(after)) - left and same(before[-right], after[-right]):
        pairs.append((len(before) - right, len(after) - right))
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
            raise DerivationError(f"{op.output.name}: executed axis {p} of {before} becomes axis {q} of {after}, "
                                  "packed on one side only")
    pairs = [(i, j) for p, q in pairs for i, j in zip(left[p], right[q])]
    before, after = expanded(before), expanded(after)
    x_at = _features(op.inputs[0], before)
    y_at = _features(op.output, after)
    links = []
    for p, q in pairs:
        if (p in x_at) != (q in y_at) or (p in x_at and before[p] != after[q]):
            raise DerivationError(f"{op.output.name}: executed axis {p} ({before[p]}) becomes {q} ({after[q]}), "
                                  "which the layouts do not record as one feature")
        if p in x_at:
            links.append([("out", y_at[q]), ("in", 0, x_at[p])])
    return links


def _features(t, layout: tuple) -> dict[int, int]:
    """Executed axis -> feature axis of ``t``: the layout's feature entries are its dims in order (else refused)."""
    at = [i for i, a in enumerate(layout) if isinstance(a, Dim)]
    if tuple(layout[i] for i in at) != t.dims:
        raise DerivationError(f"{t.name}: layout {layout} does not hold its dims {t.dims} in order")
    return {i: k for k, i in enumerate(at)}


def _selected(op) -> tuple:
    """A position selection's (axis, index); (None, None) for none, or a slice of every axis."""
    selected = op.attrs.get("position_index")
    return selected if isinstance(selected, tuple) and len(selected) == 2 else (None, None)


def source_layout(op):
    """The layout ``op`` reads its input in: the one its position selection was traced at (``input_shape``), else the
    input's recorded one."""
    return op.attrs["input_shape"] if "input_shape" in op.attrs else op.inputs[0].physical_layout


def _keeps_positions(op) -> bool:
    """Whether the output at each position regroups the input's entries at that position only."""
    attrs = op.attrs
    if attrs.get("physical_identity"):
        return True
    if {"position_index", "physical_index"} & set(attrs) or (attrs.get("slice") and not _crops(attrs)):
        return False                        # may select positions
    layout = source_layout(op)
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
    attrs, layout = op.attrs, source_layout(op)
    if "order" not in attrs or {"physical_identity", "position_index", "physical_index", "physical_shape"} & set(attrs):
        return _keeps_positions(op)
    return layout is None or len(attrs["order"]) == len(layout)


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
        keeping its end axes of identical extent) reads the recorded layout, or, unrecorded, the canonical (batch,
        position, *dims) only where that keeps every distinct feature (an unrecorded conv output executes otherwise).
        The feature reshape regroups the trailing len(dims) axes (refused if a recorded layout does not end in them);
        a ``physical_identity`` view relates two row-major views of one storage."""
        x, y = op.inputs[0], op.output
        if op.attrs.get("physical_identity"):
            return [[("out", q), ("in", 0, p)] for p, q in row_major_kept(x.dims, y.dims)]
        if not {"order", "physical_shape", "physical_index"} & set(op.attrs):
            # `run`'s feature reshape: the trailing len(dims) axes regrouped, row-major, a selected axis changed
            layout = source_layout(op)
            if layout is not None and tuple(layout[len(layout) - len(x.dims):]) != x.dims:
                raise DerivationError(f"{y.name}: {x.name}'s features are not its trailing axes in {layout}")
            selected = set(_crops(op.attrs))
            features = tuple(_CHANGED if k in selected else d for k, d in enumerate(x.dims))
            return [[("out", q), ("in", 0, p)] for p, q in row_major_kept(features, y.dims)]
        if (layout := source_layout(op)) is not None:
            return self._executed_links(op, tuple(layout))
        why = f"{y.name}: {x.name}'s executed layout is not recorded, and the canonical one "
        if len(set(x.dims)) < len(x.dims):      # which of two same dims is which is the layout's alone
            raise DerivationError(f"{why}cannot tell its repeated dims apart")
        try:
            links = self._executed_links(op, ("batch", "position", *x.dims))
        except DerivationError as error:
            raise DerivationError(f"{why}contradicts it ({error})") from error
        if {s[2] for group in links for s in group if s[0] == "in"} != set(range(len(x.dims))):
            raise DerivationError(f"{why}would not keep every feature (a conv's output, e.g., is not canonical)")
        return links

    def _executed_links(self, op, before: tuple) -> list[list]:
        """`axis_links` of a permutation, a select or a traced regroup, on the executed input layout ``before``."""
        y = op.output
        if "order" in op.attrs:
            order = op.attrs["order"]
            if len(order) != len(before):
                raise DerivationError(f"{y.name}: order {order} does not permute {before}")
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
        # a selection on the position axis (`position_axis`): an integer removes the axis, a slice keeps the positions
        # it picks; on another lead axis, an unbind or an axis order over a known layout (its slot axes stay the
        # input's slot axes): each output slot holds entries of one input slot; any other regroup keeps every entry
        # somewhere; a feature select reads each selected dim's kept fraction
        attrs, x = op.attrs, op.inputs[0]
        axis, index = _selected(op)
        layout = source_layout(op)
        ordered = "order" in attrs and layout is not None and len(attrs["order"]) == len(layout)
        if axis is not None and axis == position_axis(layout, x.dims):
            # an integer picks one, a slice keeps the positions it picks, a list gathers (its length the output's)
            relation = Map(("pick", index) if isinstance(index, Integral) else ("slice", index)
                           if isinstance(index, slice) else ("gather", len(index)) if _literal(index) else "gather")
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
        select = _crops(attrs) if attrs.get("slice") else None
        if select and len(x.dims) == len(op.output.dims) and all(
                x.dims[j] is op.output.dims[j] for j in range(len(x.dims)) if j not in select):
            relation = replace(relation, features=tuple(
                ("take", op.output.dims[j], x.dims[j], Fraction(lo), Fraction(hi)) for j, (lo, hi) in select.items()))
        return IndexMap((relation,), 1 if relation.kind == "identity" and relation.keys == "identity" else None)

    def output_layout(self, op):
        x, layout = op.inputs[0], source_layout(op)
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
        if "physical_index" in op.attrs:
            if (selection := effective_selection(op)) is None:
                return None
            axis = selection.axis
            after = (*layout[:axis], *layout[axis + 1:])
            return after if tuple(d for d in expanded(after) if isinstance(d, Dim)) == op.output.dims else None
        # `run`'s feature reshape, a selected feature range included: the trailing len(dims) axes regrouped
        if len(layout) < len(x.dims):
            return None
        if x.dims and layout[-len(x.dims):] != x.dims:
            return None
        prefix = layout[:-len(x.dims)] if x.dims else layout
        if "position_index" in op.attrs and not _full_slice(_selected(op)[1]):
            selection = effective_selection(op)
            if selection is not None:
                axis, count = selection.axis, selection.selected_count
            else:
                # A literal slice can have a known layout even when it can be empty.
                axis, index = _selected(op)
                if not _is_integer(axis) or not -len(layout) <= axis < len(layout) or not isinstance(index, slice):
                    return None
                axis %= len(layout)
                count = _slice_extent(layout[axis], index)
                if count is None:
                    return None
            if axis is None or axis >= len(prefix):
                return None
            prefix = (*prefix[:axis], *((count,) if count is not None else ()), *prefix[axis + 1:])
        elif "position_index" not in op.attrs and not _keeps_positions(op):
            return None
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
              position_index=None, physical_index=None, input_shape=None) -> Tensor:
        """Select fractional feature ranges or positions (or one entry of a physical axis), then regroup into the output
        dimensions. ``input_shape``: the layout the selection reads ``x`` in, where ``x`` records none."""
        attrs = {} if select is None else {"select": dict(select)}
        for key, value in (("position_index", position_index), ("physical_index", physical_index),
                           ("input_shape", input_shape)):
            if value is not None:
                attrs[key] = value
        return graph._op(Reshape.kind, (x,), dims, name, slice=True, **attrs)

    # ----- theory: the same entries, regrouped -----------------------------------------------------------------------
    # The scatter uses the executed cardinality ratio. A literal table bounds multiplicity by its own length.
    rule_set = rulelang.RuleSet(
        "reshape", forward=If(SELECTS, _selection_rule(claim, X), claim("RESHAPE_FORWARD", x=X)),
        delta=If(SELECTS, _selection_rule(present, DX), present("RESHAPE_FORWARD", x=DX)),
        backward=(If(UNKNOWN_COUNTS,
                     Fail("{name}: the executed scatter cardinality ratio is undetermined"),
                     If(REPEATS, claim("RESHAPE_BACKWARD_REPEATED", g=G, output_size=SCATTER_OUTPUT,
                                       input_size=SCATTER_INPUT),
                        claim("RESHAPE_BACKWARD_SCATTER", g=G, output_size=SCATTER_OUTPUT, input_size=SCATTER_INPUT))),),
        finite_rms_inputs=True)
    claims = rule_set.claims()

    def upstream_stated(self, op, d, optimizer):
        selection = effective_selection(op) if selects_entries(op) else None
        return (NONEMPTY_SELECTION,) if selection is not None and selection.may_empty else ()

    def premise_reach(self, op, graph):
        # the selection's backward reaches the parameters upstream, its value every coefficient downstream
        return tuple(graph.downstream_tensors([op.output]))

    def init_rows(self, op, over, rows):
        x = op.inputs[0]            # a plain regroup of every feature: a row holds the same entries
        return rows.of(x, x.dims) if not op.attrs and over == op.output.dims else None

    def local_along(self, op, dim, index):
        x = op.inputs[0]
        if op.attrs.get("physical_identity") or "order" in op.attrs:
            return dim in x.dims and dim in op.output.dims                  # same entries, axes permuted
        if op.attrs.get("slice") and _crops(op.attrs) and "position_index" not in op.attrs:
            return self.slice_local_along(op, dim)
        if op.attrs.get("slice") or "physical_index" in op.attrs:
            return None
        before, after = ((source_layout(op), op.attrs["physical_shape"]) if "physical_shape" in op.attrs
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

    def reads_visible_entries(self, op):
        # a regroup keeps every entry, so the visible ones' mean square is the input's
        return not selects_entries(op)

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
                _features(x, source_layout(op))
                _features(y, op.attrs["physical_shape"])
        except DerivationError:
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
        except DerivationError:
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
        if "physical_shape" in op.attrs and source_layout(op) is None:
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
        value = xs[0]
        if ctx.guard_shape_counts and value.numel() == 0:
            raise ValueError(f"{op.output.name}: reshape RMS requires a nonempty input")
        if op.attrs.get("physical_identity"):
            return value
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
        select = _crops(op.attrs)
        if ctx.guard_shape_counts and select and "physical_index" not in op.attrs:
            lead = value.ndim - len(op.inputs[0].dims)
            if lead < 0 or any(value.shape[lead + k] != ctx.size(op.inputs[0].dims[k]) for k in select):
                raise ValueError(f"{op.output.name}: cropped feature extents differ from the build")
        if {"physical_index", "position_index"} & op.attrs.keys():
            selection = effective_selection(op)
            if selection is not None and selection.axis is not None:
                layout = source_layout(op)
                rank = len(layout)
                if value.ndim != rank:
                    raise ValueError(f"{op.output.name}: selection requires rank {rank}, got {value.ndim}")
                ctx.check_extent(op, f"selected axis {selection.axis}", layout[selection.axis],
                                 value.shape[selection.axis])
        if "physical_index" in op.attrs:
            axis, index = op.attrs["physical_index"]
            return value.select(axis, index)
        if select:
            # Feature indices are recorded in the original executor layout; slice them before an integer
            # position selector can remove an axis and shift those indices.
            lead = value.dim() - len(op.inputs[0].dims)       # batch and position axes in front of the features
            kept = [slice(round(select[k][0] * n), round(select[k][1] * n)) if k in select else slice(None)
                    for k, n in enumerate(value.shape[lead:])]
            if any(kept[k].start >= kept[k].stop for k in select):
                raise ValueError(f"{op.output.name}: feature crop selects no entries")
            value = value[(*[slice(None)] * lead, *kept)]
        if "position_index" in op.attrs:
            axis, index = op.attrs["position_index"]
            kept = [slice(None)] * value.ndim
            kept[axis] = index
            value = value[tuple(kept)]
        if "position_index" in op.attrs or select:
            if ctx.guard_shape_counts and value.numel() == 0:
                raise ValueError(f"{op.output.name}: reshape RMS requires a nonempty output")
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

    def validate_shape(self, op, ctx):
        if selects_entries(op) and "physical_index" not in op.attrs:
            for k, (lo, hi) in _crops(op.attrs).items():
                dim = op.inputs[0].dims[k]
                size = ctx.size(dim)
                ctx.check_extent(op, f"cropped feature axis {k}", dim, size)
                for build, extent in (("reference", ctx.base_size(dim)), ("build", size)):
                    if _crop_count(extent, lo, hi) <= 0:
                        raise ValueError(f"{op.output.name}: feature crop selects no entries at the {build}'s extent "
                                         f"{extent}")
            axis, index = _selected(op)
            layout = source_layout(op)
            if ctx.guard_shape_counts and isinstance(index, slice) and layout is not None and _is_integer(axis):
                for build in ("reference", "build"):        # an undeclared extent: run checks it
                    extent = ctx.declared_extent(op, f"selected axis {axis}", layout[axis], build == "reference")
                    if extent is not None and not range(extent)[index]:
                        raise ValueError(f"{op.output.name}: the position selection {index} keeps no entries at the "
                                         f"{build}'s extent {extent}")

    def predict(self, op, xs, ctx):
        if "position_index" in op.attrs:
            return xs[0][0], xs[0][1]
        # independent entries of one mean stay so, selected or regrouped (their order along fixed axes is not
        # composed: a covariance is not derived), where each output entry's fixed coordinates are a function of its
        # input entry's (`_regroups_fixed`): one carved out of another axis indexes entries the input's along says
        # nothing of
        kept = not structured(xs[0].along) and self._regroups_fixed(op, ctx)
        return Moments(*xs[0], xs[0].along if kept else None)

    def _regroups_fixed(self, op, ctx) -> bool:
        """Whether every output fixed axis's coordinate is a function of the input's fixed axes' and every other input
        axis's of the output's others: an axis order or selection keeping the fixed dims, or a row-major regroup of
        trailing features (`_function_of`, both ways)."""
        x, out = op.inputs[0].dims, op.output.dims
        if op.attrs.get("physical_identity"):
            return True
        kept = Counter(fixed_dims(out))
        if "order" in op.attrs:
            return kept == Counter(fixed_dims(x))
        if "physical_shape" in op.attrs:       # its features trailing on both sides: the leading axes regroup apart
            layout = layout_of(op.inputs[0])
            if (not out or list(op.attrs["physical_shape"][-len(out):]) != list(out)
                    or (layout is not None and list(layout[-len(x):]) != list(x))):
                return False
        elif "physical_index" in op.attrs:
            return kept <= Counter(fixed_dims(x))
        sizes = [ctx.size(d) for d in x]
        if select := op.attrs.get("select"):
            for k, (lo, hi) in select.items():
                sizes[k] = round(hi * sizes[k]) - round(lo * sizes[k])
        fixed_in, fixed_out = [not d.size.powers for d in x], [not d.size.powers for d in out]
        sizes_out = [ctx.size(d) for d in out]
        if math.prod(sizes_out) != math.prod(sizes):        # positions folded into features: a regroup of no flat index
            return False
        return (_function_of(sizes_out, fixed_out, sizes, fixed_in)
                and _function_of(sizes, [not f for f in fixed_in], sizes_out, [not f for f in fixed_out]))

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def _unsupported(self, op, reason: str) -> UnsupportedFirstStepError:
        return UnsupportedFirstStepError(self.kind, op, f"{op.output.name}: {reason}")

    def first_step(self, op, xs, y, sc):
        """A regroup keeps its entries in order; a feature selection keeps its features' laws and pads the gradient
        with zeros (`Stat.profile`); a position selection restricts the uses and scatters the signals back."""
        from dataclasses import replace

        from ..along import INDEPENDENT
        from ..step_constants import GAUSSIAN_ROWS, StepRule, restrict_gradient, with_profile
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
            ms = np.zeros(kept.size)        # the scatter: n ms(input) = m ms(output) (claims.RESHAPE_BACKWARD_SCATTER)
            ms[kept] = 1.0 if g.profile is None else g.profile
            return with_profile(g, ms)
        if "position_index" not in op.attrs:
            # g . x = g_out . y keeps the radial share; a regroup or selection of i.i.d. Gaussian entries keeps them
            # so, a fixed statistic's groups are not kept
            def backward(g):
                return (replace(features(g), along=None if structured(g.along) else INDEPENDENT),)
            return StepRule(backward, abs_mean=source.abs, kurt=source.kurt, inherit=True, structured=True,
                            row=GAUSSIAN_ROWS if source.row == GAUSSIAN_ROWS else None)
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

        def backward(g):
            # a scatter of the selected positions' signals onto the source axis (repeated indices accumulate)
            return (restrict_gradient(sc, features(g), lambda m: selection.T @ m @ selection, source.positions),)
        return StepRule(backward, abs_mean=source.abs * math.sqrt(scale), kurt=source.kurt, uses=out_uses,
                        positions=len(selected), rms=source.rms * math.sqrt(scale))

    def _kept_features(self, op, sc) -> np.ndarray | None:
        """Which input features (row-major) a selection keeps, as `run` selects them; None: every one, in order."""
        x = op.inputs[0]
        shape = [sc.ctx.size(d) for d in x.dims]
        kept = np.ones(shape, dtype=bool)
        if "physical_index" in op.attrs:
            axis, index = op.attrs["physical_index"]
            k = _feature_axis(op, axis)
            if k is None:
                raise self._unsupported(op, f"an index on executed axis {axis}, which is not one of its features")
            mask = np.zeros(shape[k], dtype=bool)
            mask[index] = True
            kept &= mask.reshape([-1 if a == k else 1 for a in range(len(shape))])
        elif _crops(op.attrs):
            layout = source_layout(op)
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
        if xs[0].pairwise:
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


def _feature_axis(op, axis: int) -> int | None:
    """The feature axis of ``op``'s input at executed axis ``axis`` (`source_layout`, else the canonical (batch,
    position, *dims)), or None where that axis is not a feature dim placed once."""
    x = op.inputs[0]
    layout = source_layout(op) or ("batch", "position", *x.dims)
    entry = layout[axis] if -len(layout) <= axis < len(layout) else None
    return x.dims.index(entry) if isinstance(entry, Dim) and x.dims.count(entry) == 1 else None


def _places(sizes) -> list[tuple[int, int]]:
    """Each axis's place values [lo, hi) in a row-major flat index of axes ``sizes``."""
    return [(math.prod(sizes[k + 1:]), math.prod(sizes[k:])) for k in range(len(sizes))]


def _function_of(targets, chosen, sources, given) -> bool:
    """Whether, in a row-major regroup of axes ``sources`` into ``targets`` (equal totals), the coordinate of every
    ``chosen`` target axis is a function of the ``given`` source axes': its place values [a, b) lie within the widest
    run of given axes [L, T) (a size-1 axis has no digit, so it never breaks one) with L | a and b | T, so it is
    floor(f / a) mod (b / a) of their digits alone."""
    places = _places(sources)
    given = [g or lo == hi for (lo, hi), g in zip(places, given)]
    for (a, b), pick in zip(_places(targets), chosen):
        if not pick or b == a:
            continue
        over = [k for k, (lo, hi) in enumerate(places) if lo < b and hi > a]
        if not over or not all(given[k] for k in over):
            return False
        first, last = over[0], over[-1]
        while first > 0 and given[first - 1]:
            first -= 1
        while last < len(places) - 1 and given[last + 1]:
            last += 1
        if a % places[last][0] or places[first][1] % b:
            return False
    return True


def _is_integer(index) -> bool:
    return isinstance(index, Integral) and not isinstance(index, bool)


def _full_slice(index) -> bool:
    return (isinstance(index, slice) and index.start in (None, 0) and index.stop is None
            and index.step in (None, 1))


def selects_entries(op) -> bool:
    """Whether the executor reads a selection in place of a bijection."""
    if op.kind != "reshape":
        return False
    x, y, attrs = op.inputs[0], op.output, op.attrs
    if attrs.get("physical_identity") or {"order", "physical_shape"} & attrs.keys():
        return False
    index = attrs.get("position_index")
    full = isinstance(index, tuple) and len(index) == 2 and _full_slice(index[1])
    return ("physical_index" in attrs or bool(_crops(attrs))
            or (index is not None and not full) or (bool(attrs.get("slice")) and x.size != y.size))


class Selection(NamedTuple):
    output: Mono
    input: Mono
    repeats: bool
    axis: int | None = None
    selected_count: object = None
    may_empty: bool = False     # empty at some executed extent the build does not exclude (`NONEMPTY_SELECTION`)


def effective_selection(op) -> Selection | None:
    """Selection analysis, shared across a derivation's graph snapshot."""
    from .. import rule_memo

    return rule_memo.once(("reshape selection", op), op, lambda: _effective_selection(op))


def _effective_selection(op) -> Selection | None:
    """Resolve the executor's selector and counts together, using its extent after the feature crop."""
    from ..counts import CountAnalysis

    if not selects_entries(op):
        return Selection(ONE, ONE, False)
    x, y, attrs = op.inputs[0], op.output, op.attrs
    physical = attrs.get("physical_index")
    index = physical if physical is not None else attrs.get("position_index")
    if physical is None and _full_slice(_selected(op)[1]):
        index = None
    select = {} if physical is not None else _crops(attrs)
    if any(not _is_integer(k) or not 0 <= k < len(x.dims) or not 0 <= lo < hi <= 1
           for k, (lo, hi) in select.items()):
        return None
    layout = source_layout(op)
    if select and layout is not None and layout[len(layout) - len(x.dims):] != x.dims:
        return None
    if index is None and x.size != y.size:
        return None   # a regroup or a positive fixed fraction preserves feature growth
    for k, (lo, hi) in select.items():
        base = x.dims[k].base_size
        if base is not None and _crop_count(base, lo, hi) <= 0:
            return None
    if index is None:
        size = total_size(tuple(x.dims[k] for k in select))
        return Selection(size, size, False)
    if layout is None or not isinstance(index, tuple) or len(index) != 2:
        return None
    axis, selector = index
    if physical is not None and not _is_integer(selector):
        return None
    if not _is_integer(axis) or not -len(layout) <= axis < len(layout):
        return None
    axis %= len(layout)
    extent = layout[axis]
    feature = axis - (len(layout) - len(x.dims))
    graph = op.graph
    exact = exact_count(extent, None if graph is None else graph.position_extents)
    if exact is not None:
        if exact <= 0:
            return None
        source = ONE
    else:
        analysis = None if graph is None else CountAnalysis(graph)
        # a successful integer or nonempty table selection: a nonempty count
        scales = (None if analysis is None else analysis.positive(extent) if isinstance(selector, slice)
                  else analysis.nonempty(extent))
        if not scales:
            return None
        source = next((s for s in scales if ONE.le(s) and all(t.le(s) for t in scales)), None)
        if source is None:
            return None
    effective = exact
    if feature in select:
        if exact is not None:
            lo, hi = select[feature]
            effective = _crop_count(exact, lo, hi)
        else:
            return None  # a second selection here needs the rounded, cropped extent
    base = None if effective is not None else _base_extent(extent, graph)
    if base is not None and isinstance(selector, slice) and not range(base)[selector]:
        raise DerivationError(f"{y.name}: the position selection {selector} keeps no entries at the base build "
                              f"(extent {base})")
    selected = _selected_size(selector, source, effective, extent)
    if selected is None:
        return None
    target, repeats, count, may_empty = selected
    shared = total_size(tuple(x.dims[k] for k in select if k != feature))
    return Selection(shared + target, shared + source, repeats, axis, count, may_empty and base is None)


class _Undeclared(Exception):
    pass


def _empty_below(index: slice, settled: int) -> bool:
    """Whether ``index`` keeps no entries at some extent n < ``settled``: the clamped bounds' gap is linear in n
    between the breaks where n passes |start| or |stop|, so its least is at a break or an end (int bounds,
    `_slice_extent` casts them)."""
    ends = (abs(index.start or 0), abs(index.stop or 0))
    candidates = {1, settled - 1} | {end + delta for end in ends for delta in (-1, 0, 1)}
    return any(not range(n)[index] for n in candidates if 1 <= n < settled)


def _base_extent(extent, graph) -> int | None:
    """``extent`` at the base build where the graph declares it (dims' base sizes, traced input axes); else None."""
    def leaf(value):
        if isinstance(value, Dim) and value.base_size is not None:
            return value.base_size
        extents = {} if graph is None else graph.position_extents
        if isinstance(value, tuple) and value[0] == "input" and value[1:] in extents:
            return extents[value[1:]][0]
        raise _Undeclared
    try:
        return count_value(extent, leaf)
    except _Undeclared:
        return None


def _crop_count(size: float, lo, hi) -> int:
    return round(hi * size) - round(lo * size)


def _slice_extent(extent, index: slice) -> tuple | None:
    start, stop, step = index.start, index.stop, index.step
    if not all(i is None or _is_integer(i) for i in (start, stop, step)) or (step is not None and step <= 0):
        return None
    start, stop, step = (None if i is None else int(i) for i in (start, stop, step))     # np.int64 bounds overflow
    return ("slice", extent, start or None, stop, step)


def _selected_size(index, source: Mono, exact: int | None, extent):
    """Count scale, possible aliasing, output axis extent under PyTorch indexing, and whether some extent empties it."""
    if _is_integer(index):
        return (ONE, False, None, False) if exact is None or -exact <= index < exact else None
    if isinstance(index, slice):
        if (count := _slice_extent(extent, index)) is None:
            return None
        index = slice(*count[2:])                  # its bounds as Python ints
        if exact is not None:
            count = len(range(exact)[index])
            return (ONE, False, count, False) if count else None
        start, stop = index.start, index.stop
        if start is not None and start < 0 and stop is not None and stop >= 0:
            return None      # a negative start can overtake a fixed stop
        settled = 1 + abs(start or 0) + abs(stop or 0)      # emptiness is the same at every extent from here
        if not range(settled)[index]:
            return None      # empty at every large extent; an empty crop at a small one is refused by `run`
        grows = (start is None or start >= 0) and (stop is None or stop < 0)
        if not grows and (limit := len(range(1)[index])) == len(range(max(2, abs(start or 0), abs(stop or 0)))[index]):
            count = limit
        return (source if grows else ONE), False, count, _empty_below(index, settled)
    if not isinstance(index, (tuple, list, np.ndarray)) or not all(isinstance(i, (int, np.integer, np.bool_))
                                                                    for i in index):
        return None      # no integer or boolean table: its count is not derived
    table = np.asarray(index)
    if table.ndim != 1 or not table.size:
        return None
    if table.dtype == bool:
        count = int(table.sum())
        # Boolean indexing itself requires the mask length to match the axis.
        return (ONE, False, count, False) if count and source == ONE and exact in (None, table.size) else None
    if table.dtype.kind != "i" or (exact is not None and any(not -exact <= int(i) < exact for i in table)):
        return None
    signed = table < 0
    if exact is not None:
        table = np.where(signed, table + exact, table)
    aliases = len(np.unique(table)) < table.size or (exact is None and signed.any() and not signed.all())
    return ONE, bool(aliases), int(table.size), False


def _base_count(dims) -> int | None:
    """The number of feature entries at the traced base shape (None: a dim without a base size)."""
    sizes = [d.base_size for d in dims]
    return None if None in sizes else math.prod(sizes)


def _kept(op) -> dict | None:
    """The fraction of each feature axis a slice keeps (``feature_select``; `Reshape.run`'s feature selection or physical
    index, in the input's executed layout), or None where the selected executed axis is not a feature dim placed once."""
    x = op.inputs[0]
    kept = dict(op.attrs.get("feature_select", {}))
    for k, interval in _crops(op.attrs).items():
        axis = _feature_axis(op, 2 + k)
        if axis is None:
            return None
        kept[axis] = tuple(interval)
    if "physical_index" in op.attrs:
        position, index = op.attrs["physical_index"]
        axis = _feature_axis(op, position)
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

