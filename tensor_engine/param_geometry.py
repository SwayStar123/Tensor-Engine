"""Each parameter's operator geometry, read off the graph: what an optimizer assignment decides by.

A matrix parameter is an operator from its fan-in to its fan-out; its geometry is the norm type of what it reads
and which scaling axes its fans grow along. The input norm is "ℓ1" when a use reads a one-hot / position-index
encoded graph input directly (a column lookup), else "RMS"; outputs are measured in RMS. A vector parameter (bias,
gain, residual step) has no fan-in. Nothing here judges what a parameter is *for*: presets (`geometry.py`) assign
optimizers and manifolds by predicates on this description (`calculus.Assignment`).

A parameter used several ways (a tied embedding / head, stored (d, vocab)) has the geometry of its stored fans; its
input norm is that of its uses in the stored orientation (transposed uses read the other side). Frozen parameters
have the same geometry as trained ones.

A lookup reads ONE column per use (`claims.LINEAR_LOOKUP`), so a parameter all of whose gradient uses are lookups in its stored
orientation has a step's gradient on the columns its uses select only: its fan-in as an operator is the rows a step
reads, its distinct ids capped by its uses (`ParamGeometry.read_fan_in`; ONE while both are fixed), whether or not the
one-hot dim grows. The optimizer calculus and the fan-in predicates read that; the stored shape is still `fan_in`.

Detached applications contribute to the forward norm, but not gradient support, use counts or input-set bounds.
Dense entry/batch laws and stored-statistic scales require primitive-declared full support of every gradient
application (or one column lookup's).

Each parameter's norm (`ParamNorm`, what `calculus.Dual` takes steepest-descent steps in) is read off its forward uses:
every primitive says how it applies each stored axis of its parameter (`Primitive.param_roles`). Uses that read it
differently (a tied lookup and head) or read slices of it (a packed bias) give the max of their norms (`max_norm`).
torch-free.
"""
from __future__ import annotations

import dataclasses
import io
import math
import pickle
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby

from . import core
from .assumptions import DENSE_GRADIENT_SUPPORT, DISTINCT_POSITIONS, FIXED_ID_LAW, UNIFORM_GROWTH, Stated, beside
from .defn import memo as structural
from .errors import DerivationError, UnlinkedAxes
from .exponents import ONE, Mono, freed, is_mono, sweeping
from .graph import ONE_HOT, POSITION_INDEX, Graph, Param, batch_factor, total_size, use_batch
from .unit_ball import UnitBall


@dataclass(frozen=True)
class Collision:
    """The exponent (of the ids' size) of the chance two distinct uses of an example hold one id, None: never; and what
    it rests on."""
    exponent: Mono | None
    stated: tuple[Stated, ...] = ()


@dataclass(frozen=True)
class LookupLaw:
    """A column-lookup encoding's laws at (the ids' size, `lookup_ids`; the uses per example): ``share``, the exponent
    of the share of an example's uses holding one given id; ``collision``, two uses' (None: undetermined); ``stated``,
    what the share rests on."""
    share: Callable[[Mono, Mono], Mono]
    collision: Callable[[Mono, Mono], Collision | None]
    stated: Callable[[Mono, Mono], tuple[Stated, ...]]
    distinct_share: bool  # the certificate reads a falling share under distinct uses (`Lookup.readShare`)


def _token_law(size: Mono, uses: Mono) -> tuple[Stated, ...]:
    """A fixed table's exponents hold for any id law held fixed; a growing one's read the uniform law's."""
    return (FIXED_ID_LAW,) if size == ONE else (UNIFORM_GROWTH,)


def _distinct(size: Mono, uses: Mono) -> bool | None:
    """Whether an example's uses of a position index can hold distinct rows (`DISTINCT_POSITIONS`): not where they
    outgrow a fixed table (they repeat, by the counts' sum); None where they outgrow growing rows, whose layout
    (broadcast copies, wrapped or clamped ids) the graph does not record."""
    if size == ONE:
        return uses == ONE
    return True if uses.le(size) else None


def _position_share(size: Mono, uses: Mono) -> Mono:
    """A row's share c_t / U is at most 1 whatever the layout, and Theta(1) where the rows or the uses are fixed; where
    both grow, 1 / uses on `DISTINCT_POSITIONS` (`claims.LINEAR_LOOKUP_ROWS`), refused past the rows (`_distinct`)."""
    if ONE in (size, uses):
        return ONE
    if _distinct(size, uses) is None:
        raise DerivationError(f"a position index read by {uses} uses per example, not within its {size} rows: "
                              "positions repeat, and how (broadcast copies, wrapped or clamped ids) sets a row's share, "
                              "which the graph does not record")
    return -uses


def _position_law(size: Mono, uses: Mono) -> tuple[Stated, ...]:
    return () if ONE in (size, uses) else (DISTINCT_POSITIONS,)


def _position_collision(size: Mono, uses: Mono) -> Collision | None:
    """Never on `DISTINCT_POSITIONS`; Theta(1) where the uses outgrow a fixed table (the counts c_t sum to U over V
    rows: sum c_t (c_t - 1) / (U (U - 1)) >= (U / V - 1) / (U - 1), and at most 1); undetermined past growing rows."""
    distinct = _distinct(size, uses)
    return None if distinct is None else Collision(None, (DISTINCT_POSITIONS,)) if distinct else Collision(ONE)


# the only source of which inputs a matrix reads by column lookup (`Graph.input`, `is_lookup_input`): a token id holds
# 1 / size of the uses and two share it with chance 1 / size (size: the ids reached, `lookup_ids`); a position index
# `_position_share` and `_position_collision`
LOOKUP_ENCODINGS = {ONE_HOT: LookupLaw(lambda size, uses: -size,
                                       lambda size, uses: Collision(-size, _token_law(size, uses)), _token_law,
                                       distinct_share=False),
                    POSITION_INDEX: LookupLaw(_position_share, _position_collision, _position_law, distinct_share=True)}
PARAM_ROLES = ("in", "out", "diag")                    # `Primitive.param_roles`


def sequence_uses(op) -> Mono:
    """A use's hard count per example: its ``uses`` (positions x broadcast copies) without its batch factor
    (`graph.use_batch`)."""
    return op.attrs.get("uses", ONE) - use_batch(op)


def lookup_ids(t) -> Mono:
    """How the ids lookup input ``t`` reaches grow: its one-hot size, or its computed ids' rows (`graph.IdMap`)."""
    return t.size if t.ids is None else t.ids.count


def step_uses(op, graph) -> tuple[Mono, int | None]:
    """A use's hard per-step count, the batch times `sequence_uses` (`base.weight_gradient`'s), and its base value: the
    traced count at the step's batch (`Graph.step_batch`); None where the graph records no base count."""
    return graph.batch + sequence_uses(op), step_count(graph, graph.base_uses.get(op.output.name), op.output.name)


PAIRED_FEATURES = Stated(
    "paired feature budget",
    "The trainer excludes every coordinate shared only across paired feature maps from its token budget, "
    "even for singleton attention acting as the identity. If any count as tokens, supply both builds' step counts.")


@structural.dependent
def _links(op):
    from .primitives import of
    from .primitives.base import linked_slots
    return linked_slots(op, of(op).axis_links(op))


@structural.scope()
def step_positions(graph, *, stated: list[Stated] | None = None) -> frozenset[str] | None:
    """The run's token axes, or None if a growing coordinate's role is unknown.

    External uses declare positions. Copies and one-sided coordinates also sum into an
    activation, whatever its later readers do. For parameter sharing alone require all
    readers to establish a paired feature, under the trainer convention `PAIRED_FEATURES`.
    """
    from .defn import term
    from .defn.copy import broadcasts
    from .primitives import of
    from .provenance import broadcast_axes, member_axes

    # The trainer infers D / B, not D divided by an arbitrary projection of B.
    if not core.available() or graph.batch != Mono.of(batch=1):
        return None
    if graph.blind_axes:        # a runtime base records no law for changes in uses
        return None
    external = graph.positions.axes | graph.counts.seq.axes
    for _, scale in graph.counts.position_extents.values():
        if not is_mono(scale):
            return None
        external.update(scale.axes)
    indirect, broadcast = set(), set()
    for op in graph.ops:
        definition = structural.term_for(of(op), op)
        if definition is None:
            return None
        # The uncounted position label uses the graph/layout declarations above. Counted
        # labels also occur on consumers without a producer (e.g. supplied pair weights).
        scales = [lab.terms for t in term.walk(definition.out) for lab in t.labels
                  if lab.sort in (term.POSITION, term.KEY) and (lab.count is not None or lab.dim is not None)]
        if op.own_pairs is not None:          # include the original extents before masking
            scales.extend((op.own_pairs.queries, op.own_pairs.keys))
        for scale in scales:
            if not is_mono(scale):
                return None
            external.update(scale.axes)
        for k, source in broadcasts(op, definition):
            size = op.output.dims[k].size
            if source is not None:        # a packed repetition adds only its copy digit
                i, j = source
                size -= op.inputs[i].dims[j].size
            indirect.update(size.axes)
        if op.param is not None or len(op.inputs) > 1:
            try:
                linked = _links(op)
            except UnlinkedAxes:
                return None
            for k, dim in enumerate(op.output.dims):
                if not dim.size.axes:
                    continue
                group = linked.get(("out", k), ())
                if not group and op.param is not None:
                    return None
                if 0 < len({s[1] for s in group if s[0] == "in"}) < len(op.inputs):
                    indirect.update(dim.size.axes)
        count = op.attrs.get("uses", ONE)
        if count is None:                   # no parameter use (a parameter-free residual)
            continue
        if not is_mono(count):
            return None
        uses = step_uses(op, graph)[0]
        if op.param is not None:
            for k in member_axes(op, linked):
                indirect.update(op.output.dims[k].size.axes)
            for k in broadcast_axes(op, linked):
                uses -= op.output.dims[k].size
                broadcast.add((op.output, k))
        external.update((uses - graph.batch).axes)
    tokens = external | graph.batch.axes
    # D / B already accounts for one batch factor, not also a repeat growing with B.
    repeats = indirect | external | {
        a for t, k in broadcast for a in t.dims[k].size.axes}
    if indirect - tokens or "batch" in repeats:
        return None
    pending = {(t, k) for t, k in broadcast if t.dims[k].size.axes - tokens}
    if pending:
        if graph.paired_features is not True:
            return None
        data = {a for d in _data_dims(graph) for a in d.size.axes} - tokens
        if any(t.dims[k].size.axes & data for t, k in pending) or not _features(graph, pending):
            return None
        if stated is not None:
            stated.append(PAIRED_FEATURES)
    return frozenset(tokens)


def _features(graph, pending) -> bool:
    """Wire every reader of each coordinate to `ParamUse.features_sound`. A terminal or an
    unplaced input is an open port. A paired operand declares only its retained shared features."""
    from .defn.contractions import pairs
    from .defn.evidence import sequence
    from .primitives import of

    slots = {(op.output, k): [] for op in reversed(graph.ops) for k in range(len(op.output.dims))}
    index = {slot: i for i, slot in enumerate(slots)}
    exposed = set(graph.loss_inputs + graph.return_inputs)
    for (t, _), ports in slots.items():
        if t in exposed:
            ports.append("0 0 0")
    for op in graph.ops:
        prim = of(op)
        try:
            linked = _links(op)
        except UnlinkedAxes:
            return False
        role = pairs(structural.term_for(prim, op))
        paired = int(role.scores or bool(role.weights))
        ports = {}
        for slot, group in linked.items():
            if slot != group[0]:       # one wire per linked component
                continue
            inputs = [s for s in group if s[0] == "in"]
            outputs = sequence(index[op.output, s[1]] for s in group if s[0] == "out")
            port = f"{paired} {len(inputs)} {outputs}"
            ports.update(dict.fromkeys(inputs, port))
        for i, x in enumerate(op.inputs):
            if x.producer is not None:
                for k in range(len(x.dims)):
                    slots[x, k].append(ports.get(("in", i, k), "0 0 0"))
    graph_wire = sequence(sequence(ports) for ports in slots.values())
    requested = sequence(index[slot] for slot in pending)
    return core.ask(f"param.features {graph_wire} {requested}") == "true"


def _data_dims(graph) -> set:
    """The feature dims data can be laid out along: a graph input's, or one a parameter-free op makes from them (a
    relayout of a dim it drops)."""
    data = {dim for t in graph.tensors.values() if t.producer is None for dim in t.dims}
    for op in graph.ops:
        dims = {dim for t in op.inputs for dim in t.dims}
        if op.param is None and (dims & data) - set(op.output.dims):
            data |= set(op.output.dims) - dims
    return data


def step_count(graph, base: int | None, name: str) -> int | None:
    """``name``'s ``base`` traced uses at the step's batch (`Graph.step_batch`); None: no base count."""
    if base is None:
        return None
    count = base * graph.step_batch
    if count.denominator != 1:
        raise DerivationError(f"{name}: {base} traced uses at the step's batch are {count}, not a whole count")
    return int(count)


def is_lookup_input(t) -> bool:
    """Whether tensor ``t`` is a one-hot / position-index graph input: a linear map of it reads one column
    (`claims.LINEAR_LOOKUP`)."""
    return t.producer is None and t.encoding in LOOKUP_ENCODINGS


@dataclass(frozen=True)
class ParamNorm:
    """The norm a parameter's update is measured in, read off how its uses apply it (`Primitive.param_roles`): the
    largest over its "diag" indices of one block's operator norm from its "in" axes (ℓ1 for a one-hot input, whose axes
    then index blocks like diag ones; else RMS) to its "out" axes (RMS). ``kind``:

    * "spectral" (in and out axes): sqrt(fan_in / fan_out) ||W||_op;
    * "columns" (out axes only: an added vector, a lookup's columns): the largest column's RMS;
    * "rows" (RMS in axes only, a scalar per index): the largest sqrt(fan_in) ||w_row||_2;
    * "sign" (neither: entrywise): max |w|;
    * None: no use, a layout with no executed view, or uses whose max no single use's norm bounds along the scaling
      axes; ``reason`` says which.

    Growth does not choose the norm (along a fixed axis norms agree up to constants); ``fan_in`` / ``fan_out`` are one
    block's. ``rows``: leading stored axes (after a stack's members) forming the executed view's rows; ``flipped``: the
    view holds the block transposed; ``slice``: a sliced use's part of the single stored axis (`Bias` param_slice).
    ``uses``: when its uses read it differently or in slices, each use's norm; the parameter's norm is their max
    (`max_norm`), ``kind`` to ``flipped`` are those of the use whose norm the max is up to a Θ(1) factor along the
    scaling axes (`max_norm.bound`) and ``rows`` the uses' common view; ``governs``: a use that is so on its group of
    overlapping parts, the one `max_norm.step` steps by at every size."""
    kind: str | None
    reason: str
    fan_in: Mono = ONE
    fan_out: Mono = ONE
    rows: int = 0
    flipped: bool = False
    slice: tuple[Fraction, Fraction] | None = None
    uses: tuple[ParamNorm, ...] = ()
    governs: bool = False


# runs of roles (after a stack's members) -> (kind, flipped, whether the first run is the view's rows); a lookup's in
# axes already read as diag. A single vector (one run) is viewed as one row, (1, its size), as every 1-d parameter is.
_LAYOUTS = {(): ("sign", False, False), ("diag",): ("sign", False, False),
            ("out",): ("columns", True, False), ("out", "diag"): ("columns", False, True),
            ("diag", "out"): ("columns", True, True),
            ("in",): ("rows", False, False), ("diag", "in"): ("rows", False, True), ("in", "diag"): ("rows", True, True),
            ("out", "in"): ("spectral", False, True), ("in", "out"): ("spectral", True, True)}
_REASONS = {"spectral": "{names} map RMS[{fan_in}] to RMS[{fan_out}] through it: the RMS→RMS operator norm "
                         "sqrt(fan_in / fan_out) ||W||_op",
            "columns": "{names} write its RMS[{fan_out}] columns{lookup}: the largest column's RMS "
                        "(the ℓ1→RMS operator norm)",
            "rows": "{names} sum each row against an RMS[{fan_in}] input into a scalar: the largest "
                    "sqrt(fan_in) ||w_row||_2",
            "sign": "{names} apply it entrywise, one scalar per index: max |w| (ℓ∞)"}


def _use_read(op, lookup: bool) -> tuple[tuple[str, ...], str]:
    """(the stored axes' roles in one use, a one-hot input's in axes read as diag; the use's input norm)."""
    from .primitives import of
    roles = tuple(of(op).param_roles(op))
    if len(roles) != len(op.param.shape) or not set(roles) <= set(PARAM_ROLES):
        raise ValueError(f"{op.kind} {op.output.name}: parameter roles {roles} for stored axes {op.param.shape}")
    lookup = lookup and "in" in roles
    return (tuple("diag" if lookup and role == "in" else role for role in roles), "ℓ1" if lookup else "RMS")


def _param_norm(param: Param, uses: list[tuple]) -> ParamNorm:
    """``uses``: (op, whether it reads a one-hot input)."""
    if not uses:
        return ParamNorm(None, "no use applies it")
    reads: dict[tuple, list] = {}           # (read, slice) -> the ops reading it so
    for op, lookup in uses:
        reads.setdefault((_use_read(op, lookup), op.attrs.get("param_slice")), []).append(op)
    names = [", ".join(f"{op.kind} {op.output.name}" for op in ops) + (f" [{part[0]}, {part[1]})" if part else "")
             for (_, part), ops in reads.items()]
    norms = tuple(dataclasses.replace(_block_norm(param, *read, name), slice=part)
                  for ((read, part), name) in zip(reads, names))
    if len(norms) == 1 and norms[0].slice is None:
        return norms[0]
    return _max_norm(param, norms, names)


def _max_norm(param: Param, norms: tuple[ParamNorm, ...], names: list[str]) -> ParamNorm:
    """The max of several uses' norms, carried by the use whose norm it is along the scaling axes: on each group of
    overlapping parts the first use whose norm bounds every other one's up to a Θ(1) factor (`max_norm.governing`),
    the same rule on every group."""
    unlaid = [norm.reason for norm in norms if norm.kind is None]
    if unlaid:
        return ParamNorm(None, unlaid[0])
    dims = param.shape[len(param.group_dims):]
    if len(dims) > 1 and any(norm.slice is not None for norm in norms):
        return ParamNorm(None, f"slices of a parameter with stored axes {dims}: no executed layout of a sliced block")
    splits = {norm.rows for norm in norms if norm.kind != "sign"}      # an entrywise norm reads any view
    if len(splits) > 1:
        return ParamNorm(None, "its uses split its stored axes into rows and columns differently "
                               f"({'; '.join(norm.reason for norm in norms)}): no common view")
    rows = splits.pop() if splits else 0
    plan = _uses_plan(param, norms, rows)[2]
    found = "; ".join(norm.reason for norm in norms)
    if any(k is None for _, k in plan):
        return ParamNorm(None, f"the max of its uses' norms ({found}): no use's norm bounds the others' along the "
                               "scaling axes, so the step's scale depends on the gradient (not derived)")
    rules = {(norms[k].kind, norms[k].fan_in, norms[k].fan_out) for _, k in plan}
    if len(rules) > 1:
        return ParamNorm(None, f"the max of its uses' norms ({found}): its disjoint parts are bounded by norms of "
                               f"different rules {sorted(map(str, rules))}")
    lead = norms[plan[0][1]]
    reason = (f"{lead.kind}: the max of its uses' norms ({found}); along the scaling axes the norm of "
              f"{', '.join(names[k] for _, k in plan)} up to a Θ(1) factor")
    leads = {k for _, k in plan}
    norms = tuple(dataclasses.replace(norm, governs=i in leads) for i, norm in enumerate(norms))
    return ParamNorm(lead.kind, reason, lead.fan_in, lead.fan_out, rows, lead.flipped, uses=norms)


def _uses_plan(param: Param, norms: tuple[ParamNorm, ...], rows: int):
    """(balls, view, `max_norm.governing`) of ``norms`` on the common view of ``rows`` leading stored axes, in
    exponents: what the governing use is chosen on."""
    from .max_norm import governing
    dims = param.shape[len(param.group_dims):]
    view = (total_size(dims[:rows]), total_size(dims[rows:]))      # a slice's sizes: the axis's, up to a constant
    parts = [norm.slice or (Fraction(0), Fraction(1)) for norm in norms]
    balls = [UnitBall.of(norm.kind, norm.flipped) for norm in norms]
    return balls, view, governing(balls, [view] * len(norms), parts, lambda x: x.le(ONE))


def use_ratios(param: Param, uses: tuple[ParamNorm, ...], rows: int) -> list[tuple[int, Mono]]:
    """Per use of a resolved max of norms (`ParamNorm.uses`, ``rows``): its group's governing use and the exponent of
    `max_norm.bound` on its norm against that use's (0 for the governing use itself), on the view it was chosen on."""
    from .max_norm import bound
    balls, view, plan = _uses_plan(param, uses, rows)
    ratios = [None] * len(uses)
    for group, lead in plan:
        for j in group:
            ratios[j] = (lead, bound(balls[j], balls[lead], view, view))
    return ratios


def use_norm(op) -> ParamNorm:
    """The norm one use applies its parameter (or, sliced, its slice) in: `ParamNorm` of that use alone. The norm
    `lipschitz` measures the use's weight in (`Primitive.weight_norm`)."""
    lookup = any(is_lookup_input(t) for t in op.inputs)
    return dataclasses.replace(_block_norm(op.param, *_use_read(op, lookup), f"{op.kind} {op.output.name}"),
                               slice=op.attrs.get("param_slice"))


def contracted(op) -> Mono:
    """The size of ``op.param``'s stored axes this use sums over (its "in" axes; a lookup's read one at a time)."""
    roles, _ = _use_read(op, any(is_lookup_input(t) for t in op.inputs))
    return total_size(tuple(d for d, role in zip(op.param.shape, roles) if role == "in"))


def _blocks(norm: ParamNorm, members: int, w):
    """``w`` (torch, laid out as the parameter's shape: ``members`` stack axes first) as (members, view rows, view
    cols): the executed view `calculus.Dual` steps."""
    rows = math.prod(w.shape[members:members + norm.rows]) if norm.rows else 1
    return w.reshape(math.prod(w.shape[:members]), rows, -1)


def slice_bounds(part: tuple[Fraction, Fraction] | None, size: int, owner: str = "") -> tuple[int, int]:
    """(lo, hi) of a use's slice ``part`` of a stored axis of ``size`` (None: all of it); ``owner`` prefixes errors."""
    if part is None:
        return 0, size
    lo, hi = (size * end for end in part)
    if lo.denominator != 1 or hi.denominator != 1:
        raise ValueError(f"{owner}slice {part[0]}:{part[1]} of a stored axis of size {size}: non-integral endpoints")
    return int(lo), int(hi)


def part(norm: ParamNorm, w):
    """A use's part of ``w`` (torch, its last axis the sliced one; `Bias` param_slice)."""
    lo, hi = slice_bounds(norm.slice, w.shape[-1])
    return w[..., lo:hi]


def norm_value(norm: ParamNorm, members: int, w) -> float:
    """``w`` (torch) in ``norm``, the largest over its blocks (`_blocks`) and, for a max of uses' norms, its uses."""
    import torch
    if norm.kind is None:
        raise DerivationError(f"no norm: {norm.reason}")
    if norm.uses:
        return max(norm_value(use, members, part(use, w)) for use in norm.uses)
    ball = UnitBall.of(norm.kind, norm.flipped)
    return torch.stack([ball.norm(block) for block in _blocks(norm, members, w)]).max().item()


def block_shape(norm: ParamNorm, members: int, shape) -> tuple[int, int, int]:
    """(blocks, rows, cols) of `_blocks`'s view of a tensor of ``shape``."""
    rows = math.prod(shape[members:members + norm.rows]) if norm.rows else 1
    return math.prod(shape[:members]), rows, math.prod(shape[members:]) // rows


def spectral_factor(norm: ParamNorm, members: int, shape) -> float:
    """c with `norm_value` <= c times the largest spectral norm of the blocks of a tensor of ``shape``: an entry, a
    column or a row is at most the spectral norm in l2."""
    if norm.kind is None:
        raise DerivationError(f"no norm: {norm.reason}")
    _, rows, cols = block_shape(norm, members, shape)
    return 1 / UnitBall.of(norm.kind, norm.flipped).r(rows, cols)


def _block_norm(param: Param, roles: tuple[str, ...], input_norm: str, names: str) -> ParamNorm:
    """The norm of uses applying ``param``'s stored axes as ``roles`` to an ``input_norm`` input."""
    members = len(param.group_dims)
    rest, dims = roles[members:], param.shape[members:]
    runs = [(role, len(list(run))) for role, run in groupby(rest)]
    layout = _LAYOUTS.get(tuple(role for role, _ in runs))
    if roles[:members] != ("diag",) * members or layout is None:
        return ParamNorm(None, f"{names} apply its stored axes as {roles}: no executed layout of that block")
    kind, flipped, first_rows = layout

    def size(role):
        return total_size(tuple(d for d, r in zip(dims, rest) if r == role))
    fan_in, fan_out = (ONE, ONE) if kind == "sign" else (size("in"), size("out"))
    lookup = ", one per one-hot index read" if input_norm == "ℓ1" else " with no input side"
    reason = f"{kind}: " + _REASONS[kind].format(names=names, fan_in=fan_in, fan_out=fan_out, lookup=lookup)
    return ParamNorm(kind, reason, fan_in, fan_out, runs[0][1] if first_rows else 0, flipped)


@dataclass(frozen=True)
class ParamGeometry:
    """``fan_in`` / ``fan_out``: the fans' sizes as exponents over the scaling axes (fan-in ONE for a vector);
    ``input_norm``: "ℓ1" (a stored-orientation use reads ids) or "RMS"; ``vector``: no fan-in;
    ``lookup_only``: every gradient-contributing use is a column lookup in the stored orientation;
    ``lookup_side`` / ``class_readout_side``: the stored axis opposite the ids read / classes written, preferring
    a use in the stored orientation when both orientations occur (None: no such use);
    ``gradient_support``: full where every gradient application declares it, columns for one column lookup (None:
    unproved);
    ``uses``: the hard number of per-step
    outer-product terms (batch x sequence positions, summed over the parameter's uses, each times the layers a
    depth-tied use reading its stream runs in: `_tied_layers`) in its gradient, as an
    exponent over the scaling axes. A sum of K outer products has rank at most K without any independence
    assumption: the use count of the rank reading (`calculus.read_rank`). ``input_sets``: each use's (bound, base) on
    the distinct inputs it reads per step (`input_set.distinct_inputs`; None: some use's are unbounded), which caps
    that rank too; ``input_drifts``: some bounded use's inputs depend on trained parameters (`input_set.drifting`).
    ``routed``: each use's `Share` of the positions selecting a routed member of a stack (None: not routed,
    `member_share`). ``base_*``: those counts at the trace's base build (None: unknown). ``norm``: its `ParamNorm`
    (None only for a geometry built by hand). ``use_batch``: the batch factor of ``uses`` where `Graph.along` recorded
    its uses' (`graph.batch_factor`; None: read off ``uses``)."""
    fan_in: Mono
    fan_out: Mono
    input_norm: str = "RMS"
    vector: bool = False
    lookup_only: bool = False
    uses: Mono = ONE
    norm: ParamNorm | None = None
    input_sets: tuple[tuple[Mono, int | None], ...] | None = None
    base_fan_in: int | None = None
    base_fan_out: int | None = None
    base_uses: int | None = None
    routed: tuple[Share | None, ...] = ()
    input_drifts: bool = False
    gradient_support: str | None = None
    lookup_side: str | None = None
    class_readout_side: str | None = None
    use_batch: Mono | None = None

    @property
    def class_readout(self) -> bool:
        """Whether a matrix use supplies the loss's class logits."""
        return self.class_readout_side is not None

    @property
    def read_fan_in(self) -> Mono:
        """The fan-in of the operator a step's gradient and update live on: for a lookup-only parameter the rows a step
        reads, min(ids, uses) (at a fixed batch: its scaling is the batch clocks', `sde`)."""
        return self._lookup_rows[0] if self.lookup_only else self.fan_in

    @property
    def base_read_fan_in(self) -> int | None:
        return self._lookup_rows[1] if self.lookup_only else self.base_fan_in

    @property
    def uses_per_example(self) -> Mono:
        """``uses`` without its batch factor (`graph.batch_factor`)."""
        return self.uses - batch_factor(self.uses, self.use_batch, f"parameter {self}")

    @property
    def _lookup_rows(self) -> tuple[Mono, int | None]:
        """Its ids (at most its stored one-hot side and the ids its uses reach, `input_set`) capped by its uses per
        example. Where these grow along different axes the min is an envelope, which the rules branching on whether a
        fan grows (`fan_in_grows`, `strictly_below`) cannot carry: refused, to be derived ray by ray (`Graph.along`)."""
        uses = self.uses_per_example
        ids, base_ids = (self.fan_in, self.base_fan_in) if self.input_set is None else (
            self.fan_in.min(self.input_set[0]), None if None in (self.base_fan_in, self.input_set[1])
            else min(self.base_fan_in, self.input_set[1]))
        rows = ids.min(uses)
        if not is_mono(rows):
            raise DerivationError(f"lookup-only parameter {self}: the rows a step reads, min(ids {ids}, uses "
                             f"{uses}), differ by scaling ray; project the graph onto one with Graph.along")
        return rows, None if None in (base_ids, self.base_uses) else min(base_ids, self.base_uses)

    @property
    def input_set(self) -> tuple[Mono, int | None] | None:
        """The distinct inputs its uses read per step, summed over them, and at the base build (None: unbounded)."""
        return None if self.input_sets is None else summed("distinct-input bounds", self.input_sets)

    @property
    def fan_in_grows(self) -> bool:
        return bool(self.read_fan_in.axes)

    @property
    def fan_out_grows(self) -> bool:
        return bool(self.fan_out.axes)

    def __str__(self) -> str:
        if self.vector:
            return f"vector[{self.fan_out}]"
        return f"{self.input_norm}[{self.fan_in}]→RMS[{self.fan_out}]"


def _base(dims) -> int | None:
    sizes = [d.base_size for d in dims]
    return None if None in sizes else math.prod(sizes)


def routed_share(count: int, constant: Fraction, what: str) -> int:
    """The share ``constant`` = k / N (`route.ROUTED_ATTRS`'s exposure constant) of a base ``count``: refused where
    not a whole count, never truncated."""
    share = count * constant
    if share.denominator != 1:
        raise DerivationError(f"{what}: k / N = {constant} of {count} is {share}, not a whole count at the base build")
    return int(share)


@dataclass(frozen=True)
class Share:
    """A routed member's share k / N of the positions selecting it (`route.ROUTED_ATTRS`): its ``scale`` over the
    scaling axes and ``constant`` at the base; both None: `UNRECORDED`."""
    scale: Mono | None
    constant: Fraction | None


UNRECORDED = Share(None, None)      # the share of a routed member whose route recorded no exposure
EVERY = Share(ONE, Fraction(1))     # a route selecting every member at every size: the unrouted gradient


def op_share(op) -> Share:
    """The `Share` a route's selection records on ``op`` (`UNRECORDED` without exposure)."""
    share = Share(op.attrs.get("exposure_scale"), op.attrs.get("exposure_constant"))
    return UNRECORDED if None in (share.scale, share.constant) else share


def member_share(op) -> Share | None:
    """A use's `Share` (None: not a routed member, e.g. a router's matrix, which spans the members)."""
    return op_share(op) if op.attrs.get("support_over") in op.param.group_dims else None


def use_terms(uses: Mono, base: int | None, routed: Share | None) -> tuple[Mono, Fraction | int | None] | None:
    """A use's per-step outer-product terms as (scale, base value): all ``uses`` for a use that is not a routed member,
    its share ``routed`` of them for one, an expected count (exact; under `BALANCED_EXPOSURE` a mean, not a whole
    count). None: a member whose share is `UNRECORDED`."""
    if routed is None:
        return uses, base
    if routed == UNRECORDED:
        return None
    return uses + routed.scale, None if base is None else base * Fraction(routed.constant)


def summed(what: str, counts) -> tuple[Mono, int | None]:
    """A count summed over a parameter's uses: the largest scale (refusing incomparable ones), the bases' sum."""
    total = ONE
    for count, _ in counts:
        if total.le(count):
            total = count
        elif not count.le(total):
            raise DerivationError(f"{what} {total} and {count} are incomparable; project the graph onto a scaling ray with "
                             "Graph.along")
    bases = [base for _, base in counts]
    return total, None if None in bases else sum(bases)


def support_premises(geometry: ParamGeometry) -> tuple[Stated, ...]:
    """What a reader of declared gradient support (full, or a lookup's columns) rests on (`DENSE_GRADIENT_SUPPORT`):
    the declaration reads no structural zeros of the inputs or of the downstream reads."""
    return beside((DENSE_GRADIENT_SUPPORT,)) if geometry.gradient_support in ("full", "columns") else ()


def _support(declared: list) -> str | None:
    """A parameter's gradient support from its applications' (`Primitive.gradient_support`): full where every one is
    (their union, each sample's gradient dense), one column lookup's columns; else None (a lookup beside a dense use
    mixes two entry laws on the read columns)."""
    if declared and all(support == "full" for support in declared):
        return "full"
    return declared[0] if declared == ["columns"] else None


def _tied_layers(graph: Graph, streams: list[str], varies: bool, terms: tuple[Mono, int | None], bound):
    """A depth-tied use's outer-product terms and distinct inputs over the layers it runs in (``streams``: the blocks
    holding it, `roles.containing`). Possibly meeting a different input at each of the stream's L layers (``varies``,
    `roles.layer_varying`, at any step): L times one layer's terms and inputs. With the same input at every layer at
    every step its gradient is sum_l delta_l x^T: one layer's. In several streams' blocks (nested or sibling) how often the
    executor's walk repeats it is not derived: its base count unknown, its inputs unbounded."""
    from .primitives import of
    count, base = terms
    if len(streams) > 1:
        return count, None, None
    if not varies:
        return count, base, bound
    stream = streams[0]
    start = graph.tensors[stream].producer
    depth, layers = of(start).stream_depth(start), graph.base_depths.get(stream)
    if bound is not None:
        bound = (bound[0] + depth, None if None in (bound[1], layers) else bound[1] * layers)
    return count + depth, None if None in (base, layers) else base * layers, bound


class _StatePickler(pickle.Pickler):
    """Pickles a graph with each callable it holds (a loss law, an id map) as its identity, kept alive in ``held``."""

    def __init__(self, buffer, held: list):
        super().__init__(buffer, pickle.HIGHEST_PROTOCOL)
        self.held = held

    def persistent_id(self, value):
        if callable(value) and not isinstance(value, type):
            self.held.append(value)
            return id(value)
        return None


def _graph_state(graph: Graph) -> tuple[bytes, list]:
    """``graph``'s pickled state, callables by identity only (not by what they close over), and those callables. The
    whole graph, not a list of fields: the primitives' rules read what they like of it."""
    buffer, held = io.BytesIO(), []
    _StatePickler(buffer, held).dump(graph)
    return buffer.getvalue(), held


def param_geometry(graph: Graph) -> dict[str, ParamGeometry]:
    """Every parameter's `ParamGeometry`, read once per state of ``graph`` and availability of the verified core, and
    kept on the graph; the claim reads and rule branches of that reading are replayed (`rule_memo.OnceMemo`). Read
    afresh under swept or free axes, whose checks a kept reading would skip (`exponents.swept`)."""
    from .rule_memo import OnceMemo
    if sweeping() or freed():
        return _param_geometry(graph)
    state, held = _graph_state(graph)
    key = (state, core.available())
    memo = graph.geometry_memo
    if memo is None:
        memo = graph.geometry_memo = OnceMemo()
    if key not in memo.entries:
        memo.entries.clear()        # only the current state's reading is kept
    return dict(memo.call(key, held, lambda: _param_geometry(graph)))


def _param_geometry(graph: Graph) -> dict[str, ParamGeometry]:
    from .input_set import distinct_inputs, drifting, use_bound
    from .primitives import of
    from .roles import containing, layer_varying
    distinct, moving = distinct_inputs(graph), drifting(graph)
    held = containing(graph)
    # class logits: a loss input's lone feature dim, not a pairwise score (`validate._objective`)
    class_logits = {t for t in graph.loss_inputs if len(t.dims) == 1
                    and (t.physical_layout is None or len(t.physical_layout) != 3 + len(t.dims))}
    for op in reversed(graph.ops):
        # through a one-input elementwise tail (a bias, a softcap); a sum of two tensors is not a readout's
        if op.output in class_logits and len(op.inputs) == 1 and of(op).elementwise(op) and not of(op).applies_matrix(op):
            class_logits.update(t for t in op.inputs if t.dims == op.output.dims)
    uses: dict[str, list[bool]] = {}      # per parameter: whether each use is a column lookup
    counts: dict[str, list] = {}          # per parameter: each use's (hard outer-product terms, at the base build)
    inputs: dict[str, list] = {}          # per parameter: each use's bound on its distinct inputs (None: unbounded)
    drifts: dict[str, bool] = {}          # per parameter: whether a bounded use's inputs move with training
    applied: dict[str, list] = {}         # per parameter: (op using it, whether it reads a one-hot input)
    routed: dict[str, list] = {}          # per parameter: each use's routed share (None: not routed)
    supports: dict[str, list] = {}        # only gradient-contributing applications' primitive declarations
    examples: dict[str, list] = {}        # per parameter: each projected use's count without its batch factor
    lookup_sides: dict[str, str] = {}
    readout_sides: dict[str, str] = {}
    for op in graph.ops:
        p = op.param
        if p is None:
            continue
        name, primitive = p.name, of(op)
        lookup = any(is_lookup_input(t) for t in op.inputs)
        applied.setdefault(name, []).append((op, lookup))
        matrix = primitive.applies_matrix(op)
        stored = matrix and not primitive.param_transposed(op)
        if matrix:
            if lookup and (stored or name not in lookup_sides):
                lookup_sides[name] = "out" if stored else "in"
            out_dims = p.out_dims if stored else p.in_dims
            if op.output in class_logits and op.output.dims == out_dims and (stored or name not in readout_sides):
                readout_sides[name] = "in" if stored else "out"
        if op.attrs.get("parameter_detached"):
            continue
        support = primitive.gradient_support(op)
        supports.setdefault(name, []).append(support)
        count = op.attrs.get("uses", ONE)
        if not ONE.le(count):
            raise ValueError(
                f"parameter {name!r}, {op.kind} {op.output.name}: hard use count {count} "
                "must not shrink along any axis"
            )
        base = graph.base_uses.get(op.output.name)
        bound = use_bound(op, distinct) if matrix and len(op.inputs) == 1 else None
        if op.param.depth_tied and (streams := held.get(id(op), ())):
            varies = len(streams) == 1 and id(op) in layer_varying(graph, streams[0])
            count, base, bound = _tied_layers(graph, streams, varies, (count, base), bound)
        counts.setdefault(name, []).append((count, base))
        if "use_batch" in op.attrs:         # a projected use: its batch factor no longer reads off its count
            examples.setdefault(name, []).append((count - use_batch(op), None))
        routed.setdefault(name, []).append(member_share(op))
        inputs.setdefault(name, []).append(bound)
        drifts[name] = drifts.get(name, False) or (bound is not None and op.inputs[0].name in moving)
        uses.setdefault(name, []).append(stored and lookup)
    out = {}
    for name, p in graph.params.items():
        try:
            count, base_uses = summed("hard use counts", counts.get(name, [(ONE, None)]))
        except DerivationError as error:
            raise DerivationError(f"parameter {name!r}: {error}") from None
        batch = count - summed("per-example use counts", examples[name])[0] if name in examples else None
        bounds = inputs.get(name, [None])
        applications = applied.get(name, [])
        lookup_side = lookup_sides.get(name)
        out[name] = ParamGeometry(p.fan_in, p.fan_out, "ℓ1" if lookup_side == "out" else "RMS", not p.is_matrix,
                                  p.is_matrix and bool(uses.get(name)) and all(uses[name]), count,
                                  _param_norm(p, applications), None if None in bounds else tuple(bounds),
                                  _base(p.in_dims), _base(p.out_dims), base_uses, tuple(routed.get(name, ())),
                                  drifts.get(name, False),
                                  _support(supports.get(name, ())), lookup_side, readout_sides.get(name), batch)
    return out


# ----- predicates on geometry (what presets assign by) ----------------------------------------------------------

def is_vector(param, g: ParamGeometry) -> bool:
    return g.vector


def is_matrix(param, g: ParamGeometry) -> bool:
    return not g.vector


def is_class_readout(param, g: ParamGeometry) -> bool:
    return g.class_readout


def reads_ids(param, g: ParamGeometry) -> bool:
    return g.lookup_side is not None


def both_fans_grow(param, g: ParamGeometry) -> bool:
    return not g.vector and g.fan_in_grows and g.fan_out_grows


def fixed_fan_in(param, g: ParamGeometry) -> bool:
    return not g.vector and not g.fan_in_grows


def fixed_fan_out(param, g: ParamGeometry) -> bool:
    return not g.vector and not g.fan_out_grows


def has_group_dims(param, g: ParamGeometry) -> bool:
    return bool(param.group_dims)
