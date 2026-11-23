"""Contract trailing feature dims with a weight matrix, including convolutions and tied uses."""
from __future__ import annotations

import math
from dataclasses import replace
from functools import reduce

import numpy as np

from .. import lineage, measurable, provenance, rulelang, rules
from ..assumptions import (ALIGNED_MEMBERS, BACKWARD_ALIGNMENT, BACKWARD_CLT_CONSTANT, DECLARED_ROUTER_SOURCES,
                           PER_BLOCK_ACTION, POLAR_ROUTER_ROWS, RANDOM_FORWARD_INDEPENDENCE, ROUTED_POSITION_ALIGNMENT,
                           SELECTED_BUILT_ROWS, TRAINED_GAIN_READING, UNDRAWN_INIT_READING, VANISHING_Z_DOT,
                           Propagation, Structure)
from ..crossover import BaseCount, Crossover
from ..exponents import ONE, Mono
from ..graph import Dim, Graph, Tensor, as_dims, total_size
from ..param_geometry import (LOOKUP_ENCODINGS, LookupLaw, is_lookup_input, member_share, routed_share, sequence_uses,
                              use_terms)
from ..lipschitz import OpBound, factor, feature_axes, no_rule, trailing
from ..netsor import MatMul, Outside
from ..overlap import Carry, Role
from ..rulelang import semantics
from ..rulelang import (DX, G, K, NOTHING, ONE_, TRAINING, X, Absent, Acting, And, Attr, BuiltShare, Cat, Do, Else,
                        Emit, Expr, Flag, If, Let, MaxOf, Need, OnTestedInput, Or, PropagationGain, Ref, Scale, Str,
                        StrIn, Sub, Sum, Under, UpdateGains, Var, claim, present, present_, str_eq)
from .base import (MAPS, PARAM, POSITION, POSITION_WISE, SUBGAUSSIAN, Accumulation, Dependence, PositionMap, Primitive,
                   Sums, Tail, UnsupportedFirstStepError, bounded, derived_factor, gradient_formed, param_along, passes,
                   per_entry_support, rescaled, sign_symmetric_draw, stored_std, unknown_value, weight_gradient,
                   weight_std)
from .route import support_stated
from ..errors import DerivationError, FirstStepRefused, UnsupportedMeasurementError


SIGMA, GROWN = Var("sigma"), Var("grown")        # the weight parts (absent: zero init, no grown part)
STRUCTURE, RANK, ROUTED = Str("structure"), Var("rank"), Var("routed_output")
# The fans as used, including a tied head transposed.
_USED_FAN_IN = If(Flag("transpose"), Var("param_fan_out"), Var("param_fan_in"))
FAN_OUT = If(Flag("transpose"), Var("param_fan_in"), Var("param_fan_out"))
# a one-hot input selects one weight entry per output (claims.LINEAR_LOOKUP): the rules read the layer as a sum over
# fan-in 1 of an O(1) input, whether or not the one-hot dim grows
FAN_IN = If(Flag("selects"), Scale("LINEAR_LOOKUP", "fan_in", _USED_FAN_IN), _USED_FAN_IN)
# P_eff the weight gradient sums over: a routed member's parameter sums over the positions selecting it
# (claims.ROUTED_EFFECTIVE_POSITIONS); the group without its support raises (`vocabulary._support_over_size`), so the
# dense branch is a plain use
DENSE_POSITIONS = Else(Attr("positions"), ONE_)
ROUTED_MEMBER = And(present_(Var("support_over_size")), present_(Attr("support")))


def _routed_positions(positions: Expr) -> Expr:
    return MaxOf(claim("ROUTED_EFFECTIVE_POSITIONS", positions=positions, top=Attr("support"),
                       members=Var("support_over_size")))


ROUTED_POSITIONS = _routed_positions(DENSE_POSITIONS)
POSITIONS = Else(Attr("action_positions"),
                 If(ROUTED_MEMBER, ROUTED_POSITIONS, DENSE_POSITIONS))
BACKWARD_POSITIONS = Else(Attr("backward_action_positions"), POSITIONS)     # declared P_eff of the transposed action
# whether `POSITIONS` / `BACKWARD_POSITIONS` read a routed member's M (no declared P_eff in its place)
READS_M = And(Absent(Attr("action_positions")), ROUTED_MEMBER)
BACKWARD_READS_M = And(Absent(Attr("backward_action_positions")), READS_M)
ROUTED_ROWS = Else(ROUTED, Var("routed_group_size"))
ROUTED_STEP = And(ROUTED_MEMBER, present_(ROUTED_ROWS))
# The executed mean counts every use, including uses that share gradient directions.
HARD_POSITIONS = Need(Attr("uses"), "hard position count (uses)")
HARD_HITS = _routed_positions(HARD_POSITIONS)
# Invert SPARSE_RMS, the equality case of SELECTED_RMS, on the per-position gradient.
ALIGNED_ROUTED_SHIFT = Sum(
    Scale("SPARSE_RMS", "active", Sub(ROUTED_ROWS, Attr("support")), term=0),
    claim("ROUTED_POSITION_MEAN", hits=HARD_HITS, positions=HARD_POSITIONS))
FLAT_ROUTED = And(str_eq(STRUCTURE, "flat"), present_(ROUTED))


def _selected(e: Expr, stated) -> Expr:
    return Under((stated,), claim("SELECTED_RMS", x=e, total=ROUTED, active=Attr("support")))


# the route's declared sources at a use whose rows reach its scores (`router_source_counts`; absent: none read)
OCCUPIED, SOURCES = Var("router_occupied"), Var("router_sources")


def _sourced(e: Expr) -> Expr:
    """``e``, a flat gain, on the selected rows under the route's declared sources: its floor and, coherent, its source
    term (claims.ROUTER_SOURCE_ACTION), at most `_selected`'s bound."""
    return Under((DECLARED_ROUTER_SOURCES,), present("ROUTER_SOURCE_ACTION", x=e, fan_in=FAN_IN, members=ROUTED,
                                                     top=Attr("support"), occupied=OCCUPIED, sources=SOURCES))


def _forward_gains(part: str) -> Expr:
    gains = UpdateGains(FAN_IN, FAN_OUT, STRUCTURE, POSITIONS, RANK, part)
    return If(FLAT_ROUTED, If(present_(OCCUPIED), _sourced(gains), _selected(gains, POLAR_ROUTER_ROWS)),
              If(And(str_eq(STRUCTURE, "aligned"),
                     And(Flag("gradient_linear"), ROUTED_STEP)),
                 Under((ROUTED_POSITION_ALIGNMENT,), Sum(gains, ALIGNED_ROUTED_SHIFT)), gains))


GAINS = _forward_gains("whole")
GROWN_ACTS = And(present_(GROWN), Or(TRAINING, Absent(SIGMA)))


def routed_grown(active: Expr, blocks: Expr, block_fan_out: Expr, fan_in: Expr) -> Expr:
    """The grown part's backward on a gradient g (RMS over all its coordinates) supported on ``active`` of ``blocks``
    blocks of ``block_fan_out`` coordinates: each block's grown rows act on its own gradient like an update with the
    fans swapped (`PER_BLOCK_ACTION`, stated where N / k grows: for a flat update it is (N / k)^1/2 below the whole
    matrix's spectral bound), and the blocks add aligned over the active ones only (claims.SPARSE_ALIGNED_SUM)."""
    return Under((PER_BLOCK_ACTION,), Sum(claim("SPARSE_ALIGNED_SUM", active=active, total=blocks, x=G), GROWN, K,
                                          transposed_gains(block_fan_out, fan_in)), Sub(blocks, active))


def transposed_gains(fan_out: Expr, fan_in: Expr) -> Expr:
    """The gains of the grown part acting on g, its tested input, with the fans swapped (backward alignment)."""
    gains = OnTestedInput(UpdateGains(fan_out, fan_in, STRUCTURE, BACKWARD_POSITIONS, RANK), BACKWARD_READS_M)
    return Under((BACKWARD_ALIGNMENT,), gains, fan_out)


BACKWARD = Cat(
    # random part: CLT over fan_out (claims.LINEAR_BACKWARD_RANDOM)
    If(Absent(SIGMA), NOTHING, claim("LINEAR_BACKWARD_RANDOM", sigma=SIGMA, fan_out=FAN_OUT, g=G, factor=K)),
    # grown part: acts on g like an update acts on x, with the fans swapped; g vanishes outside the active blocks of a
    # routed output dim (`Graph.route`)
    If(GROWN_ACTS,
       If(present_(ROUTED), routed_grown(Attr("support"), ROUTED, Sub(FAN_OUT, ROUTED), FAN_IN),
          If(str_eq(STRUCTURE, "aligned"),
             claim("LINEAR_BACKWARD_ALIGNED", grown=GROWN, fan_out=FAN_OUT, g=G, factor=K),
             Sum(G, K, GROWN, transposed_gains(FAN_OUT, FAN_IN)))),
       NOTHING))

FORWARD = If(Absent(SIGMA),
             # zero init: exactly zero at init; downstream ops see the size it grows to (claims.LINEAR_ZERO_INIT_GROWN)
             claim("LINEAR_ZERO_INIT_GROWN", grown=GROWN, gain=GAINS, x=X, factor=K),
             # the input carries this weight's own row (weight reuse): a coherent sum (claims.LINEAR_INIT_COHERENT)
             If(Flag("init_coherent"), claim("LINEAR_INIT_COHERENT", sigma=SIGMA, fan_in=FAN_IN, x=X, factor=K),
                claim("LINEAR_INIT_FORWARD", sigma=SIGMA, fan_in=FAN_IN, x=X, factor=K)))

SHARE = BuiltShare(DX)
# the change channels' parts (`rules.Channel`): an update's coherent action and its own fluctuation (a sign update's,
# claims.SIGN_UPDATE_COHERENCE), W's random part on the part of dx built through W^T and its CLT action on the rest
# (claims.PROPAGATION_SPLIT)
COHERENT_GAINS = _forward_gains("coherent")
OWN_GAINS = UpdateGains(FAN_IN, FAN_OUT, STRUCTURE, POSITIONS, RANK, "own")
SHARED = str_eq(Str("channel"), "shared")


def _into(channel: str, e: Expr) -> Expr:
    """``e`` kept in ``channel``, else emitted to it."""
    return If(str_eq(Str("channel"), channel), e, Emit(channel, e))


def _propagation_gains(fan_out: Expr, share: Expr) -> tuple[Expr, Expr, Expr]:
    built = PropagationGain(FAN_IN, fan_out, share, "built")
    selected = _selected(built, SELECTED_BUILT_ROWS)
    return If(FLAT_ROUTED, selected, built), selected, PropagationGain(FAN_IN, fan_out, share, "clt")


def delta(fan_out: Expr) -> tuple[Expr, Expr, Expr, Expr]:
    """(BUILT, CLT, SPLIT_DELTA, DELTA) with W's init action on dx read on a matrix of ``fan_out`` rows
    (claims.PROPAGATION_SPLIT): the use's own fan-out, or a broadcast stack's (`grouped.PROPAGATION_FAN_OUT`)."""
    built_gain, selected_built, clt_gain = _propagation_gains(fan_out, SHARE)
    built = If(present_(SHARE), Sum(SIGMA, built_gain, DX, K), NOTHING)
    clt = Sum(SIGMA, clt_gain, DX, K)
    random_gain = If(And(FLAT_ROUTED, present_(SHARE)), MaxOf(Cat(selected_built, clt_gain)),
                     PropagationGain(FAN_IN, fan_out, SHARE))
    # a use carrying a route's selection (``support_over``, every such use: values, gates, router): its change splits
    # into parts the route reads aligned across the members in "shared" (an update's and a grown map's coherent action,
    # a built part) and parts uncorrelated across them in "local" (the CLT action; the update's and grown map's own
    # fluctuations only on a member-private input, `route.member_private`: a shared input correlates them through shared
    # positions)
    split = Let("coherent", Cat(Sum(Var("mu"), COHERENT_GAINS, K, X), built, Sum(GROWN, COHERENT_GAINS, K, DX)),
                Let("own", Cat(Sum(Var("mu"), OWN_GAINS, K, X), Sum(GROWN, OWN_GAINS, K, DX)),
                    Cat(_into("shared", Cat(Ref("coherent"), If(Flag("private_input"), NOTHING, Ref("own")))),
                        _into("local", Cat(clt, If(Flag("private_input"), Ref("own"), NOTHING))))))
    whole = If(And(StrIn(Str("channel"), ("shared", "local")), present_(Var("support_over_size"))), split,
               Let("updates", Sum(GAINS, K),
                   # random part of W @ dx; a random W rotates a shared change into a local one
                   Let("random", Sum(SIGMA, random_gain, DX, K),
                       Do(If(SHARED, Emit("local", Ref("random")), NOTHING),
                          Acting(Cat(Sum(Var("mu"), Ref("updates"), X),                # dW @ x
                                     If(SHARED, NOTHING, Ref("random")),
                                     Sum(GROWN, Ref("updates"), DX)),                  # grown part of W @ dx: aligned
                                 init=(1,), grown=(2,), decorrelates=True)))))
    return built, clt, split, whole


BUILT, CLT, SPLIT_DELTA, DELTA = delta(FAN_OUT)
# a fused multiplier scales this use's gradient contribution; a lookup row's by its `read_share` of the uses
PARAM_ACTIVATION = If(Flag("selects"), Sum(X, K, Var("read_share")), Sum(X, K))


def read_fans(op) -> tuple:
    """(fan_in, fan_out) a use reads: `FAN_IN`, `FAN_OUT`."""
    return semantics.quantity(FAN_IN, op), semantics.quantity(FAN_OUT, op)


def _names(dims) -> str:
    return " x ".join(d.name for d in dims)


def _base_size(dims) -> int | None:
    sizes = [d.base_size for d in dims]
    return None if None in sizes else math.prod(sizes)


def fan_dims(op) -> tuple[tuple, tuple]:
    """The dims a use sums over and the other side of its parameter's (its fan-in's and fan-out's)."""
    return summed_side(op), op.param.in_dims if op.attrs.get("transpose") else op.param.out_dims


def summed_side(op) -> tuple:
    """The dims a linear use sums over (its input side as used: a transposed shared weight sums its out dims)."""
    p = op.param
    return p.out_dims if op.attrs.get("transpose") else p.in_dims


def _declared_sources(op, assumptions):
    """The `RouterSources` a flat use reads (`FLAT_ROUTED`): those declared for the route whose scores its rows reach
    carrying its selection (``score_route``), if any."""
    declared = None if assumptions is None else dict(assumptions.router_sources).get(op.attrs.get("score_route"))
    if (declared is None or rules.param_structure(op, assumptions) != Structure.FLAT
            or not semantics.condition(present_(ROUTED), op)):
        return None
    return declared


def _top_base(op) -> int | None:
    """k at the base build of the route whose selection a use carries: its k / N share of the members' base size."""
    over, constant = op.attrs["support_over"], op.attrs.get("exposure_constant")
    if over.base_size is None or constant is None:
        return None
    return routed_share(over.base_size, constant, f"members selected of {over.name}")


def _source_terms(op, assumptions, declared) -> tuple[BaseCount, BaseCount, BaseCount]:
    """(sources, rows, fan-in): the declared count, the directions the rows hold (under a declared rank cap, whose base
    is unknown) and the fan-in, the terms of the rank coherent sources occupy."""
    from ..calculus import counted_rank
    fan_in, fan_out = read_fans(op)
    summed, other = fan_dims(op)
    cap = rules.update_rank(op, assumptions)
    return (BaseCount("sources", f"declared sources of route {op.attrs['score_route']}", declared.sources,
                      declared.base),
            BaseCount("rows", f"rows {_names(other)}" + ("" if cap is None else " under the rank cap"),
                      counted_rank(cap, fan_out, fan_out), None if cap is not None else _base_size(other)),
            BaseCount("fan_in", f"fan-in {_names(summed)}", fan_in, _base_size(summed)))


def unread_sources(op, assumptions) -> str | None:
    """Why a flat use does not read the sources declared for its route (`router_source_counts`), None where it does
    or none are declared: a one-hot input has no dense fan-in for the law, and coherent sources occupying more
    directions than the fan-in at the base build are outside it."""
    declared = _declared_sources(op, assumptions)
    if declared is None:
        return None
    if is_lookup_input(op.inputs[0]):
        return f"{op.output.name} reads a one-hot input"
    if declared.coherent:
        sources, rows, fan_in = _source_terms(op, assumptions, declared)
        if None not in (rows.base, fan_in.base) and min(sources.base, rows.base) > fan_in.base:
            return (f"the sources occupy min(sources, rows) = {min(sources.base, rows.base)} directions of "
                    f"{op.output.name}, more than its fan-in {fan_in.base}, at the base build")
    return None


def router_source_counts(op, assumptions) -> tuple[BaseCount, ...]:
    """The counts claims.ROUTER_SOURCE_ACTION reads at a flat use whose rows reach a route's scores carrying its
    selection, under that route's `Assumptions.router_sources`: the occupied rank, min(sources, the counted rank)
    (diffuse inputs: the counted rank), and, coherent, the sources; none where none are declared or read
    (`unread_sources`)."""
    from ..calculus import counted_rank
    declared = _declared_sources(op, assumptions)
    if declared is None or unread_sources(op, assumptions) is not None:
        return ()
    rank = counted_rank(rules.update_rank(op, assumptions), *read_fans(op))
    if not declared.coherent:
        return (BaseCount("occupied", f"counted rank of {op.output.name}", rank, None),)
    sources, rows, _ = _source_terms(op, assumptions, declared)
    return (BaseCount("occupied", f"min(declared sources, rank) of {op.output.name}", sources.size.min(rank),
                      None if rows.base is None else min(sources.base, rows.base)), sources)


def _meeting(lead: float | None, other: float | None, gap: Fraction) -> float | None:
    """The ratio along an axis where a count of base ``lead`` meets one of base ``other`` growing ``gap`` faster."""
    return None if lead is None or other is None else (lead / other) ** (1 / float(gap))


def router_source_crossovers(op, assumptions) -> tuple[Crossover, ...]:
    """Where the rank the coherent declared sources of a use occupy (`router_source_counts`), min(sources, rows),
    changes term along an axis, at the use's change row: "above" the ratio where the slower-growing of the two
    undercuts the other (the sources: the single-source cap; the rows: the overlap), the rows counted as
    N (1 - 1 / k) with k at the base build (exact where k is fixed along the axis, else the end of 1 - 1 / k's range
    that puts the ratio later); "below" the ratio where it reaches the fan-in (past it the source term is not derived).
    The floor against the source term is the claim's own crossover (`crossover.crossovers`)."""
    declared = _declared_sources(op, assumptions)
    if declared is None or not declared.coherent or unread_sources(op, assumptions) is not None:
        return ()
    sources, rows, fan_in = terms = _source_terms(op, assumptions, declared)
    top = _top_base(op)
    off_mean = None if top is None or top < 2 else 1 - 1 / top
    found = []

    def crossing(axis, leading, dropped, counts, ratio, constant, conservative, holds):
        found.append(Crossover(op.output.name, "delta", axis, DECLARED_ROUTER_SOURCES.name, "alternatives", leading,
                               dropped, counts, ratio, 1, constant, (), conservative, (DECLARED_ROUTER_SOURCES,),
                               holds))
    for axis in sorted(set().union(*(term.size.axes for term in terms))):
        rates = {term: term.size.get(axis) for term in terms}
        lead, late = sorted((sources, rows), key=rates.get)
        if rates[lead] != rates[late]:
            # 1 - 1 / k rises to 1 where k grows: its base value delays the sources' lead, 1 the rows'
            constant = off_mean if op.attrs["support"].get(axis) == 0 or lead is sources else 1.0
            bases = {sources: sources.base, rows: None if None in (rows.base, constant) else rows.base * constant}
            crossing(axis, rates[lead], rates[late], (sources, rows),
                     _meeting(bases[lead], bases[late], rates[late] - rates[lead]), constant, True, "above")
        if rates[lead] > rates[fan_in]:
            occupied = None if rows.base is None else min(sources.base, rows.base)
            crossing(axis, rates[lead], rates[fan_in], terms,
                     _meeting(fan_in.base, occupied, rates[lead] - rates[fan_in]), 1.0, False, "below")
    return tuple(found)


def executes_plain_linear(op) -> bool:
    """Whether this primitive use takes the ``torch_ops.linear`` execution branch."""
    return op.kind == Linear.kind and op.attrs.get("kernel") is None and "embedding" not in op.attrs


def spatial(op, ctx) -> dict:
    """A convolution's executed spatial attributes (`torch_ops.convolution`)."""
    attrs = op.attrs.get("spatial")
    if attrs is None:
        raise UnsupportedMeasurementError(
            f"{op.kind} convolution {op.output.name}: spatial attributes were not recorded")
    return {key: ctx.size(value) if isinstance(value, Dim) else value for key, value in attrs.items()}


class Linear(Primitive):
    kind = "linear"
    first_step_profile = MAPS  # `Stat.profile`: its random map flattens it; the gradient law reads it per row
    sums = Sums.DECLARED
    equivariant = True
    affine = True
    output_factor = True
    applies_matrix = True

    def vanishing_order(self, op, orders, n):
        """A Gaussian matrix's image: given its input x, its rows are independent N(0, |x|^2 sigma^2), so over n of them
        P(|y_S| <= rho) = E P(|g| <= rho / |x|): min(n, x's order over the fan-in). Not where x may read the weight."""
        from ..claims.core import growing
        if op.param is None or op.param.zero_init or op.param.tied:
            return None
        fan_in = op.param.out_dims if op.attrs.get("transpose") else op.param.in_dims
        count = math.inf if any(growing(d.size) for d in fan_in) else orders.numel(fan_in)
        x = orders.of(op.inputs[0], count)
        return None if x is None else min(n, x)

    def gradient_support(self, op):
        # only the ordinary, ungrouped matrix application: no kernel, routing or parameter view
        declared = frozenset({"transpose", "factor", "free_axes", "positions"})
        if len(op.inputs) != 1 or per_entry_support(op, declared) is None:
            return None
        if is_lookup_input(op.inputs[0]):
            return "columns" if not self.param_transposed(op) else None
        return "full"

    def gradient_outer_product(self, op):
        return self.gradient_support(op) in ("full", "columns")

    def axis_links(self, op):
        x, out = len(op.inputs[0].dims), len(op.output.dims)
        if "kernel" in op.attrs:                          # a conv: x's dims and a kernel window to the out side
            return ([[("in", 0, k), ("param", "in_dims", k)] for k in range(x)]
                    + [[("out", k), ("param", "out_dims", k)] for k in range(out)])
        read, other = ("out_dims", "in_dims") if op.attrs.get("transpose") else ("in_dims", "out_dims")
        prefix = x - len(getattr(op.param, read))        # x: (*prefix, *read side); output: (*prefix, *other side)
        return ([[("out", k), ("in", 0, k)] for k in range(prefix)]
                + [[("in", 0, prefix + j), ("param", read, j)] for j in range(x - prefix)]
                + [[("out", prefix + j), ("param", other, j)] for j in range(out - prefix)])

    builders = ("linear", "conv")

    def position_map(self, op):
        # a convolution reads a window of positions; contracted dims are features (positions are not in `Tensor.dims`)
        return POSITION_WISE if "kernel" not in op.attrs else PositionMap()

    def output_layout(self, op):
        x = op.inputs[0]
        layout = x.physical_layout
        if layout is not None and len(layout) >= len(x.dims):
            feature_start = len(layout) - len(x.dims)
            if layout[feature_start:] == x.dims:
                return (*layout[:feature_start], *op.output.dims)
        return None

    def layout_map(self, op, layout):
        """The input's feature dims become the output's where the layout places them: anywhere for a convolution's
        channels, else on the trailing axes (`output_layout`, the executor's reading); None elsewhere."""
        x_dims, y_dims = op.inputs[0].dims, op.output.dims
        trailing = len(x_dims) <= len(layout) and layout[len(layout) - len(x_dims):] == x_dims
        if len(x_dims) != len(y_dims) or any(layout.count(d) != 1 for d in x_dims) or not (
                trailing or "kernel" in op.attrs):
            return None
        swap = dict(zip(x_dims, y_dims))
        return tuple(swap.get(axis, axis) if isinstance(axis, Dim) else axis for axis in layout)

    def local_along(self, op, dim, index):
        return dim not in summed_side(op)

    def own_stated(self, op, assumptions=None):
        """Conditions behind the random-matrix readings and sign-update gains."""
        update = () if assumptions is None else rules.tested_use_stated(
            rules.param_structure(op, assumptions), semantics.quantity(POSITIONS, op), read_fans(op)[0],
            semantics.condition(READS_M, op))
        rows = _row_law(op).stated if _selects(op) else ()       # the gradient's `read_share`
        if provenance.zero_at_init(op.param):
            return self.assumes + update + rows
        forward = () if _selects(op) else (VANISHING_Z_DOT, RANDOM_FORWARD_INDEPENDENCE)
        undrawn = () if drawn(op.param) else (UNDRAWN_INIT_READING,)
        return self.assumes + forward + undrawn + update + rows

    def certificates(self, op):
        return {s: measurable.independent_of_weight for s in (VANISHING_Z_DOT, RANDOM_FORWARD_INDEPENDENCE)}

    # ----- builders (`Graph` methods) ------------------------------------------------------------------------------
    @staticmethod
    def linear(graph: Graph, x: Tensor, out: Dim | tuple[Dim, ...], name: str, shared: str | None = None,
               scale: Mono | None = ONE, free_axes: tuple[str, ...] | None = None, zero_init: bool = False,
               positions: Mono | None = None, uses: Mono | None = None, base_uses: int | None = None,
               over: tuple[Dim, ...] | None = None, parameter_transpose: bool | None = None) -> Tensor:
        """Contract trailing feature dims with a weight matrix of shape ``out + over`` (default: all feature dims).

        ``shared`` reuses an existing parameter (weight sharing / tying) instead of creating
        one; it may be used as declared or transposed (e.g. tied input/output embeddings).
        ``scale`` is a multiplier fused into this use; ``None`` lets the engine derive it (only
        meaningful for a shared parameter: otherwise it duplicates the weight's own scale).
        ``positions``: P_eff, the independent positions this use's weight gradient sums over per step (default:
        the graph's ``positions``).
        ``uses``: the hard count of this parameter use (default: the graph's ``uses``); ``base_uses``: its value at
        the traced base build, before the broadcast feature dims (`Graph.base_uses`).
        """
        out = as_dims(out)
        positions = graph.positions if positions is None else positions
        over = x.dims if over is None else over
        if not over or x.dims[-len(over):] != over:
            raise ValueError(f"{name}: linear contraction must use trailing feature dims, got {over}")
        prefix = x.dims[:-len(over)]
        for dim in prefix:
            positions += dim.size
        uses = graph._parameter_uses(x, over, uses, name, base_uses)
        if shared is None:
            p = graph._param(name, out, over, zero_init=zero_init)
            return graph._op(Linear.kind, (x,), prefix + out, name, param=p, transpose=False,
                             factor=scale, free_axes=free_axes, positions=positions, uses=uses)
        p = graph.params[shared]
        if parameter_transpose is None:
            transpose = (p.out_dims, p.in_dims) != (out, over) and (p.in_dims, p.out_dims) == (out, over)
            read = (over, out) if transpose else (out, over)
        else:   # the frontend's tied read, possibly through a parameter view (`ParameterMap`): out / over may be its
            transpose, read = parameter_transpose, (p.out_dims, p.in_dims)
        p = graph._param(shared, *read, group_dims=p.group_dims, shared=True)     # every member, as declared
        return graph._op(Linear.kind, (x,), prefix + out, name, param=p, transpose=transpose,
                         factor=scale, free_axes=free_axes, positions=positions, uses=uses)

    @staticmethod
    def conv(graph: Graph, x: Tensor, out: Dim | tuple[Dim, ...], kernel: Dim, name: str, zero_init: bool = False,
             positions: Mono | None = None, uses: Mono | None = None, base_uses: int | None = None,
             param_name: str | None = None) -> Tensor:
        """Convolution: a linear map from (x's feature dims x a fixed-size kernel window) to ``out``,
        applied at every spatial position (positions are implicit, like token positions); ``uses`` and ``base_uses``
        as `linear`'s, ``param_name``: the declared weight read again."""
        p = graph._param(param_name or name, as_dims(out), x.dims + (kernel,), zero_init=zero_init,
                         shared=param_name is not None)
        return graph._op(Linear.kind, (x,), p.out_dims, name, param=p, transpose=False, factor=ONE, kernel=kernel,
                         positions=graph.positions if positions is None else positions,
                         uses=graph._parameter_uses(x, x.dims, uses, name, base_uses))

    propagation_fan_out = FAN_OUT       # the rows of the matrix whose init action on a change `DELTA` reads

    def reads_gradient_linearity(self, op) -> bool:
        return semantics.condition(ROUTED_STEP, op)

    def propagation_gains(self, op, assumptions, share) -> tuple:
        """The delta rule's built and CLT gains at the given built share."""
        built, _, clt = _propagation_gains(self.propagation_fan_out, X)
        args = (op, (share,))
        return (None if share is None else semantics.quantity(built, *args, assumptions=assumptions),
                semantics.quantity(clt, *args, assumptions=assumptions))

    rule_set = rulelang.RuleSet("linear", forward=FORWARD, delta=DELTA, backward=(BACKWARD,),
                                param_activation=PARAM_ACTIVATION)
    claims = rule_set.claims()

    def capture_law(self, op, laws, scales):
        return laws[0]  # W x carries its input's frame or mean (iid W at init)

    def entry_tail(self, op, tails):
        # given a bounded x independent of W (|x_i| <= M s_x; x's entries may depend on each other), (W x)_i is
        # Gaussian of variance sigma^2 |x|^2 <= M^2 times its scale's square, at every size and fan-in (i.i.d.
        # zero-mean init entries; uniform ones: Hoeffding; an orthogonal init's rows are dependent:
        # `assumptions.subgaussian_input`), independent along the output dims indexing W (its output and group dims;
        # shared over the rest, e.g. a prefix). A tied W may read an input built from its own entries (a head tied to
        # its embedding: y_tok = sum_j E_j,tok tanh(E_j,tok) ~ sqrt(n)), so none. Of a heavier x none:
        # E e^(lambda W x) = E e^(lambda^2 sigma^2 |x|^2 / 2) is infinite at small sizes for a Gaussian x (W2 W1 x),
        # at every size for a product of three or more Gaussians (W3 W2 W1 x). Bounded
        # weights would keep a sub-Gaussian x independent along the fan-in, but the init law is chosen at `init_`, so W
        # is read Gaussian. A pretrained, constant or kept W is not that law
        if op.param.pretrained is not None or op.param.tied or not (op.param.zero_init or sign_symmetric_draw(op)):
            return None
        p = op.param          # untied, so used as declared: a transposed use is a shared one
        return Tail(SUBGAUSSIAN, param_along(op, p.group_dims + p.out_dims)) if bounded(tails[0]) else None

    # ----- structure -----------------------------------------------------------------------------------------------
    def param_roles(self, op):
        p = op.param
        out, summed = ("in", "out") if self.param_transposed(op) else ("out", "in")
        return ("diag",) * len(p.group_dims) + (out,) * len(p.out_dims) + (summed,) * len(p.in_dims)

    def param_transposed(self, op):
        return bool(op.attrs.get("transpose"))

    def overlap_carry(self, op, i):
        # a fresh i.i.d. Gaussian matrix in its stored orientation, applied position-wise and whole (no conv, routing,
        # group or embedding option): ids in, a lookup (of the whole ids: a slot axis repeats rows); else a map over its
        # in_dims, the leading axes kept
        x, p = op.inputs[0], op.param
        options = {"kernel", "spatial", "support", "support_over", "batched", "embedding", "transpose",
                    "execution_transpose"}
        if (p is None or not p.is_matrix or p.zero_init or p.pretrained or p.tied or p.group_dims or op.value_mapped
                or p.init_law not in (None, "normal") or any(op.attrs.get(key) for key in options)):
            return None
        if is_lookup_input(x):
            return Carry(Role.LOOKUP) if x.dims == p.in_dims else None
        prefix = len(x.dims) - len(p.in_dims)
        return Carry(Role.MAP, tuple(range(prefix, len(x.dims))), tuple(range(prefix)) + (None,) * len(p.out_dims))

    def rescaling(self, op):
        return rescaled(op, {0: 1, PARAM: 1})  # W x (a convolution, a lookup): degree one in x and in W

    def linear_inputs(self, op):
        return ("param",) if "embedding" in op.attrs else (0, "param")    # a lookup is linear in the table only

    def carried(self, op):
        return ()                           # a new coordinate space

    def dependence(self, op):
        # a random matrix on its input, its rows independent of it (a moment of its input: `init_parity`)
        return Dependence()

    def lineage(self, op, ins, sweep):
        # a use's output is a source named by its parameter (tied uses share it; a zero-init one is the source its
        # updates build), two uses of a random one one unless `provenance.distinct_uses`. Each entry also reads its
        # input's norm (E[(w.x)^2 (w'.x)^2] carries E|x|^4): over a fixed summed side all of it, unless one-hot; over a
        # growing one (a law-of-large-numbers mean square) only the norms the input reads (`lineage.normed`). After the
        # other orientation it also reads, coordinate by coordinate, the vectors fed to that (W W^T y carries y: the
        # Z-dot term of a matrix whose sides grow, an O(fixed side / n)^1/2 correlation at a fixed side). An output
        # axis that is its input's and not the weight's (`axis_links`) reads the same weight entries at every index:
        # sum_h W x_h = W sum_h x_h, so they are copies along it where the input's entries along it correlate
        # (`provenance.correlated`) and read as distinct ones (uncorrelated, though dependent) where they do not
        p, other, t = op.param, (op.param.name, not op.attrs.get("transpose")), op.inputs[0]
        links = [{end[0]: end[-1] for end in link} for link in self.axis_links(op)]
        carried = {link["out"]: link["in"] for link in links if "out" in link and "param" not in link}
        x = provenance.without_sources(sweep.out.parity[t.name], sweep.out.pretrained)
        summed = provenance.summed_parity(x, sweep.out)

        def correlated(axis):
            (shared,) = provenance.repeated_axes(sweep.out.lineage[t.name], t, (axis,))
            return provenance.correlated(t, summed, shared, sweep.out)
        along = tuple(k for k in range(len(op.output.dims)) if k not in carried or not correlated(carried[k]))
        grows = provenance.grows(summed_side(op))
        via = frozenset(x.items()) if grows and p.name not in sweep.out.pretrained else None
        read = [lineage.source(p.name, op.output.dims, via, along)]
        # `lineage.norms`: the pieces the input reads only through a fixed-size input's norm (`Coupling.NORMED`)
        if not _selects(op):                # its input's norm (over a growing side, only what that already reads)
            read.append(lineage.normed(lineage.norms(ins[0]) if grows else ins[0], op.output.dims))
        if other in sweep.out.transposes[op.inputs[0].name]:
            read += [lineage.onto(sweep.out.lineage[t.name], t.dims, op.output.dims) for t in sweep.fed[other]]
        return lineage.merged(read)

    def law(self, op, ins, sweep):
        # Gaussian: a random matrix's product over a growing side of a steady input (one variance at every position: no
        # position mixture, no fixed-size input's norm), not through its own transpose (the Z-dot term), and not a
        # moment of its input; or a one-hot lookup of its Gaussian entries (per entry: two positions holding one token
        # read one row)
        p, out = op.param, sweep.out
        if p.name in out.zero | out.pretrained or op.output.name in out.zdot:
            return None
        moment = any(c.op == op.output.name and c.coherent for c in out.contractions)     # coherent along some dim
        steady = ins[0] is not None and provenance.grows(summed_side(op)) and not moment
        return "gaussian" if _selects(op) or steady else None

    def coherence_sign(self, op, own):
        # W0 W0^T is PSD; the own update dW (`Transform.keeps_sign`) reads x . x', its input's producer's rule
        return None

    # ----- structural zeros: y = W x, dx = W^T g, dW = g x^T --------------------------------------------------------
    def invariance(self, op, out, copies):
        # W (x + c) = W x + W c: a position-wide shift stays one
        return [passes(out, {POSITION})] + [passes(out)] * (op.param is not None)

    def forward_zero(self, op, z, pz):
        return z[0] or pz

    def backward_zero(self, op, z, pz):
        return [bool(pz)], z[0]

    def changes(self, op, d, z0, z1, dp, pz0):
        return (dp and not z1[0]) or (not pz0 and d[0])        # dW x1 + W0 dx

    # ----- parities ------------------------------------------------------------------------------------------------
    def init_parity(self, op, xs, sweep):
        p, x = op.param, xs[0]
        src = provenance.source(p.name)
        if p.name in sweep.out.zero:
            return {}
        transpose = bool(op.attrs.get("transpose"))
        after = (p.name, not transpose) in sweep.hist          # x passed through the other side
        key = (p.name, transpose)
        sweep.fed.setdefault(key, []).append(op.inputs[0])     # every use: `lineage` reads what fed the other side
        sweep.hist = sweep.hist | {key}
        if provenance.kind_of(p) == "nn":
            # Flipping a source flips W x with x (exact). In the limit Z-hat^{Wx} is a leaf of W's Gaussian family,
            # whose law depends on its inputs only through deterministic Gram entries: the own-values flip (key~)
            # of another source fixes every W-leaf and W's own negates them all, so x's ~ keys are reset (`source`)
            y = provenance.par_mul(provenance.without_own(x), src)
            if after:                                          # the Z-dot term, a combination of the vectors fed
                sweep.out.zdot.append(op.output.name)          # to the other side
                fed = reduce(provenance.par_merge,
                             (sweep.out.parity[t.name] for t in sweep.fed[(p.name, not transpose)]))
                leaf = provenance.par_mul(provenance.without_own(fed), src)
                y = provenance.par_merge(y, provenance.zdot_parity(fed, x, leaf))
            return y
        if provenance.grows(summed_side(op)):                  # a moment of the weight's vectors with x
            # its weight's entries are independent: terms correlate only through a shared mean, along every summed dim
            grown = tuple(d for d in summed_side(op) if provenance.grows((d,)))
            shares = not provenance.odd_product(src, provenance.without_fixed(x, sweep.out))
            reason = f"input shares source {p.name}" if shares else f"input independent of {p.name}"
            coherent = grown if shares else ()
            sweep.out.contractions.append(provenance.Contraction(op.output.name, self.kind, grown, coherent, coherent,
                                                                 reason))
            return {}                                          # an LLN limit is deterministic
        y = provenance.par_mul(x, src)                         # columns times fixed-size inputs
        if not after:
            return y
        # after the other side: correlated with the vectors fed there (W^T tanh(W h) with h, at O(fixed side / n)^1/2),
        # through a fixed-size sum whose sign the parities do not follow: mixed
        return provenance.par_generic(y, *(sweep.out.parity[t.name] for t in sweep.fed[(p.name, not transpose)]))

    def change_coherence(self, op, trained, assumptions, zero):
        if provenance.kind_of(op.param) == "nn" or not provenance.grows(summed_side(op)) or op.param.name in zero:
            return None
        x = op.inputs[0].name
        derived = "built" if trained[x] else "independent"
        reason = ("input changes by updates whose gradient passed through W^T" if trained[x] else "input not trained")
        configured = "built" if (assumptions.propagation or Propagation()).builds(op.output.name) else "independent"
        return provenance.ChangeCoherence(op.output.name, "propagation", derived, configured, reason)

    def gradient_positions(self, op, graph):
        return semantics.quantity(POSITIONS, op)

    def sum_rule(self, op, d):
        """W x over fan-in, W^T g over fan-out (and a broadcast grouped use's members, under `ALIGNED_MEMBERS`) and the
        weight gradient. A one-hot input selects a column: no forward sum, and its weight gradient is a row's
        (`_row_gradient`). A routed use's output gradient is nonzero on k of the N members (`Graph.route`; the others
        add exact zeros): its sums count the nonzero terms, k / N of them, and the input gradient's gain is read over
        their RMS, (N / k)^1/2 the RMS over all that the backward rule reads."""
        if _selects(op):
            return (_row_gradient(op, d),) if op.param.trainable else ()
        fi, fo = read_fans(op)
        x, y, s = op.inputs[0].name, op.output.name, d.scales[op.param.name]
        entry = s.trained
        factor = derived_factor(op, d)
        trained = (TRAINED_GAIN_READING,)
        over = op.attrs.get("support_over")
        share = ONE if over is None else op.attrs["support"] - over.size
        routed = support_stated(op)
        sums = [Accumulation("forward", fi, d.trained(y) - factor - entry - d.trained(x), trained)]
        if gradient_formed(op, d, 0):
            g = d.grad[y]           # this use's output gradient (not the parameter's gradient)
            contribution, = self.backward(op, [d.trained(x)], g, s, factor, d.assumptions)
            members = () if op.attrs.get("batched") else op.param.group_dims     # dx = sum_g W_g^T dy_g
            summed = members + (op.param.in_dims if op.attrs.get("transpose") else op.param.out_dims)
            active = share if over in summed else ONE
            sums.append(Accumulation("input gradient", fo + total_size(members) + active,
                                     contribution - factor - entry - g + active / 2,
                                     trained + ((ALIGNED_MEMBERS,) if members else ())
                                     + (routed if over in summed else ())))
        if op.param.trainable:
            sums.append(weight_gradient(op, d, self.gradient_positions(op, d.graph)))
        return tuple(sums)

    def base_counts(self, op, graph, assumptions=None):
        fan_in, fan_out = read_fans(op)
        summed, other = fan_dims(op)
        selects = semantics.condition(Flag("selects"), op)
        fans = (1 if selects else _base_size(summed), _base_size(other))
        uses = (op.attrs.get("uses", ONE), graph.base_uses.get(op.output.name))
        # a routed member's terms are its k / N share of the uses (the rank reading's, `calculus.read_rank`); an
        # unrecorded share leaves its base unknown
        terms = use_terms(*uses, member_share(op))
        terms = terms or (uses[0], None)
        counts = [BaseCount("fan_in", "a one-hot lookup's fan-in" if selects else f"fan-in {_names(summed)}", fan_in,
                            fans[0]),
                  BaseCount("fan_out", f"fan-out {_names(other)}", fan_out, fans[1]),
                  # P_eff, at most the uses per step (a routed member's claim takes all of them as its argument and
                  # applies the share itself), and the cap on a flat update's rank, at most the use's terms per step
                  BaseCount("positions", f"{op.output.name}'s uses per step (batch x positions)", *uses, bound=True),
                  BaseCount("cap", f"{op.output.name}'s outer-product terms per step", *terms, bound=True),
                  BaseCount("rank", f"min(fan-in, fan-out) of {op.output.name}", fan_in.min(fan_out),
                            None if None in fans else min(fans))]
        if (over := op.attrs.get("support_over")) is not None:
            # a routed member: k of the N members of its group (`route.refresh_routed_support`)
            counts += [BaseCount("members", f"members of {over.name}", over.size, over.base_size),
                       BaseCount("top", f"members selected of {over.name}", op.attrs["support"], _top_base(op))]
        return tuple(counts) + router_source_counts(op, assumptions)

    # Lipschitz certificate: ||k M u|| <= |k| ||M|| ||u|| in RMS -> RMS (a lookup: l1 -> RMS, a column's RMS).
    def lipschitz_layouts(self, op):
        return True                    # checks a convolution's channel axis

    def lipschitz(self, op, xs, weight, ctx):
        # u: x, or a convolution's patch of K slots (zero padded), RMS(u) <= RMS(x); stacked matrices: each member's
        if op.attrs.get("kernel") is not None:
            if op.param.group_dims:
                return no_rule(op, "no bound derived: a grouped convolution's output holds its (group, out) dims in "
                                   "one channel axis, which no layout places")
            channels = (-1 - len(op.attrs["spatial"]["kernel_size"]),)
            if feature_axes(op.inputs[0]) != channels or feature_axes(op.output) != channels:
                return no_rule(op, "no bound derived: no layout places its channels on the axis the convolution reads")
        elif any(feature_axes(t) != trailing(t) for t in (op.inputs[0], op.output)):
            return no_rule(op, "no bound derived: its rule reads features on the trailing axes")
        k, read = factor(ctx, op), "l1" if _selects(op) else "rms"
        x = xs[0].size_in(read)
        return OpBound((read,), (k * weight,), k * weight * x, weight=k * x)

    def constants(self, op, step):
        if op.attrs.get("kernel") is not None:
            from .dependence import convolution_constants
            return convolution_constants(step, **spatial(op, step.ctx))
        import torch
        cols = len(op.param.out_dims) if op.attrs.get("transpose") else len(op.param.in_dims)
        silent = (step.constants[0] == 0).flatten(-cols).all(-1)       # every input feature an exact zero
        silent = silent.reshape(*silent.shape, *[1] * (len(step.out_shape) - silent.dim()))
        return torch.where(silent, 0.0, float("nan")).expand(step.out_shape).to(torch.float64)

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        transpose = op.attrs.get("execution_transpose", op.attrs.get("transpose"))
        if op.attrs.get("kernel") is not None:
            attrs = spatial(op, ctx)
            return torch_ops.convolution(xs[0], w, ctx.factor(op), **attrs)
        if "embedding" in op.attrs:
            return torch_ops.embedding(xs[0], w, ctx.factor(op), transpose=bool(transpose),
                                       **op.attrs.get("embedding", {}))
        assert executes_plain_linear(op)
        return torch_ops.linear(xs[0], w, len(op.param.out_dims), len(op.param.in_dims), ctx.factor(op),
                                transpose=bool(transpose))

    def predict(self, op, xs, ctx):
        x, rho = xs[0]
        fan_in = ctx.numel(summed_side(op))
        return weight_std(op, ctx) * (1.0 if _selects(op) else x * math.sqrt(fan_in)) * ctx.factor(op), rho

    def channel_law(self, op, inner):
        """A randomly drawn map of a dense input's chain adds its fan-in's chi^2 factor; a lookup, a convolution (it
        mixes positions) or a known or pretrained weight is not derived."""
        if (_selects(op) or "embedding" in op.attrs or op.attrs.get("kernel") is not None
                or unknown_value(op) != "random draw"):
            return None
        law = inner()
        out = op.param.in_dims if op.attrs.get("transpose") else op.param.out_dims
        return None if law is None else law.through(op, summed_side(op), out)

    def netsor(self, op, ctx):
        """A matrix of iid Gaussians (a plain, untransposed, ungrouped use with the Gaussian init law)."""
        from ..init_law import InitLaw
        excluded = ((op.attrs.get("transpose"), "a transposed use"),
                    (op.attrs.get("kernel") is not None, "a convolution"),
                    ("embedding" in op.attrs, "an embedding lookup"), (op.param.group_dims, "a grouped weight"),
                    (ctx.init_law != InitLaw.GAUSSIAN, f"initialised with the {ctx.init_law.value} law"),
                    (op.factor is None, "scaled by a factor the engine derives"))
        for present, why in excluded:
            if present:
                return Outside(f"linear {op.output.name!r} is {why}, not a fresh Gaussian matrix")
        side = summed_side(op)
        return MatMul(op.param.name, weight_std(op, ctx) * ctx.factor(op), ctx.numel(side), side, op.param.out_dims)

    def base_gain(self, op, ctx):
        """1/sqrt(base fan-in of this use) for dense inputs (CLT), 1 for one-hot graph inputs (token / position ids
        select one column)."""
        if _selects(op):
            return 1.0
        return 1 / math.sqrt(math.prod(ctx.base_size(d) for d in summed_side(op)))

    # ----- the infinite-width limit --------------------------------------------------------------------------------
    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..init_law import InitLaw
        from ..along import INDEPENDENT, structured
        from ..step_constants import (GAUSSIAN_ROWS, SCALED_ROWS, PointMass, GradientLaw, StepRule, dense_columns,
                                      mixed_gaussian, scaled, union_mass, varies, with_profile)
        if op.attrs.get("transpose") or op.attrs.get("kernel") is not None or op.param.group_dims:
            raise FirstStepRefused(
                f"first-step coefficients of {op.output.name}: a transposed (tied), convolutional or grouped use")
        ctx, p, x = sc.ctx, op.param, xs[0]
        factor, sigma, selects = ctx.factor(op), weight_std(op, ctx), _selects(op)
        rows, fan_in = ctx.numel(p.out_dims), ctx.numel(summed_side(op))
        stored = stored_std(op, ctx)
        copies = ctx.numel(op.inputs[0].dims) // fan_in          # the uncontracted (prefix) coordinates

        def backward(g):
            # LINEAR_BACKWARD_RANDOM gives E (k W^T delta)_j^2 = k^2 sigma^2 Sum_i E delta_i^2 for iid Gaussian rows.
            if selects:
                return (replace(g, rms=0.0, abs_mean=0.0, kurt=0.0, profile=None, along=INDEPENDENT, radial=1.0),)
            orthogonal_rows = rows if ctx.init_law == InitLaw.ORTHOGONAL else None
            mixed = mixed_gaussian(sc, op.inputs[0], g, factor ** 2 * sigma ** 2 * rows * g.rms ** 2, fan_in,
                                   orthogonal_rows)
            if sc.reads(op.inputs[0], mixed):
                sc.state(BACKWARD_CLT_CONSTANT)
            if g.profile is None:
                return (mixed,)
            # the same sum per prefix coordinate: its outputs' mean profile, alike over the contracted inputs
            return (with_profile(mixed, np.repeat(g.profile.reshape(copies, rows).mean(axis=1), fan_in)),)

        def gradient(g):
            uses = sc.uses(op, x)
            columns = sc.lookup_columns(op.inputs[0], uses, g) if selects else dense_columns(fan_in, uses, x)
            if g.profile is not None:
                g = with_profile(g, self._row_profile(op, g.profile, copies, rows))
            if g.coupled is not None:       # its energy against this input, F times the independent reading's
                if g.coupled.input is not op.inputs[0]:
                    raise UnsupportedFirstStepError(self.kind, op, f"a gradient coupled to {g.coupled.input.name}, not "
                                                                   "its input")
                g = scaled(g, math.sqrt(g.coupled.energy))
            return GradientLaw(rows, columns, factor * ctx.multiplier(op), g, uses, True, None if selects else x,
                               stored, not selects, 0.0 if selects else sc.pair_correlation(x),
                               sc.coherence(op, x, g, None if selects else fan_in))
        # independent zero-mean rows: entries independent along the output axes, whatever the input's; input axes it
        # carries (not summed) keep their correlation, not derived here
        carried = len(op.inputs[0].dims) > len(summed_side(op))
        # given a summed input row of fixed mean square (one-hot, normalised), a Gaussian weight independent of it gives
        # i.i.d. Gaussian outputs of one variance
        fixed = selects or (isinstance(x.row, frozenset) and x.row <= set(summed_side(op)))
        independent = ctx.init_law == InitLaw.GAUSSIAN and measurable.independent_of_weight(sc.facts, op)
        # given a summed row of i.i.d. Gaussian entries, the same outputs of a variance its mean square scales
        scaled_rows = (not fixed and x.row == GAUSSIAN_ROWS and set(op.inputs[0].dims) <= set(summed_side(op))
                       and independent)
        # a fixed-size summed row whose mean square varies per use scales every output's variance alike (`Stat.gated`);
        # an output row is at an atom only where its whole input row is (at 0 if theirs are): mass^fan_in of
        # independent entries
        growing = any(d.size.powers for d in summed_side(op))
        per_use = not fixed and not growing and varies(x)
        atoms = [a for a in (None if x.atom is None else replace(x.atom, mass=x.atom.mass ** fan_in), x.row_atom)
                 if a is not None]
        row_atom = PointMass(union_mass(atoms), zero=all(a.zero for a in atoms)) if atoms else None
        return StepRule(backward, gradient=gradient, inherit=True,
                        row=GAUSSIAN_ROWS if fixed and independent else SCALED_ROWS if scaled_rows else None,
                        structured=True, along=None if carried and structured(x.along) else INDEPENDENT,
                        gated=True if per_use else None, atom=None, row_atom=row_atom)

    def _row_profile(self, op, profile, copies, rows):
        """The weight rows' profile: the output profile's, the same on every prefix coordinate (a profile that differs
        between them gives the summed uses unequal scales, a law not derived)."""
        per_copy = profile.reshape(copies, rows)
        if not np.allclose(per_copy, per_copy[0]):
            raise UnsupportedFirstStepError(
                self.kind, op,
                "a gradient profile (`Stat.profile`) that differs between the uncontracted coordinates the weight's "
                "gradient sums")
        return per_copy[0]

    def limit(self, op, model, xs, layer, name):
        f = model.factor(op)
        return model.tape.scale(_product(op, model, xs[0], layer, name, f), f, name)


def drawn(p) -> bool:
    """Whether ``p``'s init is an i.i.d. zero-mean draw (`init_law.base_law`)."""
    return p.init_law in (None, "normal")


def _selects(op) -> bool:
    """Whether the op's input is a one-hot graph input, so the map selects one weight column."""
    return is_lookup_input(op.inputs[0])


def _product(op, model, x, layer: int, name: str, factor):
    """W x at factor 1: a Gaussian matrix with its updates (both sides grow), or a moment over the growing side (its
    dropped init fluctuation recorded times ``factor``)."""
    p = op.param
    transpose = bool(op.attrs.get("transpose"))
    out_dims, in_dims = (p.in_dims, p.out_dims) if transpose else (p.out_dims, p.in_dims)
    model.validate_axes(x, op.inputs[0], op, name)
    axes = model.act_axes(op.output)
    w = model.param(op, layer)
    if model.is_grown(w):
        return model.grown(w, x, transpose, op.output.dims, axes, name, op.attrs.get("batched"))
    summed = tuple(d for d in in_dims if model.layout.grows(d))
    fn = model.fn(op)

    def moment(ww, xx):
        return fn(xx, ww)
    node = model.tape.bilinear(moment, w, x, axes, moment=summed, name=name)
    model.record_fluctuation(name, moment, w.value, x.value, summed, factor)
    return node


def _row_law(op) -> LookupLaw:
    return LOOKUP_ENCODINGS[op.inputs[0].encoding]


def _row_gradient(op, d) -> Accumulation:
    """A lookup's weight gradient: the one-hot contraction gives id t's row the output gradients at the positions
    holding t (the other positions add exact zeros): `weight_gradient` over the share of an example's uses one id
    holds (`param_geometry.LookupLaw`)."""
    from . import of                              # cycles: the package and route import this module
    from .route import selects_every_member
    if "support_over" in op.attrs and not selects_every_member(op):
        raise DerivationError(
            f"{op.output.name}: a routed lookup's row gradient needs the routing's dependence on the looked-up id "
            "(independent of it: the id's share times k / N; the router reading the id's own embedding: all or none "
            "of the id's positions), which the graph structure does not give")
    law = _row_law(op)
    s = weight_gradient(op, d, of(op).gradient_positions(op, d.graph), law.share(op.inputs[0].size, sequence_uses(op)))
    return replace(s, what="row gradient", assumes=s.assumes + law.stated)
