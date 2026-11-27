"""Which derived exponents are one-sided bounds along an axis, on which side, and what each rests on.

A derived exponent is a two-sided prediction unless the rule that produced it took a bound the derivation does not
claim attained, or a measurement pooling a row's block copies reads more than its representative block. Four such
places, and a first step's unbuilt alignment, all read from the derivation's structure:
  * an unattained claim (`Claim.unattained`): a change resting on it above its attained part
    (`Derivation.attained_delta`) and a gradient no attained backward path reaches at its order
    (`Derivation.unattained_grads`) are upper bounds, the gradient only along the axes on which its reading is the
    claim's bound (`_independence_reading`); so is a gradient every backward path of which reads an upper_only entry
    of the attainment table (`solve.unproved_gradients`), which the solve reads as attained;
  * a coherent depth sum: along an axis its block count grows on, a residual stream's change whose grown channel (the
    blocks' updates and grown maps, summed aligned over the L blocks, `rules.depth_coherence`) exceeds its independent
    channel is the triangle inequality's upper bound; that it is attained is `GROWN_MAP_ATTAINMENT`;
  * a first step (no history) of a matrix with one declared outer-product use (`ParamGeometry.uses`: batch x sequence x
    broadcast copies x the layers a depth-tied one runs in, a rank-one gradient): where its rank-one total gain
    differs from its resolved gain it moves above or below its rule by that ratio; its output's change and every
    change downstream are lower or upper bounds respectively;
  * an early read: along an axis a depth stack grows on, a read of it at block l is its state over l, so the forward of
    a read in the stack's repeated block and of what carries its scale there (up to a normaliser) is the
    representative block's (l = L) and the copies pooled over the blocks are at least it: a lower bound
    (`depth_stack.EARLY_READS`). A read run once after the stack is two-sided;
  * a first step's unbuilt activation alignment: a contraction reads its change aligned through its own output's
    gradient (dq ~ sum_k dS k); where that gradient is below its steady order at step 1, the first step has not built
    the alignment, so a change that re-reading only those contractions independently puts lower (their term leads it)
    is an upper bound floored there (findings 2026-11-25).
"""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from fractions import Fraction

from . import claims, primitives, roles, rulelang
from .assumptions import ACTIVATION_ALIGNMENT, GROWN_MAP_ATTAINMENT, Coherence, Stated, Structure
from .errors import REFUSALS, DerivationError, UnsupportedMeasurementError
from .exponents import ONE, Mono, mono_max
from .primitives.base import use_positions
from .provenance import change_coherence
from .readings import reading, step_one_orders
from .rules import Channel, gradient_common, update_gains
from .sde import Undetermined
from .solve import _history_reads, unattained_below, unproved_gradients

UPPER, LOWER = "upper", "lower"     # the measured slope may fall below / rise above the exponent
UNDETERMINED = "undetermined"       # its sides cannot be read: the check is undetermined, ``why`` its reason


@dataclass(frozen=True)
class Bound:
    side: str                       # UPPER or LOWER
    why: str
    stated: Stated | None = None    # the assumption whose failure the open side allows
    floor: Mono | None = None       # an UPPER bound's attained part, its rest shown smaller: a lower bound (or None)
    slack: float = 0.0              # a measured excess's reach past the closed side, beyond the allowance


def bounds(d, grads, axis: str, first_step, pooled: Collection | None = None, source=None,
           stepped=None) -> dict[tuple[str, str], Bound]:
    """(quantity, name) -> its `Bound` along ``axis``: the exponents that are one-sided there, changes of ``d`` (at a
    first step its step-1 reading, `validate.first_step_reading`) and gradients of ``grads`` (``d`` at the gradient
    scale compared). ``first_step``: the executed optimizer where the update compared is the first (None: a later
    one). ``pooled``: the measured rows pooling copies whose count grows along ``axis`` (`Executed.varying`), the only
    ones an early read lifts; None: the derivation's rows, unmeasured. ``source``: the model's derivation whose step-1
    gradient orders `_unbuilt` reads (default ``d``); ``stepped``: the executed optimizer where the update compared is
    step 1 at any counts (default ``first_step``: `validate.Executed.stepped`)."""
    found: dict[tuple[str, str], Bound] = {}
    reads = _early_reads(d.graph, axis)
    if pooled is not None:
        reads = {key: bound for key, bound in reads.items() if key in pooled}
    for more in (_gradients(grads, axis), _depth_sums(d, axis), _unattained(d, axis), reads,
                 _rank_one_lift(d, axis, first_step) if first_step is not None else {}):
        for key, bound in more.items():
            found[key] = _merged(key, found[key], bound) if key in found else bound
    stepped = first_step if stepped is None else stepped
    if stepped is not None:
        for key, bound in _unbuilt_alignment(d, axis, stepped, d if source is None else source).items():
            found[key] = _merged(key, found[key], bound, axis) if key in found else bound
    return found


def _merged(key, a: Bound, b: Bound, axis: str | None = None) -> Bound:
    """One bound from two on the same side, their reasons joined; opposite sides, or two different assumptions or
    floors, raise. Along ``axis`` they merge instead: opposite sides to `UNDETERMINED`, the lower floor (none where
    either has none, deliberately: an unfloored bound's open side is not closed by the other's floor), the first's
    assumption kept."""
    if UNDETERMINED in (a.side, b.side):
        return a if a.side == UNDETERMINED else b
    if a.side != b.side:
        if axis is None:
            raise DerivationError(f"{key}: bounded on both sides ({a.why}; {b.why})")
        return Bound(UNDETERMINED, f"bounded on both sides ({a.why}; {b.why})")
    stated = a.stated if a.stated is not None else b.stated
    if axis is not None:
        floor = None if None in (a.floor, b.floor) else min(a.floor, b.floor, key=lambda f: f.get(axis))
        return Bound(a.side, f"{a.why}; {b.why}", stated, floor, a.slack + b.slack)
    for field in ("stated", "floor"):
        if None not in (getattr(a, field), getattr(b, field)) and getattr(a, field) != getattr(b, field):
            raise DerivationError(f"{key}: two {field}s ({getattr(a, field)}; {getattr(b, field)})")
    return Bound(a.side, f"{a.why}; {b.why}", stated, a.floor if a.floor is not None else b.floor, a.slack + b.slack)


def _aligned_contractions(d) -> list[str]:
    """The outputs of the contractions whose change the derivation reads aligned through their own output's gradient
    (`Primitive.change_coherence` under `ACTIVATION_ALIGNMENT`, `rules.activation_alignment`)."""
    return [c.op for c in change_coherence(d.graph, d.assumptions)
            if c.assumption == "activation_alignment" and c.derived == c.configured == Coherence.ALIGNED]


def _unbuilt(d, axis: str, optimizer) -> dict[str, str] | str:
    """By `_aligned_contractions` output whose gradient's step-1 order (`readings.step_one_orders`) sits below its
    steady one along ``axis`` (the first step has not built the alignment), why; a string where the step-1 orders are
    not derived."""
    try:
        run = step_one_orders(d, optimizer)
    except REFUSALS as error:
        return f"its step-1 gradients are not derived ({type(error).__name__}: {error})"
    out = {}
    for name in _aligned_contractions(d):
        first, steady = run.tensor_grad[0].get(name), run.steady["tensor_grad"].get(name)
        if steady is not None and (first is None or first.get(axis) < steady.get(axis)):
            out[name] = f"{name}'s gradient is {first} at step 1, below its steady {steady}"
    return out


def _independent(d, ops: tuple[str, ...]):
    """``d`` read with ``ops``' activation sums contracting independently, every other as ``d`` reads it
    (`readings.reading`), memoised on ``d``. A refusal is returned, not raised."""
    key = ("independent activations", ops, d.assumptions)
    if key not in d.orders_memo:
        alignments = dict(d.assumptions.activation_alignments) | dict.fromkeys(ops, Coherence.INDEPENDENT)
        try:
            d.orders_memo[key] = reading(d, d.scales, activation_alignments=tuple(sorted(alignments.items())))
        except (*REFUSALS, ValueError) as error:
            d.orders_memo[key] = error
    return d.orders_memo[key]


def _unbuilt_alignment(d, axis: str, optimizer, source) -> dict[tuple[str, str], Bound]:
    """The changes of ``d`` that re-reading only the `_unbuilt` contractions of ``source`` independently puts lower
    (their term leads the change): upper bounds floored there; another term leading keeps a change two-sided.
    `UNDETERMINED` where the step-1 orders or that reading are not derived."""
    unbuilt = _unbuilt(source, axis, optimizer)
    marks = dict.fromkeys(_aligned_contractions(d), unbuilt) if isinstance(unbuilt, str) else unbuilt
    reached = forward_reach(d.graph, lambda op: (marks[op.output.name],) if op.output.name in marks else ())
    e = _independent(d, tuple(sorted(marks))) if reached and not isinstance(unbuilt, str) else None
    if isinstance(unbuilt, str) or isinstance(e, Exception):
        why = unbuilt if isinstance(unbuilt, str) else f"its independent reading is not derived ({e})"
        return {("delta", name): Bound(UNDETERMINED, f"a first step's activation alignment: {why}")
                for name in reached if d.delta.get(name) is not None}
    out = {}
    for name, whys in reached.items():
        delta, low = d.delta.get(name), e.delta.get(name)
        if delta is not None and (low is None or low.get(axis) < delta.get(axis)):
            floor = e.attained_delta.get(name) if low is not None and unattained_below(e, name, axis) else None
            out["delta", name] = Bound(UPPER, f"a first step reads an activation sum aligned before its gradient has "
                                              f"built it ({'; '.join(whys)})", ACTIVATION_ALIGNMENT, floor)
    return out


def _gradients(d, axis: str) -> dict[tuple[str, str], Bound]:
    weak, tensors = d.unattained_grads      # one set for every axis; a tensor's reading along one may be no bound
    why = ("no attained backward path reaches its order (`solve._attained_by_order`): each path of it rests on an "
           "unattained claim (`Claim.unattained`), a sum over copies read coherent as a bound "
           "(`provenance.coherent_copy_sums`) or passes a weight that is exactly zero at init, or the attained part's "
           "envelope is incomparable with it (read unattained)")
    params, tensors_unproved = unproved_gradients(d)
    upper = ("each backward path rests on a reading the attainment table classifies upper_only (`positivity.ATTAINS`, "
             "`solve.unproved_gradients`), which the solve reads as attained")
    return ({("grad", name): Bound(UPPER, why) for name in tensors if not _independence_reading(d, name, axis)}
            | {("param", name): Bound(UPPER, why) for name in weak}
            | {("grad", name): Bound(UPPER, upper) for name in tensors_unproved}
            | {("param", name): Bound(UPPER, f"{upper}: {', '.join(refs)}") for name, refs in params.items()})


def _independence_reading(d, name: str, axis: str) -> bool:
    """Whether the unattained gradient of ``name`` is no bound along ``axis``: each reader's own gradient is attained
    and reads it by unattained claims over counts (`_unattained_counts`) whose sums the gradient scale discounts along
    the axis (`rules.gradient_common`: sqrt(count) at init). That is the rule's stated independence reading, below
    the claim's bound (the full count), so two-sided; where no count is discounted the reading is the bound."""
    readers = [(op, i) for op in d.graph.ops for i, t in enumerate(op.inputs) if t.name == name]
    return bool(readers) and all(
        op.output.name not in d.unattained_grads[1] and (counts := _unattained_counts(d.graph, op, i))
        and all(gradient_common(count, d.assumptions).get(axis) != 0 for count in counts) for op, i in readers)


def _unattained_counts(graph, op, i: int) -> tuple[Mono, ...]:
    """The counts (`Claim.counts`) of the unattained claims ``op``'s backward rule reads for input ``i`` where they fail
    (`Primitive.unattained_inputs`); none where one of them has no count or the op has no rule set."""
    primitive = primitives.of(op)
    if primitive.rule_set is None:
        return ()
    counts = []
    for node in rulelang.walk(primitive.rule_set.backward[i]):
        if not isinstance(node, rulelang.Claim):
            continue
        claim = getattr(claims, node.name)
        if claim.unattained and i in primitive.unattained_inputs(op, claim, graph):
            if not claim.counts:
                return ()
            counts += [rulelang.semantics.quantity(e, op) for arg, e in node.args if arg in claim.counts]
    return tuple(counts)


def _unattained(d, axis: str) -> dict[tuple[str, str], Bound]:
    out = {}
    for name, delta in d.delta.items():
        if delta is None:
            continue
        floor = d.attained_delta.get(name)
        if floor is None or floor.get(axis) < delta.get(axis):
            # the attained part is a floor only where its unattained rest is shown smaller (no cancellation)
            out["delta", name] = Bound(UPPER, "its change rests on an unattained claim or update above its attained "
                                              "part (`Derivation.attained_delta`)",
                                       floor=floor if unattained_below(d, name, axis) else None)
    return out


def _depth_sums(d, axis: str) -> dict[tuple[str, str], Bound]:
    out = {}
    for op in d.graph.ops:
        if primitives.of(op).stream_role != "update":
            continue
        start = d.graph.stream_of(op.output)
        if primitives.of(start.producer).stream_depth(start.producer).get(axis) <= 0:
            continue        # the depth sum's count does not grow along the axis
        channels = d.streams.get(start.name, {})
        grown, independent = channels.get(Channel.PROP_GROWN), channels.get(Channel.PROP)
        if grown is not None and (independent is None or independent.get(axis) < grown.get(axis)):
            out["delta", op.output.name] = Bound(
                UPPER, "the stream's change is its blocks' grown channel summed aligned over depth (`rules."
                       "depth_coherence`), the triangle inequality's bound", GROWN_MAP_ATTAINMENT)
    return out


def _early_reads(graph, axis: str) -> dict[tuple[str, str], Bound]:
    """The forward rows pooling a depth stack's early reads along ``axis``: a read of a stack growing along it inside
    the stack's repeated block (`roles.blocks`), and every tensor of a repeated block whose output rises with an input
    that does (`Primitive.rescaling`: the slot's degree, summed over the slots a tie moves with it, is positive; a
    normaliser's 0 or a denominator's negative degree stops it). A read run once outside its block (a final read) has
    no early copies: two-sided. A sum's other addend may lead: the row is then still at least the prediction, only less
    sharply checked."""
    pooled = roles.containing(graph)
    carried = {op.output.name for op, _, start in _history_reads(graph)
               if start.output.name in pooled.get(id(op), ()) and primitives.of(start).stream_depth(start).get(axis) > 0}
    for op in graph.ops:
        rule = primitives.of(op).rescaling(op)
        if id(op) in pooled and any(t.name in carried and _joint_degree(rule, i) > 0 for i, t in enumerate(op.inputs)):
            carried.add(op.output.name)
    why = ("a read of a depth stack at block l is its state over l (`depth_stack.EARLY_READS`): the row is the "
           "representative block's, the copies pooled over the blocks at least it")
    return {("forward", name): Bound(LOWER, why) for name in carried}


def _joint_degree(rule, slot) -> Fraction:
    """The output's degree when ``slot`` is rescaled with every slot a tie moves along with it."""
    moved = {slot} | {s for tie in rule.ties if tie.get(slot) for s, x in tie.items() if x}
    return sum((rule.degrees.get(s, 0) for s in moved), Fraction(0))


def forward_reach(graph, marks) -> dict[str, tuple]:
    """Each tensor an op ``marks`` (op -> its marks) reaches: the op's output and everything computed from it, with the
    marks reaching it, its own op's first, then its inputs' in order."""
    reached = {}
    for op in graph.ops:
        found = tuple(dict.fromkeys((*marks(op), *(m for t in op.inputs for m in reached.get(t.name, ())))))
        if found:
            reached[op.output.name] = found
    return reached


def rank_one_lifts(d, axis: str, optimizer) -> dict[str, Fraction]:
    """Per matrix with one primitive-declared outer-product use at the derivation's counts (`_one_use`), the signed
    difference of total first-step update gain under the executed ``optimizer`` at rank one and at its resolved rank.
    A matrix with several uses has no lift and is never refused. Where one use is possible (counted one, or unknown)
    and the rank-one reading differs from the resolved one, a step the transform's gains do not describe (no
    `Constraint.rank_one_gain_from` the transform: a tangent step whose rules do not read its LMO) refuses; an unknown
    count, overlapping executions or a missing outer-product certificate refuse only a lift the readings do not show
    to be zero.
    A step's entry per unit lr is read through the optimizer's own lr (stored update - lr: `Chain.lr`'s transform entry,
    or a manifold's, e.g. a normalised sphere's radius, whatever the rank).
    Only the rank varies: a one-use step's P_eff is the declared one under both
    readings (a run below it is a misdeclaration to catch, not a lift): a sign reading's dilution reads it, refused
    where it grows along the axis; so is a damping-regime change (`_damping_change`). The rank-one
    reading moves the settings a transform's rules tie to its rank
    (`Transform.at_rank`: linear-branch Orthogonal is polar at a fixed rank), which a user's own setting would not.
    Coupled L2 refuses a nonzero lift: graph uses count data-gradient terms, not the added weight's directions."""
    lifted = {}
    for name, r in d.params.items():
        if r.mu is None or not r.param.is_matrix:
            continue
        one, unknown = _one_use_at(d, name, axis)
        if one is False:
            continue        # several outer products: no rank-one first step
        if one is None:
            try:
                lift = _lift(d, name, optimizer, axis)
            except UnsupportedMeasurementError as error:
                raise UnsupportedMeasurementError(f"{unknown} ({error})") from error
            if lift is not None:
                raise UnsupportedMeasurementError(unknown)
            continue
        lift = _lift(d, name, optimizer, axis)
        if lift is None:
            continue
        uses = [op for op in d.graph.ops if op.param is not None and op.param.name == name
                and not op.attrs.get("parameter_detached")]
        if len(uses) != 1 or not primitives.of(uses[0]).gradient_outer_product(uses[0]):
            raise UnsupportedMeasurementError(f"{name}: its gradient has no primitive-declared single outer-product certificate; "
                             "keep its stated step assumptions")
        lifted[name] = lift
    return lifted


def _one_use_at(d, name: str, axis: str) -> tuple[bool | None, str]:
    """`_one_use` at the parameter's executed use count (`ParamGeometry.uses` / ``base_uses``, tied layers included),
    and why it is undecided where it is None. Refuses a use in overlapping blocks: the executor's walk can repeat it
    through a different containing stream."""
    held = roles.containing(d.graph)
    for op in d.graph.ops:
        if op.param is not None and op.param.name == name and not op.attrs.get("parameter_detached"):
            if len(streams := held.get(id(op), ())) > 1:
                return None, (f"{name}: overlapping-stream-blocks: use {op.output.name!r} belongs to streams "
                              f"{', '.join(streams)}; its executed-use count is not derived")
    geometry = d.params[name].geometry
    return _one_use((geometry.uses, geometry.base_uses), axis), (
        f"{name}: its executed uses per step at the measured counts are unknown (`ParamGeometry.base_uses`, "
        "`Graph.base_depths`), so whether its first gradient is rank one is not decided")


def _lift(d, name: str, optimizer, axis: str) -> Fraction | None:
    """``name``'s first-step lift at rank one (`rank_one_lifts`); None where the readings show none. Refuses a lift
    they do not derive (a damping-regime change, a sign reading whose declared P_eff grows along ``axis``, coupled
    L2)."""
    r = d.params[name]
    positions = mono_max([use_positions(op, d.graph) for op in d.graph.ops
                          if op.param is not None and op.param.name == name and not op.attrs.get("parameter_detached")])
    one_optimizer = optimizer.with_settings_for(r.param, r.geometry, moving=True, rank="one").first_step_probe()
    fi, fo = r.geometry.read_fan_in, r.geometry.fan_out
    readings = [(opt, opt.structure_for(r.param, r.geometry), opt.rank_for(r.param, r.geometry))
                for opt in (one_optimizer, optimizer)]
    damping = _damping_change(name, r, optimizer, one_optimizer, axis)
    if damping is None and readings[0][1:] == readings[1][1:] and one_optimizer.lr(r, ONE) == optimizer.lr(r, ONE):
        return None         # the same action and entry: the rules already read the first step's rank
    manifold = optimizer.manifold_for(r.param, r.geometry)
    if manifold is not None and not manifold.rank_one_gain_from(optimizer.transform_for(r.param, r.geometry)):
        raise UnsupportedMeasurementError(f"{name}: its {manifold.step} constrained step has no transform-derived first-step "
                         "rank-one gain certificate, and its rules read another rank; keep its stated step "
                         "assumptions")

    def gain(opt, how, rank):
        lr = opt.lr(r, ONE)     # the gauge's multiplier and a relative step's weight scale cancel in the difference
        if isinstance(lr, Undetermined):
            raise UnsupportedMeasurementError(f"{name}: its lr is not derived ({lr}), so neither is its rank-one lift")
        if how == Structure.SIGN and positions.get(axis) != 0:
            raise UnsupportedMeasurementError(f"{name}: its sign reading's declared P_eff {positions} grows along {axis}, "
                                              "beyond one use's terms per step: a misdeclaration, not a lift")
        return max(g.get(axis) for g in update_gains(fi, fo, how, positions=positions, rank=rank)) - lr.get(axis)
    lift = gain(*readings[0]) - gain(*readings[1])
    if lift == 0 and damping is None:
        return None
    if damping is not None:
        raise UnsupportedMeasurementError(damping)
    if optimizer.gradient_coupled_l2_for(r.param, r.geometry):
        raise UnsupportedMeasurementError(f"{name}: coupled-l2-rank: gradient-coupled L2 can add a full-rank weight to the data "
                         "gradient; its first-step rank-one lift is not derived")
    return lift


def _one_use(uses: tuple[Mono, int | None], axis: str) -> bool | None:
    """Whether its gradient sums one outer product per step at every size along ``axis``: one executed use at the base
    not growing along ``axis``; None where the base count is unknown."""
    scale, base = uses
    if scale.get(axis) > 0:
        return False
    return None if base is None else base == 1


def _damping_change(name, r, optimizer, one_optimizer, axis: str) -> str | None:
    """The rank-one control reads its own eps, the execution keeps the resolved one: where that outgrows the quantity it
    damps at rank one (`Optimizer.eps` tracks it), the rank-one step is in its damped regime, so a step reading a
    damped quantity's size (`grades.Expression.powers_of`) has a lift no gain reading gives."""
    executed, at_one = optimizer.eps(r, ONE), one_optimizer.eps(r, ONE)
    if executed is None or at_one is None or executed.get(axis) <= at_one.get(axis):
        return None
    output, damping = optimizer.records_for(r.param, r.geometry)
    if damping is not None and any(output.powers_of(q) != {0} for q in damping):
        return (f"{name}: at rank one its executed eps ({executed}) outgrows the quantity it damps ({at_one}) "
                f"along {axis}, and its step reads that quantity's size: the first-step lift across the "
                "damping regime is not derived")
    return None


def _rank_one_lift(d, axis: str, optimizer) -> dict[tuple[str, str], Bound]:
    lifted = rank_one_lifts(d, axis, optimizer)

    def lift(op):
        return ((op.param.name, lifted[op.param.name]),) if op.param is not None and op.param.name in lifted else ()
    found = {}
    for name, marks in forward_reach(d.graph, lift).items():
        sides = {LOWER if value > 0 else UPPER for _, value in marks}
        if len(sides) != 1:
            raise UnsupportedMeasurementError(f"{name}: rank-one steps shift its upstream gains in opposite directions along {axis}")
        readings = (optimizer.rank_reading(d.params[p].param, d.params[p].geometry) for p, _ in marks)
        premises = next((reading.premises for reading in readings if reading is not None and reading.premises), ())
        found["delta", name] = Bound(
            sides.pop(), "a rank-one first step changes the resolved update gain of "
                         f"{', '.join(f'{p} by {value}' for p, value in marks)} along {axis}",
            premises[0] if premises else None)
    return found
