"""Which derived exponents are one-sided bounds along an axis, on which side, and what each rests on.

A derived exponent is a two-sided prediction unless the rule that produced it took a bound the derivation does not
claim attained. Three such places, all read from the derivation's structure:
  * an unattained claim (`Claim.unattained`): a change resting on it above its attained part
    (`Derivation.attained_delta`) and a gradient no attained backward path reaches at its order
    (`Derivation.unattained_grads`) are upper bounds, the gradient only along the axes on which its reading is the
    claim's bound (`_independence_reading`);
  * a coherent depth sum: along an axis its block count grows on, a residual stream's change whose grown channel (the
    blocks' updates and grown maps, summed aligned over the L blocks, `rules.depth_coherence`) exceeds its independent
    channel is the triangle inequality's upper bound; that it is attained is `GROWN_MAP_ATTAINMENT`;
  * a first step (no history) of a matrix with one declared outer-product use (`ParamGeometry.uses`: batch x sequence x
    broadcast copies x the layers a depth-tied one runs in, a rank-one gradient): where its rank-one total gain
    differs from its resolved gain it moves above or below its rule by that ratio; its output's change and every
    change downstream are lower or upper bounds respectively;
  * a first step growing with its gradient (`first_step_shortfalls`): it reads the init-scale gradient, so where that
    is below the gradient its lr is sized at it moves below its rule, and every change downstream is an upper bound.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from . import claims, primitives, roles, rulelang
from .assumptions import GROWN_MAP_ATTAINMENT, Stated, Structure
from .errors import DerivationError, UnsupportedMeasurementError
from .exponents import ONE, Mono, mono_max
from .primitives.base import use_positions
from .rules import Channel, gradient_common, update_gains
from .sde import Undetermined
from .solve import unattained_below

UPPER, LOWER = "upper", "lower"     # the measured slope may fall below / rise above the exponent


@dataclass(frozen=True)
class Bound:
    side: str                       # UPPER or LOWER
    why: str
    stated: Stated | None = None    # the assumption whose failure the open side allows
    floor: Mono | None = None       # an UPPER bound's attained part, its rest shown smaller: a lower bound (or None)


def bounds(d, grads, axis: str, first_step, short: Mapping[str, Fraction]) -> dict[tuple[str, str], Bound]:
    """(quantity, name) -> its `Bound` along ``axis``: the exponents that are one-sided there, changes of ``d`` and
    gradients of ``grads`` (``d`` at the gradient scale compared). ``first_step``: the executed optimizer where the
    update compared is the first (None: a later one); ``short``: its `first_step_shortfalls`."""
    found: dict[tuple[str, str], Bound] = {}
    for more in (_gradients(grads, axis), _depth_sums(d, axis), _unattained(d, axis),
                 _first_step(d, axis, first_step, short) if first_step is not None else {}):
        for key, bound in more.items():
            found[key] = _merged(key, found[key], bound) if key in found else bound
    return found


def _merged(key, a: Bound, b: Bound) -> Bound:
    """One bound from two on the same side, their reasons joined; opposite sides, or two different assumptions or
    floors, raise."""
    if a.side != b.side:
        raise DerivationError(f"{key}: bounded on both sides ({a.why}; {b.why})")
    for field in ("stated", "floor"):
        if None not in (getattr(a, field), getattr(b, field)) and getattr(a, field) != getattr(b, field):
            raise DerivationError(f"{key}: two {field}s ({getattr(a, field)}; {getattr(b, field)})")
    return Bound(a.side, f"{a.why}; {b.why}", a.stated if a.stated is not None else b.stated,
                 a.floor if a.floor is not None else b.floor)


def _gradients(d, axis: str) -> dict[tuple[str, str], Bound]:
    weak, tensors = d.unattained_grads      # one set for every axis; a tensor's reading along one may be no bound
    why = ("no attained backward path reaches its order (`solve._attained_by_order`): each path of it rests on an "
           "unattained claim (`Claim.unattained`), a sum over copies read coherent as a bound "
           "(`provenance.coherent_copy_sums`) or passes a weight that is exactly zero at init, or the attained part's "
           "envelope is incomparable with it (read unattained)")
    return ({("grad", name): Bound(UPPER, why) for name in tensors if not _independence_reading(d, name, axis)}
            | {("param", name): Bound(UPPER, why) for name in weak})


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


def first_step_shortfalls(d, init, axis: str, optimizer) -> dict[str, Fraction]:
    """Per stepped parameter whose first step under ``optimizer`` falls below its derived update along ``axis``, the
    (negative) exponent by which it does. A step of gradient degree e (`Optimizer.noise_powers`) sized at P
    (`Optimizer.step_gradient`) moves (g / P)^e of its update, and a first step's g is the init-scale gradient
    (``init``: ``d`` read at `GradientScale.INIT`): no earlier step has correlated the sums training correlates (onset's
    recurrence reads the same, exactly at step 1: `solve._peak_onset`). A normalised step (e = 0) is never short."""
    short = {}
    for name, r in d.params.items():
        degree = optimizer.noise_powers(r.param, r.geometry)[0] if r.mu is not None else 0
        first = init.params[name].grad
        if degree and first is not None and (shift := (degree * (first - optimizer.step_gradient(r))).get(axis)) < 0:
            short[name] = shift
    return short


def _first_step(d, axis: str, optimizer, short: Mapping[str, Fraction]) -> dict[tuple[str, str], Bound]:
    """The changes a first step's shifted update gains reach (a rank-one lift, `rank_one_lifts`; a shortfall, ``short``):
    lower bounds where they rise, upper where they fall."""
    lifted = rank_one_lifts(d, axis, optimizer)

    def marks(op):
        name = None if op.param is None else op.param.name
        shift = lifted.get(name, 0) + short.get(name, 0)
        return ((name, shift),) if shift else ()
    found = {}
    for name, reached in forward_reach(d.graph, marks).items():
        sides = {LOWER if value > 0 else UPPER for _, value in reached}
        if len(sides) != 1:
            raise UnsupportedMeasurementError(f"{name}: first steps shift its upstream gains in opposite directions along {axis}")
        readings = (optimizer.rank_reading(d.params[p].param, d.params[p].geometry) for p, _ in reached if p in lifted)
        premises = next((reading.premises for reading in readings if reading is not None and reading.premises), ())
        why = "; ".join(f"{p} by {value}" + (" (rank one)" if p in lifted else "") + (
            f" (its init-scale gradient below the one its lr is sized at, short {short[p]})" if p in short else "")
            for p, value in reached)
        found["delta", name] = Bound(sides.pop(), f"a first step changes the resolved update gain of {why} along {axis}",
                                     premises[0] if premises else None)
    return found
