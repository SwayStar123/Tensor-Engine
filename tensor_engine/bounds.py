"""Which derived exponents are one-sided bounds along an axis, on which side, and what each rests on.

A derived exponent is a two-sided prediction unless the rule that produced it took a bound the derivation does not
claim attained. Three such places, all read from the derivation's structure:
  * an unattained claim (`Claim.unattained`): a change resting on it above its attained part
    (`Derivation.attained_delta`) and a gradient no attained backward path reaches (`solve.unattained_gradients`) are
    upper bounds;
  * a coherent depth sum: along an axis its block count grows on, a residual stream's change whose grown channel (the
    blocks' updates and grown maps, summed aligned over the L blocks, `rules.depth_coherence`) exceeds its independent
    channel is the triangle inequality's upper bound; that it is attained is `GROWN_MAP_ATTAINMENT`;
  * a first step (no history) of a matrix with one declared outer-product use (`executed_uses`: batch x sequence x broadcast
    copies x the layers a depth-tied one runs in, a rank-one gradient): where its rank-one total gain differs from its
    resolved gain it moves above or below its rule by that ratio; its output's change and every change downstream are
    lower or upper bounds respectively.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from . import primitives, roles
from .assumptions import GROWN_MAP_ATTAINMENT, Stated, Structure
from .exponents import ONE, Mono
from .param_geometry import summed
from .rules import Channel, update_gains
from .sde import Undetermined
from .solve import unattained_below, unattained_gradients

UPPER, LOWER = "upper", "lower"     # the measured slope may fall below / rise above the exponent


@dataclass(frozen=True)
class Bound:
    side: str                       # UPPER or LOWER
    why: str
    stated: Stated | None = None    # the assumption whose failure the open side allows
    floor: Mono | None = None       # an UPPER bound's attained part, its rest shown smaller: a lower bound (or None)


def bounds(d, grads, axis: str, first_step) -> dict[tuple[str, str], Bound]:
    """(quantity, name) -> its `Bound` along ``axis``: the exponents that are one-sided there, changes of ``d`` and
    gradients of ``grads`` (``d`` at the gradient scale compared). ``first_step``: the executed optimizer where the
    update compared is the first (None: a later one)."""
    found: dict[tuple[str, str], Bound] = {}
    for more in (_gradients(grads), _depth_sums(d, axis), _unattained(d, axis),
                 _rank_one_lift(d, axis, first_step) if first_step is not None else {}):
        for key, bound in more.items():
            found[key] = _merged(key, found[key], bound) if key in found else bound
    return found


def _merged(key, a: Bound, b: Bound) -> Bound:
    """One bound from two on the same side, their reasons joined; opposite sides, or two different assumptions or
    floors, raise."""
    if a.side != b.side:
        raise ValueError(f"{key}: bounded on both sides ({a.why}; {b.why})")
    for field in ("stated", "floor"):
        if None not in (getattr(a, field), getattr(b, field)) and getattr(a, field) != getattr(b, field):
            raise ValueError(f"{key}: two {field}s ({getattr(a, field)}; {getattr(b, field)})")
    return Bound(a.side, f"{a.why}; {b.why}", a.stated if a.stated is not None else b.stated,
                 a.floor if a.floor is not None else b.floor)


def _gradients(d) -> dict[tuple[str, str], Bound]:
    zero = {n for n, p in d.graph.params.items() if p.zero_init}
    weak, tensors = unattained_gradients(d.graph, d.assumptions, zero)
    why = ("no attained backward path reaches it: each path rests on an unattained claim (`Claim.unattained`) or "
           "passes a weight that is exactly zero at init")
    return ({("grad", t.name): Bound(UPPER, why) for t in tensors}
            | {("param", name): Bound(UPPER, why) for name in weak})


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


def rank_one_lifts(d, axis: str, optimizer, executed=None) -> dict[str, Fraction]:
    """Per matrix with one primitive-declared outer-product use (`_one_use`) at the derivation's counts, else at those
    of ``executed`` (a graph with the run's counts, `validate.at_measurement`), the signed difference of total
    first-step update gain under the executed ``optimizer`` at rank one and at its resolved rank.
    A matrix with several uses has no lift and is never refused. Where one use is possible (counted one, or unknown)
    and the rank-one reading differs from the resolved one, a step the transform's gains do not describe (a constraint
    without `Constraint.rank_one_gain_from` the transform: a tangent step whose rules do not read its LMO) refuses; an unknown count, overlapping executions or a
    missing outer-product certificate refuse only a lift the readings do not show to be zero.
    A step's entry per unit lr is read through the optimizer's own lr (stored update - lr: `Chain.lr`'s transform entry,
    or a manifold's, e.g. a normalised sphere's radius, whatever the rank).
    Only the rank varies: a one-use step's P_eff is the declared one under both
    readings (a run below it is a misdeclaration to catch, not a lift), so it cancels unless the readings differ in a
    P_eff-diluted (sign) structure, refused; so is a damping-regime change (`_damping_change`). The rank-one
    reading moves the settings a transform's rules tie to its rank
    (`Transform.at_rank`: linear-branch Orthogonal is polar at a fixed rank), which a user's own setting would not.
    Coupled L2 refuses a nonzero lift: graph uses count data-gradient terms, not the added weight's directions."""
    lifted = {}
    for name, r in d.params.items():
        if r.mu is None or not r.param.is_matrix:
            continue
        one, unknown = _one_use_at(d.graph, name, axis)
        if one is None and executed is not None:
            one, unknown = _one_use_at(executed, name, axis)
        if one is False:
            continue        # several outer products: no rank-one first step
        if one is None:
            try:
                lift = _lift(name, r, optimizer, axis)
            except ValueError as error:
                raise ValueError(f"{unknown} ({error})") from error
            if lift is not None:
                raise ValueError(unknown)
            continue
        lift = _lift(name, r, optimizer, axis)
        if lift is None:
            continue
        uses = [op for op in d.graph.ops if op.param is not None and op.param.name == name
                and not op.attrs.get("parameter_detached")]
        if len(uses) != 1 or not primitives.of(uses[0]).gradient_outer_product(uses[0]):
            raise ValueError(f"{name}: its gradient has no primitive-declared single outer-product certificate; "
                             "keep its stated step assumptions")
        lifted[name] = lift
    return lifted


def _one_use_at(graph, name: str, axis: str) -> tuple[bool | None, str]:
    """`_one_use` at ``graph``'s counts, and why it is undecided where it is None."""
    in_blocks = {}
    for stream, block in roles.blocks(graph).items():
        for op in block.ops:
            in_blocks.setdefault(op, []).append(stream)
    try:
        return _one_use(executed_uses(graph, name, in_blocks), axis), (
            f"{name}: its executed uses per step at the measured counts are unknown (`ParamGeometry.base_uses`, "
            "`Graph.base_depths`), so whether its first gradient is rank one is not decided")
    except ValueError as error:         # overlapping blocks or incomparable counts: not derived
        return None, str(error)


def _lift(name: str, r, optimizer, axis: str) -> Fraction | None:
    """``name``'s first-step lift at rank one (`rank_one_lifts`); None where the readings show none. Refuses a lift
    they do not derive (a damping-regime change, a sign structure change, coupled L2)."""
    one_optimizer = optimizer.with_settings_for(r.param, r.geometry, moving=True, rank="one")
    fi, fo = r.geometry.read_fan_in, r.geometry.fan_out
    readings = [(opt, opt.structure_for(r.param, r.geometry), opt.rank_for(r.param, r.geometry))
                for opt in (one_optimizer, optimizer)]
    damping = _damping_change(name, r, optimizer, one_optimizer, axis)
    sign_change = readings[0][1] != readings[1][1] and Structure.SIGN in (readings[0][1], readings[1][1])
    if damping is None and readings[0][1:] == readings[1][1:] and one_optimizer.lr(r, ONE) == optimizer.lr(r, ONE):
        return None         # the same action and entry: the rules already read the first step's rank
    manifold = optimizer.manifold_for(r.param, r.geometry)
    if manifold is not None and not manifold.rank_one_gain_from(optimizer.transform_for(r.param, r.geometry)):
        raise ValueError(f"{name}: its {manifold.step} constrained step has no transform-derived first-step "
                         "rank-one gain certificate, and its rules read another rank; keep its stated step "
                         "assumptions")

    def gain(opt, how, rank):
        lr = opt.lr(r, ONE)     # the gauge's multiplier and a relative step's weight scale cancel in the difference
        if isinstance(lr, Undetermined):
            raise ValueError(f"{name}: its lr is not derived ({lr}), so neither is its rank-one lift")
        return max(g.get(axis) for g in update_gains(fi, fo, how, rank=rank)) - lr.get(axis)
    lift = gain(*readings[0]) - gain(*readings[1])
    if lift == 0 and damping is None and not sign_change:
        return None
    if damping is not None:
        raise ValueError(damping)
    if sign_change:
        raise ValueError(f"{name}: a rank-one step changes its structure to or from sign, whose action reads the "
                         "use's P_eff; its first-step lift is not derived")
    if optimizer.gradient_coupled_l2_for(r.param, r.geometry):
        raise ValueError(f"{name}: coupled-l2-rank: gradient-coupled L2 can add a full-rank weight to the data "
                         "gradient; its first-step rank-one lift is not derived")
    return lift


def executed_uses(graph, name: str, in_blocks) -> tuple[Mono, int | None]:
    """Outer-product terms in ``name``'s gradient, excluding parameter-detached applications
    (``in_blocks``: op -> containing streams). Refuse overlapping
    blocks: the executor's walk can repeat a use through a different containing stream. Otherwise multiply each
    use by its stream's depth when tied (`Graph.tie_depth`), then sum; base None where a count is not recorded."""
    counts = []
    for op in graph.ops:
        if op.param is None or op.param.name != name or op.attrs.get("parameter_detached"):
            continue
        streams = in_blocks.get(op, ())
        if len(streams) > 1:
            raise ValueError(f"{name}: overlapping-stream-blocks: use {op.output.name!r} belongs to streams "
                             f"{', '.join(streams)}; its executed-use count is not derived")
        count, base = op.attrs.get("uses", ONE), graph.base_uses.get(op.output.name)
        if name in graph.depth_tied and streams:
            start = graph.tensors[streams[0]].producer
            blocks = graph.base_depths.get(streams[0])
            count += primitives.of(start).stream_depth(start)
            base = None if None in (base, blocks) else base * blocks
        counts.append((count, base))
    return summed(f"parameter {name!r}: executed use counts", counts or [(ONE, None)])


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
            raise ValueError(f"{name}: rank-one steps shift its upstream gains in opposite directions along {axis}")
        readings = (optimizer.rank_reading(d.params[p].param, d.params[p].geometry) for p, _ in marks)
        premises = next((reading.premises for reading in readings if reading is not None and reading.premises), ())
        found["delta", name] = Bound(
            sides.pop(), "a rank-one first step changes the resolved update gain of "
                         f"{', '.join(f'{p} by {value}' for p, value in marks)} along {axis}",
            premises[0] if premises else None)
    return found
