"""Which derived exponents are one-sided bounds along an axis, on which side, and what each rests on.

A derived exponent is a two-sided prediction unless the rule that produced it took a bound the derivation does not
claim attained. Three such places, all read from the derivation's structure:
  * an unattained claim (`Claim.unattained`): a change resting on it above its attained part
    (`Derivation.attained_delta`) and a gradient no attained backward path reaches (`solve.unattained_gradients`) are
    upper bounds;
  * a coherent depth sum: along an axis its block count grows on, a residual stream's change whose grown channel (the
    blocks' updates and grown maps, summed aligned over the L blocks, `rules.depth_coherence`) exceeds its independent
    channel is the triangle inequality's upper bound; that it is attained is `GROWN_MAP_ATTAINMENT`;
  * a first step with one use (a rank-one gradient, no history): a parameter whose rank-one total gain differs from
    its resolved gain moves above or below its rule by that ratio; its output's change and every change downstream
    are lower or upper bounds respectively.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from . import primitives
from .assumptions import GROWN_MAP_ATTAINMENT, Stated
from .exponents import ONE, Mono
from .rules import Channel, update_gains
from .solve import unattained_below, unattained_gradients

UPPER, LOWER = "upper", "lower"     # the measured slope may fall below / rise above the exponent


@dataclass(frozen=True)
class Bound:
    side: str                       # UPPER or LOWER
    why: str
    stated: Stated | None = None    # the assumption whose failure the open side allows
    floor: Mono | None = None       # an UPPER bound's attained part, its rest shown smaller: a lower bound (or None)


def bounds(d, grads, axis: str, first_one_use_step: bool) -> dict[tuple[str, str], Bound]:
    """(quantity, name) -> its `Bound` along ``axis``: the exponents that are one-sided there, changes of ``d`` and
    gradients of ``grads`` (``d`` at the gradient scale compared). ``first_one_use_step``: the update compared is the
    first, with one use (a rank-one gradient)."""
    found: dict[tuple[str, str], Bound] = {}
    for more in (_gradients(grads), _depth_sums(d, axis), _unattained(d, axis),
                 _rank_one_lift(d, axis) if first_one_use_step else {}):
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


def rank_one_lifts(d, axis: str) -> dict[str, Fraction]:
    """Signed differences of total update gain at rank one and the resolved rank, including entry scale."""
    if d.row_steps is None:
        raise ValueError("rank-one first-step bounds need the derivation's executed optimizer")
    optimizer = d.row_steps[0]
    one_optimizer = optimizer.with_settings(rank="one")
    lifted = {}
    for name, r in d.params.items():
        if r.mu is None:
            continue
        fi, fo = r.geometry.read_fan_in, r.geometry.fan_out

        def gain(opt, positions):
            how = opt.structure_for(r.param, r.geometry)
            rank = opt.rank_for(r.param, r.geometry)
            action = max(g.get(axis) for g in update_gains(fi, fo, how, positions=positions, rank=rank))
            lr = opt.lr(r, ONE)
            if not isinstance(lr, Mono):
                raise ValueError(f"{name}: rank-one update gain is undetermined: {lr}")
            entry = r.mu - lr
            return entry.get(axis) + action
        lift = gain(one_optimizer, ONE) - gain(optimizer, d.graph.positions)
        if lift != 0:
            lifted[name] = lift
    return lifted


def _rank_one_lift(d, axis: str) -> dict[tuple[str, str], Bound]:
    lifted = rank_one_lifts(d, axis)

    def lift(op):
        return (lifted[op.param.name],) if op.param is not None and op.param.name in lifted else ()
    reached = forward_reach(d.graph, lift)
    found = {}
    for name, lifts in reached.items():
        sides = {LOWER if value > 0 else UPPER for value in lifts}
        if len(sides) != 1:
            raise ValueError(f"{name}: rank-one steps shift its upstream gains in opposite directions along {axis}")
        found["delta", name] = Bound(sides.pop(), f"a rank-one first step changes the resolved update gain by "
                                                 f"{', '.join(map(str, lifts))} along {axis}")
    return found
