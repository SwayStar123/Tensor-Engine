"""Which derived exponents are one-sided bounds along an axis, on which side, and what each rests on.

A derived exponent is a two-sided prediction unless the rule that produced it took a bound the derivation does not
claim attained. Four such places, all read from the derivation's structure:
  * an unattained claim (`Claim.unattained`): a change resting on it above its attained part
    (`Derivation.attained_delta`) and a gradient whose attained part does not dominate the rest
    (`solve.gradient_attainment`) are upper bounds;
  * a coherent depth sum: along an axis its block count grows on, a residual stream's change whose grown channel (the
    blocks' updates and grown maps, summed aligned over the L blocks, `rules.depth_coherence`) exceeds its independent
    channel is the triangle inequality's upper bound; that it is attained is `GROWN_MAP_ATTAINMENT`, which measured
    sizes do not reach (docs/findings.md, depth coherence), so the side is open even where it is stated;
  * an assumption read only upper-free that the derivation does not state (`Derivation.lower_uses`): a change or
    gradient attained only through it (`solve.lower_parts`) is an upper bound, its failure the open side;
  * a first step with one use (a rank-one gradient, no history): a parameter whose rule rests on a `Stated` with a
    ``rank_one_lift`` steps above it by min(fan_in, fan_out)^1/2; where that grows along the axis, its output's change
    and every change downstream are lower bounds.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import primitives
from .assumptions import GROWN_MAP_ATTAINMENT, Stated
from .exponents import Mono
from .rules import Channel
from .solve import dominance, gradient_attainment, lower_parts, unattained_below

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
    first, with one use (a rank-one gradient). Refused where ``grads`` did not settle (`solve.gradient_parts`)."""
    found: dict[tuple[str, str], Bound] = {}
    unattained, depth = _unattained(d, axis), _depth_sums(d, axis)
    for more in (_gradients(grads), depth, unattained, _lower_sides(d, grads, axis, {**unattained, **depth}),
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
    why = "its gradient's attained part does not dominate the rest (`solve.gradient_attainment`)"
    return {key: Bound(UPPER, why) for key in gradient_attainment(d)[0]}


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


def _lower_sides(d, grads, axis: str, bounded: dict) -> dict[tuple[str, str], Bound]:
    """The changes of ``d`` attained along ``axis`` (not in ``bounded``) and the gradients of ``grads`` attained only
    through an assumption ``d`` reads only upper-free (`Derivation.lower_uses`) and does not state for them: upper
    bounds, its failure the open side."""
    out = {}
    weak = gradient_attainment(grads)[0]
    stated = {s.name for s in d.stated}
    for name in sorted(set(d.lower_uses) - stated):
        parts, rested = lower_parts(d, frozenset({name})), lower_parts(grads, frozenset({name}))
        assumption = next(s for use, _ in parts.rested.sides + rested.rested.sides for s in use.stated
                          if s.name == name)
        why = f"attained only through `{name}`'s lower side, read only upper-free (`lower_sides`)"
        for tensor, delta in d.delta.items():
            if delta is None or ("delta", tensor) in bounded or ("delta", tensor) in out:
                continue
            floor, rest = parts.attained.get(tensor), parts.unattained.get(tensor)
            if tensor in parts.unattained and (floor is None or floor.get(axis) < delta.get(axis)):
                out["delta", tensor] = Bound(UPPER, why, assumption, floor if floor is not None and (
                    rest is None or rest.get(axis) < floor.get(axis)) else None)
        for key, lanes in rested.grad.items():
            if key not in weak and key not in out and dominance(*lanes) == 2:
                out[key] = Bound(UPPER, why, assumption)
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


def _rank_one_lift(d, axis: str) -> dict[tuple[str, str], Bound]:
    lifted = {}
    for name, stated in d.param_stated.items():
        geometry = d.params[name].geometry
        s = next((s for s in stated if s.rank_one_lift), None)
        if s is not None and min(geometry.read_fan_in.get(axis), geometry.fan_out.get(axis)) > 0:
            lifted[name] = s
    def lift(op):
        return (lifted[op.param.name],) if op.param is not None and op.param.name in lifted else ()
    reached = forward_reach(d.graph, lift)
    return {("delta", name): Bound(LOWER, f"a rank-one first step lifts a flat rule by its rank's square root, which "
                                          f"grows along {axis} (`{s[0].name}`)", s[0]) for name, s in reached.items()}
