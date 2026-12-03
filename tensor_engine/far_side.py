"""The far side of floored divisors' crossovers along one axis: the regimes their moments move into, in the order of
their locations, each derived with the crossing divisors' branches declared (`primitives.base.floor_bound`) and kept
only where `inconsistency` finds none. What a regime rests on and does not prove: `assumptions.FAR_SIDE_CONTINUATION`.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

from . import certified, primitives
from .errors import DerivationError
from .primitives.base import EPS_DOMINATED, EPS_FREE, floor_bound, floored_sources, forward_eps
from .solve import Derivation, FloorReading, derive, derive_for, floor_reading

SIDES = {"past": 1, "below": -1}     # a branch end's far side lies up the axis, an onset's down it


@dataclass(frozen=True)
class Regime:
    """The regime starting where the divisors ``flipped`` (output name, the branch they move into) change branch, at
    ratio ``at`` to the base build along the chain's axis (None: not located; ``bound``: the flip is there or
    beyond; a located one rests on the floored rows ``premise`` names being above eps,
    `assumptions.floor_rows_above_eps`), derived with those branches declared; ``orders``: each flipped moment's orders
    in the regime before, by axis; ``ahead``: the previous regime's divisors whose moments meet eps at a finite ratio
    (what a stop at this regime gates, its own crossings being unknown)."""
    flipped: tuple[tuple[str, str], ...]
    at: float | None
    premise: tuple[str, ...]
    orders: dict[str, tuple[tuple[str, Fraction], ...]]
    derivation: Derivation
    ahead: tuple[str, ...]
    bound: bool = False


@dataclass(frozen=True)
class Chain:
    """The regimes beyond the base one along ``axis`` on ``side`` (`SIDES`), in order; ``why``: why the next one,
    through the crossovers of ``pending``, is not derived (None: no divisor crosses past the last), from ``at`` (ratio
    to the base build: their location, or the last regime's start where none is derived), a location resting on the
    floored rows ``premise`` names being above eps; ``ahead``: the last regime's divisors a stop gates, every one
    whose moment meets eps at a finite ratio (the next regime unknown, so are its crossings; a moment zero, or an eps
    of 0, meets eps at no ratio)."""
    axis: str
    side: str
    regimes: tuple[Regime, ...]
    pending: tuple[str, ...] = ()
    why: str | None = None
    at: float | None = None
    ahead: tuple[str, ...] = ()
    premise: tuple[str, ...] = ()


def chain(d: Derivation, axis: str, side: str) -> Chain:
    """``d``'s regimes along ``axis`` on ``side``, memoised on ``d`` (each costs one derivation)."""
    key = (axis, side)
    if key not in d.far_chains:
        d.far_chains[key] = _chain(d, axis, side)
    return d.far_chains[key]


def _chain(d: Derivation, axis: str, side: str) -> Chain:
    step = SIDES[side]
    regimes: list[Regime] = []
    current, declared, start, premise, placed = d, {}, 1.0, (), True     # placed: the start is a crossover's own
    seeds = {name: _seed(reading, step) for name, reading in _readings(d, axis).items()}
    seen = set()
    while True:
        readings = _readings(current, axis)
        finite = tuple(sorted(name for name, reading in readings.items() if reading.order and seeds[name].meets))
        crossing = {name: readings[name] for name in finite if _ends(current, name, readings[name].order, step)}
        if not crossing:
            return Chain(axis, side, tuple(regimes))

        def stop(pending, why, at, under):
            return Chain(axis, side, tuple(regimes), tuple(pending), why, at, finite, under if at is not None else ())

        found = {name: _location(seeds[name].terms, start, reading.order, step) for name, reading in crossing.items()}
        unlocated = sorted(name for name in crossing if found[name] is None)
        if unlocated and len(crossing) > 1:
            return stop(sorted(crossing), f"{len(crossing)} divisors cross along {axis}, {', '.join(unlocated)} at no "
                        f"derived location: the order of their crossings is not derived{_from(regimes, start)}",
                        start, premise)
        early = (min if step > 0 else max)(found[name] for name in crossing) if not unlocated else None
        flipping = sorted(name for name in crossing if found[name] == early)
        # conservative: both ends are rounded toward the base, so an exact tie with the start can read as late
        late = [name for name in flipping if early is not None and (early - start) * step < 0]
        if late:
            return stop(flipping, f"{', '.join(late)}: located at {early:g}x along {axis}, beyond the regime's start "
                        f"({start:g}x), which may then lie off its branch{_from(regimes, start)}", start, premise)
        at, under = start, premise        # where a stop below gates from, under its location's premise
        if early is not None:
            sources = tuple(source for name in flipping for source in seeds[name].premise)
            at, under = early, tuple(dict.fromkeys(premise + sources))
        bounded = [name for name in flipping if early is not None and not (placed and seeds[name].exact)]
        if bounded and len(crossing) > 1:     # it crosses there or beyond: another may cross first
            return stop(sorted(crossing), f"{', '.join(bounded)}: located only by a bound ({early:g}x along {axis}), "
                        f"crossing there or beyond, so the order of the crossings from there is not derived"
                        f"{_from(regimes, start)}", at, under)
        ops = {op.output.name: op for op in current.graph.ops}
        ruleless = [name for name in flipping if not primitives.of(ops[name]).floor_branches]
        if ruleless:
            return stop(flipping, f"{', '.join(ruleless)}: its rules read no floor-bound branch, so no far side is "
                        "derived", at, under)
        flips = tuple((name, EPS_FREE if floor_bound(ops[name]) else EPS_DOMINATED) for name in flipping)
        declared = {**declared, **dict(flips)}
        if frozenset(declared.items()) in seen:
            return stop(flipping, f"the regimes along {axis} cycle", at, under)
        seen.add(frozenset(declared.items()))
        far = _derived(d, declared)
        why = far if isinstance(far, str) else inconsistency(far, sorted(declared), flipping, axis, side)
        if why is not None:
            return stop(flipping, why, at, under)
        premise = under
        orders = {name: _orders(current, ops[name]) for name in flipping}
        regimes.append(Regime(flips, early, premise if early is not None else (), orders, far, finite, bool(bounded)))
        for name, reading in readings.items():     # each moment moves at its order up to the new start
            if seeds[name].terms is not None and early is not None and start is not None:
                seeds[name].terms.extend([(Fraction(early), -reading.order), (Fraction(start), reading.order)])
        # every divisor crossing later was not heading to eps before this flip, so a flip only at or past a bound
        # start delays it: its location by continuity from there is a bound too
        current, start, placed = far, early, placed and not bounded


def _from(regimes: list[Regime], start: float | None) -> str:
    """A stop's note where no location is derived past a derived regime: it gates from that regime's start."""
    if not regimes:
        return ""
    return f" (read from the last derived regime's start, {'an underived ratio' if start is None else f'{start:g}x'})"


class Reading(NamedTuple):
    """A floored divisor's moment along the chain's axis, in one regime (`solve.FloorReading`)."""
    order: Fraction
    floor: FloorReading
    sources: tuple[str, ...]    # the floored norms a premised location names


class Seed(NamedTuple):
    """A divisor's location data, read at the base build (every divisor, flat ones too, so a moment is continued from
    its own value): the single source of its placement."""
    terms: list | None      # eps over its moment at the regime's start, as a product of powers (None: not located)
    meets: bool             # its moment meets eps at some ratio (not a zero moment or an eps of 0)
    exact: bool             # its location is the crossover's own (`solve.FloorReading.exact`)
    premise: tuple[str, ...]


def _seed(reading: Reading, step: int) -> Seed:
    """A larger-only reading (`solve.FloorReading.larger_only`) locates nothing down the axis (``step``)."""
    q = reading.floor.eps
    meets = q is None or 0 < q < math.inf
    known = reading.floor.known and not (reading.floor.larger_only and step < 0)
    terms = [(Fraction(q), Fraction(1))] if known and q is not None and meets else None
    return Seed(terms, meets, reading.floor.exact, reading.sources)


def _readings(d: Derivation, axis: str) -> dict[str, Reading]:
    """By floored divisor: its reading along ``axis`` in ``d`` (order 0: flat)."""
    fwd = {t: d.forward[t.name] for t in d.graph.tensors.values()}
    out = {}
    for op in d.graph.ops:
        found = floor_reading(op, d.graph, fwd)
        if found is None:
            continue
        out[op.output.name] = Reading(found.moment.get(axis), found,
                                      tuple(o.output.name for o in floored_sources(op)) if found.premise else ())
    return out


def _ends(d: Derivation, name: str, order: Fraction, step: int) -> bool:
    """Whether ``name``'s branch ends moving along the axis in direction ``step``: an eps-free moment falling to eps, a
    floor-bound one growing to it."""
    op = next(op for op in d.graph.ops if op.output.name == name)
    return (order * step > 0) == floor_bound(op)


def _location(terms: list | None, start: float | None, order: Fraction, step: int) -> float | None:
    """Where a moment of eps-over-moment ``terms`` at ``start`` meets eps, moving at ``order``: start (eps / m)^(1 /
    order), rounded toward the base (a branch end down, an onset up: the branch holds at least to it); None: unknown."""
    if terms is None or start is None:
        return None
    return certified.bound([(Fraction(start), Fraction(1))] + [(b, e / order) for b, e in terms], step < 0)


def _orders(d: Derivation, op) -> tuple[tuple[str, Fraction], ...]:
    moment = forward_eps(op, d.graph, lambda t: d.forward[t.name])[0]
    return tuple((axis, moment.get(axis)) for axis in sorted(moment.axes))


def _derived(d: Derivation, declared: dict[str, str]) -> Derivation | str:
    """``d``'s source with the branches ``declared``, derived as ``d`` was (its public entry, optimizer, assumptions
    and arguments), memoised on ``d`` by the declaration; a str: why not."""
    key = frozenset(declared.items())
    if key in d.far_derived:
        return d.far_derived[key]
    if d.derived_by is None:
        found = "the derivation records no derive call to re-run (`Derivation.derived_by`)"
    else:
        graph = copy.deepcopy(d.source)
        for op in graph.ops:
            if op.output.name in declared:
                op.attrs["branch"] = declared[op.output.name]
        entry, optimizer, assumptions = d.derived_by
        try:
            found = (derive_for(graph, optimizer, assumptions, *d.derived_with) if entry == "derive_for"
                     else derive(graph, assumptions, *d.derived_with, optimizer=optimizer))
        except DerivationError as error:
            found = f"the far side's derivation fails: {error}"
    d.far_derived[key] = found
    return found


def inconsistency(far: Derivation, names: list[str], flipped: list[str], axis: str, side: str) -> str | None:
    """Why the regime ``far`` (``names``: every divisor whose branch it declares, a later flip upstream moving an
    earlier one's orders; ``flipped``: those flipping into it) fails the slope checks
    `assumptions.FAR_SIDE_CONTINUATION` names along ``axis`` on ``side``; None: it passes them. An earlier flip
    flattened sits where its own regime moved it, on its branch."""
    step = SIDES[side]
    ops = {op.output.name: op for op in far.graph.ops}
    for name in names:
        op = ops[name]
        init = forward_eps(op, far.graph, lambda t: far.forward[t.name])[0].get(axis)
        if init == 0 and name in flipped:
            return (f"{name}: on its {op.attrs['branch']} branch its moment's order along {axis} is 0: flipped at its "
                    "epsilon, it stays there, so neither branch holds past the crossover")
        if init != 0 and _ends(far, name, init, step):
            return (f"{name}: on its {op.attrs['branch']} branch its moment's order along {axis} is {init}: it turns "
                    "back to its epsilon, so neither branch holds past the crossover")
        if op.attrs["branch"] != EPS_DOMINATED:
            continue
        moved = forward_eps(op, far.graph, lambda t: far.forward[t.name] if far.delta.get(t.name) is None
                            else far.delta[t.name])[0].get(axis)
        if (moved - init) * step > 0:
            return (f"{name}: its input's change outgrows its init along {axis} (moment order {moved} against {init}): "
                    "the trained moment leaves the eps-dominated branch")
    return None
