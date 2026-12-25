"""The cell of a sweep: the located meetings its builds cross along an axis (`crossed`), and the held sizes at which
they cross none, so every build sits where the derived exponents hold (`sweep`). A meeting moves with the counts
that locate it (a sign read's with the rows it sums per step); moving it out of the sweep costs no wider build."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from .checks import Fired
from .crossover import Crossover
from .solve import Derivation
from .validate import DEFAULT_RATIOS, SMALL_SIZES, held_located

Sizes = Mapping[str, int]


@dataclass(frozen=True)
class Crossed:
    """What a sweep crosses along its axis: ``located`` crossovers, which other held sizes may move out of it, and
    ``unlocated`` ones, which no size places (their rows stay unread, each saying why)."""
    located: tuple[Crossover, ...]
    unlocated: tuple[Crossover, ...]

    def __str__(self) -> str:
        return "; ".join(map(str, self.located)) or "no located meeting"


@dataclass(frozen=True)
class Sweep:
    """The first held sizes of a lattice at which a sweep crosses no located meeting (`sweep`), their derivation, what
    it still crosses (`Crossed.unlocated`), and the sizes before them with the meetings each crosses."""
    sizes: Sizes
    derivation: Derivation
    crossed: Crossed
    rejected: tuple[tuple[Sizes, Crossed], ...]


@dataclass(frozen=True)
class NoSweep:
    """No sizes of the lattice put the sweep past every located meeting: each with the meetings it crosses."""
    rejected: tuple[tuple[Sizes, Crossed], ...]

    def __str__(self) -> str:
        return "; ".join(f"at {dict(sizes)}: {found}" for sizes, found in self.rejected) or "an empty lattice"


def crossed(d: Derivation, axis: str, ratios: Sequence[float] = DEFAULT_RATIOS, *, steps: Iterable[int] = (1,),
            held: Mapping[str, float] = MappingProxyType({})) -> Crossed:
    """The crossovers along ``axis`` a measurement of optimizer steps ``steps`` over ``ratios`` crosses
    (`Crossover.crossed_by` at `SMALL_SIZES`, the rows' own reading in `validate`), the other axes at ``held``
    (`validate.held_located`)."""
    found = dict.fromkeys(
        located for step in steps for cs in d.crossovers_along(axis, step=step).values()
        for located in (held_located(c, held) for c in cs)
        if located.crossed_by(min(ratios), max(ratios), SMALL_SIZES))
    return Crossed(tuple(c for c in found if c.crossover is not None),
                   tuple(c for c in found if c.crossover is None))


def crosses(found: Crossed) -> Fired:
    """Whether the sweep read in ``found`` crosses a located meeting: its builds do not all sit in one cell."""
    return bool(found.located)


def sweep(derive: Callable[[Sizes], Derivation], lattice: Iterable[Sizes], axis: str,
          ratios: Sequence[float] = DEFAULT_RATIOS, *, steps: Iterable[int] = (1,),
          held: Mapping[str, float] = MappingProxyType({})) -> Sweep | NoSweep:
    """The first sizes of ``lattice`` (the caller's order: cheapest first) whose derivation ``derive(sizes)`` puts
    every build of ``ratios`` along ``axis`` past every located meeting (`crossed`). The lattice holds what the
    derivation does not carry as an axis (an example's sequences and positions): each candidate is derived, and the
    one returned is accepted by its own derivation's crossovers, not by a prediction from another's."""
    steps, rejected = tuple(steps), []
    for sizes in lattice:
        d = derive(sizes)
        found = crossed(d, axis, ratios, steps=steps, held=held)
        if not crosses(found):
            return Sweep(dict(sizes), d, found, tuple(rejected))
        rejected.append((dict(sizes), found))
    return NoSweep(tuple(rejected))
