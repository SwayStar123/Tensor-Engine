"""Boundary of Core.Exclusion: strict rational forms, named generators and scoped readings."""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from . import certified, core
from .exponents import Mono, Scale, representation


@dataclass(frozen=True)
class RayLimit:
    """A derivation reading ``output`` is undetermined wherever ``growth`` is positive."""
    output: str
    growth: Scale
    reason: str


@core.verified(lambda text: core.UNKNOWN)
@lru_cache(maxsize=4096)
def exclusion(text: str):
    return core.ask(f"exclusion {text}")


def _ray(rates):
    return core._mono(Mono.from_dict(rates))


def _names(axes):
    return " ".join([str(len(axes)), *map(core._name, axes)])


def _faces(faces):
    return " ".join([str(len(faces)), *map(_names, faces)])


def covers(rates, axes):
    reply = exclusion(f"covers {_ray(rates)} {_names(axes)}")
    return reply is not core.UNKNOWN and core._truth(reply)


def mixed(rates, components, atlases=()):
    if not core.available():
        return sum(bool(rate) for rate in rates.values()) >= 2
    reply = exclusion(f"mixed {_ray(rates)} {_faces(components)} {_faces(atlases)}")
    return core._truth(reply)


def _possible(groups, rates, base):
    """No core: drop every decreasing term. Each form still needs an increasing term."""
    def increasing(m):
        return any((rates.get(a, base) > base if p > 0 else rates.get(a, base) < base) for a, p in m.powers)

    return any(all(map(increasing, g)) for g in groups)


def intersection(growth: Collection[Scale], axes: Collection[str]) -> dict[str, Fraction] | None | core.Unknown:
    """A witness on this coordinate face, None only if admitted. Unknown never supplies an atlas."""
    if not growth:
        return None
    groups = tuple(g for scale in growth for g in representation(scale))
    if not core.available():
        return core.UNKNOWN if _possible(groups, dict.fromkeys(axes, 1), 0) else None
    basis = {a: Mono.from_dict({a: 1}) for a in axes}
    generators = " ".join(f"{core._name(a)} {core._mono(m)}" for a, m in basis.items())
    reply = exclusion(f"cone {core.encode(groups)} {len(basis)} {generators}")
    found = core._ray(reply)
    return None if found is None else dict(found)


def _signs(groups, ratios):
    """Exact signs along log ratios, including cancellations; no rounded log ray."""
    def sign(m):
        terms = [(Fraction(ratios[a]), p) for a, p in m.powers if a in ratios and ratios[a] != 1]
        return f"{certified.sign_of_log(terms) if terms else 0} 1"

    return " ".join([str(len(groups)), *(" ".join([str(len(g)), *map(sign, g)]) for g in groups)])


def violations(limits: tuple[RayLimit, ...], rates: Mapping[str, Fraction | float], *, build=False) -> tuple[str, ...]:
    """The reasons excluding a ray. Without the core ignore cancellation: every required
    form need only have a term that could increase."""
    def hit(groups):
        if not core.available():
            return _possible(groups, rates, int(build))
        query = f"signs {_signs(groups, rates)}" if build else f"point {core.encode(groups)} {_ray(rates)}"
        return core._truth(exclusion(query))

    prefix = "" if core.available() else "verified core unavailable; cannot rule out joint growth: "
    return tuple(prefix + limit.reason for limit in limits if hit(representation(limit.growth)))
