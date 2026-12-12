"""Boundary of Core.Exclusion: strict rational forms, named generators and scoped readings."""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from fractions import Fraction

from . import certified, core
from .exponents import Mono, Scale, representation


@dataclass(frozen=True)
class RayLimit:
    """A derivation reading ``output`` is undetermined wherever ``growth`` is positive."""
    output: str
    growth: Scale
    reason: str


@dataclass(frozen=True)
class Verdict:
    """Only a decided exclusion can waive a check. Only admission can authorize a reading."""
    excluded: bool | core.Unknown
    limits: tuple[RayLimit, ...]

    def __bool__(self):
        raise TypeError("choose whether the check requires admission or exclusion")

    def explain(self) -> str:
        prefix = "verified core unavailable; cannot rule out: " if self.excluded is core.UNKNOWN else ""
        return prefix + "; ".join(limit.reason for limit in self.limits)


def _ray(rates) -> str:
    return core._mono(Mono.from_dict(rates))


def _names(axes) -> str:
    return " ".join([str(len(axes)), *map(core._name, axes)])


def _faces(faces) -> str:
    return " ".join([str(len(faces)), *map(_names, faces)])


def covers(rates, axes) -> bool:
    reply = core.exclusion(f"covers {_ray(rates)} {_names(axes)}")
    return reply is not core.UNKNOWN and core._truth(reply)


def mixed(rates, components, atlases=()) -> bool:
    if not core.available():
        return sum(bool(rate) for rate in rates.values()) >= 2
    reply = core.exclusion(f"mixed {_ray(rates)} {_faces(components)} {_faces(atlases)}")
    return core._truth(reply)


def _possible(groups, rates, base) -> bool:
    """No core: drop every decreasing term. Each form still needs an increasing term."""
    def increasing(m) -> bool:
        return any((rates.get(a, base) > base if p > 0 else rates.get(a, base) < base) for a, p in m.powers)

    # Opposite rows cannot both be positive, even if each has an increasing term.
    return any(all(increasing(m) and -m not in g for m in g) for g in groups)


def intersection(growth: Collection[Scale], axes: Collection[str]) -> dict[str, Fraction] | None | core.Unknown:
    """A witness on this coordinate face, None only if admitted. Unknown never supplies an atlas."""
    if not growth:
        return None
    groups = tuple(g for scale in growth for g in representation(scale))
    if not core.available():
        return core.UNKNOWN if _possible(groups, dict.fromkeys(axes, 1), 0) else None
    basis = {a: Mono.from_dict({a: 1}) for a in axes}
    generators = " ".join(f"{core._name(a)} {core._mono(m)}" for a, m in basis.items())
    reply = core.exclusion(f"cone {core.encode(groups)} {len(basis)} {generators}")
    found = core._ray(reply)
    return None if found is None else dict(found)


def _signs(groups, ratios) -> str:
    """Exact signs along log ratios, including cancellations; no rounded log ray."""
    def sign(m) -> str:
        terms = [(Fraction(ratios[a]), p) for a, p in m.powers if a in ratios and ratios[a] != 1]
        return f"{certified.sign_of_log(terms) if terms else 0} 1"

    return " ".join([str(len(groups)), *(" ".join([str(len(g)), *map(sign, g)]) for g in groups)])


def violations(limits: tuple[RayLimit, ...], rates: Mapping[str, Fraction | float], *, build=False) -> Verdict:
    """Without the core, potential hits are unknown, never evidence of exclusion."""
    if not core.available():
        possible = tuple(limit for limit in limits if _possible(representation(limit.growth), rates, int(build)))
        return Verdict(core.UNKNOWN if possible else False, possible)

    def hit(groups) -> bool:
        query = f"signs {_signs(groups, rates)}" if build else f"point {core.encode(groups)} {_ray(rates)}"
        return core._truth(core.exclusion(query))

    found = tuple(limit for limit in limits if hit(representation(limit.growth)))
    return Verdict(bool(found), found)
