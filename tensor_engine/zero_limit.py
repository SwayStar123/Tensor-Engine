"""Scales in the zero-init limit: each zero-init parameter's axis zeta grows faster than every other
(`onset.init_reading`)."""
from collections.abc import Collection

from .errors import NoLimit
from .exponents import Mono, Scale, is_envelope, normal


def vanishing(v: Scale, zetas: Collection[str]) -> tuple[Scale | None, Scale]:
    """(``v``'s limit as every axis in ``zetas`` grows faster than every other, None where it vanishes; ``v`` with those
    axes at rate 0). A max of mins: a min group vanishes with any monomial falling in some zeta and loses its monomials
    rising in one; a group of rising monomials alone, or a monomial falling in one zeta and rising in another, has no
    limit (refused)."""
    groups, terms = [], v.groups if is_envelope(v) else ((v,),)
    for g in terms:
        signs = [{z: m.get(z) for z in zetas if m.get(z)} for m in g]
        if any(min(e.values()) < 0 < max(e.values()) for e in signs if e):
            raise NoLimit(f"zero limit: {v} divides one parameter still zero by another: no limit")
        if any(e and min(e.values()) < 0 for e in signs):
            continue
        kept = [m for m, e in zip(g, signs) if not e]
        if not kept:
            raise NoLimit(f"zero limit: {v} grows as a parameter still zero vanishes (it divides by it): no limit")
        groups.append(kept)
    return (normal(groups) if groups else None), at_rate_zero(v, zetas)


def at_rate_zero(v: Scale, zetas: Collection[str]) -> Scale:
    """``v`` with the axes in ``zetas`` at rate 0."""
    return normal([[Mono.from_dict({a: q for a, q in m.powers if a not in zetas}) for m in g]
                   for g in (v.groups if is_envelope(v) else ((v,),))])


def in_limit(v: Scale | None, zetas: Collection[str]) -> Scale | None:
    """``v``'s limit as every axis in ``zetas`` grows faster than every other (`vanishing`), None where it vanishes (or
    ``v`` is None, or ``zetas`` is empty: ``v`` itself); raises `NoLimit` where it has none."""
    return v if v is None or not zetas else vanishing(v, zetas)[0]
