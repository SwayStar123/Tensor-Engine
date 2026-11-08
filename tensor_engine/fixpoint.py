"""Exact least fixed points of monotone max-min-affine systems on exponents (the stream sweep's map, `solve`).

A system maps each variable v (an axis name) to a scale over the scaling axes and the variables: a max over groups of
the min over monomials c(r) + sum_w a_w w, every variable power a_w >= 0, read on every nonnegative ray (r, w). Its
least fixed point is solved by Bekić elimination: the least v of one equation, with the later variables as parameters,
is a closed form substituted into the rest (Bekić's lemma: the least fixed point of a monotone system is the least
fixed point of each variable taken in turn, the others held), and back-substituted at the end.

One equation v = max_g min_{m in g} (c_m + a_m v), v >= 0 (rays are nonnegative): its pre-fixed points are the
intersection over groups of the union over g's monomials of {v : c_m + a_m v <= v}: [c_m / (1 - a_m), oo) for
a_m < 1, everything (a_m = 1, c_m <= 0 on every ray), nothing or everything by ray (a_m = 1 otherwise: undecided), or
(-oo, c_m / (1 - a_m)] (a_m > 1). So the least pre-fixed point (the least fixed point, Knaster-Tarski) is
max(0, max_g T_g), T_g = min_m c_m / (1 - a_m) over groups whose monomials all have a_m < 1; a group with an a_m = 1,
c_m <= 0 monomial constrains nothing; any other group's set contains [T_g, oo) (T_g over its a_m < 1 monomials) and
is dropped where an expansive monomial's down-set reaches T_g (the union is everything) or T_g is at most that max (it
cuts nothing above it); else the system is refused (`Unsolved`): its least fixed point can jump between rays (a
slope-1 piece whose constant changes sign), so no scale is it."""
from __future__ import annotations

from fractions import Fraction

from .errors import DerivationError
from .exponents import ONE, Mono, Scale, _groups, message, mono_max, mono_min


class Unsolved(DerivationError):
    """A system outside the class whose least fixed point this module solves exactly, with the reason."""


def least_fixed_point(system: dict[str, Scale]) -> dict[str, Scale]:
    """The least fixed point of ``system`` (variable -> its scale), each value free of the variables. Raises `Unsolved`
    where an equation is not monotone or its least solution is not decided on every ray."""
    variables = frozenset(system)
    for v, scale in system.items():
        for m in _monomials(scale):
            if any(m.get(w) < 0 for w in variables):
                with message():
                    raise Unsolved(f"{v}'s map is not monotone: its piece {m} decreases in a variable")
    solved, remaining = [], dict(system)
    for v in system:
        closed = _least(v, remaining.pop(v))
        remaining = {w: _substituted(scale, {v: closed}) for w, scale in remaining.items()}
        solved.append((v, closed))
    values: dict[str, Scale] = {}
    for v, closed in reversed(solved):
        values[v] = _substituted(closed, values)
    return {v: values[v] for v in system}


def _monomials(scale: Scale) -> list[Mono]:
    return [m for g in _groups(scale) for m in g]


def _split(m: Mono, v: str) -> tuple[Fraction, Mono]:
    """(the power of ``v`` in ``m``, the rest of ``m``)."""
    a = m.get(v)
    return a, m - Mono.of(**{v: a}) if a else m


def _least(v: str, scale: Scale) -> Scale:
    """The least v with scale(v) <= v, the other variables as parameters (the module docstring's rule)."""
    decided, undecided = [ONE], []     # ONE: v >= 0, the variables' range (rays are nonnegative)
    for group in _groups(scale):
        ups, downs, open_ = [], [], False
        for m in group:
            a, c = _split(m, v)
            if a < 1:
                ups.append(c / (1 - a))
            elif a == 1 and c.le(ONE):
                break                                   # every v: the group constrains nothing
            elif a == 1:
                open_ = True                            # everything or nothing, by ray or parameters
            else:
                downs.append(c / (1 - a))
        else:
            threshold = mono_min(ups)
            if not open_ and not downs:
                decided.append(threshold)
            elif threshold is None or not any(threshold.le(u) for u in downs):
                undecided.append((group, threshold))
    lower = mono_max(decided)
    for group, threshold in undecided:
        if threshold is None or not threshold.le(lower):
            with message():
                raise Unsolved(f"{v}'s least solution is not decided on every ray: its group min({', '.join(map(str, group))}) "
                               f"holds a slope-1 piece of undecided sign or an expansive piece (slope > 1) and "
                               f"its threshold {threshold} does not stay at or below {lower}")
    return lower


def _substituted(scale: Scale, values: dict[str, Scale]) -> Scale:
    """``scale`` with each variable of ``values`` replaced by its value (powers >= 0: monotone in each)."""
    def piece(m: Mono) -> Scale:
        powers = {v: m.get(v) for v in values if m.get(v)}
        out: Scale = m - Mono.from_dict(powers)
        for v, a in powers.items():
            out = out + values[v] * a
        return out
    if not any(m.get(v) for m in _monomials(scale) for v in values):
        return scale
    return mono_max(mono_min(piece(m) for m in g) for g in _groups(scale))
