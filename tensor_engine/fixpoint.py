"""Exact least fixed points of monotone max-min-affine systems on exponents (the stream sweep's map, `solve`).

A system maps each variable v (an axis name) to a scale over the scaling axes and the variables: a max over groups of
the min over monomials c(r) + sum_w a_w w, every variable power a_w >= 0, read on every nonnegative ray (r, w), and at
least 0 there (a monotone self-map of the variables' range w >= 0: both checked). Its least fixed point is solved by
Bekić elimination: the least v of one equation, with the later variables as parameters, is a closed form substituted
into the rest (Bekić's lemma: the least fixed point of a monotone system is the least fixed point of each variable
taken in turn, the others held), and back-substituted at the end.

One equation v = max_g min_{m in g} (c_m + a_m v), v >= 0 (rays are nonnegative): its pre-fixed points are the
intersection over groups of the union over g's monomials of {v : c_m + a_m v <= v}: [c_m / (1 - a_m), oo) for
a_m < 1, everything for a_m = 1 with c_m <= 0 on every ray, everything or nothing by ray otherwise (undecided), and
(-oo, c_m / (1 - a_m)] for a_m > 1. The least pre-fixed point (the least fixed point, Knaster-Tarski) is
lower = max(0, max_g T_g), T_g = min_m c_m / (1 - a_m), over the groups whose monomials all have a_m < 1, provided
lower lies on every ray in each other group's set (its union of up- and down-sets contains it); a group with an
a_m = 1, c_m <= 0 monomial constrains nothing. Otherwise the system is refused (`Unsolved`): this rule does not decide
it (its least fixed point can jump between rays, e.g. a slope-1 piece whose constant changes sign). Inside `bounded`
an undecided group with a threshold raises lower to it instead: lower then lies in its set on every ray, a pre-fixed
point above the least one (a sound upper bound, over-read on the rays where the group would constrain nothing)."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction

from .errors import DerivationError
from .exponents import ONE, Mono, Scale, _groups, message, mono_max, mono_min


class Unsolved(DerivationError):
    """A system outside the class whose least fixed point this module solves exactly, with the reason."""


_BOUNDED: ContextVar[list | None] = ContextVar("bounded", default=None)


@contextmanager
def bounded():
    """Inside the block `least_fixed_point` returns a pre-fixed point above the least one where the threshold rule does
    not decide it (the module docstring): an upper bound, for a reader that needs no more. Yields the list of the
    groups so bounded (empty: every solve was exact)."""
    token = _BOUNDED.set([])
    try:
        yield _BOUNDED.get()
    finally:
        _BOUNDED.reset(token)


def bounds() -> list[str] | None:
    """The open `bounded` block's list (a reader records there each result it reads at an upper bound), or None."""
    return _BOUNDED.get()


def least_fixed_point(system: dict[str, Scale]) -> dict[str, Scale]:
    """The least fixed point of ``system`` (variable -> its scale), each value free of the variables. Raises `Unsolved`
    where an equation is not monotone, can be negative (no floor: not a self-map of w >= 0), or its least solution is
    not decided on every ray. Inside `bounded`, a pre-fixed point of the system above the least one: each variable's
    bound is a pre-fixed point in it for every value of the later ones, so the back-substituted values are one."""
    check_monotone(system)
    solved, remaining = [], dict(system)
    for v in system:
        closed = _least(v, remaining.pop(v))
        remaining = {w: substituted(scale, {v: closed}) for w, scale in remaining.items()}
        solved.append((v, closed))
    values: dict[str, Scale] = {}
    for v, closed in reversed(solved):
        values[v] = substituted(closed, values)
    return {v: values[v] for v in system}


def check_monotone(system: dict[str, Scale]) -> None:
    """Raise `Unsolved` unless ``system`` is a monotone self-map of the variables' range w >= 0."""
    for v, scale in system.items():
        for m in _monomials(scale):
            if any(m.get(w) < 0 for w in system):
                with message():
                    raise Unsolved(f"{v}'s map is not monotone: its piece {m} decreases in a variable")
        if not ONE.le(scale):
            with message():
                raise Unsolved(f"{v}'s map {scale} is negative on some ray: no floor at 0, not a self-map of v >= 0")


def _monomials(scale: Scale) -> list[Mono]:
    return [m for g in _groups(scale) for m in g]


def _split(m: Mono, v: str) -> tuple[Fraction, Mono]:
    """(the power of ``v`` in ``m``, the rest of ``m``)."""
    a = m.get(v)
    return a, m - Mono.of(**{v: a}) if a else m


def _least(v: str, scale: Scale) -> Scale:
    """The least v with scale(v) <= v, the other variables as parameters (the module docstring's rule)."""
    decided, undecided = [ONE], []     # ONE: v >= 0, the variables' range (the map's floor keeps it there)
    for group in _groups(scale):
        ups, downs, kinds = [], [], set()
        for m in group:
            a, c = _split(m, v)
            if a < 1:
                ups.append(c / (1 - a))
            elif a == 1 and c.le(ONE):
                break                                   # every v: the group constrains nothing
            elif a == 1:
                kinds.add("a slope-1 piece of undecided sign")
            else:
                kinds.add("an expansive piece")
                downs.append(c / (1 - a))
        else:
            if kinds:
                undecided.append((group, mono_min(ups), mono_max(downs), kinds))
            else:
                decided.append(mono_min(ups))
    lower = mono_max(decided)
    raised = _BOUNDED.get()

    def outside(group, threshold, down) -> bool:
        """Whether lower can leave the group's set: at or above its threshold, or at or below a down-set's bound."""
        gaps = ([] if threshold is None else [threshold - lower]) + ([] if down is None else [lower - down])
        return not gaps or not mono_min(gaps).le(ONE)
    while failing := [u for u in undecided if outside(*u[:3])]:
        group, threshold, _, kinds = failing[0]
        with message():
            what = f"its group min({', '.join(map(str, group))}) holds {' and '.join(sorted(kinds))}"
            if raised is None or threshold is None:
                raise Unsolved(f"{v}'s least solution is not decided by the threshold rule: {what}, and the decided "
                               f"groups' max {lower} is not in its set on every ray")
            raised.append(f"{v}: {what}; read at its threshold {threshold}")
        lower = mono_max([lower, threshold])
    return lower


def substituted(scale: Scale, values: dict[str, Scale]) -> Scale:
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
