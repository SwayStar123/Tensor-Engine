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
a_m = 1, c_m <= 0 monomial constrains nothing.

Otherwise (`_by_cells`) it is decided ray by ray: the least candidate k in K = {0} u {c_m / (1 - a_m) : a_m < 1}
in every group's set, or none (+oo). Membership and order are signs of linear forms in the ray, so on each cell of
their arrangement on the simplex of rays (a sign pattern, open or a face, found by exact LP feasibility) it is one
candidate or +oo. Finitely many cells and checks: exact, terminating, no cap (the cells grow as forms^dimension). It
is a scale iff finite and continuous, continuous iff the candidates agree on every face C' of a cell C (C's signs or
0); then it is Ovchinnikov's max over cells C of the min of the candidates >= f_C on C, checked on every cell. Else
it is derived, `Diverges` (+oo on a cell) or `Jumps` (a face where they differ), when the rays are the only
parameters. With other variables as parameters only +oo at their least value 0 is decided (the map rises with them:
`Diverges`); the rest waits for the other variables' elimination (Bekić's lemma holds in any order), and is
`Unsolved` where every remaining equation waits."""
from __future__ import annotations

from fractions import Fraction

from ._parametric_affine import _memoised_feasibility, _strict_feasible
from .errors import DerivationError
from .exponents import ONE, Mono, Scale, _groups, message, mono_max, mono_min, ray_label
from .lp import Polyhedron, rational_point


class Unsolved(DerivationError):
    """A system outside the class whose least fixed point this module solves exactly, with the reason."""


class _Parametric(Unsolved):
    """An equation whose least solution is +oo or jumps on a cell of its parameters' values: another variable's
    elimination first can decide it."""


class Diverges(DerivationError):
    """Derived: the system has no finite fixed point on the rays of a cell (``ray`` one of them): no pre-fixed point of
    a variable's equation there."""

    def __init__(self, why: str, ray: dict[str, Fraction]):
        super().__init__(why)
        self.ray = ray


class Jumps(DerivationError):
    """Derived: the least fixed point is finite on every ray but not continuous, so no scale is it: a variable's least
    solution is ``values[0]`` on a cell (``rays[0]`` one of its rays), ``values[1]`` on a face of it (``rays[1]``)."""

    def __init__(self, why: str, rays: tuple[dict, dict], values: tuple[Mono, Mono]):
        super().__init__(why)
        self.rays, self.values = rays, values


def least_fixed_point(system: dict[str, Scale]) -> dict[str, Scale]:
    """The least fixed point of ``system`` (variable -> its scale), each value free of the variables. Raises `Diverges`
    or `Jumps` where derived; `Unsolved` where an equation is not monotone, can be negative (no floor: not a self-map of
    w >= 0), or waits on parameters every other equation waits on too; `ScaleTooComplex` past the monomial cap."""
    variables = frozenset(system)
    for v, scale in system.items():
        for m in _monomials(scale):
            if any(m.get(w) < 0 for w in variables):
                with message():
                    raise Unsolved(f"{v}'s map is not monotone: its piece {m} decreases in a variable")
        if not ONE.le(scale):
            with message():
                raise Unsolved(f"{v}'s map {scale} is negative on some ray: no floor at 0, not a self-map of v >= 0")
    solved, remaining = [], dict(system)
    while remaining:
        undecided = []      # equations undecided only for their parameters: eliminated after the others (Bekić holds
        for v in remaining:     # in any order)
            try:
                closed = _least(v, remaining[v], frozenset(remaining), [w for w, _ in solved])
                break
            except _Parametric as error:
                undecided.append(error)
        else:
            raise Unsolved(str(undecided[0]))
        del remaining[v]
        remaining = {w: substituted(scale, {v: closed}) for w, scale in remaining.items()}
        solved.append((v, closed))
    values: dict[str, Scale] = {}
    for v, closed in reversed(solved):
        values[v] = substituted(closed, values)
    return {v: values[v] for v in system}


def _monomials(scale: Scale) -> list[Mono]:
    return [m for g in _groups(scale) for m in g]


def _split(m: Mono, v: str) -> tuple[Fraction, Mono]:
    """(the power of ``v`` in ``m``, the rest of ``m``)."""
    a = m.get(v)
    return a, m - Mono.of(**{v: a}) if a else m


def _least(v: str, scale: Scale, variables: frozenset[str], eliminated: list[str]) -> Scale:
    """The least v with scale(v) <= v, the other ``variables`` as parameters (the module docstring's rule)."""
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
    for group, threshold, down, kinds in undecided:
        # lower is in the group's set on every ray: at or above its threshold, or at or below a down-set's bound
        gaps = ([] if threshold is None else [threshold - lower]) + ([] if down is None else [lower - down])
        if not gaps or not mono_min(gaps).le(ONE):
            return _by_cells(v, scale, variables, eliminated)
    return lower


def _by_cells(v: str, scale: Scale, variables: frozenset[str], eliminated: list[str]) -> Scale:
    """The least v with scale(v) <= v decided cell by cell (the module docstring's second rule); ``eliminated``: the
    variables whose closed forms ``scale`` holds (the cycle passes through them)."""
    after = f" (after substituting {', '.join(eliminated)})" if eliminated else ""
    groups = [[_split(m, v) for m in g] for g in _groups(scale)]
    candidates = list(dict.fromkeys([ONE] + [c / (1 - a) for g in groups for a, c in g if a < 1]))
    forms = list(candidates) + [k - k2 for i, k in enumerate(candidates) for k2 in candidates[i + 1:]]
    forms += [c if a == 1 else k - c / (1 - a) for k in candidates for g in groups for a, c in g]
    axes = sorted(set().union(*(f.axes for f in forms)))
    cells = _Cells(axes, forms)
    values = [_least_candidate(cells, sign, candidates, groups) for sign in cells.signs]
    parameters = sorted(w for w in variables - {v} if w in axes)
    if parameters and (None in values or cells.jump(values)):
        # the map rises with the parameters, so a variable with no pre-fixed point at their least value 0 has none
        least = mono_max(mono_min(m - Mono.from_dict({w: m.get(w) for w in parameters}) for m in g)
                         for g in _groups(scale))
        if None in values:
            try:
                _by_cells(v, least, frozenset({v}), eliminated + [f"0 for {', '.join(parameters)}"])
            except Jumps:       # a jump at 0 says nothing of the parameters' values: undecided below
                pass
        with message():
            raise _Parametric(f"{v}'s least solution, with {', '.join(parameters)} as parameters, is +oo or jumps on a "
                           f"cell of their values and the rays: the equation alone does not decide it")
    if None in values:
        cell = values.index(None)
        empty = [g for g in _groups(scale) if not any(_holds(cells, cells.signs[cell], k, _split(m, v)) for k in
                                                       candidates for m in g)]
        with message():
            sets = (f"the set of its group(s) {', '.join(_min(g) for g in empty)}" if empty else
                    "every group's set (the groups' sets do not meet)")
            raise Diverges(f"{v} = {scale}{after} has no finite least solution: on rays such as "
                           f"{ray_label(cells.ray(cell))} no value of {v} >= 0 is in {sets}", cells.ray(cell))
    if (jump := cells.jump(values)) is not None:
        cell, face = jump
        rays = cells.ray(cell), cells.ray(face)
        with message():
            raise Jumps(f"{v} = {scale}{after} has a least solution that jumps: {values[cell]} on rays such as "
                        f"{ray_label(rays[0])} but {values[face]} on the face through {ray_label(rays[1])}", rays,
                        (values[cell], values[face]))
    # Ovchinnikov: a continuous piecewise-linear map is the max over its cells of the min of the pieces above it there
    solution = mono_max(mono_min(f for f in dict.fromkeys(values) if cells.sign(sign, f - value) >= 0)
                        for sign, value in zip(cells.signs, values))
    for sign, value in zip(cells.signs, values):
        if cells.sign(sign, cells.at(sign, solution) - value):
            with message():
                raise RuntimeError(f"Ovchinnikov's envelope {solution} of {v}'s cells is not {value} on a cell")
    return solution


def _min(group) -> str:
    return f"min({', '.join(map(str, group))})"


def _holds(cells: "_Cells", sign: tuple[int, ...], k: Mono, piece: tuple[Fraction, Mono]) -> bool:
    """Whether v = k >= 0 is in the pre-fixed set of the piece (a, c), c + a v <= v, on the cell ``sign``."""
    a, c = piece
    if cells.sign(sign, k) < 0:
        return False
    if a == 1:
        return cells.sign(sign, c) <= 0
    return cells.sign(sign, k - c / (1 - a)) * (1 if a < 1 else -1) >= 0


def _least_candidate(cells: "_Cells", sign: tuple[int, ...], candidates: list[Mono], groups) -> Mono | None:
    """The least candidate at least 0 in every group's set on the cell ``sign``, or None (+oo)."""
    found = [k for k in candidates if cells.sign(sign, k) >= 0 and all(any(_holds(cells, sign, k, p) for p in g)
                                                                         for g in groups)]
    return next((k for k in found if all(cells.sign(sign, k - o) <= 0 for o in found)), None)


class _Cells:
    """The cells of the arrangement of ``forms`` (monomials read as linear forms in the rays over ``axes``) on the
    simplex of nonnegative rays: each a sign per form, nonempty by an exact LP feasibility check."""

    def __init__(self, axes: list[str], forms: list[Mono]):
        self.axes = axes
        self.keys: dict[tuple[Fraction, ...], int] = {}
        for f in forms:
            key, _ = self._key(f)
            if key is not None:
                self.keys.setdefault(key, len(self.keys))
        simplex = [(tuple(-Fraction(i == j) for j in range(len(axes))), Fraction(0), False) for i in range(len(axes))]
        simplex += [(tuple(Fraction(1) for _ in axes), Fraction(1), False),
                    (tuple(Fraction(-1) for _ in axes), Fraction(-1), False)]
        self.signs: list[tuple[int, ...]] = []
        self._rows_of: dict[tuple[int, ...], list] = {}       # each cell's rows
        with _memoised_feasibility():
            self._split(list(self.keys), simplex, ())

    def _key(self, f: Mono) -> tuple[tuple[Fraction, ...] | None, int]:
        """(``f``'s direction scaled to a first nonzero entry of 1, the sign of that entry); (None, 0) for zero."""
        vector = tuple(f.get(a) for a in self.axes)
        lead = next((x for x in vector if x), None)
        if lead is None:
            return None, 0
        return tuple(x / abs(lead) * (1 if lead > 0 else -1) for x in vector), 1 if lead > 0 else -1

    @staticmethod
    def _rows(key: tuple[Fraction, ...], sign: int) -> list:
        """``key`` . r has ``sign`` (as `_strict_feasible` rows: form . r <= bound, strict or not)."""
        negated = tuple(-x for x in key)
        if sign == 0:
            return [(key, Fraction(0), False), (negated, Fraction(0), False)]
        return [(key if sign < 0 else negated, Fraction(0), True)]

    def _split(self, keys: list, rows: list, sign: tuple[int, ...]) -> None:
        if len(sign) == len(keys):
            self.signs.append(sign)
            self._rows_of[sign] = rows
            return
        for s in (-1, 0, 1):
            more = rows + self._rows(keys[len(sign)], s)
            if _strict_feasible(more):
                self._split(keys, more, sign + (s,))

    def sign(self, sign: tuple[int, ...], f: Mono) -> int:
        """The sign of ``f`` on the cell ``sign`` (its key is one of the arrangement's)."""
        key, lead = self._key(f)
        return 0 if key is None else lead * sign[self.keys[key]]

    def at(self, sign: tuple[int, ...], x: Scale) -> Mono:
        """``x`` (an envelope of the arrangement's candidates) on the cell: the monomial it is there."""
        mins = [next(m for m in g if all(self.sign(sign, m - o) <= 0 for o in g)) for g in _groups(x)]
        return next(m for m in mins if all(self.sign(sign, m - o) >= 0 for o in mins))

    def jump(self, values: list) -> tuple[int, int] | None:
        """(a cell, a face of it) on which the cells' ``values`` (finite) differ, or None: continuity."""
        for i, outer in enumerate(self.signs):
            for j, face in enumerate(self.signs):
                if (i != j and values[i] != values[j] and all(f in (o, 0) for o, f in zip(outer, face))
                        and self.sign(face, values[i] - values[j])):
                    return i, j
        return None

    def ray(self, cell: int) -> dict[str, Fraction]:
        """A ray of the cell (exact: an LP vertex, rationalised and checked)."""
        rows = self._rows_of[self.signs[cell]]
        n = len(self.axes)
        polyhedron = Polyhedron([({i: c for i, c in enumerate(form) if c} | ({n: Fraction(1)} if strict else {}),
                                  bound) for form, bound, strict in rows] + [({n: Fraction(1)}, Fraction(1))], n + 1)
        result = polyhedron.maximize({n: 1.0})
        point = rational_point(polyhedron.rows, {}, result.x)
        return dict(zip(self.axes, point[:n]))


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
