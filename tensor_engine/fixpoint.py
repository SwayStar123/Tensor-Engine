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

Otherwise (`_by_cells`) it is decided ray by ray: the least candidate k in K = {0} u {c_m / (1 - a_m) : a_m < 1} in
every group's set, or none (+oo). Membership and order are signs of linear forms in the ray, so on each cell of their
arrangement on the simplex of rays (a sign pattern, open or a face, found by exact LP feasibility in integer pivots,
`_Margin`) it is one candidate or +oo. Finitely many cells and checks: exact, terminating, no cap (the cells grow as
forms^dimension). It is a scale iff finite and continuous, continuous iff the candidates agree on every face C' of a
cell C (C's signs or 0); then it is Ovchinnikov's max over cells C of the min of the candidates >= f_C on C, checked on
every cell. Else it is derived, `Diverges` (+oo on a cell) or `Jumps` (a face where they differ), when the rays are the
only parameters. With other variables as parameters only +oo at their least value 0 is decided (the map rises with them:
`Diverges`); the rest waits for the other variables' elimination (Bekić's lemma holds in any order). With no +oo cell
any jump makes it wait: one met on the simplex's edges (exact points, no LP) decides that before any cell is found,
identically wherever the cell search returns, and exactly in some cases it refuses (its LP work budget spent).

Where every remaining equation waits (`_enforced`), enforcement iteration decides them together, ray by ray. A
group of v's equation with a piece of slope a >= 1 in v waits: that piece's excess over v, c + (a - 1) v + (the
other variables' terms), rises with every variable, so where it exceeds v at a state it does at every state above.
Read the system with the waiting groups of a set N enforced (those pieces removed) and the other waiting groups
dropped, and let u be the least fixed point of that reading. While every group of N is violated by its slope >= 1
pieces at the least fixed point w*, w* is a pre-fixed point of the reading, so u <= w*; a dropped group violated
at u is then violated at w* by those pieces, and joins N; with none violated u is a pre-fixed point of the system,
so u = w*. From N empty that is one reading and at most one more per waiting group; a reading with no finite u on
the ray has w* = +oo there (`Diverges`).

Inside `bounded` a jump, or the first equation where every one waits and `_enforced` decides nothing, raises lower
to each undecided group's threshold instead: lower then lies in its set on every ray, a pre-fixed point above the
least one (a sound upper bound, over-read on the rays where the group would constrain nothing). A divergence after
substituting a bound is the bound's, not the system's: `Unsolved`."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from math import lcm

from . import exponents, rule_memo
from ._parametric_affine import _charge_work, mutable_lp_state_active
from .checks import Fired
from .claims import FIXPOINT_BEKIC, FIXPOINT_LEAST_CANDIDATE
from .errors import DerivationError, ScaleTooComplex
from .exponents import (_POWERS, ONE, Mono, NotUniform, Scale, _groups, exact_key, message, mono_max, mono_min,
                        ray_label)


class Unsolved(DerivationError):
    """A system outside the class whose least fixed point this module solves exactly, with the reason."""


_BOUNDED: ContextVar[list | None] = ContextVar("bounded", default=None)


@contextmanager
def bounded():
    """Inside the block `least_fixed_point` returns a pre-fixed point above the least one where the cells do not decide
    it (the module docstring): an upper bound, for a reader that needs no more. Yields the list of the groups so
    bounded (empty: every solve was exact)."""
    token = _BOUNDED.set([])
    try:
        yield _BOUNDED.get()
    finally:
        _BOUNDED.reset(token)


def bounds() -> list[str] | None:
    """The open `bounded` block's list (a reader records there each result it reads at an upper bound), or None."""
    return _BOUNDED.get()


class _Parametric(Unsolved):
    """An equation whose least solution is +oo or jumps on a cell of its parameters' values: another variable's
    elimination first can decide it."""


class Diverges(DerivationError):
    """Derived: the system has no finite fixed point on ``ray`` (`_by_cells`: on its cell's rays, no pre-fixed point
    of a variable's equation there)."""

    def __init__(self, why: str, ray: dict[str, Fraction]):
        super().__init__(why)
        self.ray = ray


class Jumps(DerivationError):
    """Derived: a variable's least solution, the variables eliminated before it exact, is finite on every ray but not
    continuous, so no scale is it (the later equations' finiteness unchecked): ``values[0]`` on a cell (``rays[0]``
    one of its rays), ``values[1]`` on a face of it (``rays[1]``)."""

    def __init__(self, why: str, rays: tuple[dict, dict], values: tuple[Mono, Mono]):
        super().__init__(why)
        self.rays, self.values = rays, values


_SOLVES: ContextVar[rule_memo.OnceMemo | None] = ContextVar("stream_fixed_points", default=None)


@contextmanager
def memoized():
    """Reuse exact stream solves within the block (a damping evaluation, a reading) and tally memo calls and hits."""
    memo = rule_memo.OnceMemo()
    token = _SOLVES.set(memo)
    try:
        yield memo
    finally:
        memo.entries.clear()
        _SOLVES.reset(token)


def _memo_key(system, floor):
    """Key the scale context and `_BOUNDED` mode. `_SOLVES` only selects the memo."""
    try:
        if not all(exponents.is_mono(x) or exponents.is_envelope(x) for x in system.values()) or not all(
                exponents.is_mono(x) for x in floor.values()):
            return None
    except NotUniform:      # a free axis: its slices' forms can differ
        return None
    settings = bounds() is not None, exponents.scale_context_key()
    key = settings, tuple((axis, exact_key(scale)) for axis, scale in system.items()), tuple(floor.items())
    try:
        hash(key)
    except (TypeError, NotUniform):
        return None
    return key


@dataclass(frozen=True)
class _Refusal:
    kind: type[Exception]
    args: tuple
    witnesses: dict

    @classmethod
    def capture(cls, error):
        witnesses = {name: value for name, value in vars(error).items() if name in ("ray", "rays", "values")}
        return cls(type(error), error.args, witnesses)

    def raised(self):
        args, witnesses = deepcopy((self.args, self.witnesses))
        return self.kind(*args, **witnesses)


def _stream_solve(system: dict[str, Scale], floor: dict) -> dict[str, Scale]:
    """Solve the certified system; replay raw bound notes for the caller to name at its stream paths."""
    memo = _SOLVES.get()
    # With replay enabled, least_fixed_point reads only keyed inputs and spends search steps.
    if memo is None or mutable_lp_state_active():
        return least_fixed_point(system)
    key = _memo_key(system, floor)
    if key is None:
        return least_fixed_point(system)
    raised = bounds()
    mark = 0 if raised is None else len(raised)

    def compute():
        try:
            value = least_fixed_point(system)
        except (Unsolved, Diverges, Jumps, NotUniform, ScaleTooComplex) as error:
            value = _Refusal.capture(error)
        return value, () if raised is None else tuple(raised[mark:])

    value, notes = memo.call(key, None, compute, remaining_steps=exponents.search_steps_remaining())
    if raised is not None:
        raised[mark:] = notes
    if isinstance(value, _Refusal):
        raise value.raised()
    return dict(value)


def least_fixed_point(system: dict[str, Scale]) -> dict[str, Scale]:
    """The least fixed point of ``system`` (variable -> its scale), each value free of the variables. Raises `Diverges`
    or `Jumps` where derived; `Unsolved` where an equation is not monotone, can be negative (no floor: not a self-map of
    w >= 0), or the equations wait on each other and `_enforced` refuses them; `ScaleTooComplex` past the monomial cap.
    Inside `bounded`, a pre-fixed point of the system above the least one where a jump or a wait is bounded: each
    variable's bound is a pre-fixed point in it for every value of the later ones, so the back-substituted values are
    one, and a divergence after a bound is refused (it may be the bound's); a refused solve leaves no bound recorded."""
    check_monotone(system)
    raised = bounds()
    bound_start = len(raised or ())
    try:
        return _eliminated(system, raised, bound_start)
    except Exception:
        if raised is not None:
            del raised[bound_start:]
        raise


def _eliminated(system: dict[str, Scale], raised: list | None, bound_start: int) -> dict[str, Scale]:
    """`least_fixed_point`'s elimination, the bounds it records appended to ``raised`` past ``bound_start``."""
    solved, remaining = [], dict(system)
    while remaining:
        variables, eliminated = frozenset(remaining), [w for w, _ in solved]
        try:
            for v in remaining:     # Bekić permits eliminating parameter-dependent equations later
                try:
                    closed = {v: _least(v, remaining[v], variables, eliminated)}
                    break
                except _Parametric:
                    continue
            else:       # each equation waits on the others
                try:
                    with _exactly():
                        closed = _enforced(remaining, eliminated)
                except (Unsolved, Jumps):
                    if raised is None:
                        raise
                    v = next(iter(remaining))       # inside `bounded` the first equation is bounded instead
                    closed = {v: _least(v, remaining[v], variables, eliminated, wait=False)}
        except Diverges as error:      # after a bound, a divergence of the bounded substitution, not of the system
            if raised is not None and len(raised) > bound_start:
                raise Unsolved(f"after a bounded substitution (the last: {raised[-1]}): {error}") from None
            raise
        if "variable_elimination" in FIXPOINT_BEKIC.facts:      # Bekić's lemma, Lean `fixpoint_bekic`
            remaining = {w: substituted(scale, closed) for w, scale in remaining.items() if w not in closed}
        else:
            raise Unsolved("variable elimination rests on `claims.FIXPOINT_BEKIC`")
        solved += closed.items()
    values: dict[str, Scale] = {}
    for v, closed in reversed(solved):
        values[v] = substituted(closed, values)
    return {v: values[v] for v in system}


@contextmanager
def _exactly():
    """Inside the block every solve is exact, whatever `bounded` block is open."""
    token = _BOUNDED.set(None)
    try:
        yield
    finally:
        _BOUNDED.reset(token)


def _enforced(system: dict[str, Scale], eliminated: list[str]) -> dict[str, Scale]:
    """The least fixed point of a system each equation of which waits on the others (the rays its only parameters),
    by enforcement iteration (the module docstring), exact: one reading, then one per round that enforces a group,
    each solved by `least_fixed_point` on fewer waiting variables (its first equation is decided). The rounds run on
    a ray of each cell of the arrangement of the forms their comparisons read, refined until it holds them all; the
    cells' values are joined as `_by_cells`' are (`Jumps`). `Diverges` where a reading has no finite solution on its
    ray; `Unsolved` where it has no scale on every ray otherwise."""
    after = f" (after substituting {', '.join(eliminated)})" if eliminated else ""
    kept: dict[str, list[Scale]] = {v: [ONE] for v in system}       # ONE: v >= 0, the variables' range
    waits = []      # (v, a group of v's equation with a piece of slope >= 1 in v)
    for v, scale in system.items():
        for g in _groups(scale):
            if any(m.get(v) >= 1 for m in g):
                waits.append((v, g))
            else:
                kept[v].append(mono_min(g))
    solutions: dict[frozenset[int], dict | Exception | None] = {}

    def reduced(enforced: frozenset[int]) -> dict[str, Scale] | None:
        """``system`` with the waiting groups of ``enforced`` read without their pieces of slope >= 1 and the other
        waiting groups dropped; None where an enforced group has no other piece (no pre-fixed point)."""
        groups = {v: list(scales) for v, scales in kept.items()}
        for v, g in (waits[i] for i in sorted(enforced)):
            groups[v].append(mono_min(m for m in g if m.get(v) < 1))
        return None if any(None in scales for scales in groups.values()) else {
            v: mono_max(scales) for v, scales in groups.items()}

    def solution(enforced: frozenset[int]):
        """`reduced`'s least fixed point on every ray, or the exception that refuses or derives none, or None."""
        if enforced not in solutions:
            try:
                solutions[enforced] = (at := reduced(enforced)) and least_fixed_point(at)
            except (Unsolved, Diverges, Jumps) as error:
                solutions[enforced] = error
        return solutions[enforced]

    def rounds(ray: dict[str, Fraction]) -> tuple[list[frozenset[int]], dict | Exception | None]:
        """(the sets enforced on ``ray`` in turn, the last one's `solution`: a dict where no dropped group is
        violated at it)."""
        trail = [frozenset()]
        while isinstance(u := solution(trail[-1]), dict):
            at = {w: u[w].at(ray) for w in system}
            violated = {i for i, (v, g) in enumerate(waits) if i not in trail[-1] and at[v] < min(
                m.at(ray) + sum(m.get(w) * at[w] for w in system) for m in g)}
            if not violated:
                break
            trail.append(trail[-1] | violated)
        return trail, u

    axes = sorted(set().union(*(m.axes for scale in system.values() for m in _monomials(scale))) - set(system))
    forms: set[Mono] = set()
    while True:
        cells, found, read = _Cells(axes, sorted(forms, key=_POWERS)), [], []
        while cells.more():
            ray = cells.ray(len(cells.signs) - 1) if axes else {}
            trail, u = rounds(ray)
            if not isinstance(u, dict):
                with message():
                    names = ", ".join(system)
                    groups = ", ".join(f"{waits[i][0]}'s {_min(waits[i][1])}" for i in sorted(trail[-1]))
                    where = f"on the ray {ray_label(ray)}, with the group(s) {groups} enforced (their pieces of "
                    where += "slope >= 1 exceed their variables there)"
                    if u is None or _diverges_on(reduced(trail[-1]), ray):
                        raise Diverges(f"{names}{after} have no finite least solution {where}: "
                                       f"{'a group so read has no piece left' if u is None else u}", ray)
                    raise Unsolved(f"the mutual wait of {names}{after} is not decided {where}: the system so read "
                                   f"has no scale on every ray ({u})")
            found.append(u)
            for enforced in trail:      # the monomials each comparison of a round reads, and the solution's
                at = solution(enforced)
                read += [_monomials(substituted(mono_min(g), at)) + _monomials(at[v])
                         for i, (v, g) in enumerate(waits) if i not in enforced]
            read += [_monomials(u[v]) for v in system]
        new = _differences(read)
        if all(map(cells.known, new)):
            values = {v: [cells.at(sign, u[v]) for sign, u in zip(cells.signs, found)] for v in system}
            new = _differences(values.values())
            if all(map(cells.known, new)):
                break
        forms |= new
    together = f" (solved with {', '.join(system)} together){after}"
    out = {v: _joined(cells, values[v], v, system[v], together) for v in system}
    for v, scale in system.items():
        applied = substituted(scale, out)
        if not (applied.le(out[v]) and out[v].le(applied)):
            with message():
                raise RuntimeError(f"the enforced solution {out} is no fixed point of {v} = {scale}")
    return out


def _diverges_on(system: dict[str, Scale], ray: dict[str, Fraction]) -> bool:
    """Whether ``system`` has no finite least fixed point on ``ray``: solved there, its constants read along it."""
    def on_ray(m: Mono) -> Mono:
        return Mono.from_dict({":ray": m.at(ray), **{w: m.get(w) for w in system}})
    try:
        least_fixed_point({v: mono_max(mono_min(map(on_ray, g)) for g in _groups(scale))
                           for v, scale in system.items()})
    except Diverges:
        return True
    return False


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


def _least(v: str, scale: Scale, variables: frozenset[str], eliminated: list[str], *, wait: bool = True) -> Scale:
    """The least v with scale(v) <= v, the other ``variables`` as parameters (the module docstring's rule); ``wait``
    False: inside `bounded`, a wait on the parameters is bounded too."""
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
    if "threshold_lower_bound" in FIXPOINT_LEAST_CANDIDATE.facts and not any(outside(*u[:3]) for u in undecided):
        return lower
    try:
        return _by_cells(v, scale, variables, eliminated)
    except _Parametric:
        if raised is None or wait:
            raise
    except Jumps:
        if raised is None:
            raise
    while failing := [u for u in undecided if outside(*u[:3])]:
        group, threshold, _, kinds = failing[0]
        with message():
            what = f"its group min({', '.join(map(str, group))}) holds {' and '.join(sorted(kinds))}"
            if threshold is None:
                raise Unsolved(f"{v}'s least solution is not decided cell by cell nor bounded: {what} with no "
                               f"threshold, and the decided groups' max {lower} is not in its set on every ray")
            raised.append(f"{v}: {what}; read at its threshold {threshold}")
        lower = mono_max([lower, threshold])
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
    value = _least_candidate(cells, candidates, groups)
    parameters = sorted(w for w in variables - {v} if w in axes)
    # each group with a piece holding every v above its threshold (a < 1) or every v (a = 1, c = 0): no cell is +oo
    finite = all(any(a < 1 or (a == 1 and c == ONE) for a, c in g) for g in groups)
    # with parameters and no +oo cell, an edge's jump decides (the module docstring)
    jumped = bool(parameters) and finite and cells.jumps_on_edges(value)
    values = []     # the cells in order, up to one that decides: a +oo, or a jump with parameters and no +oo cell
    stopped = False     # at a cell whose values differ from a found one's on a face: `jump` finds one
    while not jumped and cells.more():
        values.append(value(cells.signs[-1]))
        if values[-1] is None:
            break
        if parameters and finite and cells.jumps_at(values):
            stopped = True
            break
    if parameters and (jumped or stopped or None in values or cells.jump(values)):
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
        ray = cells.ray(cell)
        with message():
            sets = (f"the set of its group(s) {', '.join(_min(g) for g in empty)}" if empty else
                    "every group's set (the groups' sets do not meet)")
            raise Diverges(f"{v} = {scale}{after} has no finite least solution: on rays such as "
                           f"{ray_label(ray)} no value of {v} >= 0 is in {sets}", ray)
    return _joined(cells, values, v, scale, after)


def _joined(cells: "_Cells", values: list[Mono], v: str, scale: Scale, after: str) -> Scale:
    """The scale that is ``values`` (a monomial per cell, the cells all found, the values' differences among their
    forms) on the cells, the least solution of ``v`` = ``scale``; `Jumps` where two differ on a face."""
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


def _differences(lists) -> set[Mono]:
    """The differences of the monomials of each list of ``lists``, each pair once."""
    return {a - b for monomials in lists for i, a in enumerate(monomials) for b in monomials[:i]}


def _min(group) -> str:
    return f"min({', '.join(map(str, group))})"


def _piece(k: Mono, piece: tuple[Fraction, Mono]) -> tuple[Mono, int]:
    """(f, side): v = k is in the pre-fixed set of the piece (a, c), c + a v <= v, where f's sign times side is >= 0."""
    a, c = piece
    return (c, -1) if a == 1 else (k - c / (1 - a), 1 if a < 1 else -1)


def _holds(cells: "_Cells", sign: tuple[int, ...], k: Mono, piece: tuple[Fraction, Mono]) -> bool:
    """Whether v = k >= 0 is in the pre-fixed set of the piece (a, c), c + a v <= v, on the cell ``sign``."""
    f, side = _piece(k, piece)
    return cells.sign(sign, k) >= 0 and cells.sign(sign, f) * side >= 0


def _least_candidate(cells: "_Cells", candidates: list[Mono], groups):
    """A cell's sign -> the least candidate at least 0 in every group's set there, or None (+oo): the least fixed point
    there (Lean `fixpoint_least_candidate`); every form's place in the arrangement is looked up once, not per cell."""
    if "least_pre_fixed_candidate" not in FIXPOINT_LEAST_CANDIDATE.facts:
        raise Unsolved("the cell rule rests on `claims.FIXPOINT_LEAST_CANDIDATE`")
    tests = [(cells.index(k), [[cells.index(*_piece(k, p)) for p in g] for g in groups]) for k in candidates]
    above = [[cells.index(k - o) for o in candidates] for k in candidates]     # k - o <= 0: k is at most o

    def least(sign: tuple[int, ...]) -> Mono | None:
        found = [i for i, (k, sets) in enumerate(tests) if cells.signed(sign, k) >= 0 and
                 all(any(cells.signed(sign, t) >= 0 for t in g) for g in sets)]
        return next((candidates[i] for i in found if all(cells.signed(sign, above[i][j]) <= 0 for j in found)), None)
    return least


def _beyond(rows: list, p: tuple[Fraction, ...], q: tuple[Fraction, ...], integral: dict) -> tuple[Fraction, ...] | None:
    """A point q + e (q - p) in ``rows`` (p and q are in them, q on a hyperplane p is off: the point is past it), e
    halving every row's slack at q along the step; None where a row the step leaves has none. In integers:
    ``integral`` holds each row's (`_integral`), by the row's id."""
    step = [y - x for x, y in zip(p, q)]
    scale = lcm(*(d.denominator for d in step))
    whole = [d.numerator * (scale // d.denominator) for d in step]     # the step times scale
    common = lcm(*(y.denominator for y in q))
    at = [y.numerator * (common // y.denominator) for y in q]          # q times common
    e = 1, 1        # its numerator and denominator
    for row in rows:
        form, divisor, top, bottom = integral[id(row)]
        rise = sum(a * d for a, d in zip(form, whole))     # the rise times scale times divisor
        if rise > 0:
            slack = top * divisor * common - bottom * sum(a * y for a, y in zip(form, at))    # times bottom divisor common
            if slack <= 0:
                return None
            half = slack * scale, 2 * bottom * common * rise        # the slack over the rise, halved
            if half[0] * e[1] < e[0] * half[1]:
                e = half
    e = Fraction(*e)
    return tuple(y + e * d for y, d in zip(q, step))


def _integral(row) -> tuple[tuple[int, ...], int, int, int]:
    """A row (form, bound, strict) in integers: (the form times its entries' common denominator, that denominator, the
    bound's numerator and denominator)."""
    form, bound, _ = row
    divisor = lcm(*(a.denominator for a in form))
    return tuple(a.numerator * (divisor // a.denominator) for a in form), divisor, bound.numerator, bound.denominator


def _holds_names(node: dict, sign: tuple[int, ...]) -> bool:
    """Whether the trie ``node`` (key -> its sign -> the rest; None: an end) holds a name set ``sign`` has."""
    stack = [node]
    while stack:
        node = stack.pop()
        if None in node:
            return True
        stack += [by[sign[k]] for k, by in node.items() if k is not None and sign[k] in by]
    return False


class _Margin:
    """The LP max t over r >= 0, sum r = 1, 0 <= t <= 1 and rows form . r + t <= 0 (strict) or form . r <= 0, exact in
    integers: a condensed tableau over a common denominator (each entry a minor of the rows: integer pivots divide
    exactly), re-optimised by the dual simplex (Bland's rule) as rows are added. Variables: r_0..r_{d-1}, t = d, the
    slack of row k = d + 1 + k; rows 0 and 1 are sum r <= 1 and -sum r <= -1, row 2 is t <= 1."""

    def __init__(self, d: int):
        self.d = d
        self.rows = 0
        self.basic: list[int] = []
        self.row_of: dict[int, int] = {}        # each basic r_i or t's row
        self.columns = list(range(d + 1))       # the nonbasic variables, by column
        self.table: list[list[int]] = []        # per basic variable: its column coefficients, then its value
        self.cost = [0] * d + [-1, 0]       # the objective row, z = t: z = cost[-1] - sum cost[j] N_j, over divisor
        self.divisor = 1
        self._append((1,) * d + (0,), 1)
        self._append((-1,) * d + (0,), -1)
        self._append((0,) * d + (1,), 1)
        self._pivot(2, d)       # t basic: t = 1
        self._pivot(1, 0)       # r_0 basic: r_0 = 1, every value >= 0 and every cost >= 0: optimal

    def copy(self) -> "_Margin":
        """An independent copy (a part's LP is its children's start)."""
        new = _Margin.__new__(_Margin)
        new.d, new.rows, new.divisor = self.d, self.rows, self.divisor
        new.basic, new.row_of, new.columns = list(self.basic), dict(self.row_of), list(self.columns)
        new.cost = list(self.cost)
        new.table = [list(row) for row in self.table]
        return new

    def _append(self, coefficients: tuple[int, ...], bound: int) -> None:
        """Row a . (r, t) + s = bound (integers), its slack basic, written over the current nonbasic variables."""
        out = [0] * (len(self.columns) + 1)
        out[-1] = bound * self.divisor
        for x, a in enumerate(coefficients):
            if not a:
                continue
            if x in self.row_of:
                out = [o - a * y for o, y in zip(out, self.table[self.row_of[x]])]
            else:
                out[self.columns.index(x)] += a * self.divisor
        self.basic.append(self.d + 1 + self.rows)
        self.table.append(out)
        self.rows += 1

    def _pivot(self, r: int, c: int) -> None:
        """Exchange basic row ``r`` and nonbasic column ``c``; the divisor becomes |pivot| (the tableau negated too)."""
        table, p, divisor = self.table, self.table[r][c], self.divisor
        sign, q = (1, p) if p > 0 else (-1, -p)
        pivot_row = table[r]
        for row in table + [self.cost]:
            if row is pivot_row:
                continue
            factor = sign * row[c]
            if factor:
                row[:] = [(x * q - factor * y) // divisor for x, y in zip(row, pivot_row)]
                row[c] = -factor
            elif q != divisor:
                row[:] = [x * q // divisor for x in row]
        if sign < 0:
            pivot_row[:] = [-y for y in pivot_row]
        pivot_row[c] = sign * divisor
        self.divisor = q
        entering, leaving = self.columns[c], self.basic[r]
        self.basic[r], self.columns[c] = entering, leaving
        self.row_of.pop(leaving, None)
        if entering <= self.d:
            self.row_of[entering] = r

    def _optimise(self) -> int | None:
        """Dual simplex to optimality (None) or to an infeasible row (its index: every coefficient >= 0, value < 0)."""
        while True:
            negative = [i for i, row in enumerate(self.table) if row[-1] < 0]
            if not negative:
                return None
            r = min(negative, key=lambda i: self.basic[i])
            row = self.table[r]
            best = None
            for j, a in enumerate(row[:-1]):
                if a < 0:
                    # ratio cost[j] / -a, least; ties: the least variable
                    if best is None or self.cost[j] * -row[best] < self.cost[best] * -a or (
                            self.cost[j] * -row[best] == self.cost[best] * -a and self.columns[j] < self.columns[best]):
                        best = j
            if best is None:
                return r
            self._pivot(r, best)

    def add(self, rows: list[tuple[tuple[int, ...], bool]]) -> tuple[tuple[Fraction, ...] | None, list[int]]:
        """Add rows (an integer form, strict) and re-optimise: (a point with margin t > 0, []) or (None, the indices of
        the rows after the first three in a certificate of none: an optimal dual's, or the infeasible row's)."""
        for form, strict in rows:
            self._append((*form, int(strict)), 0)
        infeasible = self._optimise()
        if infeasible is None:
            t = next((row[-1] for row, v in zip(self.table, self.basic) if v == self.d), 0)
            if t > 0:
                values = {v: row[-1] for row, v in zip(self.table, self.basic)}
                return tuple(Fraction(values.get(x, 0), self.divisor) for x in range(self.d)), []
            weights = {v: w for v, w in zip(self.columns, self.cost[:-1]) if w}
            used = [v - self.d - 1 for v in weights if v > self.d]
        else:
            row = self.table[infeasible]
            used = [v - self.d - 1 for v, a in zip(self.columns, row[:-1]) if a and v > self.d]
            if self.basic[infeasible] > self.d:
                used.append(self.basic[infeasible] - self.d - 1)
        return None, sorted(k - 3 for k in used if k >= 3)


_VALUES = "values"      # a cell trie node's key: the bits of the values of the found cells below it


class _Cells:
    """The cells of the arrangement of ``forms`` (monomials read as linear forms in the rays over ``axes``) on the
    simplex of nonnegative rays: each a sign per form, nonempty by an exact LP feasibility check, found in order (each
    key's signs -1, 0, 1) as `more` asks."""

    def __init__(self, axes: list[str], forms: list[Mono]):
        self.axes = axes
        self.keys: dict[tuple[Fraction, ...], int] = {}
        for f in forms:
            key, _ = self._key(f)
            if key is not None:
                self.keys.setdefault(key, len(self.keys))
        self._keys = list(self.keys)
        self._integral_keys = [_integral((key, Fraction(0), False))[0] for key in self._keys]
        simplex = [(tuple(-Fraction(i == j) for j in range(len(axes))), Fraction(0), False) for i in range(len(axes))]
        simplex += [(tuple(Fraction(1) for _ in axes), Fraction(1), False),
                    (tuple(Fraction(-1) for _ in axes), Fraction(-1), False)]
        self._simplex = simplex
        self._key_rows_made: dict[tuple[int, int], list] = {}      # `_key_rows`, by (key index, sign)
        self._integral = {id(row): _integral(row) for row in simplex}     # `_beyond`'s, of the rows made here
        self.signs: list[tuple[int, ...]] = []
        self._index: dict[Mono, tuple[int, int]] = {}       # `index` by form
        self._empty: dict[int, dict] = {}       # by key index: a trie of row names with no point (`_point`)
        self._trie: dict = {}       # the cells' signs, a cell's index under None at its end
        self._bits: dict[Mono, int] = {}        # a found cell's value -> its bit, by first appearance (`_mark`)
        self._valued: list | None = None        # the values marked (`_mark`)
        self._marked = 0        # the cells whose value bits are in the trie
        self._differences: dict[tuple[Mono, Mono], tuple[int, int]] = {}     # `index` of a difference of two values
        # the parts still to split: (rows, the signs so far, a point in them, the LP of the last part an LP split), the
        # next last; the barycentre is in all
        self._pending = [(simplex, (), tuple(Fraction(1, len(axes)) for _ in axes), (None, 0))]

    def _key(self, f: Mono) -> tuple[tuple[Fraction, ...] | None, int]:
        """(``f``'s direction scaled to a first nonzero entry of 1, the sign of that entry); (None, 0) for zero."""
        vector = tuple(f.get(a) for a in self.axes)
        lead = next((x for x in vector if x), None)
        if lead is None:
            return None, 0
        return tuple(x / abs(lead) * (1 if lead > 0 else -1) for x in vector), 1 if lead > 0 else -1

    @staticmethod
    def _rows(key: tuple[Fraction, ...], sign: int) -> list:
        """``key`` . r has ``sign`` (as rows form . r <= bound, strict or not)."""
        negated = tuple(-x for x in key)
        if sign == 0:
            return [(key, Fraction(0), False), (negated, Fraction(0), False)]
        return [(key if sign < 0 else negated, Fraction(0), True)]

    def more(self) -> bool:
        """Find the next cell; False once every one is found. A part is split by its next key, its point deciding one
        side: one or two LPs, not three."""
        while self._pending:
            rows, sign, point, lp = self._pending.pop()
            if len(sign) == len(self._keys):
                node = self._trie
                for s in sign:
                    node = node.setdefault(s, {})
                node[None] = len(self.signs)
                self.signs.append(sign)
                return True
            k = len(sign)
            common = lcm(*(x.denominator for x in point))
            at = sum(a * x.numerator * (common // x.denominator) for a, x in zip(self._integral_keys[k], point))
            side = (at > 0) - (at < 0)
            found = {side: (point, lp)}
            for s in ((0, -side) if side else (-1, 1)):
                beyond = side and s and _beyond(rows, point, found[0][0], self._integral)
                found[s] = (beyond, lp) if beyond else self._point(sign + (s,), lp)
                if found[s] is None and s == 0:
                    break       # convex, with no point on the key's hyperplane: none on its other side
            self._pending += [(rows + self._key_rows(k, s), sign + (s,), *found[s]) for s in (1, 0, -1)
                              if found.get(s) is not None]
        return False

    def _key_rows(self, k: int, s: int) -> list:
        """Key ``k``'s rows with sign ``s`` (`_rows`), made once (their ids key ``_integral``: kept alive here)."""
        if (k, s) not in self._key_rows_made:
            self._key_rows_made[k, s] = rows = self._rows(self._keys[k], s)
            self._integral.update((id(row), _integral(row)) for row in rows)
        return self._key_rows_made[k, s]

    def _point(self, sign: tuple[int, ...],
               lp: tuple[_Margin | None, int]) -> tuple[tuple[Fraction, ...], tuple] | None:
        """(a point of the part ``sign`` names, its LP), by ``lp`` (an enclosing part's, solved for its first keys;
        None: none solved) with the rest of ``sign``'s keys added; None, without an LP where they hold the rows of an
        earlier certificate of none (a system holding an empty one is empty); rows are named by (key, sign)."""
        empty = self._empty.setdefault(len(sign) - 1, {})
        if _holds_names(empty, sign):
            return None
        _charge_work()
        margin, solved = _Margin(len(self.axes)) if lp[0] is None else lp[0].copy(), lp[1]
        point, support = margin.add([(self._integral[id(row)][0], row[2]) for k in range(solved, len(sign))
                                     for row in self._key_rows(k, sign[k])])
        if point is None:
            names = [(k, s) for k, s in enumerate(sign) for _ in range(2 - abs(s))]
            node = empty
            for k, s in sorted({names[i] for i in support}):
                node = node.setdefault(k, {}).setdefault(s, {})
            node[None] = True
            return None
        return point, (margin, len(sign))

    def known(self, f: Mono) -> bool:
        """Whether ``f`` is zero or its key one of the arrangement's: its sign is one per cell."""
        key, _ = self._key(f)
        return key is None or key in self.keys

    def index(self, f: Mono, side: int = 1) -> tuple[int, int]:
        """(the index of ``f``'s key, the sign of ``f`` times ``side`` where the key is positive), for `signed`."""
        if f not in self._index:
            key, lead = self._key(f)
            self._index[f] = (0, 0) if key is None else (self.keys[key], lead)
        index, lead = self._index[f]
        return index, lead * side

    @staticmethod
    def signed(sign: tuple[int, ...], indexed: tuple[int, int]) -> int:
        """The sign on the cell ``sign`` of a form `index`ed."""
        index, lead = indexed
        return lead and lead * sign[index]

    def sign(self, sign: tuple[int, ...], f: Mono) -> int:
        """The sign of ``f`` on the cell ``sign`` (its key is one of the arrangement's)."""
        return self.signed(sign, self.index(f))

    def at(self, sign: tuple[int, ...], x: Scale) -> Mono:
        """``x`` (an envelope of the arrangement's candidates) on the cell: the monomial it is there."""
        mins = [next(m for m in g if all(self.sign(sign, m - o) <= 0 for o in g)) for g in _groups(x)]
        return next(m for m in mins if all(self.sign(sign, m - o) >= 0 for o in mins))

    def _holding(self, sign: tuple[int, ...], faces: bool = False, among: int = -1, killed: dict | None = None):
        """The cells found (in order) holding ``sign`` as a face, or (``faces``) its faces; only those whose value's bit
        (`_mark`) is in ``among`` (default: every cell), less, below a face's 0 at a key, that key's ``killed`` bits."""
        stack = [(self._trie, 0, among)]
        while stack:
            node, depth, live = stack.pop()
            if not node.get(_VALUES, -1) & live:
                continue
            if depth == len(sign):
                if None in node:
                    yield node[None]
                continue
            s = sign[depth]
            ts = ((s, 0) if s < 0 else (0, s) if s > 0 else (0,)) if faces else (-1, 0, 1) if s == 0 else (s,)
            stack += [(node[t], depth + 1, live & ~killed.get(depth, 0) if killed and s and not t else live)
                      for t in reversed(ts) if t in node]

    def _mark(self, values: list) -> None:
        """Or each newly valued cell's value bit into the nodes on its trie path (`_VALUES`); another list than the
        one marked so far (which only grows) is marked afresh."""
        if values is not self._valued:
            stack = [self._trie]
            while stack:
                node = stack.pop()
                node.pop(_VALUES, None)
                stack += [child for key, child in node.items() if key is not None]
            self._valued, self._bits, self._marked = values, {}, 0
        for cell in range(self._marked, len(values)):
            bit = self._bits.setdefault(values[cell], 1 << len(self._bits))
            node = self._trie
            for s in self.signs[cell]:
                node[_VALUES] = node.get(_VALUES, 0) | bit
                node = node[s]
            node[_VALUES] = bit
        self._marked = len(values)

    def _differing(self, values: list, at: int, face: tuple[int, ...]) -> tuple[int, dict[int, int]]:
        """(The bits of the found cells' values that differ on ``face`` from cell ``at``'s (`_differ`), each such bit
        by the key of its difference): a cell whose value has none of them differs from it on no face of ``face``,
        since a face's nonzero signs are ``face``'s, nor does one whose difference's key a face zeroes."""
        self._mark(values)
        value, found, killed = values[at], 0, {}
        for other, bit in self._bits.items():
            if other != value:
                if (other, value) not in self._differences:
                    self._differences[other, value] = self.index(other - value)
                key = self._differences[other, value]
                if self.signed(face, key):
                    found |= bit
                    killed[key[0]] = killed.get(key[0], 0) | bit
        return found, killed

    def _differ(self, value: Mono, at_face: Mono, face: tuple[int, ...]) -> bool:
        """Whether a cell's ``value`` differs from its face ``face``'s value ``at_face`` on that face."""
        return value != at_face and bool(self.sign(face, value - at_face))

    def jumps_on_edges(self, value) -> Fired:
        """Whether ``value`` (a sign -> its value, never None there) jumps between a cell and a face of it on an edge
        of the simplex: the edge's points and the open pieces between them are cells, each piece holding its ends."""
        n = len(self.axes)
        for i in range(n):
            for j in range(i + 1, n):
                # the edge's points r(t) = t e_i + (1 - t) e_j, where each key changes sign
                ts = sorted({Fraction(0), Fraction(1)} | {key[j] / (key[j] - key[i]) for key in self._keys
                                                           if key[i] * key[j] < 0})
                points = [self._edge_sign(i, j, t) for t in ts]
                for k, (low, high) in enumerate(zip(ts, ts[1:])):
                    piece = self._edge_sign(i, j, (low + high) / 2)
                    inside, ends = value(piece), [value(face) for face in points[k:k + 2]]
                    if None in (inside, *ends):
                        raise RuntimeError(f"a +oo cell on an edge: {piece} (`jumps_on_edges` reads finite values)")
                    if any(self._differ(inside, end, face) for end, face in zip(ends, points[k:k + 2])):
                        return True
        return False

    def _edge_sign(self, i: int, j: int, t: Fraction) -> tuple[int, ...]:
        """The sign of every key at the edge point t e_i + (1 - t) e_j."""
        return tuple((x > 0) - (x < 0) for key in self._keys for x in [key[i] * t + key[j] * (1 - t)])

    def jumps_at(self, values: list) -> bool:
        """Whether the values (finite) of the cells found differ on a face held by the last found or one of its."""
        last = len(values) - 1
        face = self.signs[last]
        among, killed = self._differing(values, last, face)
        return (any(self._differ(values[i], values[last], face) for i in self._holding(face, among=among))
                or any(self._differ(values[last], values[j], self.signs[j])
                       for j in self._holding(face, True, among, killed)))

    def jump(self, values: list) -> tuple[int, int] | None:
        """The first (a cell, a face of it) on which the cells' ``values`` (finite) differ, or None: continuity."""
        for i, cell in enumerate(self.signs):
            for j in self._holding(cell, True, *self._differing(values, i, cell)):
                if self._differ(values[i], values[j], self.signs[j]):
                    return i, j
        return None

    def ray(self, cell: int) -> dict[str, Fraction]:
        """An exact rational ray of the cell: the point of its strict-feasibility LP (`_Margin`), checked in it."""
        rows = [row for k, s in enumerate(self.signs[cell]) for row in self._key_rows(k, s)]
        point, _ = _Margin(len(self.axes)).add([(self._integral[id(row)][0], row[2]) for row in rows])
        if point is None:
            raise RuntimeError(f"the found cell {self.signs[cell]} has no point")
        for form, bound, strict in self._simplex + rows:
            gap = bound - sum(a * x for a, x in zip(form, point))
            if gap < 0 or (strict and gap == 0):
                raise RuntimeError(f"the LP's point {point} is outside the cell {self.signs[cell]}")
        return dict(zip(self.axes, point))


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
