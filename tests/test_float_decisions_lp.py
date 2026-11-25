"""Randomized differential tests of the LP verdicts HiGHS's floats used to decide, against an exact Fourier-Motzkin
reference over small rational LPs (rows tight at the anchor point, off it by an exact amount float rounding cannot
see or by 2^-40, inside HiGHS's tolerances; coefficients below HiGHS's 1e-9 matrix tolerance; denominators beyond
`lp.DENOMINATOR`): `uniqueness.Space` bounds without and with disjunctions, `uniqueness._direction`, and every
verdict of `solve._solve_axis` (values, Infeasible with its conflict, Unbounded), with desiderata, certifying and
not, fresh and memoised. A verdict agrees with the reference or is refused (`CertificateValidationError`: HiGHS's
answer is not made exact); constructed cases pin the regressions."""
import math
import random
from collections import Counter
from contextlib import contextmanager
from fractions import Fraction
from itertools import product

import pytest

from tensor_engine import solve
from tensor_engine import uniqueness as uq
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.errors import CertificateValidationError
from tensor_engine.exponents import Affine, Mono, Var
from tensor_engine.lp import Certificate, dot, satisfies

from tests.witnessed_rows import witnessed

F = Fraction
N = 3


# ----- the exact reference -------------------------------------------------------------------------------

def _normal(form: dict, bound: Fraction):
    """The row scaled to unit largest coefficient, hashable; None if trivially true, ((), -1) if trivially false."""
    scale = max((abs(c) for c in form.values() if c), default=None)
    if scale is None:
        return None if bound >= 0 else ((), F(-1))
    return tuple(sorted((i, c / scale) for i, c in form.items() if c)), bound / scale


def _project(rows, eliminated) -> set:
    """Fourier-Motzkin: the rows of the projection eliminating the ``eliminated`` variables."""
    current = {row for row in (_normal(form, bound) for form, bound in rows) if row is not None}
    for j in eliminated:
        pos, neg, rest = [], [], set()
        for row in current:
            c = dict(row[0]).get(j, 0)
            if c > 0:
                pos.append(row)
            elif c < 0:
                neg.append(row)
            else:
                rest.add(row)
        for (fp, bp), (fn, bn) in product(pos, neg):
            a, b = dict(fp)[j], -dict(fn)[j]
            form: dict = {}
            for i, c in fp:
                form[i] = form.get(i, 0) + c * b
            for i, c in fn:
                form[i] = form.get(i, 0) + c * a
            form.pop(j)
            row = _normal(form, bp * b + bn * a)
            if row is not None:
                rest.add(row)
        current = rest
    return current


def exact_max(rows, objective: dict, fixed: dict):
    """("infeasible",), ("unbounded",) or ("max", value) of ``objective`` over ``rows`` (over N variables) with the
    ``fixed`` coordinates, by eliminating every free variable from the rows and z = objective . x."""
    z = N
    sub = [({i: c for i, c in form.items() if i not in fixed},
            bound - sum(c * fixed[i] for i, c in form.items() if i in fixed)) for form, bound in rows]
    free = {i: c for i, c in objective.items() if i not in fixed}
    shift = sum((c * fixed[i] for i, c in objective.items() if i in fixed), F(0))
    sub += [({**{i: -c for i, c in free.items()}, z: F(1)}, F(0)), ({**free, z: F(-1)}, F(0))]
    upper, lower = None, None
    for form, bound in _project(sub, [i for i in range(N) if i not in fixed]):
        if not form:
            return ("infeasible",)
        (_, a), = form
        if a > 0:
            upper = bound / a if upper is None else min(upper, bound / a)
        else:
            lower = bound / a if lower is None else max(lower, bound / a)
    if upper is not None and lower is not None and lower > upper:
        return ("infeasible",)
    return ("unbounded",) if upper is None else ("max", upper + shift)


def union_max(rows, disjunctions, objective: dict, fixed: dict):
    """`exact_max` over the union of the pieces one alternative of each disjunction makes."""
    results = [exact_max(list(rows) + list(choice), objective, fixed) for choice in product(*disjunctions)]
    if any(r[0] == "unbounded" for r in results):
        return ("unbounded",)
    maxima = [r[1] for r in results if r[0] == "max"]
    return ("max", max(maxima)) if maxima else ("infeasible",)


def lex_reference(rows, disjunctions, order, pins: dict):
    """The exact lexicographic maximum over the union of the pieces one alternative of each disjunction makes:
    ("infeasible",), ("unbounded", t) or ("max", values)."""
    fixed = dict(pins)
    live = [list(rows) + list(choice) for choice in product(*disjunctions)]
    live = [piece for piece in live if exact_max(piece, {}, fixed)[0] != "infeasible"]
    if not live:
        return ("infeasible",)
    for t in order:
        results = [exact_max(piece, {t: F(1)}, fixed) for piece in live]
        if any(r[0] == "unbounded" for r in results):
            return ("unbounded", t)
        fixed[t] = max(r[1] for r in results)
        live = [piece for piece, r in zip(live, results) if r[1] == fixed[t]]
    return ("max", fixed)


# ----- random small LPs ------------------------------------------------------------------------------------

def _coefficient(rng: random.Random) -> Fraction:
    """Small integers, denominators beyond 1000, or magnitudes HiGHS drops (< 1e-9)."""
    kind = rng.random()
    sign = rng.choice((-1, 1))
    if kind < 0.45:
        return F(sign * rng.randint(1, 3))
    if kind < 0.85:
        return F(sign * rng.randint(1, 3000), rng.randint(1001, 3000))
    return F(sign, rng.randint(10 ** 10, 2 * 10 ** 10))


def _slack(rng: random.Random, value: Fraction) -> Fraction:
    """Zero (a tie), half the way from ``value`` to the nearer end of the interval rounding to its float (a tie in
    floats, not exactly), 2^-40 (inside HiGHS's tolerances) or O(1)."""
    kind = rng.random()
    if kind < 0.3:
        return F(0)
    if kind < 0.5:
        f = float(value)
        ends = [(F(math.nextafter(f, side)) + F(f)) / 2 for side in (-math.inf, math.inf)]
        slack = min(value - ends[0], ends[1] - value) / 2
        assert slack > 0 and float(value + slack) == float(value - slack) == f
        return slack
    if kind < 0.7:
        return F(1, 2 ** 40)
    return F(rng.randint(1, 3000), rng.randint(1, 1500))


def _form(rng: random.Random, size: int | None = None) -> dict:
    return {i: _coefficient(rng) for i in rng.sample(range(N), size or rng.randint(1, N))}


def _anchor(rng: random.Random) -> list[Fraction]:
    return [F(rng.randint(-3000, 3000), rng.randint(1, 1500)) for _ in range(N)]


def _rows(rng: random.Random, x, count: int, sign: int = 1):
    """Rows through or near ``x`` (it satisfies them for sign 1; sign -1 may cut it off by a slack)."""
    return [(form, dot(form, x) + sign * _slack(rng, dot(form, x))) for form in (_form(rng) for _ in range(count))]


def _space(rows, disjunctions, x):
    """The `uniqueness.Space` of objectives 0..N-1 over ``rows`` and ``disjunctions`` at the point ``x``."""
    cert = Certificate("t", [f"x{i}" for i in range(N)], [str(r) for r in range(len(rows))], rows, [], x,
                       [(t, {}) for t in range(N)], disjunctions=disjunctions)
    return uq.Space(cert)


def _bound_verdicts(seed: int, draws: int, disjunctive: bool):
    """Each Space bound e_t <= x*_t (with no objective or every other one fixed) against `union_max`: a proof that
    checks exactly where the reference bounds it, an exact point of S beating it where not."""
    rng = random.Random(seed)
    decided = {True: 0, False: 0}
    for _ in range(draws):
        x = _anchor(rng)
        rows = _rows(rng, x, rng.randint(1, 4))
        disjunctions = []
        if disjunctive:
            for _ in range(rng.randint(1, 2)):
                alternatives = _rows(rng, x, rng.randint(1, 2), -1)
                alternatives[0] = (alternatives[0][0], dot(alternatives[0][0], x))      # x is in S
                disjunctions.append(alternatives)
        space = _space(rows, disjunctions, x)
        for t, extra in product(range(N), ((), "others")):
            fixed_extra = tuple(k for k in range(N) if k != t) if extra else ()
            fixed = space.fixed(fixed_extra)
            reference = union_max(rows, disjunctions, {t: F(1)}, fixed)
            proved = reference[0] == "infeasible" or (reference[0] == "max" and reference[1] <= x[t])
            case = (rows, disjunctions, x, t, fixed_extra)
            try:
                outcome = space.search({t: F(1)}, fixed_extra)
            except CertificateValidationError:
                continue
            assert (outcome is None) == proved, case
            decided[proved] += 1
            if proved:
                proof = space.prove({t: F(1)}, fixed_extra)
                assert sc._proof_problems(disjunctions, x, set(fixed), {t: F(1)}, rows, proof,
                                          len(disjunctions) + 1, "bound") == [], case
            else:
                point = outcome.point
                assert all(type(p) is Fraction for p in point) and point[t] > x[t], case
                assert all(point[i] == v for i, v in fixed.items()) and satisfies(rows, point), case
                assert all(any(dot(form, point) <= bound for form, bound in d) for d in disjunctions), case
    assert decided[True] and decided[False]


def test_bounds_are_decided_exactly():
    """`Space._prove`: 'proved' only by exact multipliers, 'not proved' only by an exact point beating the limit.
    Master's `value <= limit + 1e-9` proved x0 <= 0 at x* = 0 over the row x0 <= 1e-10."""
    _bound_verdicts(seed=1, draws=150, disjunctive=False)


def test_disjunction_splits_are_decided_exactly():
    """A disjunction is split where the exact point violates it. Master's `> 1e-7` read the alternative x0 <= 0,
    violated by 1e-8 at (1e-8, 0, 0) under the row x0 <= 1e-8, as held: x0 <= 0 left open, though S proves it."""
    _bound_verdicts(seed=2, draws=150, disjunctive=True)


# ----- gauge directions --------------------------------------------------------------------------------------

def _direction_exists(rows, disjunctions, x, p) -> bool:
    """`_direction`'s system, decided by `exact_max`: d_p = -1, every row of two or more variables kept exactly
    (single ones may gain slack), every alternative holding at x kept, and some other objective raised by 1/64."""
    held = [form for d in disjunctions for form, bound in d if dot(form, x) <= bound]
    system = [(form, F(0)) for form, _ in rows]
    system += [({i: -c for i, c in form.items()}, F(0)) for form, _ in rows if len(form) >= 2]
    system += [(form, F(0)) for form in held]
    return any(exact_max(system + [({q: F(-1)}, F(-1, 64))], {}, {p: F(-1)})[0] != "infeasible"
               for q in range(N) if q != p)


def test_gauge_directions_are_decided_exactly():
    """`_direction`: a direction exactly where the reference has one, however large its denominators. Master's
    limit_denominator(1000) lost (-1, 1009/1013, 0) for the row 1009 x0 + 1013 x1 <= 0 and reported none."""
    rng = random.Random(3)
    found = {True: 0, False: 0}
    for _ in range(200):
        x = _anchor(rng)
        rows = _rows(rng, x, rng.randint(1, 3))
        disjunctions = [_rows(rng, x, 2, -1)] if rng.random() < 0.3 else []
        space = _space(rows, disjunctions, x)
        p = rng.randrange(N)
        case = (rows, disjunctions, x, p)
        try:
            d = uq._direction(space, [p], p, [])
        except CertificateValidationError:
            continue
        exists = _direction_exists(rows, disjunctions, x, p)
        assert (d is not None) == exists, case
        found[exists] += 1
        if d is not None:
            assert d[p] == -1 and any(d[q] >= F(1, 64) for q in range(N) if q != p), case
            assert all(dot(form, d) == 0 if len(form) >= 2 else dot(form, d) <= 0 for form, _ in rows), case
            assert all(dot(form, d) <= 0 for alternatives in disjunctions for form, bound in alternatives
                       if dot(form, x) <= bound), case
    assert found[True] and found[False]


# ----- lexicographic solves ------------------------------------------------------------------------------------

VARIABLES = [Var("mu", f"v{i}") for i in range(N)]


def _affine(form: dict, bound: Fraction) -> Affine:
    return Affine(Mono.of(width=-bound), tuple((VARIABLES[i], c) for i, c in form.items()))


def _lp_case(rng: random.Random):
    """Rows near an anchor (some cutting it off by a slack), an order, maybe a pin, and in a third of the cases one or
    two disjunctions near it, with a box (`enforce` raises Unbounded for a piece unbounded in a later objective even
    where the union's maximum of an earlier one leaves that piece out: a separate finding)."""
    x = _anchor(rng)
    rows = _rows(rng, x, rng.randint(1, 3)) + _rows(rng, x, rng.randint(0, 2), -1)
    disjunctions = []
    if rng.random() < 0.3:
        rows += [({i: F(sign)}, sign * x[i] + 10) for i in range(N) for sign in (1, -1)]
        disjunctions = [_rows(rng, x, 2, -1) for _ in range(rng.randint(1, 2))]
    order = rng.sample(range(N), N)
    pins = {}
    if rng.random() < 0.3:
        pinned = order.pop()
        pins[pinned] = x[pinned]
    return rows, disjunctions, order, pins


@contextmanager
def _context(certifying: bool, memo: dict | None):
    tokens = [(var, var.set(value)) for var, value in ((solve._solve_certificates, [] if certifying else None),
                                                       (solve._solve_memo, memo))]
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def _desiderata(disjunctions):
    return tuple(witnessed("non_lazy", tuple(_affine(form, bound) for form, bound in d), f"disjunction {k}")
                 for k, d in enumerate(disjunctions))


def _axis(rows, desiderata, order, pins):
    """`solve._solve_axis`'s verdict on the case: ("max", values), ("infeasible", conflict or "undecided"),
    ("unbounded", variable) or ("undecided",)."""
    try:
        solution = solve._solve_axis([(_affine(form, bound), f"row {k}") for k, (form, bound) in enumerate(rows)],
                                     VARIABLES, [VARIABLES[t] for t in order], "width",
                                     {VARIABLES[i]: v for i, v in pins.items()}, desiderata)
    except solve.Infeasible as error:
        try:
            return ("infeasible", error.conflict)
        except CertificateValidationError:
            return ("infeasible", "undecided")
    except solve.Unbounded as error:
        return ("unbounded", error.reason.split(" is unbounded")[0])
    except CertificateValidationError:
        return ("undecided",)
    return ("max", solution)


def _conflict_problems(conflict, rows, disjunctions, desiderata, pins) -> list[str]:
    """Why ``conflict`` is not an exactly infeasible, minimal set of rows, disjunctions and pins (by `union_max`)."""
    named_rows = [rows[int(why.split()[1])] for why in conflict.rows]
    named = [disjunctions[desiderata.index(d)] for d in conflict.desiderata]
    named_pins = {i: v for i, v in pins.items() if str(VARIABLES[i]) in conflict.pins}

    def infeasible(rows_now, disjunctions_now, pins_now) -> bool:
        return union_max(rows_now, disjunctions_now, {}, pins_now)[0] == "infeasible"

    problems = [] if infeasible(named_rows, named, named_pins) else ["feasible"]
    problems += [f"row {k} not needed" for k in range(len(named_rows))
                 if infeasible(named_rows[:k] + named_rows[k + 1:], named, named_pins)]
    problems += [f"disjunction {k} not needed" for k in range(len(named))
                 if infeasible(named_rows, named[:k] + named[k + 1:], named_pins)]
    problems += [f"pin {i} not needed" for i in named_pins
                 if infeasible(named_rows, named, {j: v for j, v in named_pins.items() if j != i})]
    return problems


@pytest.mark.parametrize("certifying", [False, True])
@pytest.mark.parametrize("memoised", [False, True])
def test_every_verdict_of_a_solve_is_exact(certifying, memoised):
    """`_solve_axis`: each verdict (a value, Infeasible and its named conflict, Unbounded at the variable) is the exact
    reference's, or undecided (counted apart). Memoised, the case is solved twice (the second a hit), its desiderata
    solve after the plain one (warm: the root's maximum and point replayed from the memo). Master raised Infeasible for
    x0 >= 1, x0 <= 1e-10 x1 (unbounded; HiGHS drops the 1e-10) and, not certifying, returned x0 = -1e-10 for
    0 <= x0 <= -1e-10 (a dual bound within 1e-7 of HiGHS's, never attained)."""
    rng = random.Random(4)
    verdicts = Counter()        # (verdict, with desiderata)
    for _ in range(300):
        rows, disjunctions, order, pins = case = _lp_case(rng)
        desiderata = _desiderata(disjunctions)
        reference = lex_reference(rows, disjunctions, order, pins)
        calls = ([(), desiderata, desiderata] if desiderata else [(), ()]) if memoised else [desiderata]
        with _context(certifying, {} if memoised else None):
            outcomes = [_axis(rows, d, order, pins) for d in calls]
        for asked, outcome in zip(calls, outcomes):
            expected = reference if asked == desiderata else lex_reference(rows, (), order, pins)
            if outcome[0] == "undecided":
                verdicts["undecided", bool(asked)] += 1
                continue
            assert outcome[0] == expected[0], case      # the verdict first, even where its conflict is undecided
            if outcome[1] == "undecided":
                verdicts["conflict undecided", bool(asked)] += 1
                continue
            verdicts[outcome[0], bool(asked)] += 1
            if outcome[0] == "max":
                assert outcome[1] == {VARIABLES[i]: v for i, v in expected[1].items()}, case
            elif outcome[0] == "unbounded":
                assert outcome[1] == str(VARIABLES[expected[1]]), case
            else:
                assert _conflict_problems(outcome[1], rows, disjunctions if asked else [], asked, pins) == [], case
        if memoised:
            assert outcomes[-1] == outcomes[-2], case       # a memo hit repeats its solve
    assert all(verdicts[kind, False] for kind in ("max", "infeasible", "unbounded")), verdicts
    assert verdicts["max", True] and verdicts["infeasible", True], verdicts


# ----- constructed regressions -------------------------------------------------------------------------------

TINY = F(1, 10 ** 10)       # below HiGHS's 1e-9 matrix tolerance: dropped from its model


@pytest.mark.parametrize("certifying", [False, True])
@pytest.mark.parametrize("memoised", [False, True])
def test_a_disjunction_holds_only_where_it_holds_exactly(certifying, memoised):
    """Maximise x0 with x0 <= 1, x1 pinned to -10^10, and x0 + 10^-10 x1 <= -2^-40 or <= -2^-39: the exact maximum is
    1 - 2^-40. At x0 = 1 both alternatives fail by 2^-40, which HiGHS's floats (x1's coefficient dropped) read as held.
    Master and #451 before this check returned x0 = 1 (the float residual 2^-40 was below `enforce`'s 1e-9, and the
    completion LP gave no exact point); memoised, the root's maximum comes from the plain solve's memo entry (warm) and
    the desiderata solve is then repeated (a hit)."""
    rows = [({0: F(1)}, F(1))]
    desiderata = _desiderata([[({0: F(1), 1: TINY}, -F(1, 2 ** k)) for k in (40, 39)]])
    pins = {1: F(-10 ** 10)}
    expected = ("max", {VARIABLES[0]: 1 - F(1, 2 ** 40), VARIABLES[1]: pins[1]})
    with _context(certifying, {} if memoised else None):
        if memoised:
            assert _axis(rows, (), [0], pins) == ("max", {VARIABLES[0]: F(1), VARIABLES[1]: pins[1]})
        assert [_axis(rows, desiderata, [0], pins) for _ in range(1 + memoised)] == [expected] * (1 + memoised)


def test_a_float_farkas_support_is_no_refutation():
    """x0 >= 1, x0 <= 10^-10 x1 is feasible (x1 = 10^10); HiGHS drops the 10^-10 and proposes the Farkas support of
    both rows. `_refute` repairs it exactly or finds no refutation (undecided, a ValueError), and caches no core. Master
    and #451 before this repair refuted the node and cached the core, pruning every later node holding both rows;
    `_solve_axis` on these rows is undecided (master raised Infeasible)."""
    elements = [[({0: F(-1)}, F(-1))], [({0: F(1), 1: -TINY}, F(0))]]
    cores = []
    with pytest.raises(ValueError, match="could not repair an infeasibility witness"):
        solve._refute(elements, [0, 1], N, {}, cores)
    assert cores == []
    assert _axis([row for (row,) in elements], (), [0], {}) == ("undecided",)


def test_carriers_decide_each_alternative_exactly():
    """`_carriers` keeps an alternative only where an exact point shows the piece feasible, and drops it only on an
    exact witness. x0 >= 1 with x0 <= 1 - 2^-40 is a tie in HiGHS's tolerance but infeasible: the second alternative
    is the carrier (master took the first). x0 >= 1 with x0 <= 10^-10 x1 is feasible though HiGHS calls it infeasible:
    undecided (master dropped it and, the other alternative infeasible too, reported no feasible choice)."""
    rows = [({0: F(-1)}, F(-1))]
    tie, wide = ({0: F(1)}, 1 - F(1, 2 ** 40)), ({0: F(1)}, F(2))
    assert sc._carriers(rows, N, {}, [[tie, wide]]) == [wide]
    with pytest.raises(CertificateValidationError, match="is not made exact"):
        sc._carriers(rows, N, {}, [[({0: F(1), 1: -TINY}, F(0)), ({0: F(1)}, F(0))]])


def test_carriers_refuse_a_piece_neither_proved_feasible_nor_infeasible():
    """Review: 1 + 2^-54 <= x <= 1 + 2^-53 is feasible, but HiGHS reads both bounds as 1, its point does not
    reconstruct exactly and no Farkas witness exists: `_carriers` refuses (loud), it does not guess either way."""
    rows = [({0: Fraction(-1)}, -(1 + Fraction(1, 2 ** 54))), ({0: Fraction(1)}, 1 + Fraction(1, 2 ** 53))]
    with pytest.raises(CertificateValidationError, match="not made exact"):
        sc._carriers(rows, 1, {}, [[({0: Fraction(1)}, Fraction(2))]])
