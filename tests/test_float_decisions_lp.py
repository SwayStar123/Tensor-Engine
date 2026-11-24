"""Randomized differential tests of the LP verdicts HiGHS's floats used to decide, against an exact Fourier-Motzkin
reference over small rational LPs (rows tight or within 1e-8 / 1e-10 of the anchor point, coefficients below HiGHS's
1e-9 matrix tolerance, denominators beyond `lp.DENOMINATOR`): `uniqueness.Space` bounds without and with
disjunctions, `uniqueness._direction`, and `solve._lexicographic_solve`'s statuses and values, certifying and not. A
verdict agrees with the reference or is refused (`CertificateValidationError`: HiGHS's answer is not made exact)."""
import random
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


def lex_reference(rows, order, pins: dict):
    """The exact lexicographic maximum: ("infeasible",), ("unbounded", t) or ("max", values)."""
    fixed = dict(pins)
    if exact_max(rows, {}, fixed)[0] == "infeasible":
        return ("infeasible",)
    for t in order:
        status = exact_max(rows, {t: F(1)}, fixed)
        if status[0] == "unbounded":
            return ("unbounded", t)
        fixed[t] = status[1]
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


def _slack(rng: random.Random) -> Fraction:
    """Tight, within 1e-10 or 1e-8 (inside HiGHS's tolerances), or O(1)."""
    kind = rng.random()
    if kind < 0.3:
        return F(0)
    if kind < 0.5:
        return F(1, rng.randint(10 ** 10, 2 * 10 ** 10))
    if kind < 0.7:
        return F(1, rng.randint(10 ** 8, 2 * 10 ** 8))
    return F(rng.randint(1, 3000), rng.randint(1, 1500))


def _form(rng: random.Random, size: int | None = None) -> dict:
    return {i: _coefficient(rng) for i in rng.sample(range(N), size or rng.randint(1, N))}


def _anchor(rng: random.Random) -> list[Fraction]:
    return [F(rng.randint(-3000, 3000), rng.randint(1, 1500)) for _ in range(N)]


def _rows(rng: random.Random, x, count: int, sign: int = 1):
    """Rows through or near ``x`` (it satisfies them for sign 1; sign -1 may cut it off by a slack)."""
    return [(form, dot(form, x) + sign * _slack(rng)) for form in (_form(rng) for _ in range(count))]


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


def _affine_rows(rows):
    return [(Affine(Mono.of(width=-bound), tuple((VARIABLES[i], c) for i, c in form.items())), f"row {k}")
            for k, (form, bound) in enumerate(rows)]


def _lp_case(rng: random.Random):
    """Rows near an anchor (some cutting it off by a slack), an order and maybe a pin."""
    x = _anchor(rng)
    rows = _rows(rng, x, rng.randint(1, 3)) + _rows(rng, x, rng.randint(0, 2), -1)
    order = rng.sample(range(N), N)
    pins = {}
    if rng.random() < 0.3:
        pinned = order.pop()
        pins[pinned] = x[pinned]
    return rows, order, pins


@contextmanager
def _certifying(on: bool):
    token = solve._solve_certificates.set([] if on else None)
    try:
        yield
    finally:
        solve._solve_certificates.reset(token)


def _solve(rows, order, pins, certifying: bool):
    with _certifying(certifying):
        return solve._lexicographic_solve(_affine_rows(rows), VARIABLES, [VARIABLES[t] for t in order], "width",
                                          {VARIABLES[i]: v for i, v in pins.items()})


def test_infeasible_and_unbounded_are_exact():
    """`_lexicographic_solve`: Infeasible / Unbounded only where the reference says so, at the variable it says.
    Master raised Infeasible for x0 >= 1, x0 <= 1e-10 x1 (unbounded; HiGHS drops the 1e-10)."""
    rng = random.Random(4)
    raised = {"infeasible": 0, "unbounded": 0}
    for _ in range(300):
        rows, order, pins = case = _lp_case(rng)
        reference = lex_reference(rows, order, pins)
        try:
            _solve(rows, order, pins, certifying=False)
        except solve.Infeasible:
            assert reference[0] == "infeasible", case
            raised["infeasible"] += 1
        except solve.Unbounded as error:
            assert reference[0] == "unbounded", case
            assert error.reason.startswith(f"{VARIABLES[reference[1]]} is unbounded"), case
            raised["unbounded"] += 1
        except CertificateValidationError:
            pass
    assert raised["infeasible"] and raised["unbounded"]


@pytest.mark.parametrize("certifying", [True, False])
def test_solved_values_are_attained_exactly(certifying):
    """A returned solution is the exact lexicographic maximum, with certification off (`_probing`) too. Master, not
    certifying, returned x0 = -1e-10 for 0 <= x0 <= -1e-10 (a dual bound within 1e-7 of HiGHS's, never attained)."""
    rng = random.Random(5)
    solved = 0
    for _ in range(300):
        rows, order, pins = case = _lp_case(rng)
        reference = lex_reference(rows, order, pins)
        try:
            solution = _solve(rows, order, pins, certifying)
        except (solve.Infeasible, solve.Unbounded, CertificateValidationError):
            continue
        assert reference[0] == "max", case
        assert solution == {VARIABLES[i]: v for i, v in reference[1].items()}, case
        solved += 1
    assert solved
