"""Shared affine and feasibility operations for parametric linear programs."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
from math import gcd, lcm

from .exponents import ZERO, Mono, is_envelope, is_mono
from .lp import TOL, Polyhedron, exact_dual, infeasibility_witness, rational_point, vertex
from .parametric import (Affine, Bound, ParameterRegion, ParametricBranch, ParametricFamily,
                         ParametricPin, ParametricRow)

_feasibility_cache: ContextVar[dict | None] = ContextVar("_feasibility_cache", default=None)
_work_budget: ContextVar[list[int] | None] = ContextVar("_work_budget", default=None)


def mutable_lp_state_active() -> bool:
    """Whether the shared `_feasibility_cache` or `_work_budget` is active."""
    return _feasibility_cache.get() is not None or _work_budget.get() is not None


class WorkBudgetExceeded(RuntimeError):
    """Deterministic exploration limit reached before the cone was covered."""

    def __init__(self, completed: int):
        self.completed = completed
        super().__init__(f"budget exhausted after {completed} work units")


def _charge_work() -> None:
    budget = _work_budget.get()
    if budget is None:
        return
    if budget[0] >= budget[1]:
        raise WorkBudgetExceeded(budget[0])
    budget[0] += 1


def _affine_scale(value: Fraction, form: Affine) -> Affine:
    return value * form[0], tuple(value * coefficient for coefficient in form[1])


def _affine_combination(terms: Sequence[tuple[Fraction | int, Affine]], k: int) -> Affine:
    """Σ coefficient·form over the shortest of k and the forms' lengths, each entry summed as integers over a running
    common denominator and normalised once; zero coefficients and entries are skipped (most entries are zero)."""
    size = min([k] + [len(form[1]) for _, form in terms]) + 1
    numerators = [0] * size
    denominators = [1] * size
    for coefficient, (constant, coefficients) in terms:
        if not coefficient:
            continue
        top, bottom = coefficient.as_integer_ratio()
        for index, value in enumerate((constant, *coefficients[:size - 1])):
            if not value:
                continue
            numerator, denominator = value.as_integer_ratio()
            denominator *= bottom
            current = denominators[index]
            if denominator == current:
                numerators[index] += top * numerator
            else:
                common = gcd(current, denominator)
                numerators[index] = (numerators[index] * (denominator // common)
                                     + top * numerator * (current // common))
                denominators[index] = current // common * denominator
    values = [ZERO if not numerator else Fraction(numerator) if denominator == 1 else Fraction(numerator, denominator)
              for numerator, denominator in zip(numerators, denominators)]
    return values[0], tuple(values[1:])


def _affine_difference(x: Affine, y: Affine) -> Affine:
    return _affine_combination(((1, x), (-1, y)), len(x[1]))


def _affine_slack(row: ParametricRow, forms: Sequence[Affine], k: int) -> Affine:
    """The row's bound minus its form evaluated on the affine map ``forms``."""
    return _affine_combination([(1, row.bound)] + [(-coefficient, forms[variable])
                                                   for variable, coefficient in row.form.items()], k)


def _affine_zero(k: int) -> Affine:
    return Fraction(0), (Fraction(0),) * k


def _primitive(form: Affine) -> Affine:
    """Remove the positive rational scale from an affine inequality normal."""
    values = (form[0],) + form[1]
    denominator = lcm(*(value.denominator for value in values))
    integers = tuple(value.numerator * (denominator // value.denominator) for value in values)
    divisor = gcd(*(abs(value) for value in integers))
    if not divisor:
        return form
    reduced = tuple(Fraction(value // divisor) for value in integers)
    return reduced[0], reduced[1:]


def _mono_affine(value: Mono, parameters: Sequence[str]) -> Affine:
    return Fraction(0), tuple(value.get(name) for name in parameters)


def _linear_bound(value: Bound, parameters: Sequence[str], point: Sequence[Fraction]) -> Affine:
    if isinstance(value, tuple):
        return value
    if is_mono(value):
        return _mono_affine(value, parameters)
    groups = [[(_mono_affine(term, parameters), term.at(dict(zip(parameters, point))))
               for term in group] for group in value.groups]
    minima = [min(group, key=lambda item: item[1]) for group in groups]
    return max(minima, key=lambda item: item[1])[0]


def _bound_cell(value: Bound, parameters: Sequence[str], point: Sequence[Fraction]) -> tuple[Affine, ...]:
    """Guards for one local linear piece of a symbolic bound."""
    if not is_envelope(value):
        return ()
    groups = [[(_mono_affine(term, parameters), term.at(dict(zip(parameters, point))))
               for term in group] for group in value.groups]
    minima = [min(group, key=lambda item: item[1]) for group in groups]
    winner_index = max(range(len(minima)), key=lambda index: minima[index][1])
    winner = minima[winner_index][0]
    guards = []
    guards.extend(_affine_difference(term, winner)
                  for term, _ in groups[winner_index])
    guards.extend(_affine_difference(winner, minimum)
                  for index, (minimum, _) in enumerate(minima) if index != winner_index)
    return tuple(dict.fromkeys(_primitive(guard) for guard in guards if any(guard[1])))


def _linear_cell(family: "ParametricFamily", point: Sequence[Fraction]) -> tuple["ParametricFamily", tuple[Affine, ...]]:
    values = [row.bound for row in family.rows] + [pin.value for pin in family.pins]
    values += [row.bound for group in family.disjunctions for branch in group for row in branch.rows]
    values += [pin.value for group in family.disjunctions for branch in group for pin in branch.pins]
    guards = tuple(dict.fromkeys(guard for value in values
                                 for guard in _bound_cell(value, family.parameters, point)))
    return _linear_family(family, point), guards


def _linear_family(family: "ParametricFamily", point: Sequence[Fraction]) -> "ParametricFamily":
    def row(item):
        return ParametricRow(item.form, _linear_bound(item.bound, family.parameters, point))

    def pin(item):
        return ParametricPin(item.variable, _linear_bound(item.value, family.parameters, point))

    disjunctions = tuple(tuple(ParametricBranch(tuple(row(item) for item in branch.rows),
                                                tuple(pin(item) for item in branch.pins))
                               for branch in group)
                         for group in family.disjunctions)
    return ParametricFamily(family.names, family.parameters, tuple(row(item) for item in family.rows),
                            tuple(pin(item) for item in family.pins), family.order, disjunctions)


def _has_symbolic_bounds(family: "ParametricFamily") -> bool:
    values = [row.bound for row in family.rows] + [pin.value for pin in family.pins]
    values += [row.bound for group in family.disjunctions for branch in group for row in branch.rows]
    values += [pin.value for group in family.disjunctions for branch in group for pin in branch.pins]
    return any(not isinstance(value, tuple) for value in values)


@contextmanager
def _memoised_feasibility() -> Iterator[None]:
    """Within the block each exact-content feasibility query (`_strict_witness`) is decided once; a nested block shares
    the outer one's answers."""
    if _feasibility_cache.get() is not None:
        yield
        return
    token = _feasibility_cache.set({})
    try:
        yield
    finally:
        _feasibility_cache.reset(token)


def _strict_feasible(inequalities: Sequence[tuple[tuple[Fraction, ...], Fraction, bool]]) -> bool:
    """Decide affine feasibility (`_strict_witness`)."""
    return _strict_witness(inequalities)[0] is not None


def _strict_witness(inequalities: Sequence[tuple[tuple[Fraction, ...], Fraction, bool]]
                    ) -> tuple[tuple[Fraction, ...] | None, frozenset[int]]:
    """(an exact point satisfying ``inequalities``, the strict ones strictly, or None where none does; the indices of
    the inequalities an exact certificate of none uses: every system holding them has none), reusing exact-content
    queries within `_memoised_feasibility`."""
    key = tuple(inequalities)
    cache = _feasibility_cache.get()
    if cache is not None and key in cache:
        return cache[key]
    result = _strict_witness_uncached(key)
    if cache is not None:
        cache[key] = result
    return result


def _strict_witness_uncached(inequalities: Sequence[tuple[tuple[Fraction, ...], Fraction, bool]]
                             ) -> tuple[tuple[Fraction, ...] | None, frozenset[int]]:
    """`_strict_witness` with an exactly certified maximum strict margin."""
    _charge_work()
    dimensions = len(inequalities[0][0]) if inequalities else 0
    margin = dimensions
    rows = []
    for coefficients, bound, strict in inequalities:
        form = {i: value for i, value in enumerate(coefficients) if value}
        if strict:
            form[margin] = Fraction(1)
        rows.append((form, bound))
    rows.extend((({margin: Fraction(-1)}, Fraction(0)),
                 ({margin: Fraction(1)}, Fraction(1))))
    polyhedron = Polyhedron(rows, dimensions + 1)
    result = polyhedron.maximize({margin: 1.0}, {})
    if result.status == "infeasible":      # a Farkas witness
        return None, frozenset(r for r in infeasibility_witness(rows, dimensions + 1, {}) if r < len(inequalities))
    if not result.optimal or result.x is None or result.dual is None:
        raise ValueError("strict-feasibility LP did not have a finite optimum")
    point = rational_point(rows, {}, result.x)
    if point[margin] > 0:       # a point: no dual needed
        return tuple(point[:dimensions]), frozenset()
    dual = exact_dual(rows, (), {margin: Fraction(1)}, result.dual[:len(rows)])
    bound = sum(value * rows[row][1] for row, value in dual.items())
    if bound > 0:      # a margin below the rounding's resolution: the exact vertex has it
        point = vertex(rows, {}, result.x)
        if point[margin] > 0:
            return tuple(point[:dimensions]), frozenset()
        raise ValueError("strict-feasibility primal and dual certificates disagree")
    return None, frozenset(r for r in dual if r < len(inequalities))        # the margin is at most bound <= 0


def _region_failures(region: ParameterRegion) -> list[tuple[tuple[tuple[Fraction, ...], Fraction, bool], ...]]:
    failures = []
    for constant, coefficients in region.nonnegative:
        failures.append(((coefficients, -constant, True),))  # form < 0
    for constant, coefficients in region.positive:
        failures.append(((coefficients, -constant, False),))  # form <= 0
    for constant, coefficients in region.equal:
        failures.append((
            (coefficients, -constant, True),
            (tuple(-value for value in coefficients), constant, True),
        ))
    return failures


def _region_inequalities(region: ParameterRegion):
    result = [(tuple(-value for value in coefficients), constant, False)
              for constant, coefficients in region.nonnegative]
    result += [(tuple(-value for value in coefficients), constant, True)
               for constant, coefficients in region.positive]
    for constant, coefficients in region.equal:
        result.append((coefficients, -constant, False))
        result.append((tuple(-value for value in coefficients), constant, False))
    return result


def _parameter_point(path, k: int) -> tuple[Fraction, ...] | None:
    """Return a rational point in a strict affine cell, using HiGHS only as a proposer."""
    from scipy.optimize import linprog

    bounds = [(0.0, None)] * k + [(0.0, 1.0)]
    a_ub, b_ub = [], []
    for coefficients, bound, strict in path:
        a_ub.append([float(value) for value in coefficients] + ([1.0] if strict else [0.0]))
        b_ub.append(float(bound))
    result = linprog([0.0] * k + [-1.0], A_ub=a_ub or None, b_ub=b_ub or None,
                     bounds=bounds, method="highs")
    if not result.success or result.x[-1] <= TOL:
        if _strict_feasible(path):
            # Equality-only cells need no margin; find any bounded point.
            result = linprog([0.0] * (k + 1), A_ub=a_ub or None, b_ub=b_ub or None,
                             bounds=bounds, method="highs")
        if not result.success:
            return None
    point = tuple(Fraction(float(value)).limit_denominator(10**6) for value in result.x[:k])
    if all(sum(a * b for a, b in zip(coefficients, point)) < bound if strict
           else sum(a * b for a, b in zip(coefficients, point)) <= bound
           for coefficients, bound, strict in path):
        return point
