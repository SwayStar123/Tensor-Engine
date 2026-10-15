"""HiGHS linear programs with exact rational certificate reconstruction and verification."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations, product
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

import highspy
import numpy as np

Row = tuple[dict[int, Fraction], Fraction]       # form . x <= bound
Affine = tuple[Fraction, tuple[Fraction, ...]]
DENOMINATOR = 1000
TOL = 1e-7


def _affine_add(left: Affine, right: Affine) -> Affine:
    return left[0] + right[0], tuple(a + b for a, b in zip(left[1], right[1]))


def _affine_scale(value: Fraction, form: Affine) -> Affine:
    return value * form[0], tuple(value * coefficient for coefficient in form[1])


def _affine_zero(k: int) -> Affine:
    return Fraction(0), (Fraction(0),) * k


@dataclass(frozen=True)
class ParametricRow:
    """An inequality ``form . x <= bound[0] + bound[1] . w``."""

    form: dict[int, Fraction]
    bound: Affine


@dataclass(frozen=True)
class ParametricPin:
    """An equality fixing one LP coordinate to an affine parameter form."""

    variable: int
    value: Affine


@dataclass(frozen=True)
class ParametricFamily:
    """An LP family whose constraint matrix is independent of its parameters."""

    names: tuple[str, ...]
    parameters: tuple[str, ...]
    rows: tuple[ParametricRow, ...]
    pins: tuple[ParametricPin, ...]
    order: tuple[int, ...]


@dataclass(frozen=True)
class ParameterRegion:
    """A relatively open polyhedral region in parameter space."""

    nonnegative: tuple[Affine, ...] = ()
    positive: tuple[Affine, ...] = ()
    equal: tuple[Affine, ...] = ()


@dataclass(frozen=True)
class RegionalCertificate:
    """A linear primal witness and exact stage duals on one region."""

    region: ParameterRegion
    primal: tuple[Affine, ...]
    duals: tuple[dict[int, Fraction], ...]
    stage_values: tuple[Affine, ...]


@dataclass(frozen=True)
class AtlasLeaf:
    """A split-tree leaf contained in one certified region."""

    certificate: int


@dataclass(frozen=True)
class AtlasEmpty:
    """A split-tree leaf whose path is exactly infeasible."""

    pass


@dataclass(frozen=True)
class AtlasSplit:
    """A three-way split on the sign of an affine form."""

    form: Affine
    negative: "AtlasTree"
    equal: "AtlasTree"
    positive: "AtlasTree"


AtlasTree = AtlasLeaf | AtlasEmpty | AtlasSplit


class _Uncovered(ValueError):
    def __init__(self, point: tuple[Fraction, ...]):
        self.point = point


@dataclass(frozen=True)
class ParametricAtlas:
    """Regional certificates with an exact orthant coverage proof."""

    regions: tuple[RegionalCertificate, ...]
    tree: AtlasTree


def verify_region(family: ParametricFamily, certificate: RegionalCertificate) -> list[str]:
    """Rebuild all affine primal, pin, and lexicographic dual identities."""
    problems: list[str] = []
    k = len(family.parameters)
    family_forms = ([row.bound for row in family.rows] + [pin.value for pin in family.pins])
    region_forms = (list(certificate.region.nonnegative) + list(certificate.region.positive)
                    + list(certificate.region.equal))
    if any(len(form[1]) != k for form in family_forms + list(certificate.primal)
           + list(certificate.stage_values) + region_forms):
        return ["affine form has the wrong parameter dimension"]
    if any(variable < 0 or variable >= len(family.names)
           for row in family.rows for variable in row.form):
        return ["row refers to an absent variable"]
    if any(pin.variable < 0 or pin.variable >= len(family.names) for pin in family.pins):
        return ["pin refers to an absent variable"]
    if any(target < 0 or target >= len(family.names) for target in family.order):
        return ["objective order refers to an absent variable"]
    if len({pin.variable for pin in family.pins}) != len(family.pins):
        return ["family pins a variable more than once"]
    if len(set(family.order)) != len(family.order):
        return ["objective order repeats a variable"]
    if len(certificate.primal) != len(family.names):
        return ["primal map has the wrong dimension"]
    if len(certificate.duals) != len(family.order):
        problems.append("stage dual count differs from the objective order")
    if len(certificate.stage_values) != len(family.order):
        problems.append("stage value count differs from the objective order")
    forms = certificate.primal
    for pin in family.pins:
        if pin.variable >= len(forms) or forms[pin.variable] != pin.value:
            problems.append(f"pin {family.names[pin.variable]} is not reproduced by the primal map")
    slacks: list[Affine] = []
    for row in family.rows:
        used = _affine_zero(k)
        for variable, coefficient in row.form.items():
            used = _affine_add(used, _affine_scale(coefficient, forms[variable]))
        slacks.append(_affine_add(row.bound, _affine_scale(Fraction(-1), used)))
    assumptions = _region_inequalities(certificate.region)
    for row, slack in enumerate(slacks):
        if _strict_feasible(assumptions + [(slack[1], -slack[0], True)]):
            problems.append(f"row {row} feasibility is not a region guard")
    fixed = {pin.variable for pin in family.pins}
    for stage, (target, dual) in enumerate(zip(family.order, certificate.duals)):
        name = family.names[target]
        if any(row < 0 or row >= len(family.rows) for row in dual):
            problems.append(f"stage {name}: dual refers to an absent row")
            continue
        if any(value < 0 for value in dual.values()):
            problems.append(f"stage {name}: negative dual multiplier")
        combined = _combination([(row.form, Fraction(0)) for row in family.rows], dual)
        combined[target] = combined.get(target, Fraction(0)) - 1
        residual = {i: value for i, value in combined.items() if i not in fixed and value}
        if residual:
            problems.append(f"stage {name}: dual leaves free coefficients {residual}")
        bound = _affine_zero(k)
        for row, multiplier in dual.items():
            bound = _affine_add(bound, _affine_scale(multiplier, family.rows[row].bound))
        for variable, coefficient in combined.items():
            bound = _affine_add(bound, _affine_scale(-coefficient, forms[variable]))
        if stage >= len(certificate.stage_values) or certificate.stage_values[stage] != forms[target]:
            problems.append(f"stage {name}: value is not the primal objective map")
        if stage < len(certificate.stage_values) and bound != certificate.stage_values[stage]:
            problems.append(f"stage {name}: primal and dual affine values differ")
        fixed.add(target)
    return problems


def _strict_feasible(inequalities: Sequence[tuple[tuple[Fraction, ...], Fraction, bool]]) -> bool:
    """Decide rational affine feasibility by strict Fourier--Motzkin elimination."""
    system = list(inequalities)
    dimensions = len(system[0][0]) if system else 0
    for column in reversed(range(dimensions)):
        positive = [item for item in system if item[0][column] > 0]
        negative = [item for item in system if item[0][column] < 0]
        zero = [item for item in system if item[0][column] == 0]
        reduced = [(coefficients[:column] + coefficients[column + 1:], bound, strict)
                   for coefficients, bound, strict in zero]
        for upper in positive:
            for lower in negative:
                up_scale = -lower[0][column]
                low_scale = upper[0][column]
                coefficients = tuple(up_scale * a + low_scale * b
                                     for a, b in zip(upper[0], lower[0]))
                coefficients = coefficients[:column] + coefficients[column + 1:]
                reduced.append((coefficients, up_scale * upper[1] + low_scale * lower[1],
                                upper[2] or lower[2]))
        system = reduced
    return not any(bound < 0 or (strict and bound == 0) for _, bound, strict in system)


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


def verify_atlas(family: ParametricFamily,
                 atlas: ParametricAtlas | Sequence[RegionalCertificate]) -> list[str]:
    """Verify regional identities and exact coverage of the nonnegative orthant."""
    certificates = atlas.regions if isinstance(atlas, ParametricAtlas) else tuple(atlas)
    problems: list[str] = []
    for index, certificate in enumerate(certificates):
        problems.extend(f"region {index}: {problem}" for problem in verify_region(family, certificate))
    if not certificates:
        return problems + ["atlas does not cover the nonnegative parameter cone"]
    if isinstance(atlas, ParametricAtlas):
        orthant = [
            (tuple(Fraction(-1) if i == j else Fraction(0)
                   for i in range(len(family.parameters))), Fraction(0), False)
            for j in range(len(family.parameters))
        ]

        def visit(node: AtlasTree, path, where: str):
            if isinstance(node, AtlasEmpty):
                if _strict_feasible(orthant + path):
                    problems.append(f"{where}: split-tree empty leaf is feasible")
                return
            if isinstance(node, AtlasLeaf):
                if node.certificate < 0 or node.certificate >= len(certificates):
                    problems.append(f"{where}: split-tree leaf refers to an absent region")
                    return
                region = certificates[node.certificate].region
                failures = [[(form[1], -form[0], True)] for form in region.nonnegative]
                failures += [[(form[1], -form[0], False)] for form in region.positive]
                failures += [[(form[1], -form[0], True),
                              (tuple(-x for x in form[1]), form[0], True)]
                             for form in region.equal]
                for alternatives in failures:
                    if any(_strict_feasible(orthant + path + [choice])
                           for choice in alternatives):
                        problems.append(
                            f"{where}: split-tree leaf is not inside region {node.certificate}")
                        return
                return
            constant, coefficients = node.form
            negative = (coefficients, -constant, True)
            positive = (tuple(-x for x in coefficients), constant, True)
            at_most = (tuple(-x for x in coefficients), constant, False)
            at_least = (coefficients, -constant, False)
            visit(node.negative, path + [negative], where + "/negative")
            visit(node.equal, path + [at_most, at_least], where + "/equal")
            visit(node.positive, path + [positive], where + "/positive")

        visit(atlas.tree, [], "root")
        return problems
    choices = [_region_failures(certificate.region) for certificate in certificates]
    if any(not failures for failures in choices):
        return problems
    nonnegative = [
        (tuple(Fraction(-1) if i == j else Fraction(0) for i in range(len(family.parameters))),
         Fraction(0), False)
        for j in range(len(family.parameters))
    ]
    for selected in product(*choices):
        for alternatives in product(*selected):
            if _strict_feasible(nonnegative + list(alternatives)):
                problems.append("atlas does not cover the nonnegative parameter cone")
                return problems
    return problems


def _rank(equations: Sequence[tuple[dict[int, Fraction], Fraction]], n: int) -> int:
    matrix = [[form.get(i, Fraction(0)) for i in range(n)] for form, _ in equations]
    rank = 0
    for column in range(n):
        pivot = next((row for row in range(rank, len(matrix)) if matrix[row][column]), None)
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        scale = matrix[rank][column]
        matrix[rank] = [value / scale for value in matrix[rank]]
        for row in range(len(matrix)):
            if row != rank and matrix[row][column]:
                scale = matrix[row][column]
                matrix[row] = [a - scale * b for a, b in zip(matrix[row], matrix[rank])]
        rank += 1
    return rank


def _point_in_region(region: ParameterRegion, point: Sequence[Fraction]) -> bool:
    at = lambda form: form[0] + sum(a * b for a, b in zip(form[1], point))
    return (all(at(form) >= 0 for form in region.nonnegative)
            and all(at(form) > 0 for form in region.positive)
            and all(at(form) == 0 for form in region.equal))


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
    return None


def _solve_region(family: ParametricFamily, parameter: tuple[Fraction, ...]) -> RegionalCertificate:
    n = len(family.names)
    rows = [(row.form, row.bound[0] + sum(a * b for a, b in zip(row.bound[1], parameter)))
            for row in family.rows]
    fixed = {pin.variable: pin.value[0] + sum(a * b for a, b in zip(pin.value[1], parameter))
             for pin in family.pins}
    polyhedron = Polyhedron(rows, n)
    duals = []
    point = None
    for target in family.order:
        result = polyhedron.maximize({target: 1.0}, fixed)
        if not result.optimal or result.x is None or result.dual is None:
            raise ValueError(f"stage {family.names[target]} is {result.status} at {parameter}")
        point = rational_point(rows, fixed, result.x)
        duals.append(exact_dual(rows, n, set(fixed), target, result.dual[:len(rows)]))
        fixed[target] = point[target]
    if point is None:
        result = polyhedron.maximize({}, fixed)
        if not result.optimal or result.x is None:
            raise ValueError(f"family is {result.status} at {parameter}")
        point = rational_point(rows, fixed, result.x)

    equations = [({pin.variable: Fraction(1)}, pin.value) for pin in family.pins]
    tight = [index for index, (form, bound) in enumerate(rows)
             if sum(value * point[i] for i, value in form.items()) == bound]
    needed = n - _rank([(form, value[0]) for form, value in equations], n)
    chosen = next((choice for choice in combinations(tight, needed)
                   if _rank([(form, value[0]) for form, value in equations]
                            + [rows[index] for index in choice], n) == n), None)
    if chosen is None:
        raise ValueError(f"optimal face at {parameter} does not define a unique primal map")
    symbolic = equations + [(family.rows[index].form, family.rows[index].bound) for index in chosen]
    primal = []
    for variable in range(n):
        values = []
        for coordinate in range(len(family.parameters) + 1):
            numeric = [(form, bound[0] if coordinate == 0 else bound[1][coordinate - 1])
                       for form, bound in symbolic]
            solution = _solve_exact(numeric, list(range(n)))
            if solution is None:
                raise ValueError("singular optimal basis")
            values.append(solution[variable])
        primal.append((values[0], tuple(values[1:])))
    slacks = []
    for row in family.rows:
        used = _affine_zero(len(parameter))
        for variable, coefficient in row.form.items():
            used = _affine_add(used, _affine_scale(coefficient, primal[variable]))
        slacks.append(_affine_add(row.bound, _affine_scale(Fraction(-1), used)))
    stage_values = tuple(primal[target] for target in family.order)
    return RegionalCertificate(ParameterRegion(nonnegative=tuple(slacks)), tuple(primal),
                               tuple(duals), stage_values)


def _split_tree(forms: tuple[Affine, ...], certificates: Sequence[RegionalCertificate], k: int,
                index: int = 0, path=()) -> AtlasTree:
    if not _strict_feasible(list(path)):
        return AtlasEmpty()
    if index == len(forms):
        point = _parameter_point(path, k)
        if point is None:
            return AtlasEmpty()
        match = next((i for i, certificate in enumerate(certificates)
                      if _point_in_region(certificate.region, point)), None)
        if match is None:
            raise _Uncovered(point)
        return AtlasLeaf(match)
    form = forms[index]
    constant, coefficients = form
    negative = (coefficients, -constant, True)
    positive = (tuple(-x for x in coefficients), constant, True)
    at_most = (tuple(-x for x in coefficients), constant, False)
    at_least = (coefficients, -constant, False)
    return AtlasSplit(
        form,
        _split_tree(forms, certificates, k, index + 1, path + (negative,)),
        _split_tree(forms, certificates, k, index + 1, path + (at_most, at_least)),
        _split_tree(forms, certificates, k, index + 1, path + (positive,)),
    )


def explore(family: ParametricFamily) -> ParametricAtlas:
    """Discover exact regional bases until their guards cover the parameter orthant."""
    k = len(family.parameters)
    certificates: list[RegionalCertificate] = []
    pending = [tuple(Fraction(0) for _ in range(k)), tuple(Fraction(1) for _ in range(k))]
    while pending:
        point = pending.pop()
        if any(_point_in_region(certificate.region, point) for certificate in certificates):
            continue
        certificates.append(_solve_region(family, point))
        forms = tuple(dict.fromkeys(
            form for certificate in certificates for form in certificate.region.nonnegative
            if form[0] or any(form[1])
        ))
        orthant = tuple(
            (tuple(Fraction(-1) if i == j else Fraction(0) for i in range(k)),
             Fraction(0), False)
            for j in range(k)
        )
        try:
            tree = _split_tree(forms, certificates, k, path=orthant)
        except _Uncovered as error:
            pending.append(error.point)
            continue
        atlas = ParametricAtlas(tuple(certificates), tree)
        problems = verify_atlas(family, atlas)
        if problems:
            raise ValueError("invalid explored atlas: " + "; ".join(problems))
        return atlas
    raise ValueError("could not cover the parameter cone")


@dataclass
class Certificate:
    """Exact lexicographic LP certificate; rows after base_row_count restrict it to a union piece."""

    label: str
    names: list[str]
    whys: list[str]
    rows: list[Row]
    pins: list[int]
    point: list[Fraction]
    steps: list[tuple[int, dict[int, Fraction]]]
    disjunctions: list[list[Row]] = field(default_factory=list)
    levels: list[Fraction] = field(default_factory=list)
    disjunction_whys: list[str] = field(default_factory=list)
    frozen: list[int] = field(default_factory=list)
    loss: list[int] = field(default_factory=list)
    objectives: list[int] = field(default_factory=list)
    pin_values: dict[int, Fraction] = field(default_factory=dict)
    weights: dict[str, Fraction] = field(default_factory=dict)
    infeasible: dict[int, Fraction] = field(default_factory=dict)
    samples: dict[str, Fraction] = field(default_factory=dict)
    sample_inputs: dict[str, dict[int, Fraction]] = field(default_factory=dict)
    base_row_count: int | None = None

    @property
    def order(self) -> list[int]:
        return [target for target, _ in self.steps]


@dataclass
class SearchNode:
    """One node of an exhaustive disjunction search."""

    split: int | None = None
    children: list["SearchNode"] = field(default_factory=list)
    leaf: Certificate | None = None


@dataclass
class SearchCertificate:
    """An exhaustive search tree and the result selected from its feasible leaves."""

    label: str
    names: list[str]
    whys: list[str]
    rows: list[Row]
    objectives: list[int]
    pin_values: dict[int, Fraction]
    disjunctions: list[list[Row]]
    disjunction_whys: list[str]
    tree: SearchNode
    result: list[Fraction] | None
    levels: list[Fraction] = field(default_factory=list)
    weights: dict[str, Fraction] = field(default_factory=dict)
    samples: dict[str, Fraction] = field(default_factory=dict)
    sample_inputs: dict[str, dict[int, Fraction]] = field(default_factory=dict)

    @property
    def point(self) -> list[Fraction]:
        """The accepted result; rejected searches have no returned point."""
        return self.result or []


def _solve_exact(equations: list[tuple[dict[int, Fraction], Fraction]], unknowns: list[int]) -> dict[int, Fraction] | None:
    """Solve sparse rational equations, setting free unknowns to zero."""
    column = {unknown: i for i, unknown in enumerate(unknowns)}
    matrix = [[Fraction(0)] * (len(unknowns) + 1) for _ in equations]
    for r, (form, rhs) in enumerate(equations):
        for unknown, coefficient in form.items():
            matrix[r][column[unknown]] += coefficient
        matrix[r][-1] = rhs
    pivots = []
    row = 0
    for col in range(len(unknowns)):
        pivot = next((r for r in range(row, len(matrix)) if matrix[r][col]), None)
        if pivot is None:
            continue
        matrix[row], matrix[pivot] = matrix[pivot], matrix[row]
        scale = matrix[row][col]
        matrix[row] = [value / scale for value in matrix[row]]
        for r in range(len(matrix)):
            if r != row and matrix[r][col]:
                scale = matrix[r][col]
                matrix[r] = [a - scale * b for a, b in zip(matrix[r], matrix[row])]
        pivots.append(col)
        row += 1
    if any(values[-1] and not any(values[:-1]) for values in matrix):
        return None
    solution = {unknown: Fraction(0) for unknown in unknowns}
    for r, col in enumerate(pivots):
        solution[unknowns[col]] = matrix[r][-1]
    return solution


def _combination(rows: Sequence[Row], dual: dict[int, Fraction]) -> dict[int, Fraction]:
    result: dict[int, Fraction] = {}
    for r, multiplier in dual.items():
        for i, coefficient in rows[r][0].items():
            result[i] = result.get(i, Fraction(0)) + multiplier * coefficient
    return result


def exact_dual(rows: Sequence[Row], n: int, fixed: set[int], target: int,
               multipliers: Sequence[float]) -> dict[int, Fraction]:
    """Rationalise a HiGHS dual, repairing its support by exact elimination."""
    dual = {r: Fraction(float(value)).limit_denominator(DENOMINATOR)
            for r, value in enumerate(multipliers) if value > TOL}

    def residual(candidate):
        combined = _combination(rows, candidate)
        combined[target] = combined.get(target, Fraction(0)) - 1
        return {i: value for i, value in combined.items() if i not in fixed and value}

    if not residual(dual) and all(value >= 0 for value in dual.values()):
        return dual
    support = sorted(dual)
    equations = []
    for i in range(n):
        if i in fixed:
            continue
        equation = {r: rows[r][0][i] for r in support if i in rows[r][0]}
        rhs = Fraction(1) if i == target else Fraction(0)
        if equation or rhs:
            equations.append((equation, rhs))
    repaired = _solve_exact(equations, support)
    if repaired is None or any(value < 0 for value in repaired.values()):
        raise ValueError("could not repair dual multipliers")
    return {r: value for r, value in repaired.items() if value}


def rational_point(rows: Sequence[Row], fixed: dict[int, Fraction], values: Sequence[float]) -> list[Fraction]:
    """Rationalise a solver point and repair its free coordinates exactly when rounding breaks feasibility."""
    n = len(values)
    point = [fixed[i] if i in fixed else Fraction(float(values[i])).limit_denominator(DENOMINATOR) for i in range(n)]
    if all(sum(c * point[i] for i, c in form.items()) <= bound for form, bound in rows):
        return point
    slack = [float(bound) - sum(float(c) * values[i] for i, c in form.items()) for form, bound in rows]
    free = [i for i in range(n) if i not in fixed]
    equations = [({i: c for i, c in form.items() if i in free},
                  bound - sum(c * fixed[i] for i, c in form.items() if i in fixed))
                 for (form, bound), gap in zip(rows, slack) if abs(gap) < TOL]
    repaired = _solve_exact(equations, free)
    if repaired is None:
        raise ValueError("could not reconstruct exact primal point")
    point = [fixed[i] if i in fixed else repaired[i] for i in range(n)]
    if any(sum(c * point[i] for i, c in form.items()) > bound for form, bound in rows):
        raise ValueError("reconstructed primal point is infeasible")
    return point


def infeasibility_witness(rows: Sequence[Row], n: int,
                          fixed: dict[int, Fraction]) -> dict[int, Fraction]:
    """Return an exact Farkas witness that ``rows`` are infeasible with ``fixed`` coordinates."""
    from scipy.optimize import linprog

    free = [i for i in range(n) if i not in fixed]
    adjusted = [bound - sum(form.get(i, Fraction(0)) * value for i, value in fixed.items())
                for form, bound in rows]
    equalities = [[float(form.get(i, 0)) for r, (form, _) in enumerate(rows)] for i in free]
    equalities.append([float(value) for value in adjusted])
    result = linprog([0.0] * len(rows), A_eq=equalities,
                     b_eq=[0.0] * len(free) + [-1.0], bounds=(0, None), method="highs")
    if not result.success:
        raise ValueError("could not construct an infeasibility witness")
    support = [r for r, value in enumerate(result.x) if value > TOL]
    equations = []
    for i in free:
        equations.append(({r: rows[r][0].get(i, Fraction(0)) for r in support}, Fraction(0)))
    equations.append(({r: adjusted[r] for r in support}, Fraction(-1)))
    repaired = _solve_exact(equations, support)
    if repaired is None or any(value < 0 for value in repaired.values()):
        raise ValueError("could not repair an infeasibility witness")
    return {r: value for r, value in repaired.items() if value}


def verify(certificate: Certificate | SearchCertificate, *, rows: Sequence[Row] | None = None,
           objectives: Sequence[int] | None = None, pins: dict[int, Fraction] | None = None,
           piece: bool = False) -> list[str]:
    """Check exact LP or exhaustive search optimality; piece=True checks only the selected rows."""
    if isinstance(certificate, SearchCertificate):
        return _verify_search(certificate, rows=rows, objectives=objectives, pins=pins)
    problems = []
    if not piece and certificate.base_row_count is not None and certificate.base_row_count < len(certificate.rows):
        problems.append("piece certificate: union optimality requires a matching union proof")
    point = certificate.point
    expected_rows = list(rows) if rows is not None else certificate.rows
    expected_objectives = list(objectives) if objectives is not None else certificate.objectives
    expected_pins = pins if pins is not None else certificate.pin_values
    if certificate.rows != expected_rows:
        problems.append("certificate rows differ from the solve request")
    for k, alternatives in enumerate(certificate.disjunctions):
        why = certificate.disjunction_whys[k] if k < len(certificate.disjunction_whys) else str(k)
        residuals = [bound - sum(coefficient * point[i] for i, coefficient in form.items())
                     for form, bound in alternatives]
        if not any(residual >= 0 for residual in residuals):
            problems.append(f"disjunction {why} has no satisfied alternative")
    if any(level > 0 for level in certificate.levels):
        problems.append("certificate has a positive desideratum violation level")
    if certificate.pin_values != expected_pins:
        problems.append("certificate pin values differ from the solve request")
    if certificate.infeasible:
        combined = _combination(certificate.rows, certificate.infeasible)
        if any(value < 0 for value in certificate.infeasible.values()):
            problems.append("infeasibility witness has a negative multiplier")
        if any(value for i, value in combined.items() if i not in expected_pins):
            problems.append("infeasibility witness leaves free coefficients")
        bound = sum(value * certificate.rows[r][1] for r, value in certificate.infeasible.items())
        bound -= sum(combined.get(i, Fraction(0)) * value for i, value in expected_pins.items())
        if bound >= 0:
            problems.append("infeasibility witness does not prove a contradiction")
        return problems
    if certificate.order != expected_objectives:
        problems.append(f"objective stages {certificate.order} != requested {expected_objectives}")
    if set(certificate.pins) != set(expected_pins):
        problems.append("certificate pins differ from the solve request")
    for i, value in expected_pins.items():
        if i >= len(point) or point[i] != value:
            problems.append(f"pin {i}: certificate value differs from requested {value}")
    for r, (form, bound) in enumerate(certificate.rows):
        if sum(c * point[i] for i, c in form.items()) > bound:
            problems.append(f"row {r} ({certificate.whys[r]}) violated")
    fixed = set(certificate.pins)
    for target, dual in certificate.steps:
        name = certificate.names[target]
        if any(value < 0 for value in dual.values()):
            problems.append(f"stage {name}: negative dual multiplier")
        combined = _combination(certificate.rows, dual)
        combined[target] = combined.get(target, Fraction(0)) - 1
        residual = {i: value for i, value in combined.items() if i not in fixed and value}
        if residual:
            problems.append(f"stage {name}: dual leaves free coefficients {residual}")
        dual_value = sum(value * certificate.rows[r][1] for r, value in dual.items())
        dual_value -= sum(value * point[i] for i, value in combined.items())
        if dual_value != point[target]:
            problems.append(f"stage {name}: primal {point[target]} != dual {dual_value}")
        fixed.add(target)
    return problems


def search_check(certificate: SearchCertificate) -> bool:
    """Faithful Python transcription of Lean's ``Solver.searchCheck``."""
    pins = sorted(certificate.pin_values)

    def at(point: list[Fraction], i: int) -> Fraction:
        return point[i] if i < len(point) else Fraction(0)

    def holds(row: Row, point: list[Fraction]) -> bool:
        form, bound = row
        return sum(coefficient * at(point, i) for i, coefficient in form.items()) <= bound

    def lex_le(left: list[Fraction], right: list[Fraction]) -> bool:
        for i in certificate.objectives:
            if at(left, i) != at(right, i):
                return at(left, i) < at(right, i)
        return True

    feasible: list[list[Fraction]] = []

    def tree_ok(node: SearchNode, remaining: list[int], rows: list[Row], fuel: int) -> bool:
        if fuel == 0:
            return False
        if node.leaf is not None:
            leaf = node.leaf
            if node.split is not None or node.children or leaf.rows != rows or leaf.pins != pins:
                return False
            if leaf.pins != sorted(leaf.pin_values) or leaf.pin_values != certificate.pin_values:
                return False
            if any(at(leaf.point, i) != value for i, value in certificate.pin_values.items()):
                return False
            if leaf.infeasible:
                if leaf.steps:
                    return False
            elif leaf.order != certificate.objectives:
                return False
            problems = verify(leaf, rows=rows, objectives=certificate.objectives, pins=certificate.pin_values)
            if problems:
                return False
            if not leaf.infeasible:
                feasible.append(leaf.point)
            return True
        if node.split is None or node.split not in remaining or node.split >= len(certificate.disjunctions):
            return False
        alternatives = certificate.disjunctions[node.split]
        if len(node.children) != len(alternatives):
            return False
        rest = list(remaining)
        rest.remove(node.split)
        return all(tree_ok(child, rest, rows + [alternative], fuel - 1)
                   for alternative, child in zip(alternatives, node.children))

    if not tree_ok(certificate.tree, list(range(len(certificate.disjunctions))), certificate.rows, 1000):
        return False
    if certificate.result is None:
        return not feasible
    result = certificate.result
    return (all(holds(row, result) for row in certificate.rows)
            and all(any(holds(row, result) for row in alternatives) for alternatives in certificate.disjunctions)
            and all(at(result, i) == value for i, value in certificate.pin_values.items())
            and all(lex_le(point, result) for point in feasible))


def _verify_search(certificate: SearchCertificate, *, rows: Sequence[Row] | None,
                   objectives: Sequence[int] | None, pins: dict[int, Fraction] | None) -> list[str]:
    """Rebuild every leaf request from the root request and its split path."""
    problems: list[str] = []
    expected_rows = list(rows) if rows is not None else certificate.rows
    expected_objectives = list(objectives) if objectives is not None else certificate.objectives
    expected_pins = pins if pins is not None else certificate.pin_values
    if certificate.rows != expected_rows:
        problems.append("search rows differ from the solve request")
    feasible: list[list[Fraction]] = []

    def visit(node: SearchNode, path_rows: list[Row], remaining: tuple[int, ...], where: str) -> None:
        if node.leaf is not None:
            if node.split is not None or node.children:
                problems.append(f"{where}: leaf also contains a split")
            leaf_problems = verify(node.leaf, rows=path_rows, objectives=expected_objectives, pins=expected_pins)
            for disjunction in remaining if certificate.result is not None and not node.leaf.infeasible else ():
                alternatives = certificate.disjunctions[disjunction]
                if not any(sum(c * node.leaf.point[i] for i, c in form.items()) <= bound
                           for form, bound in alternatives):
                    leaf_problems.append(
                        f"remaining disjunction {certificate.disjunction_whys[disjunction]} has no satisfied alternative")
            problems.extend(f"{where}: {problem}" for problem in leaf_problems)
            if not node.leaf.infeasible and not leaf_problems:
                feasible.append(node.leaf.point)
            return
        if node.split is None:
            problems.append(f"{where}: node has neither a split nor a leaf")
            return
        if node.split not in remaining:
            problems.append(f"{where}: split {node.split} is absent or repeated")
            return
        alternatives = certificate.disjunctions[node.split]
        if len(node.children) != len(alternatives):
            problems.append(f"{where}: split {node.split} has {len(node.children)} children, expected {len(alternatives)}")
        rest = tuple(item for item in remaining if item != node.split)
        for alternative, child in zip(alternatives, node.children):
            visit(child, path_rows + [alternative], rest, f"{where}/{node.split}")

    visit(certificate.tree, list(expected_rows), tuple(range(len(certificate.disjunctions))), "root")
    if certificate.result is None:
        if feasible:
            problems.append("rejected search contains a feasible leaf")
    elif not feasible:
        problems.append("accepted search contains no feasible leaf")
    else:
        winner = max(feasible, key=lambda point: tuple(point[i] for i in expected_objectives))
        if len(certificate.result) != len(certificate.names):
            problems.append("search result has the wrong dimension")
        elif any(certificate.result[i] != value for i, value in expected_pins.items()):
            problems.append("search result differs from a requested pin")
        elif any(sum(c * certificate.result[i] for i, c in form.items()) > bound
                 for form, bound in expected_rows):
            problems.append("search result violates a requested row")
        elif any(not any(sum(c * certificate.result[i] for i, c in form.items()) <= bound
                         for form, bound in alternatives)
                 for alternatives in certificate.disjunctions):
            problems.append("search result violates a disjunction")
        elif any(certificate.result[i] != winner[i] for i in expected_objectives):
            problems.append("search result differs from the certified maximum over feasible leaves")
        residuals = [max(bound - sum(c * certificate.result[i] for i, c in form.items())
                         for form, bound in alternatives)
                     for alternatives in certificate.disjunctions]
        if certificate.levels != residuals:
            problems.append("search levels differ from the result residuals")
    return problems


def _sparse():
    from scipy import sparse

    return sparse


@dataclass
class Result:
    status: str                       # "optimal", "unbounded" or "infeasible"
    value: float | None = None        # the maximum
    x: np.ndarray | None = None       # a point attaining it
    dual: np.ndarray | None = None    # row multipliers (rows, extra, equalities); only inequality multipliers are nonnegative

    @property
    def optimal(self) -> bool:
        return self.status == "optimal"


class Polyhedron:
    """``rows`` over ``n`` variables."""

    def __init__(self, rows: Sequence[Row], n: int):
        self.n = n
        self.rows = list(rows)
        self._matrix = self._csr(self.rows, n)
        self._upper = np.array([float(bound) for _, bound in self.rows])

    @staticmethod
    def _csr(rows: Sequence[Row], n: int) -> csr_matrix:
        sparse = _sparse()
        indptr, indices, data = [0], [], []
        for form, _ in rows:
            for i, c in form.items():
                indices.append(i)
                data.append(float(c))
            indptr.append(len(indices))
        return sparse.csr_matrix((data, indices, indptr), shape=(len(rows), n))

    def maximize(self, objective: dict[int, float], fixed: dict[int, Fraction | float] | None = None,
                 extra: Sequence[Row] = (), equalities: Sequence[Row] = ()) -> Result:
        """Return the optimum, primal point and row multipliers; equality multipliers are signed."""
        n = self.n
        matrix, upper = self._matrix, self._upper
        if extra or equalities:
            sparse = _sparse()
            added = list(extra) + list(equalities)
            matrix = sparse.vstack([matrix, self._csr(added, n)], format="csr")
            upper = np.concatenate([upper, [float(bound) for _, bound in added]])
        inf = highspy.kHighsInf
        lower_bounds = np.full(n, -inf)
        upper_bounds = np.full(n, inf)
        for i, value in (fixed or {}).items():
            lower_bounds[i] = upper_bounds[i] = float(value)
        cost = np.zeros(n)
        for i, c in objective.items():
            cost[i] = -float(c)
        csc = matrix.tocsc()
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = n, matrix.shape[0]
        lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, lower_bounds, upper_bounds
        row_lower = np.full(matrix.shape[0], -inf)
        if equalities:
            row_lower[-len(equalities):] = upper[-len(equalities):]
        lp.row_lower_, lp.row_upper_ = row_lower, upper
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = csc.indptr, csc.indices, csc.data
        model = highspy.Highs()
        model.setOptionValue("output_flag", False)
        model.passModel(lp)
        status = highs_status(model)
        if status == highspy.HighsModelStatus.kUnbounded:
            return Result("unbounded")
        if status != highspy.HighsModelStatus.kOptimal:
            return Result("infeasible")
        solution = model.getSolution()
        dual = -np.array(solution.row_dual)
        inequalities = len(self.rows) + len(extra)
        dual[:inequalities] = np.maximum(dual[:inequalities], 0.0)
        return Result("optimal", -float(model.getInfo().objective_function_value), np.array(solution.col_value), dual)


def highs_status(model: highspy.Highs) -> highspy.HighsModelStatus:
    """Run HiGHS, distinguishing an unbounded model from an infeasible one."""
    model.run()
    status = model.getModelStatus()
    if status == highspy.HighsModelStatus.kUnknown:
        model.clearSolver()  # Retry the unchanged LP without the previous objective's basis.
        model.run()
        status = model.getModelStatus()
    if status != highspy.HighsModelStatus.kUnboundedOrInfeasible:
        return status
    objective = model.getLp().col_cost_
    model.changeColsCost(len(objective), np.arange(len(objective), dtype=np.int32), np.zeros(len(objective)))
    model.run()
    feasible = model.getModelStatus() == highspy.HighsModelStatus.kOptimal
    model.changeColsCost(len(objective), np.arange(len(objective), dtype=np.int32), np.array(objective))
    return highspy.HighsModelStatus.kUnbounded if feasible else highspy.HighsModelStatus.kInfeasible
