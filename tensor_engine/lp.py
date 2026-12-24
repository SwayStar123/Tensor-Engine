"""HiGHS linear programs with exact rational certificate reconstruction and verification."""
from __future__ import annotations

import functools
import threading
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from math import lcm

import highspy
import numpy as np

from .checks import Guarded, Passed, guard
from .errors import CertificateValidationError

Row = tuple[dict[int, Fraction], Fraction]       # form . x <= bound
DENOMINATOR = 1000
TOL = 1e-7


@dataclass
class Certificate:
    """Exact lexicographic LP certificate."""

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
    """One node of an exhaustive disjunction search: a leaf, or a split on a `merged` group of disjunctions (child k
    adds every member's k-th alternative)."""

    split: tuple[int, ...] | None = None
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


@functools.lru_cache(maxsize=1 << 16)
def _rationalised(value: float, denominator: int) -> Fraction:
    return Fraction(value).limit_denominator(denominator)


def rational(value: float) -> Fraction:
    """A solver float as a fraction of denominator at most DENOMINATOR (the solves repeat a few values)."""
    return _rationalised(float(value), DENOMINATOR)


def rref(rows: Sequence[Sequence[Fraction]], n: int) -> tuple[list[list[Fraction]], list[int]]:
    """The reduced row echelon form of ``rows`` (pivots in the first n columns; any further columns, e.g. right-hand
    sides, are carried along) and its pivot columns: row i has its pivot at column pivots[i], zeros elsewhere there."""
    m = [[x if type(x) is Fraction else Fraction(x) for x in row] for row in rows]
    pivots: list[int] = []
    for col in range(n):
        r = next((i for i in range(len(pivots), len(m)) if m[i][col]), None)
        if r is None:
            continue
        k = len(pivots)
        m[k], m[r] = m[r], m[k]
        m[k] = [x / m[k][col] for x in m[k]]
        for i in range(len(m)):
            factor = m[i][col]
            if i != k and factor:
                m[i] = [a - factor * b if b else a for a, b in zip(m[i], m[k])]
        pivots.append(col)
    return m, pivots


def solve_exact(equations: list[tuple[dict[int, Fraction], Fraction]],
                unknowns: list[int]) -> dict[int, Fraction] | None:
    """Solve sparse rational equations, setting free unknowns to zero."""
    column = {unknown: i for i, unknown in enumerate(unknowns)}
    matrix = [[Fraction(0)] * (len(unknowns) + 1) for _ in equations]
    for r, (form, rhs) in enumerate(equations):
        for unknown, coefficient in form.items():
            matrix[r][column[unknown]] += coefficient
        matrix[r][-1] = rhs
    matrix, pivots = rref(matrix, len(unknowns))
    if any(values[-1] and not any(values[:-1]) for values in matrix):
        return None
    solution = {unknown: Fraction(0) for unknown in unknowns}
    for r, col in enumerate(pivots):
        solution[unknowns[col]] = matrix[r][-1]
    return solution


def dot(form: dict[int, Fraction], point: Sequence[Fraction]) -> Fraction:
    """The exact sum of ``form``'s terms at ``point``, reduced once at the end (a Fraction sum reduces at every term)."""
    num, den = 0, 1
    for i, c in form.items():
        p = point[i]
        term = c.denominator * p.denominator
        num = num * term + c.numerator * p.numerator * den
        den *= term
    return Fraction(num, den)


def violated(rows: Sequence[Row], point: Sequence[Fraction]):
    """The indices of the rows ``point`` violates (``dot(form, point) > bound``), in order, exactly in integers over
    the point's common denominator."""
    common = lcm(*(p.denominator for p in point))
    scaled = [p.numerator * (common // p.denominator) for p in point]
    for r, (form, bound) in enumerate(rows):
        num, den = 0, 1                  # the form's value times ``common``, as num / den
        for i, c in form.items():
            d = c.denominator
            if d == 1:
                num += c.numerator * scaled[i] * den
            else:
                num = num * d + c.numerator * scaled[i] * den
                den *= d
        if num * bound.denominator > bound.numerator * den * common:
            yield r


def satisfies(rows: Sequence[Row], point: Sequence[Fraction]) -> bool:
    """Whether ``point`` satisfies every row exactly."""
    return next(violated(rows, point), None) is None


def _shift(row: Row, base: Row) -> Row:
    form = dict(row[0])
    for i, c in base[0].items():
        form[i] = form.get(i, 0) - c
    return {i: c for i, c in form.items() if c}, row[1] - base[1]


def shifted(base: Sequence[Row], alternatives: Sequence[Row]) -> bool:
    """Whether two disjunctions' k-th alternatives differ by the same row for every k (alternatives g_k + h_i): then
    both hold exactly where one k has both k-th alternatives hold (take the k of least g_k)."""
    shifts = [_shift(row, other) for row, other in zip(alternatives, base)]
    return len(alternatives) == len(base) and all(shift == shifts[0] for shift in shifts)


def _shifted_group(disjunctions: Sequence[Sequence[Row]], group: Sequence[int]) -> bool:
    """A nonempty group of distinct existing disjunctions, each `shifted` from the first (Lean's ``Solver.shiftedOk``)."""
    return (bool(group) and len(set(group)) == len(group) and all(0 <= d < len(disjunctions) for d in group)
            and all(shifted(disjunctions[group[0]], disjunctions[d]) for d in group[1:]))


def _offsets(alternatives: Sequence[Row]) -> tuple:
    """A disjunction's alternatives less its first (the first's own zero row included; an empty one: ()): equal for two
    disjunctions exactly when they are `shifted` (A_k - B_k = A_0 - B_0 for every k is A_k - A_0 = B_k - B_0)."""
    return tuple((frozenset(form.items()), bound)
                 for form, bound in (_shift(row, alternatives[0]) for row in alternatives))


def merged(disjunctions: Sequence[Sequence[Row]]) -> list[list[int]]:
    """The disjunctions' indices in groups `shifted` from their first member, ordered by it (`shifted` is an
    equivalence, keyed by `_offsets`)."""
    groups: dict[tuple, list[int]] = {}
    for k, alternatives in enumerate(disjunctions):
        groups.setdefault(_offsets(alternatives), []).append(k)
    return list(groups.values())


def adjusted(row: Row, fixed: dict[int, Fraction]) -> Fraction:
    """The row's bound less its terms in the fixed coordinates (reduced once, as `dot`)."""
    return Fraction(*_adjusted(row, fixed))


def _adjusted(row: Row, fixed: dict[int, Fraction]) -> tuple[int, int]:
    """`adjusted` as an unreduced numerator and positive denominator."""
    form, bound = row
    num, den = bound.numerator, bound.denominator
    for i, c in form.items():
        if i in fixed:
            p = fixed[i]
            term = c.denominator * p.denominator
            num = num * term - c.numerator * p.numerator * den
            den *= term
    return num, den


def combination(rows: Sequence[Row], dual: dict[int, Fraction]) -> dict[int, Fraction]:
    """The multiplier-weighted sum of the rows' forms, reduced once per coordinate (as `dot`)."""
    sums: dict[int, tuple[int, int]] = {}
    for r, multiplier in dual.items():
        for i, coefficient in rows[r][0].items():
            term = multiplier.denominator * coefficient.denominator
            num, den = sums.get(i, (0, 1))
            sums[i] = (num * term + multiplier.numerator * coefficient.numerator * den, den * term)
    return {i: Fraction(num, den) for i, (num, den) in sums.items()}


class Inexact(ValueError):
    """HiGHS's float answer has no exact reconstruction (its rows are the exact ones rounded): no verdict either way."""


def exact_dual(rows: Sequence[Row], fixed: Collection[int], form: dict[int, Fraction],
               multipliers: Sequence[float]) -> dict[int, Fraction]:
    """Exact multipliers y >= 0 with sum_r y_r form_r = ``form`` off the fixed coordinates (they bound ``form`` over
    the rows), from a HiGHS dual: the
    rationalised dual, else the exact solution on its support, else on the support of a basic solution over the rows
    the dual uses (a degenerate dual's support is dependent, and its exact solve can go negative)."""
    values = np.asarray(multipliers, dtype=float)
    dual = {int(r): rational(values[r]) for r in np.flatnonzero(values > TOL)}

    def residual(candidate):
        combined = combination(rows, candidate)
        for i, coefficient in form.items():
            combined[i] = combined.get(i, Fraction(0)) - coefficient
        return {i: value for i, value in combined.items() if i not in fixed and value}

    if not residual(dual) and all(value >= 0 for value in dual.values()):
        return dual
    used = [int(r) for r in np.flatnonzero(values > 0)]
    free = sorted({i for r in used for i in rows[r][0]} - set(fixed) | {i for i in form if i not in fixed})

    def solved_on(support):
        equations = [({r: rows[r][0][i] for r in support if i in rows[r][0]}, form.get(i, Fraction(0)))
                     for i in free]
        return solve_exact(equations, support)

    def basic_support():
        from scipy.optimize import linprog
        if not used:
            raise Inexact("could not repair dual multipliers: HiGHS's dual is zero")

        column = {i: k for k, i in enumerate(free)}
        entries = [(float(c), column[i], k) for k, r in enumerate(used) for i, c in rows[r][0].items() if i in column]
        data, at, by = zip(*entries) if entries else ((), (), ())
        matrix = _sparse().csr_matrix((data, (at, by)), shape=(len(free), len(used)))
        result = linprog(np.zeros(len(used)), A_eq=matrix, b_eq=[float(form.get(i, 0)) for i in free],
                         bounds=(0, None), method="highs-ds")
        if not result.success:
            raise Inexact("could not repair dual multipliers: no basic dual on their support")
        return [used[k] for k, value in enumerate(result.x) if value > 0]

    def valid(candidate):
        return candidate is not None and all(value >= 0 for value in candidate.values())

    repaired = solved_on(sorted(dual))
    if not valid(repaired):
        repaired = solved_on(basic_support())
    if not valid(repaired):
        raise Inexact("could not repair dual multipliers")
    return {r: value for r, value in repaired.items() if value}


def rational_point(rows: Sequence[Row], fixed: dict[int, Fraction], values: Sequence[float]) -> list[Fraction]:
    """Rationalise a solver point and repair its free coordinates exactly when rounding breaks feasibility."""
    n = len(values)
    point = [fixed[i] if i in fixed else rational(values[i]) for i in range(n)]
    return point if satisfies(rows, point) else vertex(rows, fixed, values)


def vertex(rows: Sequence[Row], fixed: dict[int, Fraction], values: Sequence[float]) -> list[Fraction]:
    """The exact point on the rows a solver point holds tight (its float slack below TOL), checked feasible; the
    coordinates the rows leave free are zero, preferring those the solver has at zero (a basic solution's nonbasic
    free columns)."""
    n = len(values)
    slack = [float(bound) - sum(float(c) * values[i] for i, c in form.items()) for form, bound in rows]
    free = sorted((i for i in range(n) if i not in fixed), key=lambda i: values[i] == 0)
    equations = [({i: c for i, c in form.items() if i in free},
                  bound - sum(c * fixed[i] for i, c in form.items() if i in fixed))
                 for (form, bound), gap in zip(rows, slack) if abs(gap) < TOL]
    repaired = solve_exact(equations, free)
    if repaired is None:
        raise Inexact("could not reconstruct exact primal point")
    point = [fixed[i] if i in fixed else repaired[i] for i in range(n)]
    if not satisfies(rows, point):
        raise Inexact("reconstructed primal point is infeasible")
    return point


def recession(rows: Sequence[Row], n: int, fixed: dict[int, Fraction],
              objective: dict[int, Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    """An exact point of the rows with the ``fixed`` coordinates and an exact ray (zero on them, every form <= 0 along
    it, ``objective`` >= 1): ``objective`` is unbounded above there. ValueError where HiGHS finds none exactly."""
    cone = [(form, Fraction(0)) for form, _ in rows] + [({i: -c for i, c in objective.items()}, Fraction(-1))]
    zero = dict.fromkeys(fixed, Fraction(0))
    found, ray = Polyhedron(rows, n).maximize({}, fixed), Polyhedron(cone, n).maximize({}, zero)
    if not (found.optimal and ray.optimal):
        raise Inexact(f"no point ({found.status}) or no ray ({ray.status})")
    return rational_point(rows, fixed, found.x), rational_point(cone, zero, ray.x)


class FeasibleRows(ValueError):
    """The rows (with the fixed coordinates) have a point, so there is no infeasibility witness."""


def farkas_support(rows: Sequence[Row], n: int, fixed: dict[int, Fraction],
                   cost: Sequence[float]) -> list[int] | None:
    """Float support of a Farkas witness that ``rows`` are infeasible with ``fixed`` coordinates (None when they are
    feasible in floats); among witnesses, one minimising ``cost``. Only a proposal: `witness_on` decides it. HiGHS
    directly: `linprog`'s overhead dominated small LPs."""
    model = _farkas_model(rows, n, fixed, np.array(cost, dtype=float), balanced=False)
    status = highs_status(model)
    if status == highspy.HighsModelStatus.kInfeasible:      # exactly when the rows are feasible
        return None
    if status != highspy.HighsModelStatus.kOptimal:
        raise ValueError("could not construct an infeasibility witness")
    return [r for r, value in enumerate(model.getSolution().col_value) if value > 0]     # nonbasic: exact zeros


def _balanced_support(rows: Sequence[Row], n: int, fixed: dict[int, Fraction]) -> list[int] | None:
    """The support of a y >= 0, sum y = 1, A^T y = 0 minimising b^T y: a witness proposal (the exact repair decides it)
    for rows whose bounds round to a feasible system (x <= 1, x >= 1 + 2^-54); None where there is no such y."""
    bounds = np.array([_float(Fraction(*_adjusted(row, fixed))) for row in rows])
    model = _farkas_model(rows, n, fixed, bounds, balanced=True)
    if highs_status(model) != highspy.HighsModelStatus.kOptimal:
        return None
    return [r for r, value in enumerate(model.getSolution().col_value) if value > 0]


def _farkas_model(rows: Sequence[Row], n: int, fixed: dict[int, Fraction], cost: np.ndarray, balanced: bool):
    """HiGHS over y >= 0 with A^T y = 0 on the free coordinates and b^T y = -1 (or, ``balanced``, sum y = 1)."""
    free = {i: k for k, i in enumerate(i for i in range(n) if i not in fixed)}
    start, index, data = [0], [], []        # column r: row r's free coefficients, then its adjusted bound (or 1)
    for row in rows:
        entries = sorted((free[i], c) for i, c in row[0].items() if i in free)
        index.extend(k for k, _ in entries)
        data.extend(_float(c) for _, c in entries)
        num, den = _adjusted(row, fixed)
        if balanced or num:
            index.append(len(free))
            data.append(1.0 if balanced else num / den)
        start.append(len(index))
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = len(rows), len(free) + 1
    lp.col_cost_ = cost
    lp.col_lower_, lp.col_upper_ = np.zeros(len(rows)), np.full(len(rows), highspy.kHighsInf)
    lp.row_lower_ = lp.row_upper_ = np.concatenate([np.zeros(len(free)), [1.0 if balanced else -1.0]])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = np.array(start, dtype=np.int32)
    lp.a_matrix_.index_, lp.a_matrix_.value_ = np.array(index, dtype=np.int32), np.array(data, dtype=float)
    model = _one_shot()
    model.passModel(lp)
    return model


def infeasibility_witness(rows: Sequence[Row], n: int,
                          fixed: dict[int, Fraction]) -> dict[int, Fraction]:
    """Return an exact Farkas witness that ``rows`` are infeasible with ``fixed`` coordinates."""
    if not rows:
        raise FeasibleRows("no rows")
    support = farkas_support(rows, n, fixed, [0.0] * len(rows))
    balanced = support is None      # HiGHS's rounded rows are feasible; the exact ones may not be
    if balanced:
        support = _balanced_support(rows, n, fixed)
    if support is None:
        raise FeasibleRows("the rows are feasible")
    repaired = witness_on(rows, n, fixed, support)
    if repaired is None:
        if balanced:        # only a proposal on rows HiGHS finds feasible: no witness found
            raise FeasibleRows("the rows are feasible (in floats; no exact witness on the proposal)")
        raise Inexact("could not repair an infeasibility witness")
    return repaired


def witness_on(rows: Sequence[Row], n: int, fixed: dict[int, Fraction],
               support: Sequence[int]) -> dict[int, Fraction] | None:
    """The exact Farkas witness on a proposed ``support`` (`farkas_support`'s floats), or None where it has none."""
    forms = ({r: rows[r][0][i] for r in support if i in rows[r][0]} for i in range(n) if i not in fixed)
    equations = [(form, Fraction(0)) for form in forms if form]     # an empty one reads 0 = 0 (RREF is unique)
    equations.append(({r: adjusted(rows[r], fixed) for r in support}, Fraction(-1)))
    repaired = solve_exact(equations, list(support))
    if repaired is None or any(value < 0 for value in repaired.values()):
        return None
    return {r: value for r, value in repaired.items() if value}


@guard(Guarded.COEFFICIENT)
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
        residuals = [bound - dot(form, point)
                     for form, bound in alternatives]
        if not any(residual >= 0 for residual in residuals):
            problems.append(f"disjunction {why} has no satisfied alternative")
    if any(level > 0 for level in certificate.levels):
        problems.append("certificate has a positive desideratum violation level")
    if certificate.pin_values != expected_pins:
        problems.append("certificate pin values differ from the solve request")
    if certificate.infeasible:
        if certificate.steps:
            problems.append("infeasible certificate carries objective stages")
        combined = combination(certificate.rows, certificate.infeasible)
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
    for r in violated(certificate.rows, point):
        problems.append(f"row {r} ({certificate.whys[r]}) violated")
    fixed = set(certificate.pins)
    for target, dual in certificate.steps:
        name = certificate.names[target]
        if any(value < 0 for value in dual.values()):
            problems.append(f"stage {name}: negative dual multiplier")
        combined = combination(certificate.rows, dual)
        combined[target] = combined.get(target, Fraction(0)) - 1
        residual = {i: value for i, value in combined.items() if i not in fixed and value}
        if residual:
            problems.append(f"stage {name}: dual leaves free coefficients {residual}")
        dual_value = sum(value * certificate.rows[r][1] for r, value in dual.items())
        dual_value -= dot(combined, point)
        if dual_value != point[target]:
            problems.append(f"stage {name}: primal {point[target]} != dual {dual_value}")
        fixed.add(target)
    return problems


@guard(Guarded.COEFFICIENT)
def search_check(certificate: SearchCertificate) -> Passed:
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
        if node.split is None or not _shifted_group(certificate.disjunctions, node.split):
            return False
        if not all(d in remaining for d in node.split):
            return False
        cases = len(certificate.disjunctions[node.split[0]])
        if len(node.children) != cases:
            return False
        rest = [d for d in remaining if d not in node.split]
        return all(tree_ok(child, rest, rows + [certificate.disjunctions[d][k] for d in node.split], fuel - 1)
                   for k, child in enumerate(node.children))

    if not tree_ok(certificate.tree, list(range(len(certificate.disjunctions))), certificate.rows, 1000):
        return False
    if certificate.result is None:
        return not feasible
    result = certificate.result
    return (all(holds(row, result) for row in certificate.rows)
            and all(any(holds(row, result) for row in alternatives) for alternatives in certificate.disjunctions)
            and all(at(result, i) == value for i, value in certificate.pin_values.items())
            and all(lex_le(point, result) for point in feasible))


@guard(Guarded.COEFFICIENT)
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
                if not any(dot(form, node.leaf.point) <= bound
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
        if not node.split or not all(d in remaining for d in node.split):
            problems.append(f"{where}: split {node.split} is empty, absent or repeated")
            return
        if not _shifted_group(certificate.disjunctions, node.split):
            problems.append(f"{where}: split {node.split} merges disjunctions that are not shifted")
            return
        cases = len(certificate.disjunctions[node.split[0]])
        if len(node.children) != cases:
            problems.append(f"{where}: split {node.split} has {len(node.children)} children, expected {cases}")
        rest = tuple(item for item in remaining if item not in node.split)
        for k, child in enumerate(node.children):
            visit(child, path_rows + [certificate.disjunctions[d][k] for d in node.split], rest,
                  f"{where}/{','.join(map(str, node.split))}")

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
        elif not satisfies(expected_rows, certificate.result):
            problems.append("search result violates a requested row")
        elif any(not any(dot(form, certificate.result) <= bound
                         for form, bound in alternatives)
                 for alternatives in certificate.disjunctions):
            problems.append("search result violates a disjunction")
        elif any(certificate.result[i] != winner[i] for i in expected_objectives):
            problems.append("search result differs from the certified maximum over feasible leaves")
        residuals = [max(bound - dot(form, certificate.result)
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


def _float(x: Fraction | float) -> float:
    """``float(x)``, for a Fraction without the `numbers.Rational` dispatch (the same correctly rounded division)."""
    return x.numerator / x.denominator if type(x) is Fraction else float(x)


def _colwise(forms: Sequence[dict[int, float]], n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The forms as the rows of an n-column matrix in HiGHS's column-wise arrays (start, index, value), row indices
    ascending within a column (scipy's CSC of the same rows)."""
    columns = np.fromiter((i for form in forms for i in form), dtype=np.int32)
    rows = np.repeat(np.arange(len(forms), dtype=np.int32), [len(form) for form in forms])
    values = np.fromiter((c for form in forms for c in form.values()), dtype=float, count=len(columns))
    order = np.argsort(columns, kind="stable")
    start = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(np.bincount(columns, minlength=n), out=start[1:])
    return start, rows[order], values[order]


class Polyhedron:
    """``rows`` over ``n`` variables; ``floats``: the rows as float (form, bound), when the caller has them."""

    def __init__(self, rows: Sequence[Row], n: int,
                 floats: Sequence[tuple[dict[int, float], float]] | None = None):
        self.n = n
        self.rows = list(rows)
        if floats is None:
            floats = [({i: _float(c) for i, c in form.items()}, _float(bound)) for form, bound in self.rows]
        else:       # the caller's forms, as they are now
            floats = [(dict(form), bound) for form, bound in floats]
        self._forms = [form for form, _ in floats]
        self._upper = np.array([bound for _, bound in floats], dtype=float)
        self._colwise = _colwise(self._forms, n)

    def maximize(self, objective: dict[int, float], fixed: dict[int, Fraction | float] | None = None,
                 extra: Sequence[Row] = (), equalities: Sequence[Row] = ()) -> Result:
        """Return the optimum, primal point and row multipliers; equality multipliers are signed."""
        n = self.n
        start, index, data = self._colwise
        upper = self._upper
        if extra or equalities:
            added = list(extra) + list(equalities)
            start, index, data = _colwise(self._forms + [{i: _float(c) for i, c in form.items()} for form, _ in added], n)
            upper = np.concatenate([upper, [_float(bound) for _, bound in added]])
        inf = highspy.kHighsInf
        lower_bounds = np.full(n, -inf)
        upper_bounds = np.full(n, inf)
        for i, value in (fixed or {}).items():
            lower_bounds[i] = upper_bounds[i] = float(value)
        cost = np.zeros(n)
        for i, c in objective.items():
            cost[i] = -float(c)
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = n, len(upper)
        lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, lower_bounds, upper_bounds
        row_lower = np.full(len(upper), -inf)
        if equalities:
            row_lower[-len(equalities):] = upper[-len(equalities):]
        lp.row_lower_, lp.row_upper_ = row_lower, upper
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = start, index, data
        model = _one_shot()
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


# ----- exact selection around HiGHS (the verified core decides whether the data it yields is accepted) -------------

class NoAlternatives(ValueError):
    """No choice of the desiderata's alternatives is feasible at the point (`carriers`)."""


def carriers(rows: list[Row], n: int, fixed: dict[int, Fraction], disjunctions: list[list[Row]]) -> list[Row]:
    """One alternative of each disjunction such that the rows with the fixed variables fixed and these alternatives
    are feasible (depth-first): where x*'s bound variables can sit. Each feasibility is decided exactly (an exact point
    or an exact Farkas witness); CertificateValidationError where neither is found."""
    poly = Polyhedron(rows, n)
    chosen: list[Row] = []
    stuck = False       # a dead end seen: from then on, look ahead

    def feasible(alts: list[Row]) -> bool:
        piece = rows + chosen + alts
        result = poly.maximize({}, fixed, chosen + alts)
        if result.optimal:
            try:
                rational_point(piece, fixed, result.x)
                return True
            except Inexact:
                pass        # HiGHS's rows are the exact ones rounded: the exact ones may be infeasible
        try:
            infeasibility_witness(piece, n, fixed)
        except ValueError as error:
            raise CertificateValidationError(f"a desideratum's alternatives: HiGHS's {result.status} is not made exact "
                                             f"({error})") from error
        return False

    def fits_ahead(k: int) -> bool:
        """Forward checking: every later disjunction has an alternative that fits the choice so far (it prunes only
        branches without a solution, so the first solution found is the plain search's)."""
        return all(any(feasible([alt]) for alt in d) for d in disjunctions[k + 1:])

    def go(k: int) -> bool:
        nonlocal stuck
        if k == len(disjunctions):
            return True
        for alt in disjunctions[k]:
            chosen.append(alt)
            if feasible([]) and (not stuck or fits_ahead(k)) and go(k + 1):
                return True
            chosen.pop()
        stuck = True
        return False

    if not go(0):
        raise NoAlternatives("no choice of alternatives of the desiderata is feasible at the engine's point")
    return chosen


def complete_point(rows: Sequence[Row], n: int, fixed: dict[int, Fraction]) -> list[Fraction]:
    """x* with the fixed values, the other (auxiliary) variables from a feasibility solve; exact."""
    # the auxiliary variables are upper bounds: take them as small as allowed (a vertex, simple rationals); where some
    # has no row bounding it below there is no smallest point, and any feasible one serves
    poly = Polyhedron(rows, n)
    objective = {i: -1.0 for i in range(n) if i not in fixed}   # boundary: float — HiGHS objective handoff
    result = poly.maximize(objective, fixed)
    if result.status == "unbounded":
        result = poly.maximize({}, fixed)
    if not result.optimal:
        raise ValueError(f"the engine's solution is infeasible for its own LP ({result.status})")
    x = [fixed[i] if i in fixed else rational(result.x[i]) for i in range(n)]
    if satisfies(rows, x):
        return x
    # rounding broke a row: recompute the free coordinates exactly from the rows tight at the float vertex
    slack = [float(bound) - sum(float(c) * result.x[i] for i, c in form.items())  # boundary: float — a HiGHS point
             for form, bound in rows]
    tight = [row for row, s in zip(rows, slack) if abs(s) < TOL]
    free = [i for i in range(n) if i not in fixed]
    eqs = [({i: c for i, c in form.items() if i not in fixed},
            bound - sum(c * fixed[i] for i, c in form.items() if i in fixed)) for form, bound in tight]
    sol = solve_exact(eqs, free)
    if sol is None:
        raise ValueError("could not reconstruct an exact feasible point")
    x = [fixed[i] if i in fixed else sol[i] for i in range(n)]
    if not satisfies(rows, x):
        raise ValueError("reconstructed point is infeasible")
    return x


def bounding_dual(poly: Polyhedron, fixed: dict[int, Fraction],
                  form: dict[int, Fraction], extra: Sequence[Row] = ()) -> dict[int, Fraction] | None:
    """Multipliers y >= 0 (by row, ``extra`` rows after the polyhedron's) bounding ``form`` over the rows with the fixed
    variables fixed: HiGHS's, made exact by `exact_dual`. None: the form is unbounded above (or the rows
    infeasible)."""
    objective = {i: float(c) for i, c in form.items()}      # boundary: float — HiGHS objective handoff
    result = poly.maximize(objective, fixed, extra)
    if not result.optimal:
        return None
    return exact_dual(poly.rows + list(extra), fixed, form, result.dual)


def residual_of(rows: Sequence[Row], dual: dict[int, Fraction], fixed: Collection[int],
                form: dict[int, Fraction]) -> dict[int, Fraction]:
    """Coefficients of sum_r y_r form_r - ``form`` off the fixed variables that are not zero."""
    out = combination(rows, dual)
    for i, c in form.items():
        out[i] = out.get(i, Fraction(0)) - c
    return {i: c for i, c in out.items() if c != 0 and i not in fixed}


def bound_problems(rows: Sequence[Row], x: Sequence[Fraction], fixed: Collection[int], form: dict[int, Fraction],
                   dual: dict[int, Fraction], what: str) -> list[str]:
    """Problems with multipliers ``dual`` over ``rows`` bounding ``form`` by its value at ``x`` with ``fixed`` fixed
    (Lean's `boundOk`, and `stepOk` for the form e_target)."""
    problems = []
    if any(y < 0 for y in dual.values()):
        problems.append(f"{what}: negative multiplier")
    combined = combination(rows, dual)
    for i, c in form.items():
        combined[i] = combined.get(i, Fraction(0)) - c
    residual = {i: c for i, c in combined.items() if c != 0 and i not in fixed}
    if residual:
        problems.append(f"{what}: multipliers leave free coefficients {residual}")
    bound = sum(y * rows[r][1] for r, y in dual.items()) - sum(c * x[i] for i, c in combined.items())
    if bound > sum(c * x[i] for i, c in form.items()):
        problems.append(f"{what}: bound {bound} exceeds the value at x*")
    return problems


def dual_value(rows: Sequence[Row], dual: dict[int, Fraction], form: dict[int, Fraction],
               x: Sequence[Fraction]) -> Fraction:
    """The bound on ``form`` the multipliers give: sum y_r b_r - (sum y_r form_r - form) . x (as Lean's `boundOk`)."""
    f = combination(rows, dual)
    for i, c in form.items():
        f[i] = f.get(i, Fraction(0)) - c
    return sum((y * rows[r][1] for r, y in dual.items()), Fraction(0)) - sum(c * x[i] for i, c in f.items())


_thread = threading.local()


def _one_shot() -> highspy.Highs:
    """This thread's HiGHS instance for a solve that passes its model and is done with it before the next one:
    `passModel` resets the model, basis and solution, so each solve is cold (one `Highs()` per LP cost ~3 % of a
    derivation)."""
    model = getattr(_thread, "model", None)
    if model is None:
        model = _thread.model = highspy.Highs()
        model.setOptionValue("output_flag", False)
    return model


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
