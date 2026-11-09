"""Exact exploration and factorisation of parametric linear programs."""
from __future__ import annotations

import heapq
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction

from .lp import Polyhedron, combination, exact_dual, infeasibility_witness, rational, rational_point
from .parametric import (Affine, AtlasEmpty, AtlasLeaf, AtlasSplit, AtlasTree,
                         DisjunctiveCertificate, FamilyCertificate, InfeasibleCertificate,
                         ParameterRegion, ParametricAtlas, ParametricBranch, ParametricFamily,
                         RegionalCertificate, UnboundedCertificate)
from ._parametric_affine import (_affine_add, _affine_scale, _affine_zero, _charge_work,
                                 _has_symbolic_bounds, _linear_cell, _memoised_feasibility,
                                 _parameter_point, _primitive, _region_failures, _strict_feasible, _work_budget)
from .parametric_verify import (_branch_family, _certificate_outcome, _certificate_stage_values,
                                _verify_status, certificate_primal, verify_atlas)


class AtlasUncertified(ValueError):
    """The explorer found no atlas it can certify: its own check rejected the atlas, or the cone was not covered."""


class _Uncovered(ValueError):
    def __init__(self, point: tuple[Fraction, ...]):
        self.point = point

class _SparseFactorization:
    """Incremental exact row echelon factorisation with affine right-hand sides."""

    def __init__(self, n: int, k: int, column_weight: dict[int, int]):
        self.n = n
        self.k = k
        self.column_weight = column_weight
        self.rows: list[tuple[int, dict[int, Fraction], Affine]] = []
        self.pivots: dict[int, int] = {}        # pivot column -> its row's index

    def add(self, form: dict[int, Fraction], right: Affine, *, required: bool = False) -> bool:
        row = {column: value for column, value in form.items() if value}
        rhs = right
        # the rows whose pivot the row holds, in row order: a row holds no earlier row's pivot, so eliminating one
        # brings in only later rows' pivots
        pending = [self.pivots[column] for column in row if column in self.pivots]
        heapq.heapify(pending)
        while pending:
            pivot, existing, existing_rhs = self.rows[heapq.heappop(pending)]
            factor = row.pop(pivot, None)
            if factor is None:              # the row holds only nonzero entries
                continue
            for column, value in existing.items():
                if column == pivot:
                    continue
                updated = row.get(column, Fraction(0)) - factor * value
                if updated:
                    if column not in row and column in self.pivots:
                        heapq.heappush(pending, self.pivots[column])
                    row[column] = updated
                else:
                    row.pop(column, None)
            rhs = _affine_add(rhs, _affine_scale(-factor, existing_rhs))
        if not row:
            if required and rhs != _affine_zero(self.k):
                raise ValueError("dependent required equations have inconsistent affine values")
            return False
        pivot = min(row, key=lambda column: (self.column_weight.get(column, 0), column))
        scale = row[pivot]
        row = {column: value / scale for column, value in row.items()}
        rhs = _affine_scale(Fraction(1, 1) / scale, rhs)
        self.pivots[pivot] = len(self.rows)
        self.rows.append((pivot, row, rhs))
        return True

    def solve(self) -> tuple[Affine, ...]:
        if len(self.rows) != self.n:
            raise ValueError("factorisation is not square")
        solution = [_affine_zero(self.k) for _ in range(self.n)]
        for pivot, row, rhs in reversed(self.rows):
            value = rhs
            for column, coefficient in row.items():
                if column != pivot:
                    value = _affine_add(value, _affine_scale(-coefficient, solution[column]))
            solution[pivot] = value
        return tuple(solution)


def _point_in_region(region: ParameterRegion, point: Sequence[Fraction]) -> bool:
    def at(form):
        return form[0] + sum(a * b for a, b in zip(form[1], point))

    return (all(at(form) >= 0 for form in region.nonnegative)
            and all(at(form) > 0 for form in region.positive)
            and all(at(form) == 0 for form in region.equal))


def _regional_map(family: ParametricFamily, parameter: tuple[Fraction, ...],
                  point: Sequence[Fraction], duals: Sequence[dict[int, Fraction]]):
    equations = [({pin.variable: Fraction(1)}, pin.value) for pin in family.pins]
    fixed_forms = {pin.variable: pin.value for pin in family.pins}
    stage_values = []
    row_forms = [(row.form, Fraction(0)) for row in family.rows]
    for target, dual in zip(family.order, duals):
        combined = combination(row_forms, dual)
        combined[target] = combined.get(target, Fraction(0)) - 1
        value = _affine_zero(len(parameter))
        for row, multiplier in dual.items():
            value = _affine_add(value, _affine_scale(multiplier, family.rows[row].bound))
        for variable, coefficient in combined.items():
            if variable in fixed_forms:
                value = _affine_add(value, _affine_scale(-coefficient, fixed_forms[variable]))
        stage_values.append(value)
        fixed_forms[target] = value
        equations.append(({target: Fraction(1)}, value))
    rows = [(row.form, row.bound[0] + sum(a * b for a, b in zip(row.bound[1], parameter)))
            for row in family.rows]
    tight = [index for index, (form, bound) in enumerate(rows)
             if sum(value * point[i] for i, value in form.items()) == bound]
    candidate_forms = [form for form, _ in equations] + [rows[index][0] for index in tight]
    uses = Counter(column for form in candidate_forms for column in form)
    column_weight = {column: uses[column] for column in range(len(family.names))}
    factorization = _SparseFactorization(len(family.names), len(parameter), column_weight)
    for form, bound in equations:
        factorization.add(form, bound, required=True)
    for index in sorted(tight, key=lambda item: len(rows[item][0])):
        factorization.add(rows[index][0], family.rows[index].bound)
        if len(factorization.rows) == len(family.names):
            break
    for variable in range(len(family.names)):
        if len(factorization.rows) == len(family.names):
            break
        factorization.add({variable: Fraction(1)},
                          (Fraction(point[variable]), (Fraction(0),) * len(parameter)))
    if len(factorization.rows) != len(family.names):
        raise ValueError(f"optimal face at {parameter} does not define a unique primal map")
    return factorization.solve(), tuple(stage_values)


def _unbounded_certificate(family: ParametricFamily, stage: int, parameter: tuple[Fraction, ...],
                           fixed: dict[int, Fraction], duals: Sequence[dict[int, Fraction]]) -> UnboundedCertificate:
    from scipy.optimize import linprog

    n = len(family.names)
    target = family.order[stage]
    a_ub = [[float(row.form.get(i, 0)) for i in range(n)] for row in family.rows]
    b_ub = [0.0] * len(a_ub)
    bounds = [(None, None)] * n
    fixed = {pin.variable for pin in family.pins} | set(family.order[:stage])
    for variable in fixed:
        bounds[variable] = (0.0, 0.0)
    a_ub.append([float(-1 if i == target else 0) for i in range(n)])
    b_ub.append(-1.0)
    result = linprog([0.0] * n, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not result.success:
        raise ValueError(f"could not reconstruct recession direction for stage {family.names[target]}")
    direction = tuple(rational(value) for value in result.x)
    rows = [(row.form, row.bound[0] + sum(a * b for a, b in zip(row.bound[1], parameter)))
            for row in family.rows]
    feasible = Polyhedron(rows, n).maximize({}, fixed)
    if not feasible.optimal or feasible.x is None:
        raise ValueError("unbounded family has no feasible witness")
    point = rational_point(rows, fixed, feasible.x)
    witness, stage_values = _regional_map(family, parameter, point, duals)
    guards = []
    for row in family.rows:
        used = _affine_zero(len(parameter))
        for variable, coefficient in row.form.items():
            used = _affine_add(used, _affine_scale(coefficient, witness[variable]))
        slack = _affine_add(row.bound, _affine_scale(-1, used))
        if any(slack[1]):
            guards.append(_primitive(slack))
        elif slack[0] < 0:
            raise ValueError("unbounded witness violates a constant row")
    certificate = UnboundedCertificate(ParameterRegion(nonnegative=tuple(dict.fromkeys(guards))),
                                       stage, direction, witness,
                                       tuple(duals), stage_values)
    problems = _verify_status(family, certificate)
    if problems:
        raise ValueError("invalid recession direction: " + "; ".join(problems))
    return certificate


def _solve_region(family: ParametricFamily, parameter: tuple[Fraction, ...]) -> FamilyCertificate:
    _charge_work()
    n = len(family.names)
    rows = [(row.form, row.bound[0] + sum(a * b for a, b in zip(row.bound[1], parameter)))
            for row in family.rows]
    fixed = {pin.variable: pin.value[0] + sum(a * b for a, b in zip(pin.value[1], parameter))
             for pin in family.pins}
    polyhedron = Polyhedron(rows, n)
    duals = []
    point = None
    for stage, target in enumerate(family.order):
        result = polyhedron.maximize({target: 1.0}, fixed)
        if not result.optimal or result.x is None or result.dual is None:
            if result.status == "infeasible":
                witness = infeasibility_witness(rows, n, fixed)
                contradiction = _affine_zero(len(parameter))
                for row, value in witness.items():
                    contradiction = _affine_add(
                        contradiction, _affine_scale(value, family.rows[row].bound))
                for variable, value in fixed.items():
                    pin = next((pin for pin in family.pins if pin.variable == variable), None)
                    form = pin.value if pin is not None else _affine_zero(len(parameter))
                    contradiction = _affine_add(contradiction, _affine_scale(-sum(
                        witness.get(r, 0) * family.rows[r].form.get(variable, 0)
                        for r in witness), form))
                return InfeasibleCertificate(ParameterRegion(positive=(_affine_scale(-1, contradiction),)), witness)
            return _unbounded_certificate(family, stage, parameter, fixed, duals)
        point = rational_point(rows, fixed, result.x)
        duals.append(exact_dual(rows, fixed, {target: Fraction(1)}, result.dual[:len(rows)]))
        fixed[target] = point[target]
    if point is None:
        result = polyhedron.maximize({}, fixed)
        if not result.optimal or result.x is None:
            raise ValueError(f"family is {result.status} at {parameter}")
        point = rational_point(rows, fixed, result.x)

    primal, stage_values = _regional_map(family, parameter, point, duals)
    slacks = []
    for row in family.rows:
        used = _affine_zero(len(parameter))
        for variable, coefficient in row.form.items():
            used = _affine_add(used, _affine_scale(coefficient, primal[variable]))
        slacks.append(_affine_add(row.bound, _affine_scale(Fraction(-1), used)))
    guards = []
    for slack in slacks:
        if any(slack[1]):
            guards.append(_primitive(slack))
        elif slack[0] < 0:
            raise ValueError(f"reconstructed map violates a constant row at {parameter}")
    return RegionalCertificate(ParameterRegion(nonnegative=tuple(dict.fromkeys(guards))), tuple(primal),
                               tuple(duals), tuple(stage_values))


def _path_inside_region(path, region: ParameterRegion) -> bool:
    for failure in _region_failures(region):
        if any(_strict_feasible(list(path) + [choice]) for choice in failure):
            return False
    return True


def _split_tree(forms: tuple[Affine, ...], certificates: Sequence[FamilyCertificate], k: int,
                index: int = 0, path=()) -> AtlasTree:
    _charge_work()
    if not _strict_feasible(list(path)):
        return AtlasEmpty()
    match = next((i for i, certificate in enumerate(certificates)
                  if _path_inside_region(path, certificate.region)), None)
    if match is not None:
        return AtlasLeaf(match)
    form = None
    for candidate in forms:
        constant, coefficients = candidate
        negative = (coefficients, -constant, True)
        positive = (tuple(-x for x in coefficients), constant, True)
        at_most = (tuple(-x for x in coefficients), constant, False)
        at_least = (coefficients, -constant, False)
        cells = (path + (negative,), path + (at_most, at_least), path + (positive,))
        if sum(_strict_feasible(list(cell)) for cell in cells) >= 2:
            form = candidate
            break
    if form is None:
        point = _parameter_point(path, k)
        if point is None:
            return AtlasEmpty()
        raise _Uncovered(point)
    constant, coefficients = form
    negative = (coefficients, -constant, True)
    positive = (tuple(-x for x in coefficients), constant, True)
    at_most = (tuple(-x for x in coefficients), constant, False)
    at_least = (coefficients, -constant, False)
    return AtlasSplit(
        form,
        _split_tree(forms, certificates, k, path=path + (negative,)),
        _split_tree(forms, certificates, k, path=path + (at_most, at_least)),
        _split_tree(forms, certificates, k, path=path + (positive,)),
    )


def _path_region(path) -> ParameterRegion:
    nonnegative = []
    positive = []
    for coefficients, bound, strict in path:
        form = (bound, tuple(-value for value in coefficients))
        (positive if strict else nonnegative).append(form)
    return ParameterRegion(tuple(nonnegative), tuple(positive))


def _explore_branched_relaxation(family: ParametricFamily) -> ParametricAtlas:
    """Branch one group and compare its recursively relaxed children."""
    branch_atlases = [explore(_branch_family(family, branch))
                      for branch in range(len(family.disjunctions[0]))]
    forms = []
    for atlas in branch_atlases:
        for certificate in atlas.regions:
            forms.extend(certificate.region.nonnegative)
            forms.extend(certificate.region.positive)
    regional = [[certificate for certificate in atlas.regions
                 if _certificate_stage_values(certificate) is not None]
                for atlas in branch_atlases]
    for left in range(len(regional)):
        for right in range(left + 1, len(regional)):
            for a in regional[left]:
                for b in regional[right]:
                    forms.extend(_affine_add(x, _affine_scale(-1, y))
                                 for x, y in zip(_certificate_stage_values(a),
                                                 _certificate_stage_values(b)))
    forms = tuple(dict.fromkeys(form for form in forms if any(form[1])))
    certificates = []
    k = len(family.parameters)
    orthant = tuple((tuple(Fraction(-1) if i == j else Fraction(0) for i in range(k)),
                     Fraction(0), False) for j in range(k))

    def build(index, path):
        _charge_work()
        if not _strict_feasible(list(path)):
            return AtlasEmpty()
        if index < len(forms):
            constant, coefficients = forms[index]
            return AtlasSplit(
                forms[index],
                build(index + 1, path + ((coefficients, -constant, True),)),
                build(index + 1, path + ((tuple(-x for x in coefficients), constant, False),
                                         (coefficients, -constant, False))),
                build(index + 1, path + ((tuple(-x for x in coefficients), constant, True),)))
        point = _parameter_point(path, k)
        if point is None:
            return AtlasEmpty()
        selected = [next(c for c in atlas.regions if _point_in_region(c.region, point))
                    for atlas in branch_atlases]
        def outcome(item):
            status, values = _certificate_outcome(item)
            if status == "infeasible":
                return (0,)
            prefix = tuple(_at(value, point) for value in values)
            return (1, *prefix, float("inf")) if status == "unbounded" else (1, *prefix)

        winner_branch, winner = max(enumerate(selected), key=lambda pair: outcome(pair[1]))
        losing = tuple(item for branch, item in enumerate(selected) if branch != winner_branch)
        region = _path_region(path)
        certificates.append(DisjunctiveCertificate(
            region, winner, winner=winner_branch, losing=losing))
        return AtlasLeaf(len(certificates) - 1)

    tree = build(0, orthant)
    atlas = ParametricAtlas(tuple(certificates), tree)
    problems = verify_atlas(family, atlas)
    if problems:
        raise AtlasUncertified("invalid explored disjunctive atlas: " + "; ".join(problems))
    return atlas


def _branch_guards(branch: ParametricBranch, primal: tuple[Affine, ...], k: int):
    nonnegative = []
    equal = []
    for row in branch.rows:
        used = _affine_zero(k)
        for variable, coefficient in row.form.items():
            used = _affine_add(used, _affine_scale(coefficient, primal[variable]))
        slack = _affine_add(row.bound, _affine_scale(-1, used))
        if any(slack[1]):
            nonnegative.append(_primitive(slack))
        elif slack[0] < 0:
            return None
    for pin in branch.pins:
        difference = _affine_add(primal[pin.variable], _affine_scale(-1, pin.value))
        if any(difference[1]):
            equal.append(_primitive(difference))
        elif difference[0]:
            return None
    return tuple(dict.fromkeys(nonnegative)), tuple(dict.fromkeys(equal))


def _explore_disjunction(family: ParametricFamily) -> ParametricAtlas:
    """Certify a union from its relaxation, branching only when it is not feasible."""
    relaxation = replace(family, disjunctions=())
    relaxed = explore(relaxation)
    k = len(family.parameters)
    orthant = tuple(
        (tuple(Fraction(-1) if i == j else Fraction(0) for i in range(k)),
         Fraction(0), False)
        for j in range(k)
    )
    certificates: list[FamilyCertificate] = []

    def add_at(point: tuple[Fraction, ...]) -> bool:
        inner = next((item for item in relaxed.regions
                      if _point_in_region(item.region, point)), None)
        if inner is None:
            raise ValueError(f"relaxation atlas has no certificate at {point}")
        primal = certificate_primal(inner)
        if primal is None:
            return False
        choices = []
        nonnegative = list(inner.region.nonnegative)
        equal = list(inner.region.equal)
        for group in family.disjunctions:
            selected = None
            for choice, branch in enumerate(group):
                guards = _branch_guards(branch, primal, k)
                if guards is None:
                    continue
                branch_nonnegative, branch_equal = guards
                if (all(_at(form, point) >= 0 for form in branch_nonnegative)
                        and all(_at(form, point) == 0 for form in branch_equal)):
                    selected = choice, branch_nonnegative, branch_equal
                    break
            if selected is None:
                return False
            choice, branch_nonnegative, branch_equal = selected
            choices.append(choice)
            nonnegative.extend(branch_nonnegative)
            equal.extend(branch_equal)
        region = ParameterRegion(tuple(dict.fromkeys(nonnegative)),
                                 inner.region.positive,
                                 tuple(dict.fromkeys(equal)))
        certificates.append(DisjunctiveCertificate(region, inner, tuple(choices)))
        return True

    seeds = [tuple(Fraction(0) for _ in range(k)), tuple(Fraction(1) for _ in range(k))]
    while True:
        while seeds:
            point = seeds.pop()
            if any(_point_in_region(item.region, point) for item in certificates):
                continue
            if not add_at(point):
                return _explore_branched_relaxation(family)
        forms = tuple(dict.fromkeys(
            form for item in certificates
            for form in item.region.nonnegative + item.region.positive + item.region.equal
            if form[0] or any(form[1])
        ))
        try:
            tree = _split_tree(forms, certificates, k, path=orthant)
        except _Uncovered as error:
            seeds.append(error.point)
            continue
        atlas = ParametricAtlas(tuple(certificates), tree)
        problems = verify_atlas(family, atlas)
        if problems:
            raise AtlasUncertified("invalid explored disjunctive atlas: " + "; ".join(problems))
        return atlas


def _at(form: Affine, point: Sequence[Fraction]) -> Fraction:
    return form[0] + sum(a * b for a, b in zip(form[1], point))


def explore(family: ParametricFamily, max_regions: int | None = None) -> ParametricAtlas:
    """Discover exact regional bases until their guards cover the parameter orthant: an atlas `verify_atlas` passes on
    ``family`` (else AtlasUncertified)."""
    if max_regions is not None and _work_budget.get() is None:
        token = _work_budget.set([0, max_regions])
        try:
            return explore(family)
        finally:
            _work_budget.reset(token)
    with _memoised_feasibility():
        return _explore(family)


def _explore(family: ParametricFamily) -> ParametricAtlas:
    if _has_symbolic_bounds(family):
        return _explore_symbolic(family)
    if family.disjunctions:
        return _explore_disjunction(family)
    k = len(family.parameters)
    certificates: list[FamilyCertificate] = []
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
            raise AtlasUncertified("invalid explored atlas: " + "; ".join(problems))
        return atlas
    raise AtlasUncertified("could not cover the parameter cone")


def _explore_symbolic(family: ParametricFamily) -> ParametricAtlas:
    """Explore symbolic bounds one active cell at a time."""
    k = len(family.parameters)
    certificates: list[FamilyCertificate] = []
    pending = [tuple(Fraction(0) for _ in range(k)), tuple(Fraction(1) for _ in range(k))]
    orthant = tuple(
        (tuple(Fraction(-1) if i == j else Fraction(0) for i in range(k)),
         Fraction(0), False)
        for j in range(k)
    )
    while pending:
        point = pending.pop()
        if any(_point_in_region(certificate.region, point) for certificate in certificates):
            continue
        linear, guards = _linear_cell(family, point)
        local = explore(linear)
        for certificate in local.regions:
            if not _point_in_region(certificate.region, point):
                continue
            region = certificate.region
            narrowed = ParameterRegion(tuple(dict.fromkeys(region.nonnegative + guards)),
                                       region.positive, region.equal)
            certificates.append(replace(certificate, region=narrowed))
        forms = tuple(dict.fromkeys(
            form for certificate in certificates
            for form in certificate.region.nonnegative + certificate.region.positive + certificate.region.equal
            if form[0] or any(form[1])
        ))
        try:
            tree = _split_tree(forms, certificates, k, path=orthant)
        except _Uncovered as error:
            pending.append(error.point)
            continue
        atlas = ParametricAtlas(tuple(certificates), tree)
        problems = verify_atlas(family, atlas)
        if problems:
            raise AtlasUncertified("invalid explored symbolic atlas: " + "; ".join(problems))
        return atlas
    raise AtlasUncertified("could not cover the symbolic parameter cone")
