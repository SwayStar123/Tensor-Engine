"""Exact certificate-driven exploration of parametric linear programs."""
from __future__ import annotations

from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product
from math import gcd, lcm

from .lp import DENOMINATOR, TOL, Polyhedron, combination, exact_dual, infeasibility_witness, rational_point
from .exponents import Envelope, Mono

Affine = tuple[Fraction, tuple[Fraction, ...]]
Bound = Affine | Mono | Envelope

_feasibility_cache: ContextVar[dict | None] = ContextVar("_feasibility_cache", default=None)
_work_budget: ContextVar[list[int] | None] = ContextVar("_work_budget", default=None)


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


def _affine_add(left: Affine, right: Affine) -> Affine:
    return left[0] + right[0], tuple(a + b for a, b in zip(left[1], right[1]))


def _affine_scale(value: Fraction, form: Affine) -> Affine:
    return value * form[0], tuple(value * coefficient for coefficient in form[1])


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
    if isinstance(value, Mono):
        return _mono_affine(value, parameters)
    groups = [[(_mono_affine(term, parameters), term.at(dict(zip(parameters, point))))
               for term in group] for group in value.groups]
    minima = [min(group, key=lambda item: item[1]) for group in groups]
    return max(minima, key=lambda item: item[1])[0]


def _bound_cell(value: Bound, parameters: Sequence[str], point: Sequence[Fraction]) -> tuple[Affine, ...]:
    """Guards for one local linear piece of a symbolic bound."""
    if not isinstance(value, Envelope):
        return ()
    groups = [[(_mono_affine(term, parameters), term.at(dict(zip(parameters, point))))
               for term in group] for group in value.groups]
    minima = [min(group, key=lambda item: item[1]) for group in groups]
    winner_index = max(range(len(minima)), key=lambda index: minima[index][1])
    winner = minima[winner_index][0]
    guards = []
    guards.extend(_affine_add(term, _affine_scale(-1, winner))
                  for term, _ in groups[winner_index])
    guards.extend(_affine_add(winner, _affine_scale(-1, minimum))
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
    row = lambda item: ParametricRow(item.form, _linear_bound(item.bound, family.parameters, point))
    pin = lambda item: ParametricPin(item.variable, _linear_bound(item.value, family.parameters, point))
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


@dataclass(frozen=True)
class ParametricRow:
    """An inequality ``form . x <= bound[0] + bound[1] . w``."""

    form: dict[int, Fraction]
    bound: Bound


@dataclass(frozen=True)
class ParametricPin:
    """An equality fixing one LP coordinate to an affine parameter form."""

    variable: int
    value: Bound


@dataclass(frozen=True)
class ParametricBranch:
    """Additional rows and pins for one member of a polyhedral union."""

    rows: tuple[ParametricRow, ...] = ()
    pins: tuple[ParametricPin, ...] = ()


@dataclass(frozen=True)
class ParametricFamily:
    """An LP family whose constraint matrix is independent of its parameters."""

    names: tuple[str, ...]
    parameters: tuple[str, ...]
    rows: tuple[ParametricRow, ...]
    pins: tuple[ParametricPin, ...]
    order: tuple[int, ...]
    disjunctions: tuple[tuple[ParametricBranch, ...], ...] = ()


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
class InfeasibleCertificate:
    """A regional Farkas contradiction."""

    region: ParameterRegion
    multipliers: dict[int, Fraction]


@dataclass(frozen=True)
class UnboundedCertificate:
    """A parameter-independent recession direction at an objective stage."""

    region: ParameterRegion
    stage: int
    direction: tuple[Fraction, ...]
    witness: tuple[Affine, ...] = ()
    duals: tuple[dict[int, Fraction], ...] = ()
    stage_values: tuple[Affine, ...] = ()


@dataclass(frozen=True)
class DisjunctiveCertificate:
    """A relaxation optimum made feasible by one choice per disjunction."""

    region: ParameterRegion
    certificate: FamilyCertificate
    choices: tuple[int, ...] | None = None
    winner: int | None = None
    losing: tuple[FamilyCertificate, ...] = ()


FamilyCertificate = (RegionalCertificate | InfeasibleCertificate | UnboundedCertificate
                     | DisjunctiveCertificate)


@dataclass(frozen=True)
class AtlasLeaf:
    """A split-tree leaf contained in one certified region."""

    certificate: int


@dataclass(frozen=True)
class AtlasEmpty:
    pass  # A split-tree leaf whose path is exactly infeasible.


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

    regions: tuple[FamilyCertificate, ...]
    tree: AtlasTree


def region_implies_nonnegative(region: ParameterRegion, form: Affine) -> bool:
    """Return whether a region exactly implies that an affine form is nonnegative."""
    return not _strict_feasible(
        _region_inequalities(region) + [(form[1], -form[0], True)]
    )


def certificate_primal(certificate: FamilyCertificate) -> tuple[Affine, ...] | None:
    """Return the certified optimal map, when the region has a finite optimum."""
    if isinstance(certificate, RegionalCertificate):
        return certificate.primal
    if isinstance(certificate, DisjunctiveCertificate):
        return certificate_primal(certificate.certificate)
    return None


def atlas_envelope(family: ParametricFamily, atlas: ParametricAtlas, variable: int) -> Envelope | Mono:
    """Render one continuous homogeneous regional optimum as an exactly checked envelope."""
    selected = []
    for certificate in atlas.regions:
        primal = certificate_primal(certificate)
        if primal is None:
            raise ValueError(f"{family.names[variable]} has no finite regional map")
        form = primal[variable]
        if form[0]:
            raise ValueError(f"{family.names[variable]} has a non-homogeneous regional map")
        selected.append((certificate.region, form))
    forms = tuple(dict.fromkeys(form for _, form in selected))
    groups = []
    for region, chosen in selected:
        group = tuple(form for form in forms if region_implies_nonnegative(
            region, _affine_add(form, _affine_scale(-1, chosen))))
        if chosen not in group:
            raise ValueError(f"{family.names[variable]} has an unrepresentable regional map")
        groups.append(tuple(Mono.from_dict(dict(zip(family.parameters, form[1]))) for form in group))
    envelope = Envelope(tuple(groups))
    for region, chosen in selected:
        for group in envelope.groups:
            if not any(region_implies_nonnegative(region, (
                    -chosen[0],
                    tuple(a - term.get(name) for a, name in zip(chosen[1], family.parameters)),
            )) for term in group):
                raise ValueError(f"{family.names[variable]} jumps across a regional hyperplane")
    return envelope


def _certificate_stage_values(certificate: FamilyCertificate) -> tuple[Affine, ...] | None:
    if isinstance(certificate, RegionalCertificate):
        return certificate.stage_values
    if isinstance(certificate, DisjunctiveCertificate):
        return _certificate_stage_values(certificate.certificate)
    return None


def _certificate_outcome(certificate: FamilyCertificate):
    """Return infeasible, finite, or unbounded with its exact finite prefix."""
    if isinstance(certificate, DisjunctiveCertificate):
        return _certificate_outcome(certificate.certificate)
    if isinstance(certificate, InfeasibleCertificate):
        return "infeasible", ()
    if isinstance(certificate, UnboundedCertificate):
        return "unbounded", certificate.stage_values
    return "finite", certificate.stage_values


def _family_structure_problems(family: ParametricFamily) -> list[str]:
    """Validate every row and pin before a certificate can index its primal."""
    k = len(family.parameters)
    problems = []

    def check(rows, pins, where, inherited_pins):
        if any(variable < 0 or variable >= len(family.names)
               for row in rows for variable in row.form):
            problems.append(f"{where}row refers to an absent variable")
        if any(pin.variable < 0 or pin.variable >= len(family.names) for pin in pins):
            problems.append(f"{where}pin refers to an absent variable")
        forms = [row.bound for row in rows] + [pin.value for pin in pins]
        if any(isinstance(form, tuple) and len(form[1]) != k for form in forms):
            problems.append(f"{where}affine form has the wrong parameter dimension")
        variables = [pin.variable for pin in pins]
        if len(set(variables)) != len(variables) or any(v in inherited_pins for v in variables):
            problems.append(f"{where}family pins a variable more than once")

    base_pins = {pin.variable for pin in family.pins}
    check(family.rows, family.pins, "", set())
    prior_groups: set[int] = set()
    for group_index, group in enumerate(family.disjunctions):
        group_pins: set[int] = set()
        for branch_index, branch in enumerate(group):
            check(branch.rows, branch.pins,
                  f"disjunction {group_index} branch {branch_index}: ",
                  base_pins | prior_groups)
            group_pins.update(pin.variable for pin in branch.pins)
        prior_groups.update(group_pins)
    return problems


def _atlas_structure_problems(
        atlas: ParametricAtlas | Sequence[RegionalCertificate], dimensions: int) -> list[str]:
    """Validate parameter-space forms before any feasibility query."""
    certificates = atlas.regions if isinstance(atlas, ParametricAtlas) else tuple(atlas)
    problems = []

    def check_certificate(certificate: FamilyCertificate, where: str) -> None:
        forms = (certificate.region.nonnegative + certificate.region.positive
                 + certificate.region.equal)
        if any(len(form[1]) != dimensions for form in forms):
            problems.append(f"{where}affine form has the wrong parameter dimension")
        if isinstance(certificate, DisjunctiveCertificate):
            check_certificate(certificate.certificate, where + "inner certificate: ")
            for index, losing in enumerate(certificate.losing):
                check_certificate(losing, where + f"losing certificate {index}: ")

    for index, certificate in enumerate(certificates):
        check_certificate(certificate, f"region {index}: ")

    def check_tree(node: AtlasTree, where: str) -> None:
        if not isinstance(node, AtlasSplit):
            return
        if len(node.form[1]) != dimensions:
            problems.append(f"{where}: split-tree form has the wrong parameter dimension")
        check_tree(node.negative, where + "/negative")
        check_tree(node.equal, where + "/equal")
        check_tree(node.positive, where + "/positive")

    if isinstance(atlas, ParametricAtlas):
        check_tree(atlas.tree, "root")
    return problems


def _branch_family(family: ParametricFamily, branch: int) -> ParametricFamily:
    selected = family.disjunctions[0][branch]
    return ParametricFamily(family.names, family.parameters, family.rows + selected.rows,
                            family.pins + selected.pins, family.order, family.disjunctions[1:])


def _verify_status(family: ParametricFamily, certificate: FamilyCertificate) -> list[str]:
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
    if isinstance(certificate, DisjunctiveCertificate):
        if not family.disjunctions:
            return ["disjunctive certificate has no family disjunction to resolve"]
        if certificate.choices is None:
            return _verify_enumerated_disjunction(family, certificate)
        problems = []
        if len(certificate.choices) != len(family.disjunctions):
            return ["disjunctive choice count differs from the family"]
        relaxation = replace(family, disjunctions=())
        inner = replace(certificate.certificate, region=certificate.region)
        problems.extend("relaxation: " + item for item in _verify_status(relaxation, inner))
        primal = certificate_primal(certificate.certificate)
        if primal is None:
            return problems + ["disjunctive relaxation has no finite primal map"]
        assumptions = _region_inequalities(certificate.region)
        for group, choice in enumerate(certificate.choices):
            if choice < 0 or choice >= len(family.disjunctions[group]):
                problems.append(f"disjunction {group} choice refers to an absent branch")
                continue
            branch = family.disjunctions[group][choice]
            for row, item in enumerate(branch.rows):
                used = _affine_zero(len(family.parameters))
                for variable, coefficient in item.form.items():
                    used = _affine_add(used, _affine_scale(coefficient, primal[variable]))
                slack = _affine_add(item.bound, _affine_scale(-1, used))
                if _strict_feasible(assumptions + [(slack[1], -slack[0], True)]):
                    problems.append(f"disjunction {group} branch row {row} is not a region guard")
            for pin, item in enumerate(branch.pins):
                difference = _affine_add(primal[item.variable], _affine_scale(-1, item.value))
                for sign in (Fraction(1), Fraction(-1)):
                    failure = _affine_scale(sign, difference)
                    if _strict_feasible(assumptions + [(failure[1], -failure[0], True)]):
                        problems.append(f"disjunction {group} branch pin {pin} is not fixed on the region")
                        break
        return problems
    if isinstance(certificate, RegionalCertificate):
        if family.disjunctions:
            return ["regional certificate does not resolve the family's disjunctions"]
        return verify_region(family, certificate)
    if isinstance(certificate, InfeasibleCertificate):
        problems = []
        if family.disjunctions:
            return ["infeasible certificate does not resolve the family's disjunctions"]
        if any(row < 0 or row >= len(family.rows) for row in certificate.multipliers):
            return ["Farkas certificate refers to an absent row"]
        if any(len(form[1]) != len(family.parameters)
               for form in (list(certificate.region.nonnegative) + list(certificate.region.positive)
                            + list(certificate.region.equal) + [row.bound for row in family.rows]
                            + [pin.value for pin in family.pins])):
            return ["affine form has the wrong parameter dimension"]
        if any(value < 0 for value in certificate.multipliers.values()):
            problems.append("Farkas certificate has a negative multiplier")
        combined = combination([(row.form, Fraction(0)) for row in family.rows], certificate.multipliers)
        pinned = {pin.variable: pin for pin in family.pins}
        free = {variable: value for variable, value in combined.items()
                if variable not in pinned and value}
        if free:
            problems.append("Farkas certificate leaves free coefficients")
        contradiction = _affine_zero(len(family.parameters))
        for row, value in certificate.multipliers.items():
            contradiction = _affine_add(contradiction, _affine_scale(value, family.rows[row].bound))
        for variable, value in combined.items():
            if value and variable in pinned:
                contradiction = _affine_add(
                    contradiction, _affine_scale(-value, pinned[variable].value))
        if _strict_feasible(_region_inequalities(certificate.region)
                            + [(tuple(-x for x in contradiction[1]), contradiction[0], False)]):
            problems.append("Farkas certificate is not contradictory throughout its region")
        return problems
    problems = []
    if family.disjunctions:
        return ["unbounded certificate does not resolve the family's disjunctions"]
    if certificate.stage < 0 or certificate.stage >= len(family.order):
        return ["unbounded certificate refers to an absent stage"]
    if len(certificate.direction) != len(family.names):
        return ["unbounded direction has the wrong dimension"]
    k = len(family.parameters)
    forms = (list(certificate.region.nonnegative) + list(certificate.region.positive)
             + list(certificate.region.equal) + [row.bound for row in family.rows]
             + [pin.value for pin in family.pins] + list(certificate.witness)
             + list(certificate.stage_values))
    if any(len(form[1]) != k for form in forms):
        return ["affine form has the wrong parameter dimension"]
    if len(certificate.witness) != len(family.names):
        problems.append("unbounded certificate has no feasible regional witness")
    else:
        prefix = RegionalCertificate(certificate.region, certificate.witness, certificate.duals,
                                     certificate.stage_values)
        prefix_family = replace(family, order=family.order[:certificate.stage])
        problems.extend("finite prefix: " + item for item in verify_region(prefix_family, prefix))
    for row, item in enumerate(family.rows):
        if sum(value * certificate.direction[i] for i, value in item.form.items()) > 0:
            problems.append(f"unbounded direction violates row {row}")
    fixed = {pin.variable for pin in family.pins} | set(family.order[:certificate.stage])
    if any(certificate.direction[i] for i in fixed):
        problems.append("unbounded direction moves a fixed coordinate")
    target = family.order[certificate.stage]
    if certificate.direction[target] <= 0:
        problems.append(f"stage {family.names[target]} does not increase along unbounded direction")
    return problems


def _verify_enumerated_disjunction(
        family: ParametricFamily, certificate: DisjunctiveCertificate) -> list[str]:
    problems = []
    if not family.disjunctions or not family.disjunctions[0]:
        return ["winner refers to an absent branch"]
    if certificate.winner is None or not 0 <= certificate.winner < len(family.disjunctions[0]):
        return ["winner refers to an absent branch"]
    if len(certificate.losing) != len(family.disjunctions[0]) - 1:
        return ["a losing branch certificate is missing"]
    winner_family = _branch_family(family, certificate.winner)
    winner = replace(certificate.certificate, region=certificate.region)
    problems.extend("winner: " + item for item in _verify_status(winner_family, winner))

    def can_beat(ours, theirs):
        ours_status, ours_values = ours
        theirs_status, theirs_values = theirs
        if theirs_status == "infeasible":
            return False
        if ours_status == "infeasible":
            return True
        equalities = []
        assumptions = _region_inequalities(certificate.region)
        for ours_value, theirs_value in zip(ours_values, theirs_values):
            difference = _affine_add(ours_value, _affine_scale(-1, theirs_value))
            if _strict_feasible(assumptions + equalities
                                + [(difference[1], -difference[0], True)]):
                return True
            equalities.extend(((difference[1], -difference[0], False),
                               (tuple(-x for x in difference[1]), difference[0], False)))
        theirs_ends_first = len(theirs_values) < len(ours_values)
        same_stage_against_finite = (len(theirs_values) == len(ours_values)
                                     and ours_status == "finite")
        return (theirs_status == "unbounded"
                and (theirs_ends_first or same_stage_against_finite)
                and _strict_feasible(assumptions + equalities))

    losing_index = 0
    for branch in range(len(family.disjunctions[0])):
        if branch == certificate.winner:
            continue
        other = certificate.losing[losing_index]
        losing_index += 1
        branch_family = _branch_family(family, branch)
        narrowed = replace(other, region=certificate.region)
        problems.extend(f"branch {branch}: {item}" for item in _verify_status(branch_family, narrowed))
        ours_values = _certificate_outcome(certificate.certificate)
        their_values = _certificate_outcome(other)
        if can_beat(ours_values, their_values):
            detail = ("unbounded branch can beat the winner"
                      if their_values[0] == "unbounded"
                      else "feasible branch beats the infeasible winner"
                      if ours_values[0] == "infeasible"
                      else "bound can beat the winner")
            problems.append(f"branch {branch}: {detail}")
    return problems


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
        combined = combination([(row.form, Fraction(0)) for row in family.rows], dual)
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
    """Decide affine feasibility, reusing exact-content queries within one exploration."""
    key = tuple(inequalities)
    cache = _feasibility_cache.get()
    if cache is not None and key in cache:
        return cache[key]
    result = _strict_feasible_uncached(key)
    if cache is not None:
        cache[key] = result
    return result


def _strict_feasible_uncached(inequalities: Sequence[tuple[tuple[Fraction, ...], Fraction, bool]]) -> bool:
    """Decide affine feasibility with an exactly certified maximum strict margin."""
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
    if result.status == "infeasible":
        infeasibility_witness(rows, dimensions + 1, {})
        return False
    if not result.optimal or result.x is None or result.dual is None:
        raise ValueError("strict-feasibility LP did not have a finite optimum")
    point = rational_point(rows, {}, result.x)
    dual = exact_dual(rows, dimensions + 1, set(), margin, result.dual[:len(rows)])
    bound = sum(value * rows[row][1] for row, value in dual.items())
    if point[margin] > 0:
        return True
    if bound > 0:
        raise ValueError("strict-feasibility primal and dual certificates disagree")
    return False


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
    problems: list[str] = _family_structure_problems(family)
    problems.extend(_atlas_structure_problems(atlas, len(family.parameters)))
    if problems:
        return problems
    for index, certificate in enumerate(certificates):
        checked_family = family
        if _has_symbolic_bounds(family):
            point = _relative_interior(certificate.region, len(family.parameters))
            if point is None:
                problems.append(f"region {index}: piecewise bound region has no representative point")
                continue
            checked_family, active = _linear_cell(family, point)
            for guard in active:
                if not region_implies_nonnegative(certificate.region, guard):
                    problems.append(f"region {index}: active piece is not guarded throughout the region")
        problems.extend(f"region {index}: {problem}" for problem in _verify_status(checked_family, certificate))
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


def _relative_interior(region: ParameterRegion, dimensions: int) -> tuple[Fraction, ...] | None:
    """Find a point away from every inequality that is not fixed by the region's equalities."""
    equalities = ParameterRegion(equal=region.equal)
    inequalities = _region_inequalities(equalities)
    for form in region.nonnegative:
        fixed = region_implies_nonnegative(region, _affine_scale(-1, form))
        inequalities.append((tuple(-value for value in form[1]), form[0], not fixed))
    inequalities.extend((tuple(-value for value in form[1]), form[0], True)
                        for form in region.positive)
    return _parameter_point(inequalities, dimensions)


class _SparseFactorization:
    """Incremental exact row echelon factorisation with affine right-hand sides."""

    def __init__(self, n: int, k: int, column_weight: dict[int, int]):
        self.n = n
        self.k = k
        self.column_weight = column_weight
        self.rows: list[tuple[int, dict[int, Fraction], Affine]] = []

    def add(self, form: dict[int, Fraction], right: Affine, *, required: bool = False) -> bool:
        row = {column: value for column, value in form.items() if value}
        rhs = right
        for pivot, existing, existing_rhs in self.rows:
            factor = row.pop(pivot, Fraction(0))
            if not factor:
                continue
            for column, value in existing.items():
                if column == pivot:
                    continue
                updated = row.get(column, Fraction(0)) - factor * value
                if updated:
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


def _regional_map(family: ParametricFamily, parameter: tuple[Fraction, ...],
                  point: Sequence[Fraction], duals: Sequence[dict[int, Fraction]]):
    equations = [({pin.variable: Fraction(1)}, pin.value) for pin in family.pins]
    fixed_forms = {pin.variable: pin.value for pin in family.pins}
    stage_values = []
    for target, dual in zip(family.order, duals):
        combined = combination([(row.form, Fraction(0)) for row in family.rows], dual)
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
    column_weight = {column: sum(column in form for form in candidate_forms)
                     for column in range(len(family.names))}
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
    direction = tuple(Fraction(float(value)).limit_denominator(DENOMINATOR) for value in result.x)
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
        duals.append(exact_dual(rows, n, set(fixed), target, result.dual[:len(rows)]))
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
        raise ValueError("invalid explored disjunctive atlas: " + "; ".join(problems))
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
            raise ValueError("invalid explored disjunctive atlas: " + "; ".join(problems))
        return atlas


def _at(form: Affine, point: Sequence[Fraction]) -> Fraction:
    return form[0] + sum(a * b for a, b in zip(form[1], point))


def explore(family: ParametricFamily, max_regions: int | None = None) -> ParametricAtlas:
    """Discover exact regional bases until their guards cover the parameter orthant."""
    if max_regions is not None and _work_budget.get() is None:
        token = _work_budget.set([0, max_regions])
        try:
            return explore(family)
        finally:
            _work_budget.reset(token)
    if _feasibility_cache.get() is not None:
        return _explore(family)
    token = _feasibility_cache.set({})
    try:
        return _explore(family)
    finally:
        _feasibility_cache.reset(token)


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
            raise ValueError("invalid explored atlas: " + "; ".join(problems))
        return atlas
    raise ValueError("could not cover the parameter cone")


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
            raise ValueError("invalid explored symbolic atlas: " + "; ".join(problems))
        return atlas
    raise ValueError("could not cover the symbolic parameter cone")
