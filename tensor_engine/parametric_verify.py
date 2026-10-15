"""Exact verification of parametric LP certificates and atlas coverage."""
from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from dataclasses import replace
from itertools import product

from .exponents import Envelope, Mono
from .lp import combination
from .parametric import *
from ._parametric_affine import (_affine_add, _affine_scale, _affine_zero, _has_symbolic_bounds,
                                _linear_cell, _parameter_point, _region_failures,
                                _region_inequalities, _strict_feasible)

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
        if isinstance(node, AtlasEmpty):
            return
        if isinstance(node, AtlasLeaf):
            if type(node.certificate) is not int:
                problems.append(f"{where}: split-tree leaf certificate is not an integer")
            return
        if not isinstance(node, AtlasSplit):
            problems.append(f"{where}: split-tree node has invalid type")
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
