import random
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine.parametric import (
    AtlasEmpty,
    AtlasLeaf,
    AtlasSplit,
    ParameterRegion,
    ParametricBranch,
    ParametricFamily,
    ParametricPin,
    ParametricRow,
    RegionalCertificate,
)
from tensor_engine._parametric_affine import WorkBudgetExceeded, _strict_witness_uncached
from tensor_engine.parametric_explore import explore
from tensor_engine.parametric_verify import (_relative_interior, certificate_primal, region_implies_nonnegative,
                                             verify_atlas)
from tensor_engine.exponents import Envelope, Mono, mono_min


def affine(constant=0, *coefficients):
    return Fraction(constant), tuple(Fraction(value) for value in coefficients)


def b6_atlas():
    family = ParametricFamily(
        names=("x",),
        parameters=("u", "v"),
        rows=(
            ParametricRow({0: Fraction(1)}, affine(0, 1, Fraction(-1499, 1000))),
            ParametricRow({0: Fraction(1)}, affine(0, -1, Fraction(1501, 1000))),
            ParametricRow({0: Fraction(1)}, affine(0, 0, 0)),
        ),
        pins=(),
        order=(0,),
    )
    pieces = (
        RegionalCertificate(
            ParameterRegion(nonnegative=(affine(0, 0, 0), affine(0, -2, 3),
                                            affine(0, -1, Fraction(1499, 1000)))),
            (affine(0, 1, Fraction(-1499, 1000)),),
            ({0: Fraction(1)},),
            (affine(0, 1, Fraction(-1499, 1000)),),
        ),
        RegionalCertificate(
            ParameterRegion(nonnegative=(affine(0, 1, Fraction(-1499, 1000)),
                                            affine(0, -1, Fraction(1501, 1000)),
                                            affine(0, 0, 0))),
            (affine(0, 0, 0),),
            ({2: Fraction(1)},),
            (affine(0, 0, 0),),
        ),
        RegionalCertificate(
            ParameterRegion(nonnegative=(affine(0, 2, -3), affine(0, 0, 0),
                                            affine(0, 1, Fraction(-1501, 1000)))),
            (affine(0, -1, Fraction(1501, 1000)),),
            ({1: Fraction(1)},),
            (affine(0, -1, Fraction(1501, 1000)),),
        ),
    )
    return family, pieces


def evaluate(form, point):
    return form[0] + sum(coefficient * value for coefficient, value in zip(form[1], point))


def test_b6_exact_regions_cover_narrow_cone_and_sampling_misses_it():
    family, _ = b6_atlas()
    atlas = explore(family)
    pieces = atlas.regions
    assert verify_atlas(family, atlas) == []
    expected = {
        (Fraction(1499), Fraction(1000)): Fraction(0),
        (Fraction(3), Fraction(2)): Fraction(0),
        (Fraction(1501), Fraction(1000)): Fraction(0),
        (Fraction(0), Fraction(1)): Fraction(-1499, 1000),
        (Fraction(1), Fraction(0)): Fraction(-1),
        (Fraction(0), Fraction(0)): Fraction(0),
    }
    for point, optimum in expected.items():
        values = [evaluate(piece.primal[0], point) for piece in pieces
                  if all(evaluate(guard, point) >= 0 for guard in piece.region.nonnegative)]
        assert values
        assert values == [optimum] * len(values)
    sampled = ((Fraction(u), Fraction(v)) for u in (1, 2, 4) for v in (1, 2, 4))
    def wrong(u, v):
        return min(u - Fraction(1499, 1000) * v,
                   Fraction(1501, 1000) * v - u)

    assert all(wrong(u, v) == min(wrong(u, v), Fraction(0)) for u, v in sampled)
    assert wrong(Fraction(3), Fraction(2)) == Fraction(1, 500)


def test_exploration_has_a_deterministic_regional_solve_budget():
    family, _ = b6_atlas()
    with pytest.raises(WorkBudgetExceeded, match="budget exhausted after 1 work units") as caught:
        explore(family, max_regions=1)
    assert caught.value.completed == 1


def test_split_tree_mutations_are_rejected():
    family, _ = b6_atlas()
    atlas = explore(family)
    assert isinstance(atlas.tree, AtlasSplit)
    missing = replace(atlas, tree=AtlasEmpty())
    assert any("empty leaf is feasible" in problem for problem in verify_atlas(family, missing))
    wrong_side = replace(
        atlas,
        tree=replace(atlas.tree, negative=atlas.tree.positive, positive=atlas.tree.negative),
    )
    assert verify_atlas(family, wrong_side)
    bad_index = replace(atlas, tree=AtlasLeaf("0"))
    assert any("leaf certificate is not an integer" in problem
               for problem in verify_atlas(family, bad_index))
    bad_node = replace(atlas, tree=object())
    assert any("node has invalid type" in problem
               for problem in verify_atlas(family, bad_node))


def test_split_tree_form_with_wrong_parameter_dimension_is_reported():
    family = ParametricFamily(
        names=("x",),
        parameters=("u",),
        rows=(ParametricRow({0: Fraction(1)}, affine(0, 1)),),
        pins=(),
        order=(0,),
    )
    atlas = explore(family)
    malformed = replace(
        atlas,
        tree=AtlasSplit(affine(0, 1, 1), AtlasLeaf(0), AtlasLeaf(0), AtlasLeaf(0)),
    )
    assert any("split-tree form has the wrong parameter dimension" in problem
               for problem in verify_atlas(family, malformed))


def test_symbolic_certificate_region_with_wrong_parameter_dimension_is_reported():
    family = ParametricFamily(
        names=("x",),
        parameters=("u",),
        rows=(ParametricRow({0: Fraction(1)}, Mono.of(u=1)),),
        pins=(),
        order=(0,),
    )
    atlas = explore(family)
    malformed = replace(
        atlas.regions[0],
        region=ParameterRegion(nonnegative=(affine(0, 1, 2),)),
    )
    changed = replace(atlas, regions=(malformed,) + atlas.regions[1:])
    assert any("affine form has the wrong parameter dimension" in problem
               for problem in verify_atlas(family, changed))


@pytest.mark.parametrize("seed", range(3))
def test_explore_maps_match_small_random_families(seed):
    randomizer = random.Random(seed)
    parameters = ("u", "v") if seed < 2 else ("u", "v", "q")
    rows = []
    bounds = []
    for variable in range(3):
        alternatives = []
        for _ in range(2):
            coefficients = tuple(Fraction(randomizer.randint(0, 4)) for _ in parameters)
            alternatives.append(affine(0, *coefficients))
            rows.append(ParametricRow({variable: Fraction(1)}, alternatives[-1]))
        bounds.append(alternatives)
    family = ParametricFamily(tuple(f"x{i}" for i in range(3)), parameters,
                              tuple(rows), (), (0, 1, 2))
    atlas = explore(family)
    assert verify_atlas(family, atlas) == []
    for _ in range(8):
        point = tuple(Fraction(randomizer.randint(0, 8), 8) for _ in parameters)
        expected = tuple(min(evaluate(bound, point) for bound in alternatives)
                         for alternatives in bounds)
        maps = [tuple(evaluate(form, point) for form in certificate.primal)
                for certificate in atlas.regions
                if _contains(certificate.region, point)]
        assert maps
        assert maps == [expected] * len(maps)


def _contains(region, point):
    return (all(evaluate(form, point) >= 0 for form in region.nonnegative)
            and all(evaluate(form, point) > 0 for form in region.positive)
            and all(evaluate(form, point) == 0 for form in region.equal))


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("remove", "atlas does not cover"),
        ("piece", "row 0 feasibility"),
        ("guard", "row 1 feasibility"),
        ("dual", "dual leaves free coefficients"),
    ),
)
def test_b6_certificate_mutations_are_rejected(mutation, message):
    family, original = b6_atlas()
    pieces = list(original)
    if mutation == "remove":
        pieces.pop(1)
    elif mutation == "piece":
        pieces[0] = replace(pieces[0], primal=(affine(0, 2, Fraction(-1499, 1000)),))
    elif mutation == "guard":
        guards = list(pieces[0].region.nonnegative)
        pieces[0] = replace(
            pieces[0], region=ParameterRegion(nonnegative=(guards[0], affine(0, 1, 0)))
        )
    else:
        pieces[0] = replace(pieces[0], duals=({0: Fraction(2)},))
    assert any(message in problem for problem in verify_atlas(family, pieces))


def test_disjunctive_branch_wins_only_on_narrow_cone():
    from tensor_engine.parametric import DisjunctiveCertificate, ParametricBranch

    family = ParametricFamily(
        names=("x",),
        parameters=("u", "v"),
        rows=(),
        pins=(),
        order=(0,),
        disjunctions=((
            ParametricBranch(rows=(
                ParametricRow({0: Fraction(1)}, affine(0, 1, Fraction(-1499, 1000))),
                ParametricRow({0: Fraction(1)}, affine(0, -1, Fraction(1501, 1000))),
            )),
            ParametricBranch(rows=(ParametricRow({0: Fraction(1)}, affine(0, 0, 0)),)),
        ),),
    )
    atlas = explore(family)
    assert verify_atlas(family, atlas) == []
    narrow = [certificate for certificate in atlas.regions
              if isinstance(certificate, DisjunctiveCertificate)
              and certificate.winner == 0
              and _contains(certificate.region, (Fraction(3), Fraction(2)))]
    assert narrow
    broken = replace(narrow[0], losing=narrow[0].losing[:-1])
    regions = tuple(broken if certificate is narrow[0] else certificate
                    for certificate in atlas.regions)
    assert any("losing branch certificate is missing" in problem
               for problem in verify_atlas(family, replace(atlas, regions=regions)))


def test_disjunctive_exploration_does_not_split_on_an_objective_map():
    """Only differences between branch objectives can change the winning branch."""
    from tensor_engine.parametric import AtlasLeaf, DisjunctiveCertificate, ParametricBranch

    shared = affine(0, 1, -1)
    family = ParametricFamily(
        names=("x",), parameters=("u", "v"), rows=(), pins=(), order=(0,),
        disjunctions=((
            ParametricBranch(rows=(ParametricRow({0: Fraction(1)}, shared),)),
            ParametricBranch(rows=(ParametricRow(
                {0: Fraction(1)}, affine(-1, 1, -1)),)),
        ),),
    )
    atlas = explore(family)
    assert verify_atlas(family, atlas) == []
    assert isinstance(atlas.tree, AtlasLeaf)
    certificate = atlas.regions[atlas.tree.certificate]
    assert isinstance(certificate, DisjunctiveCertificate)
    assert certificate.winner == 0
    for point in ((Fraction(3), Fraction(1)), (Fraction(1), Fraction(3))):
        assert evaluate(certificate.certificate.primal[0], point) == point[0] - point[1]


def test_piecewise_bound_refines_a_narrow_binding_cone():
    bound = mono_min((Mono.of(u=1, v=Fraction(-1499, 1000)),
                      Mono.of(u=-1, v=Fraction(1501, 1000)), Mono()))
    family = ParametricFamily(
        names=("x",), parameters=("u", "v"),
        rows=(ParametricRow({0: Fraction(1)}, bound),), pins=(), order=(0,),
    )
    atlas = explore(family)
    assert verify_atlas(family, atlas) == []
    for point, expected in (((Fraction(3), Fraction(2)), Fraction(0)),
                            ((Fraction(1499), Fraction(1000)), Fraction(0)),
                            ((Fraction(1), Fraction(1)), Fraction(-499, 1000))):
        values = [evaluate(certificate.primal[0], point) for certificate in atlas.regions
                  if isinstance(certificate, RegionalCertificate)
                  and _contains(certificate.region, point)]
        assert values == [expected] * len(values) and values


def test_piecewise_bound_only_refines_active_pieces(monkeypatch):
    """Dominated envelope pieces do not create their global hyperplane arrangement."""
    import tensor_engine.parametric_explore as parametric

    bound = Envelope(((Mono(), *(Mono.of(u=power) for power in range(1, 25))),))
    family = ParametricFamily(
        names=("x",), parameters=("u",),
        rows=(ParametricRow({0: Fraction(1)}, bound),), pins=(), order=(0,),
    )
    solves = 0
    original = parametric._solve_region

    def measured(*args, **kwargs):
        nonlocal solves
        solves += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(parametric, "_solve_region", measured)
    atlas = explore(family)
    assert verify_atlas(family, atlas) == []
    assert [evaluate(certificate_primal(certificate)[0], (Fraction(3),))
            for certificate in atlas.regions] == [Fraction(0)]
    assert solves == 1

    certificate = atlas.regions[0]
    broken = replace(certificate, region=ParameterRegion())
    assert "active piece is not guarded" in " ".join(
        verify_atlas(family, replace(atlas, regions=(broken,))))


def test_infeasible_and_unbounded_regions_are_certified():
    from tensor_engine.parametric import InfeasibleCertificate, UnboundedCertificate

    infeasible = ParametricFamily(
        ("x",), ("u",),
        (ParametricRow({0: Fraction(1)}, affine(-1, 0)),
         ParametricRow({0: Fraction(-1)}, affine(-1, 0))),
        (), (0,),
    )
    infeasible_atlas = explore(infeasible)
    assert verify_atlas(infeasible, infeasible_atlas) == []
    assert isinstance(infeasible_atlas.regions[0], InfeasibleCertificate)

    unbounded = ParametricFamily(("x",), ("u",), (), (), (0,))
    unbounded_atlas = explore(unbounded)
    assert verify_atlas(unbounded, unbounded_atlas) == []
    assert isinstance(unbounded_atlas.regions[0], UnboundedCertificate)


def test_an_infeasible_part_of_the_cone_is_split_off_by_its_strict_guard():
    """1 + u + 2v - 2w <= x <= 2u - v is infeasible where u - 3v + 2w < 1: that certificate's guard is strict and on no
    regional guard's hyperplane, so the cover splits on it (else a point inside it is reported uncovered, then skipped
    as covered, and the cone is never covered)."""
    from tensor_engine.parametric import InfeasibleCertificate

    family = ParametricFamily(
        ("x",), ("u", "v", "w"),
        (ParametricRow({0: Fraction(1)}, affine(0, 2, -1, 0)), ParametricRow({0: Fraction(-1)}, affine(-1, -1, -2, 2))),
        (), (0,))
    atlas = explore(family)
    assert verify_atlas(family, atlas) == []
    infeasible = [region for region in atlas.regions if isinstance(region, InfeasibleCertificate)]
    assert [region.region.positive for region in infeasible] == [(affine(1, -1, 3, -2),)]


def test_all_disjunctive_branches_infeasible_are_certified_without_exception():
    family = ParametricFamily(
        ("x",), ("u",), (), (), (0,),
        ((ParametricBranch(rows=(ParametricRow({0: Fraction(1)}, affine(0, 0)),
                                ParametricRow({0: Fraction(-1)}, affine(-1, 0)))),
          ParametricBranch(rows=(ParametricRow({0: Fraction(1)}, affine(-2, 0)),
                                ParametricRow({0: Fraction(-1)}, affine(1, 0))))),),
    )
    atlas = explore(family)
    assert verify_atlas(family, atlas) == []


def test_disjunctive_winner_cannot_hide_unbounded_or_feasible_branch():
    from tensor_engine.parametric import DisjunctiveCertificate, InfeasibleCertificate

    family = ParametricFamily(
        ("x",), ("u",), (), (), (0,),
        ((ParametricBranch(rows=(ParametricRow({0: Fraction(1)}, affine(0, 0)),)),
          ParametricBranch()),),
    )
    atlas = explore(family)
    certificate = atlas.regions[0]
    assert isinstance(certificate, DisjunctiveCertificate)
    broken = replace(certificate, winner=0, certificate=certificate.losing[0],
                     losing=(certificate.certificate,))
    assert any("unbounded branch can beat" in problem
               for problem in verify_atlas(family, replace(atlas, regions=(broken,))))

    bounded_family = replace(family, disjunctions=((
        ParametricBranch(rows=(ParametricRow({0: Fraction(1)}, affine(0, 0)),)),
        ParametricBranch(rows=(ParametricRow({0: Fraction(1)}, affine(1, 0)),))),))
    bounded_atlas = explore(bounded_family)
    bounded = bounded_atlas.regions[0]
    infeasible = InfeasibleCertificate(bounded.region, {})
    broken = replace(bounded, winner=0, certificate=infeasible,
                     losing=(bounded.certificate,))
    assert any("feasible branch beats" in problem
               for problem in verify_atlas(bounded_family, replace(bounded_atlas, regions=(broken,))))


def test_nested_disjunction_preserves_an_unbounded_outcome():
    from tensor_engine.parametric import DisjunctiveCertificate, UnboundedCertificate

    family = ParametricFamily(
        ("x",), (), (), (), (0,),
        ((ParametricBranch(),
          ParametricBranch(rows=(ParametricRow({0: Fraction(1)}, affine(0)),))),
         (ParametricBranch(),)),
    )
    atlas = explore(family)
    outer = atlas.regions[0]
    assert isinstance(outer, DisjunctiveCertificate)
    assert isinstance(outer.certificate, DisjunctiveCertificate)
    assert isinstance(outer.certificate.certificate, UnboundedCertificate)
    assert verify_atlas(family, atlas) == []

    bounded = outer.losing[0]
    broken = replace(outer, winner=1, certificate=bounded,
                     losing=(outer.certificate,))
    problems = verify_atlas(family, replace(atlas, regions=(broken,)))
    assert any("unbounded branch can beat the winner" in problem for problem in problems)


@pytest.mark.parametrize(
    ("branch", "message"),
    ((ParametricBranch(rows=(ParametricRow({1: Fraction(1)}, affine(0)),)),
      "row refers to an absent variable"),
     (ParametricBranch(pins=(ParametricPin(1, affine(0)),)),
      "pin refers to an absent variable")),
)
def test_malformed_disjunctive_branch_is_reported(branch, message):
    family = ParametricFamily(
        ("x",), (), (ParametricRow({0: Fraction(1)}, affine(0)),), (), (0,),
        ((branch, ParametricBranch()),),
    )
    valid_family = replace(family, disjunctions=((ParametricBranch(), ParametricBranch()),))
    atlas = explore(valid_family)
    assert any(message in problem for problem in verify_atlas(family, atlas))


def test_disjunctive_comparison_continues_after_identical_regional_stage():
    from tensor_engine.parametric import DisjunctiveCertificate

    family = ParametricFamily(
        ("x", "y"), ("u",), (), (), (0, 1),
        ((ParametricBranch(pins=(
            ParametricPin(0, affine(0, 0)), ParametricPin(1, affine(0, 0)))),
          ParametricBranch(pins=(
            ParametricPin(0, affine(0, 1)), ParametricPin(1, affine(5, 0))))),),
    )
    atlas = explore(family)
    correct = next(c for c in atlas.regions if isinstance(c, DisjunctiveCertificate)
                   and not c.region.positive and len(c.region.nonnegative) > 1)
    wrong = replace(correct, winner=1 - correct.winner, certificate=correct.losing[0],
                    losing=(correct.certificate,))
    assert any("bound can beat" in problem for problem in verify_atlas(
        family, replace(atlas, regions=(wrong,), tree=AtlasLeaf(0))))


def test_bare_certificate_cannot_ignore_disjunctions():
    family = ParametricFamily(
        ("x",), ("u",), (ParametricRow({0: Fraction(1)}, affine(0, 0)),), (), (0,),
        ((ParametricBranch(pins=(ParametricPin(0, affine(-1, 0)),)),
          ParametricBranch(pins=(ParametricPin(0, affine(-2, 0)),))),),
    )
    certificate = RegionalCertificate(ParameterRegion(), (affine(0, 0),), ({0: Fraction(1)},), (affine(0, 0),))
    assert "does not resolve" in " ".join(verify_atlas(family, (certificate,)))


def test_unbounded_certificate_requires_feasible_witness():
    from tensor_engine.parametric import UnboundedCertificate

    family = ParametricFamily(
        ("x",), ("u",),
        (ParametricRow({0: Fraction(1)}, affine(-1, 0)),
         ParametricRow({0: Fraction(-1)}, affine(0, 0))), (), (0,),
    )
    certificate = UnboundedCertificate(ParameterRegion(), 0, (Fraction(1),))
    assert "no feasible regional witness" in " ".join(verify_atlas(family, (certificate,)))


def test_regional_guards_omit_constants_and_reduce_primitive_normals():
    family = ParametricFamily(
        names=("x",), parameters=("u",),
        rows=(ParametricRow({0: Fraction(1)}, affine(0, 3)),
              ParametricRow({0: Fraction(1)}, affine(0, 5)),
              ParametricRow({0: Fraction(1)}, affine(1, 3))),
        pins=(), order=(0,),
    )
    atlas = explore(family)
    assert verify_atlas(family, atlas) == []
    certificate = atlas.regions[0]
    assert isinstance(certificate, RegionalCertificate)
    assert certificate.region.nonnegative == (affine(0, 1),)
    assert certificate_primal(certificate) == (affine(0, 3),)


def test_region_implication_is_exact_on_boundary_and_strict_interior():
    region = ParameterRegion(nonnegative=(affine(0, 1, -1),))
    assert region_implies_nonnegative(region, affine(0, 2, -2))
    assert not region_implies_nonnegative(region, affine(0, -1, 1))


def test_multiple_disjunctions_are_conjoined_and_certified():
    family = ParametricFamily(
        names=("x",), parameters=("u", "v"), rows=(), pins=(), order=(0,),
        disjunctions=(
            (ParametricBranch(rows=(ParametricRow({0: Fraction(1)}, affine(0, 1, 0)),)),
             ParametricBranch(rows=(ParametricRow({0: Fraction(1)}, affine(0, 0, 1)),))),
            (ParametricBranch(rows=(ParametricRow(
                {0: Fraction(1)}, affine(0, Fraction(1, 2), 0)),)),
             ParametricBranch(rows=(ParametricRow(
                 {0: Fraction(1)}, affine(0, 0, Fraction(1, 2))),))),
        ),
    )
    atlas = explore(family)
    assert verify_atlas(family, atlas) == []
    for point, expected in (((Fraction(1), Fraction(3)), Fraction(3, 2)),
                            ((Fraction(3), Fraction(1)), Fraction(3, 2))):
        maps = [certificate_primal(certificate) for certificate in atlas.regions
                if _contains(certificate.region, point)]
        assert maps
        assert [evaluate(primal[0], point) for primal in maps] == [expected] * len(maps)


def test_many_independent_disjunctions_use_one_relaxation_atlas(monkeypatch):
    import tensor_engine.parametric_explore as parametric

    count = 12
    upper_u = []
    upper_v = []
    groups = []
    for variable in range(count):
        upper_u.append(ParametricRow({variable: Fraction(1)}, affine(0, 1, 0)))
        upper_v.append(ParametricRow({variable: Fraction(1)}, affine(0, 0, 1)))
        groups.append((
            ParametricBranch(rows=(ParametricRow(
                {variable: Fraction(-1)}, affine(0, -1, 0)),)),
            ParametricBranch(rows=(ParametricRow(
                {variable: Fraction(-1)}, affine(0, 0, -1)),)),
        ))
    family = ParametricFamily(
        tuple(f"x{i}" for i in range(count)), ("u", "v"), tuple(upper_u + upper_v), (),
        tuple(range(count)), tuple(groups),
    )
    solves = 0
    original = parametric._solve_region

    def measured(*args, **kwargs):
        nonlocal solves
        solves += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(parametric, "_solve_region", measured)
    atlas = explore(family)
    assert verify_atlas(family, atlas) == []
    point = (Fraction(2), Fraction(3))
    maps = [certificate_primal(certificate) for certificate in atlas.regions
            if _contains(certificate.region, point)]
    assert maps
    assert [[evaluate(form, point) for form in primal] for primal in maps] == [[Fraction(2)] * count]
    # The relaxation has two bases; enumerating the 12 binary groups would need 4096 leaves.
    assert solves <= 4


def test_disjunctive_relaxation_certifies_a_narrow_cone_choice():
    from tensor_engine.parametric import DisjunctiveCertificate

    bounds = (affine(0, 1, Fraction(-1499, 1000)),
              affine(0, -1, Fraction(1501, 1000)), affine(0, 0, 0))
    family = ParametricFamily(
        ("x",), ("u", "v"),
        tuple(ParametricRow({0: Fraction(1)}, bound) for bound in bounds), (), (0,),
        (tuple(ParametricBranch(rows=(ParametricRow({0: Fraction(-1)},
                                                    _affine_negative(bound)),))
               for bound in bounds),),
    )
    atlas = explore(family)
    assert verify_atlas(family, atlas) == []
    point = (Fraction(3), Fraction(2))
    certificates = [certificate for certificate in atlas.regions
                    if _contains(certificate.region, point)]
    assert certificates
    assert all(isinstance(certificate, DisjunctiveCertificate)
               and certificate.choices == (2,) for certificate in certificates)
    assert [evaluate(certificate_primal(certificate)[0], point)
            for certificate in certificates] == [Fraction(0)] * len(certificates)
    broken = replace(certificates[0], choices=(0,))
    regions = tuple(broken if item is certificates[0] else item for item in atlas.regions)
    assert any("branch row 0 is not a region guard" in problem
               for problem in verify_atlas(family, replace(atlas, regions=regions)))


def _affine_negative(form):
    return -form[0], tuple(-value for value in form[1])


def test_redundant_tight_rows_reconstruct_the_full_affine_basis():
    """Many repeated tight rows do not trigger a combinatorial basis search."""
    variables = 20
    rows = tuple(
        ParametricRow({variable: Fraction(1)}, affine(0, 1))
        for variable in range(variables)
        for _ in range(5)
    )
    family = ParametricFamily(
        tuple(f"x{i}" for i in range(variables)), ("u",), rows, (), tuple(range(variables)),
    )
    atlas = explore(family)
    assert verify_atlas(family, atlas) == []
    for certificate in atlas.regions:
        primal = certificate_primal(certificate)
        assert primal is not None
        assert primal == (affine(0, 1),) * variables


def test_sparse_factorization_shares_rank_selection_and_affine_solve():
    """A sparse dependency chain reconstructs every affine right-hand side exactly."""
    from tensor_engine.parametric_explore import _SparseFactorization

    factorization = _SparseFactorization(3, 2, {0: 1, 1: 2, 2: 2})
    assert factorization.add({0: Fraction(1), 1: Fraction(1)}, affine(1, 1, 0))
    assert factorization.add({1: Fraction(2), 2: Fraction(1)}, affine(2, 0, 1))
    assert not factorization.add({0: Fraction(2), 1: Fraction(2)}, affine(2, 2, 0))
    with pytest.raises(ValueError, match="dependent required equations"):
        factorization.add({0: Fraction(2), 1: Fraction(2)}, affine(2, 0, 0), required=True)
    assert factorization.add({2: Fraction(1)}, affine(3, 1, 1))
    assert factorization.solve() == (
        affine(Fraction(3, 2), Fraction(3, 2), 0),
        affine(Fraction(-1, 2), Fraction(-1, 2), 0),
        affine(3, 1, 1),
    )


def test_affine_combination_is_the_exact_fraction_sum():
    """`_affine_combination` equals Σ coefficient·form in Fraction arithmetic, entry for entry and as Fractions, over the
    shortest of k and the forms' lengths, on random sparse forms with zero coefficients and mixed denominators."""
    from tensor_engine._parametric_affine import _affine_combination

    def entry(rng):
        if rng.random() < 0.15:     # large coprime denominators
            return Fraction(rng.choice([-1, 1]) * rng.randrange(1, 10**19), rng.choice([10**9 + 7, 2**61 - 1, 10**18 + 9]))
        return Fraction(rng.choice([0, 0, 0, 1, -1, 2, -3, 5]), rng.choice([1, 1, 2, 3, 4, 6]))

    rng = random.Random(0)
    for _ in range(500):
        k = rng.randint(0, 4)
        terms = [(rng.choice([0, 1, -1, entry(rng)]),
                  (entry(rng), tuple(entry(rng) for _ in range(k + rng.choice([0, 0, 1, -1]) if k else k))))
                 for _ in range(rng.randint(0, 5))]
        size = min([k] + [len(form[1]) for _, form in terms])
        result = _affine_combination(terms, k)
        assert result == (sum((c * form[0] for c, form in terms), Fraction(0)),
                          tuple(sum((c * form[1][i] for c, form in terms), Fraction(0)) for i in range(size)))
        assert all(type(value) is Fraction for value in (result[0], *result[1]))


def test_sparse_factorization_eliminates_exactly_as_a_pass_over_every_row():
    """`_SparseFactorization.add` visits only the rows whose pivot the new row holds: the rows, and so the solve, are
    those of eliminating against every earlier row in order, on random sparse systems with cancellations."""
    from tensor_engine._parametric_affine import _affine_scale
    from tensor_engine.parametric_explore import _SparseFactorization

    def every_row(rows, form, rhs):
        row = {column: value for column, value in form.items() if value}
        for pivot, existing, existing_rhs in rows:
            factor = row.pop(pivot, None)
            if factor is None:
                continue
            for column, value in existing.items():
                if column == pivot:
                    continue
                updated = row.get(column, Fraction(0)) - factor * value
                if updated:
                    row[column] = updated
                else:
                    row.pop(column, None)
            rhs = (rhs[0] - factor * existing_rhs[0],
                   tuple(a - factor * b for a, b in zip(rhs[1], existing_rhs[1])))
        return row, rhs

    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(2, 9)
        factorization = _SparseFactorization(n, 1, {c: rng.randint(0, 3) for c in range(n)})
        for _ in range(2 * n):
            form = {c: Fraction(rng.choice([-2, -1, 1, 2, 3]), rng.choice([1, 2]))
                    for c in rng.sample(range(n), rng.randint(1, n))}
            right = affine(rng.randint(-3, 3), rng.randint(-3, 3))
            expected = every_row(factorization.rows, form, right)
            before = list(factorization.rows)
            added = factorization.add(form, right)
            assert added == bool(expected[0])
            if added:
                pivot, row, rhs = factorization.rows[-1]
                scale = expected[0][pivot]
                assert factorization.rows[:-1] == before and list(row.items()) == [
                    (column, value / scale) for column, value in expected[0].items()]
                assert rhs == _affine_scale(Fraction(1) / scale, expected[1])


def test_explore_caches_identical_feasibility_queries(monkeypatch):
    """Split containment and final verification share exact feasibility answers."""
    import tensor_engine._parametric_affine as parametric

    family = ParametricFamily(
        ("x",), ("u", "v"),
        (ParametricRow({0: Fraction(1)}, affine(0, 1, 0)),
         ParametricRow({0: Fraction(1)}, affine(0, 0, 1))),
        (), (0,),
    )
    original = parametric._strict_witness_uncached
    queries = set()

    def unique(inequalities):
        key = tuple(inequalities)
        assert key not in queries
        queries.add(key)
        return original(inequalities)

    monkeypatch.setattr(parametric, "_strict_witness_uncached", unique)
    atlas = explore(family)
    assert sorted(evaluate(certificate_primal(certificate)[0], (2, 1))
                  for certificate in atlas.regions if _contains(certificate.region, (2, 1))) == [Fraction(1)]


def test_atlas_envelope_drops_a_dominated_region_group():
    """Each region contributes the forms at or above its optimum there; a group another region's group dominates on
    every ray is dropped (exact): min(a, c), chosen as a on p < n, as c on p > n and as b on the boundary p = n (where
    a = b = c), renders as min(a, c), not max(min(a, c), min(a, b, c))."""
    from tensor_engine.parametric import ParametricAtlas
    from tensor_engine.parametric_verify import atlas_envelope
    F = Fraction
    a, b, c = (F(0), (F(1, 2), F(-1))), (F(0), (F(1), F(-3, 2))), (F(0), (F(0), F(-1, 2)))
    orthant = ((F(0), (F(1), F(0))), (F(0), (F(0), F(1))))
    below = ParameterRegion(nonnegative=orthant, positive=((F(0), (F(-1), F(1))),))     # p < n: optimum a
    above = ParameterRegion(nonnegative=orthant, positive=((F(0), (F(1), F(-1))),))     # p > n: optimum c
    boundary = ParameterRegion(nonnegative=orthant, equal=((F(0), (F(1), F(-1))),))     # p = n: optimum b
    family = ParametricFamily(("mu",), ("positions", "width"), (), (), ())
    atlas = ParametricAtlas(tuple(RegionalCertificate(region, (form,), (), ()) for region, form in
                                  ((below, a), (above, c), (boundary, b))), None)
    mono = lambda form: Mono.from_dict(dict(zip(family.parameters, form[1])))  # noqa: E731
    assert atlas_envelope(family, atlas, 0).groups == mono_min([mono(a), mono(c)]).groups     # the groups: `Envelope ==` is semantic


def test_a_region_on_a_boundary_ray_of_the_cone_has_a_representative_point():
    """{x <= 0, y >= x, y >= 0} meets the nonnegative cone only on the ray x = 0: that equality comes from the cone,
    not the region, and the representative point lies on the ray (it is not asked to make x < 0)."""
    F = Fraction
    region = ParameterRegion(nonnegative=((F(0), (F(-1), F(0))), (F(0), (F(-1), F(1))), (F(0), (F(0), F(1)))))
    point = _relative_interior(region, 2)
    assert point is not None and point[0] == 0 and point[1] > 0


def _plain_family():
    return ParametricFamily(("x",), ("u",), (ParametricRow({0: Fraction(1)}, affine(0, 1)),), (), (0,))


def _direct_disjunctive_family():
    return ParametricFamily(
        ("x",), ("u",), (ParametricRow({0: Fraction(1)}, affine(0, 1)),), (), (0,),
        ((ParametricBranch(rows=(ParametricRow({0: Fraction(-1)}, affine(0, -1)),)),
          ParametricBranch(rows=(ParametricRow({0: Fraction(-1)}, affine(-1, -1)),))),),
    )


def _branched_disjunctive_family():
    return ParametricFamily(
        ("x",), ("u", "v"), (), (), (0,),
        ((ParametricBranch(rows=(
            ParametricRow({0: Fraction(1)}, affine(0, 1, Fraction(-1499, 1000))),
            ParametricRow({0: Fraction(1)}, affine(0, -1, Fraction(1501, 1000))),
        )), ParametricBranch(rows=(ParametricRow({0: Fraction(1)}, affine(0, 0, 0)),))),),
    )


def _symbolic_family():
    return ParametricFamily(("x",), ("u",), (ParametricRow({0: Fraction(1)}, Mono.of(u=1)),), (), (0,))


@pytest.mark.parametrize("build, path", [
    (_plain_family, "_explore"),
    (_direct_disjunctive_family, "_explore_disjunction"),
    (_branched_disjunctive_family, "_explore_branched_relaxation"),
    (_symbolic_family, "_explore_symbolic"),
])
def test_explore_verifies_its_atlas_on_every_path(monkeypatch, build, path):
    """`explore` returns only an atlas `verify_atlas` passes, on each family kind (solve relies on it)."""
    import tensor_engine.parametric_explore as parametric

    family = build()
    reached = []
    original = getattr(parametric, path)

    def spy(candidate):
        reached.append(candidate is family)
        return original(candidate)

    monkeypatch.setattr(parametric, path, spy)
    # Only the top-level family is rejected: its internal sub-explorations must pass, so the final check is what raises.
    monkeypatch.setattr(parametric, "verify_atlas",
                        lambda candidate, atlas: ["probe"] if candidate is family else [])
    with pytest.raises(parametric.AtlasUncertified, match="probe"):
        explore(family)
    assert True in reached


def test_a_later_unbounded_stage_is_certified_at_the_earlier_stages_values():
    """x <= a is solved first; y >= 0 then has no maximum: the recession certificate's witness keeps x at a."""
    family = ParametricFamily(("x", "y"), ("a",), (ParametricRow({0: Fraction(1)}, affine(0, 1)),
                                                   ParametricRow({1: Fraction(-1)}, affine(0, 0))), (), (0, 1))
    atlas = explore(family)
    assert [type(c).__name__ for c in atlas.regions] == ["UnboundedCertificate"]
    assert atlas.regions[0].stage == 1 and atlas.regions[0].direction == (0, 1)
    assert verify_atlas(family, atlas) == []


def test_a_strict_margin_below_the_rounding_resolution_is_found_exactly():
    """0 < x < 1/2340: the optimal margin 1/2341 rounds to 0 at the solver's denominator (1000), a point the rows
    accept; the exact vertex of the tight rows has it, so the cell is strictly feasible, not a certificate mismatch."""
    (x,), _ = _strict_witness_uncached([((Fraction(-1),), Fraction(0), True), ((Fraction(2340),), Fraction(1), True)])
    assert 0 < x < Fraction(1, 2340)
