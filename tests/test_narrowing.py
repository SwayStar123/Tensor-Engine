"""Per-coefficient sufficient tag sets (`tensor_engine.narrowing`): on these LPs the joint release keeps exactly the
tags whose admitted failures could move a coefficient or empty the optimum (in general a sufficient set, not a minimal
one), and `verify_narrowing` refuses unsound narrowings."""
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import narrowing
from tensor_engine.errors import DerivationError
from tensor_engine.narrowing import (Deletion, Interval, NarrowingCertificate, TaggedLP, TaggedRow, certify, components,
                                     exists, release, released_family, sufficient)
from tensor_engine.parametric import ParametricBranch, ParametricFamily, ParametricRow, Witness, WorldBounds
from tensor_engine.parametric_verify import box_vertices, joint_system, verify_narrowing, worlds

ONE, HALF, ZERO = Fraction(1), Fraction(1, 2), Fraction(0)
DELETION = Deletion()
NO_ATTAINMENT = "failures (): no union branch attains the prefix at every box vertex"


def x_of(variable: int = 0) -> tuple:
    return {variable: ONE}, ZERO


def verified(narrowed) -> list[str]:
    return verify_narrowing(narrowed.family, narrowed.box, narrowed.renderer, narrowed.certificate)


def lifted(lp: TaggedLP, renderer, released) -> tuple[list[str], str]:
    """An unsound narrowing's verdicts: `verify_narrowing` on the nominal certificate reused at every world and box
    vertex of the ``released`` family (each multiplier moved to the row it named, θ columns aside, or dropped with it),
    and `certify`'s reason."""
    nominal_family, _ = released_family(lp, ())
    nominal = certify(lp, renderer, ())
    family, box = released_family(lp, released)
    n = len(family.names)

    def moved(proof, world, values):
        old = joint_system(nominal_family, (), home, values)
        new = [({i: c for i, c in form.items() if i < n}, bound) for form, bound in
               joint_system(family, box, world, values)]
        return {new.index(old[row]): value for row, value in proof.items() if old[row] in new}

    bounds, witnesses = {}, []
    home = nominal.witnesses[0].world
    base = nominal.bounds[home]
    values = nominal.values
    for world in worlds(family):
        bounds[world] = WorldBounds(
            tuple(moved(proof, world, values[:stage]) for stage, proof in enumerate(base.prefix)),
            tuple(moved(proof, world, values) for proof in base.render),
            tuple(moved(proof, world, values) for proof in base.later))
        witnesses += [Witness(world, vertex, nominal.witnesses[0].point) for vertex in box_vertices(box)]
    certificate = NarrowingCertificate(values, nominal.value, tuple(witnesses), bounds)
    return verify_narrowing(family, box, renderer, certificate), certify(lp, renderer, released)


# a. two copies of x <= 1 (tags A, B: deletions) under the cap x <= 2: either copy can go, not both
COPIES = TaggedLP(("x",), (TaggedRow({0: ONE}, ONE, removes=("A",)), TaggedRow({0: ONE}, ONE, removes=("B",)),
                           TaggedRow({0: ONE}, Fraction(2))), (0,), {"A": DELETION, "B": DELETION})


def test_two_copies_keep_exactly_one_and_single_tag_narrowing_is_refused():
    narrowed = release(COPIES, x_of())
    assert (narrowed.kept, narrowed.certificate.value, verified(narrowed)) == (frozenset({"B"}), ONE, [])
    single = {tag for tag in "AB" if isinstance(certify(COPIES, x_of(), {tag}), NarrowingCertificate)}
    assert single == {"A", "B"}     # the planted fault: each tag passes alone, so single-tag narrowing drops both
    assert certify(COPIES, x_of(), single) == "prefix 1: world ((0, 1), ()): stage 0 may exceed 1"
    alone = certify(COPIES, x_of(), {"A"})
    family, box = released_family(COPIES, single)
    both = WorldBounds(({0: ONE},), ({1: ONE}, {2: ONE}), ())      # x <= 2 cannot bound x by 1
    bounds = {((), ()): alone.bounds[((), ())], ((0,), ()): alone.bounds[((0,), ())],
              ((1,), ()): alone.bounds[((0,), ())], ((0, 1), ()): both}
    witnesses = tuple(Witness(world, (), (ONE,)) for world in worlds(family))
    joint = replace(alone, witnesses=witnesses, bounds=bounds)
    assert verify_narrowing(family, box, x_of(), joint) == ["world ((0, 1), ()): stage 0 may exceed 1"]


def stream(moving: bool, depth: int = 3) -> TaggedLP:
    """An embedding e and blocks h_1..h_depth, block i's row tagged T_i with θ_i in [-1/2, 1/2]; maximise e. Moving:
    e + sum h <= 0 with h_i >= -θ_i, so e = sum θ_i rests on every T_i. Not moving: e <= 1 caps e, the stream
    s = e + sum h (maximised after e) only reads it, and 0 <= h_i <= 1 + θ_i stays feasible: no T_i can move e."""
    blocks = range(1, depth + 1)
    contracts = {f"T{i}": Interval(-HALF, HALF) for i in blocks}
    stream_form = {0: ONE, **{i: ONE for i in blocks}}
    if moving:
        rows = (TaggedRow(stream_form, ZERO), *(TaggedRow({i: -ONE}, ZERO, shifts={f"T{i}": ONE}) for i in blocks))
        return TaggedLP(("e", *(f"h{i}" for i in blocks)), rows, (0,), contracts)
    s = depth + 1
    rows = (TaggedRow({0: ONE}, ONE), TaggedRow({**stream_form, s: -ONE}, ZERO),
            TaggedRow({**{i: -c for i, c in stream_form.items()}, s: ONE}, ZERO),
            *(TaggedRow({i: ONE}, ONE, shifts={f"T{i}": ONE}) for i in blocks),
            *(TaggedRow({i: -ONE}, ZERO) for i in blocks))
    return TaggedLP(("e", *(f"h{i}" for i in blocks), "s"), rows, (0, s), contracts)


def test_stream_embedding_rests_on_every_block_whose_failure_moves_it():
    lp = stream(moving=True)
    narrowed = release(lp, x_of())
    assert (narrowed.kept, narrowed.certificate.value, verified(narrowed)) == (frozenset({"T1", "T2", "T3"}), 0, [])
    assert lifted(lp, x_of(), {"T1"}) == (
        ["witness 0 (((), ()) at (-1/2)) is not a prefix point of a world at a box vertex", NO_ATTAINMENT,
         "world ((), ()): stage 0 may exceed 0"], f"prefix 1: {NO_ATTAINMENT}")


def test_stream_embedding_connected_to_blocks_releases_them_by_the_numbers():
    lp = stream(moving=False)
    assert components(lp) == [frozenset(range(5))]
    narrowed = release(lp, x_of())
    assert (narrowed.kept, narrowed.certificate.values, narrowed.certificate.value, verified(narrowed)) == (
        frozenset(), (ONE,), ONE, [])


# c. maximise x <= 1 with x >= -θ (tag T, θ in [-2, 0]): T's row is off the optimal dual, yet θ = -2 empties the LP
OFF_SUPPORT = TaggedLP(("x",), (TaggedRow({0: ONE}, ONE), TaggedRow({0: -ONE}, ZERO, shifts={"T": ONE})), (0,),
                       {"T": Interval(Fraction(-2), ZERO)})


def test_dual_support_narrowing_is_unsound():
    nominal = certify(OFF_SUPPORT, x_of(), ())
    assert nominal.bounds[((), ())].prefix == ({0: ONE},)      # a dual-support rule would release T (row 1)
    narrowed = release(OFF_SUPPORT, x_of())
    assert (narrowed.kept, verified(narrowed)) == (frozenset({"T"}), [])
    assert lifted(OFF_SUPPORT, x_of(), {"T"}) == (
        ["witness 0 (((), ()) at (-2)) is not a prefix point of a world at a box vertex", NO_ATTAINMENT],
        f"prefix 1: {NO_ATTAINMENT}")


# d. x <= 1 and, apart, y <= 1 + θ_U (U in [0, 1]: loosening) with y >= -θ_T (T in [-2, 0]: may empty y's component)
APART = TaggedLP(("x", "y"), (TaggedRow({0: ONE}, ONE), TaggedRow({1: ONE}, ONE, shifts={"U": ONE}),
                              TaggedRow({1: -ONE}, ZERO, shifts={"T": ONE})), (0, 1),
                 {"T": Interval(Fraction(-2), ZERO), "U": Interval(ZERO, ONE)})


def test_components_factor_the_value_from_the_existence_obligation():
    assert components(APART) == [frozenset({0}), frozenset({1})]
    value, existence = release(APART, x_of()), exists(APART)
    assert (value.kept, value.certificate.value, verified(value)) == (frozenset(), ONE, [])
    assert (existence.kept, verified(existence)) == (frozenset({"T"}), [])
    assert certify(APART, x_of(), {"T"}) == f"prefix 1: {NO_ATTAINMENT} | prefix 2: {NO_ATTAINMENT}"   # unfactored
    assert lifted(APART, ({}, ZERO), {"T"}) == (
        ["witness 0 (((), ()) at (-2)) is not a prefix point of a world at a box vertex", NO_ATTAINMENT],
        f"prefix 0: {NO_ATTAINMENT} | prefix 1: {NO_ATTAINMENT} | prefix 2: {NO_ATTAINMENT}")


# e. x <= 1 then y <= x (tag D: deletion): x's value survives D, but without it y is unbounded and no optimum exists
EMISSION = TaggedLP(("x", "y"), (TaggedRow({0: ONE}, ONE), TaggedRow({1: ONE, 0: -ONE}, ZERO, removes=("D",))),
                    (0, 1), {"D": DELETION})


def test_a_deletion_that_unbounds_a_later_stage_is_kept():
    value, existence = release(EMISSION, x_of()), exists(EMISSION)
    assert (value.kept, existence.kept, verified(value), verified(existence)) == (
        frozenset({"D"}), frozenset({"D"}), [], [])
    assert lifted(EMISSION, x_of(), {"D"}) == (
        ["world ((0,), ()): later stage 1 is not bounded"],
        "prefix 1: world ((0,), ()): later stage 1 unbounded | "
        "prefix 2: world ((0,), ()): stage 1 unbounded")


def test_an_arbitrary_contract_is_never_released():
    lp = TaggedLP(("x",), (TaggedRow({0: ONE}, ONE), TaggedRow({0: ONE}, ONE, removes=("Z",))), (0,))
    narrowed = release(lp, x_of())
    assert (narrowed.kept, verified(narrowed)) == (frozenset({"Z"}), [])
    assert certify(lp, x_of(), {"Z"}) == "['Z'] may fail arbitrarily (no contract, or one given a released tag)"


# x <= 1 under x <= 2 + θ_T (T given G) and x <= 3 + θ_G, θ in [-1/2, 1/2]: each alone is harmless
GIVEN = TaggedLP(("x",), (TaggedRow({0: ONE}, ONE), TaggedRow({0: ONE}, Fraction(2), shifts={"T": ONE}),
                          TaggedRow({0: ONE}, Fraction(3), shifts={"G": ONE})), (0,),
                 {"T": Interval(-HALF, HALF, given=("G",)), "G": Interval(-HALF, HALF)})


def test_a_contract_given_a_released_tag_is_arbitrary():
    assert all(isinstance(certify(GIVEN, x_of(), released), NarrowingCertificate) for released in ({"T"}, {"G"}))
    assert certify(GIVEN, x_of(), {"T", "G"}) == ("['T'] may fail arbitrarily (no contract, or one given a "
                                                  "released tag)")
    narrowed = release(GIVEN, x_of())
    assert (narrowed.kept, verified(narrowed)) == (frozenset({"T"}), [])
    assert (narrowed.family.parameters, narrowed.certificate.value) == (("G",), ONE)


def test_a_released_tag_keeps_the_tags_its_contract_is_given():
    """No row carries G, so only the contract names it: releasing T rests on G holding."""
    lp = TaggedLP(("x",), (TaggedRow({0: ONE}, ONE), TaggedRow({0: ONE}, Fraction(2), shifts={"T": ONE})), (0,),
                  {"T": Interval(-HALF, HALF, given=("G",))})
    value, existence = release(lp, x_of()), exists(lp)
    assert (value.kept, existence.kept, value.family.parameters, verified(value), verified(existence)) == (
        frozenset({"G"}), frozenset({"G"}), ("T",), [], [])


# max x then y over a pinned z = 1/2 and x - z <= 1 + θ_T, in a union of {x <= 1, y <= 1} and {x <= 2, y <= 0}:
# nominally the second branch wins (x = 3/2, y = 0); tightening by θ_T = -1/2 ties x = 1 and the first branch's y = 1
# wins
BRANCHES = TaggedLP(
    ("x", "y", "z"), (TaggedRow({0: ONE, 2: -ONE}, ONE, shifts={"T": ONE}),), (0, 1), {"T": Interval(-HALF, ZERO)},
    {2: HALF},
    (((TaggedRow({0: ONE}, ONE), TaggedRow({1: ONE}, ONE)),
      (TaggedRow({0: ONE}, Fraction(2)), TaggedRow({1: ONE}, ZERO))),))


def test_a_failure_that_moves_the_optimum_onto_another_branch_is_kept():
    narrowed = release(BRANCHES, x_of(1))
    assert (narrowed.kept, narrowed.certificate.values, narrowed.certificate.value, verified(narrowed)) == (
        frozenset({"T"}), (Fraction(3, 2), ZERO), ZERO, [])
    assert lifted(BRANCHES, x_of(1), {"T"}) == (
        ["witness 0 (((), (0,)) at (-1/2)) is not a prefix point of a world at a box vertex",
         "witness 1 (((), (0,)) at (0)) is not a prefix point of a world at a box vertex",
         "witness 2 (((), (1,)) at (-1/2)) is not a prefix point of a world at a box vertex", NO_ATTAINMENT,
         "world ((), (0,)): stage 0 may exceed 3/2", "world ((), (0,)): stage 1 may exceed 0",
         "world ((), (1,)): stage 0 may exceed 3/2"], f"prefix 2: {NO_ATTAINMENT}")


def tied(y_second: Fraction) -> TaggedLP:
    """Max x over {x <= 1, y = 1} or {x <= 1, y = y_second}, both tied at x = 1, under the slack x <= 2 + θ_T."""
    def branch(y):
        return TaggedRow({0: ONE}, ONE), TaggedRow({1: ONE}, y), TaggedRow({1: -ONE}, -y)
    return TaggedLP(("x", "y"), (TaggedRow({0: ONE}, Fraction(2), shifts={"T": ONE}),), (0,),
                    {"T": Interval(-HALF, HALF)}, disjunctions=((branch(ONE), branch(y_second)),))


def test_tied_branches_must_render_alike():
    narrowed = release(tied(ONE), x_of(1))
    assert (narrowed.kept, narrowed.certificate.values, narrowed.certificate.value, verified(narrowed)) == (
        frozenset(), (), ONE, [])     # y = 1 on both branches: pinned before any stage
    with pytest.raises(DerivationError, match="no prefix pins the rendered value nominally"):
        release(tied(Fraction(2)), x_of(1))


def test_a_dominated_branch_unbounded_later_leaves_the_union_optimum():
    """{x <= 0} or {x <= 1, y <= 0} under x <= 1 + θ_T: the first branch's unbounded y never reaches the optimum."""
    lp = TaggedLP(("x", "y"), (TaggedRow({0: ONE}, ONE, shifts={"T": ONE}),), (0, 1), {"T": Interval(ZERO, HALF)},
                  disjunctions=(((TaggedRow({0: ONE}, ZERO),),
                                 (TaggedRow({0: ONE}, ONE), TaggedRow({1: ONE}, ZERO))),))
    existence = exists(lp)
    assert (existence.kept, existence.certificate.values, verified(existence)) == (frozenset(), (ONE,), [])


def test_branches_tied_at_a_stage_leave_the_next_stage_to_pick():
    """{x <= 1, y <= 1} or {x <= 1, y <= 2}: x ties, then y picks the second branch (y = 2)."""
    lp = TaggedLP(("x", "y"), (TaggedRow({0: ONE}, Fraction(2), shifts={"T": ONE}),), (0, 1),
                  {"T": Interval(-HALF, HALF)},
                  disjunctions=(((TaggedRow({0: ONE}, ONE), TaggedRow({1: ONE}, ONE)),
                                 (TaggedRow({0: ONE}, ONE), TaggedRow({1: ONE}, Fraction(2)))),))
    narrowed = release(lp, x_of(1))
    assert (narrowed.kept, narrowed.certificate.values, narrowed.certificate.value, verified(narrowed)) == (
        frozenset(), (ONE, Fraction(2)), Fraction(2), [])


def test_a_given_tag_in_another_component_is_kept_without_charging_that_component():
    """x's T is given G, which sizes y only: x's value keeps G, not U, the tag y's stage rests on; existence releases G
    first (name order), so it keeps T."""
    lp = TaggedLP(("x", "y"), (TaggedRow({1: ONE}, ONE, shifts={"U": ONE}), TaggedRow({1: ONE}, Fraction(5),
                                                                                       shifts={"G": ONE}),
                               TaggedRow({0: ONE}, ONE), TaggedRow({0: ONE}, Fraction(2), shifts={"T": ONE})),
                  (1, 0), {"T": Interval(-ONE, ONE, given=("G",)), "G": Interval(-ONE, ONE), "U": Interval(-ONE, ONE)})
    assert (release(lp, x_of()).kept, sufficient(lp, x_of())) == (frozenset({"G"}), frozenset({"G", "T"}))


def test_a_contract_the_release_cannot_read_is_refused():
    with pytest.raises(ValueError, match=r"tags \[.T.\] have no contract the release reads"):
        TaggedLP(("x",), (TaggedRow({0: ONE}, ONE, shifts={"T": ONE}),), (0,), {"T": object()})


def test_a_tag_without_a_contract_is_kept_outside_the_coefficient_s_component():
    """y <= 1 rests on A, with no contract: an arbitrary failure may replace it by x + y <= 0 and move x from 1 to 0."""
    lp = TaggedLP(("x", "y"), (TaggedRow({0: ONE}, ONE), TaggedRow({1: -ONE}, ZERO),
                               TaggedRow({1: ONE}, ONE, removes=("A",))), (0, 1))
    assert components(lp) == [frozenset({0}), frozenset({1})]
    value = release(lp, x_of())
    assert (value.kept, value.certificate.value, verified(value), sufficient(lp, x_of())) == (
        frozenset({"A"}), ONE, [], frozenset({"A"}))


def test_a_float_at_the_checker_boundary_is_refused():
    """{x <= 1} or {x - y <= 1.0} with y <= 2^-54: the second branch reaches 1 + 2^-54, but the float bound sum rounds
    the false stage bound x <= 1 to an accepted one."""
    tiny = Fraction(1, 2 ** 54)

    def problems(one):
        family = ParametricFamily(("x", "y"), (), (ParametricRow({1: ONE}, (tiny, ())),), (), (0,), ((
            ParametricBranch((ParametricRow({0: ONE}, (ONE, ())),)),
            ParametricBranch((ParametricRow({0: ONE, 1: -ONE}, (one, ())),))),))
        pinned = ({2: ONE}, {3: ONE})
        bounds = {((), (0,)): WorldBounds(({1: ONE},), pinned, ()), ((), (1,)): WorldBounds(({0: ONE, 1: ONE},),
                                                                                           pinned, ())}
        certificate = NarrowingCertificate((ONE,), ONE, (Witness(((), (0,)), (), (ONE, ZERO)),), bounds)
        return verify_narrowing(family, (), x_of(), certificate)

    assert problems(1.0) == ["a bound is not an exact affine form"]
    assert problems(ONE) == ["world ((), (1,)): stage 0 may exceed 1"]
    with pytest.raises(ValueError, match="a number is not an int or a Fraction"):
        TaggedLP(("x",), (TaggedRow({0: ONE}, 1.0),), (0,))


def test_an_outside_tag_s_given_tag_is_held_in_the_coefficient_s_component():
    """T sizes y only and is given G, which sizes x: x's value keeps G unreleased (were G to fail, T's failure would be
    arbitrary and could reach x), though x's slack row alone would release it."""
    lp = TaggedLP(("x", "y"), (TaggedRow({0: ONE}, ONE), TaggedRow({0: ONE}, Fraction(5), shifts={"G": ONE}),
                               TaggedRow({1: -ONE}, ZERO), TaggedRow({1: ONE}, ONE, shifts={"T": ONE})), (0, 1),
                  {"G": Interval(-ONE, ONE), "T": Interval(-ONE, ONE, given=("G",))})
    value = release(lp, x_of())
    assert (value.kept, value.family.parameters, verified(value)) == (frozenset({"G"}), (), [])
    assert isinstance(certify(lp, x_of(), {"G"}), NarrowingCertificate)


def test_a_malformed_certificate_or_inexact_index_is_reported():
    narrowed = release(COPIES, x_of())
    certificate = narrowed.certificate
    witness = certificate.witnesses[0]
    for malformed in (replace(certificate, witnesses=(replace(witness, point=None),)),
                      replace(certificate, witnesses=(replace(witness, world=5),)),
                      replace(certificate, bounds={5: next(iter(certificate.bounds.values()))})):
        assert verify_narrowing(narrowed.family, narrowed.box, x_of(), malformed) == ["the certificate is not exact"]
    for family in (replace(narrowed.family, failures=((Fraction(1, 2),),)),
                   replace(narrowed.family, rows=(replace(narrowed.family.rows[0], form={Fraction(0): ONE}),
                                                  *narrowed.family.rows[1:]))):
        assert verify_narrowing(family, narrowed.box, x_of(), certificate) == [
            "an index is not an int, or a coefficient not an int or a Fraction"]
    assert verify_narrowing(narrowed.family, narrowed.box, ({0: 1.5}, ZERO), certificate) == [
        "the renderer or the box is not exact"]
    with pytest.raises(DerivationError, match="the renderer is not an exact"):
        release(COPIES, ({0: 1.5}, ZERO))


def test_the_falsifiers_never_change_a_release(monkeypatch):
    """`refuting` (a world at one contract end) and `_pinned_prefix` (a prefix leaving the renderer free) only skip
    tests that `_certify` / `nominal_start` would refuse: with them off, the same kept sets and certificates."""
    cases = [(lp, x_of(i)) for lp in (COPIES, stream(True), stream(False), OFF_SUPPORT, APART, GIVEN, BRANCHES,
                                     tied(ONE), EMISSION) for i in range(len(lp.names))]
    fired = []
    with monkeypatch.context() as patch:
        for name in ("refuting", "_pinned_prefix"):
            patch.setattr(narrowing, name, lambda *args, run=getattr(narrowing, name), name=name: fired.append(
                (name, found := run(*args))) or found)
        fast = [release(lp, renderer) for lp, renderer in cases]
    assert {name for name, found in fired if found} == {"refuting", "_pinned_prefix"}     # each skipped a test
    monkeypatch.setattr(narrowing, "refuting", lambda *args: "")
    monkeypatch.setattr(narrowing, "_pinned_prefix", lambda *args: 0)
    assert [release(lp, renderer) for lp, renderer in cases] == fast


def test_a_certificate_that_is_no_certificate_is_refused_not_read():
    narrowed = release(stream(moving=False), x_of())
    for wrong in (None, (), narrowed.certificate.bounds):
        assert verify_narrowing(narrowed.family, narrowed.box, x_of(), wrong) == [
            "the certificate is not a NarrowingCertificate"]
