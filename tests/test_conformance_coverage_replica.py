"""The DeepSeek-V4.1 replica's conformance coverage along width (`tensor_engine.coverage`), release tier: one test per
parameter (its coverage reads take ~25 min), each on the run's one width conformance at 8 seeds (`replica_conformance`).
With the first test they assert exactly the listed failed cells (the seven mHC alpha lrs and the decoder router's) and
no other; each routed down-projection's lr, whose envelope's branches move apart along width with no P_eff declared,
is undetermined, naming the declaration that decides it."""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, finite_width
from tensor_engine.coverage import coverage
from tensor_engine.effective_positions import declared, routed
from tensor_engine.verification import Outcome
from tests.coverage_replica import DIGEST, conformance, derived, digest
from tests.known_misses import listed

pytestmark = pytest.mark.release
PARAMETERS = 83         # the replica's parameters: one test each
LISTED = set(listed("deepseek_v41 replica width coverage"))
W_DOWN = ("enc.0.moe.body.w_down", "dec.0.moe.body.w_down")


def test_the_tests_cover_every_parameter_and_every_listed_cell():
    names = list(derived()[2])
    assert [names[index] for index in range(PARAMETERS)] == names
    assert {name for name, _ in LISTED} <= set(names)


@pytest.mark.parametrize("index", range(PARAMETERS))
def test_a_parameter_fails_along_width_only_its_listed_cells(index, replica_conformance, record_property):
    result = conformance()     # first: a worker waiting on the run's measurement holds no derivation
    record_property(DIGEST, digest())
    _, derivation, rules = derived()
    name = list(rules)[index]
    cells = coverage(derivation, {name: rules[name]}, result, ("width",))
    assert {(name, coefficient) for coefficient, by_axis in cells[name].items()
            if by_axis["width"].status is Outcome.FAILED} == {cell for cell in LISTED if cell[0] == name}
    if name in W_DOWN:
        cell = cells[name]["lr"]["width"]
        assert cell.status is Outcome.UNDETERMINED and any(
            f"{name}'s lr is open" in c and "declare P_eff (finite_width.declare)" in c for c in cell.checks), cell


def test_a_declared_p_eff_decides_the_routed_down_projections_lr_branch():
    """Undeclared, each routed down-projection's lr envelope is open along width, naming the P_eff declaration that
    places its sign-coherence crossover; at a declared P_eff (`finite_width.declare`) both width builds sit on the side
    `finite_width.report` reads, and that side's branch is the one executed (`finite_width.branch`)."""
    _, derivation, rules = derived()
    positions = declared(16.0, "a test's declared P_eff")
    sides = {r.param: {w.side for w in r.widths}
             for r in finite_width.report(derivation, ADAM, positions, "width", (1, 2), damping=0.0)}
    declared_d = finite_width.declare(derivation, ADAM, positions, damping=0.0)
    ratios = {"width": 2, "depth": 2, "experts": 1, "granularity": 1}     # the measured build over the traced base
    for name in W_DOWN:
        what, lr = f"{name}.lr", rules[name].lr
        chosen, why = finite_width.branch(derivation, name, lr, ratios, "width", what)
        assert chosen is None and "declare P_eff (finite_width.declare)" in why
        (side,) = sides[name]
        chosen, why = finite_width.branch(declared_d, name, lr, ratios, "width", what)
        ray = {"width": Fraction(1 if side == finite_width.AFTER else -1)}
        assert chosen.at(ray) == lr.at(ray) and f"sit {side}" in why and "declared positions law" in why



def test_the_derived_p_eff_puts_the_width_sweep_across_the_routed_down_projections_crossover():
    """The routed down-projections' P_eff from the replica's own counts (`effective_positions.routed`: its example's
    positions and its members' routed exposure k / N) places their sign-coherence meeting inside the measured width
    sweep (`validate.DEFAULT_RATIOS`): the 2x build sits with the base on one side, decided; the 4x build straddles it,
    a stated finite-width crossover, so the lr stays open there with no declaration that is not a pick."""
    from tensor_engine.validate import DEFAULT_RATIOS
    from tests.coverage_replica import _example
    traced, derivation, rules = derived()
    (batch, seq) = _example(None)[0].shape
    uses = {op.output.name: op.param.name for op in derivation.graph.ops
            if op.param is not None and op.param.name in W_DOWN}
    (share,) = {s.constant for name in W_DOWN for s in derivation.params[name].geometry.routed}   # k / N at the base
    declared_d = finite_width.declare(derivation, ADAM, dict.fromkeys(uses, routed(batch * seq, share)), damping=0.0)
    for name in W_DOWN:
        decided = [finite_width.branch(declared_d, name, rules[name].lr,
                                       {"width": r, "depth": 2, "experts": 1, "granularity": 1}, "width",
                                       f"{name}.lr")[0] is not None for r in DEFAULT_RATIOS[1:]]
        assert decided == [True, False]
