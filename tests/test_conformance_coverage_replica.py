"""The DeepSeek-V4.1 replica's conformance coverage along width (`tensor_engine.coverage`), release tier: one test per
parameter (its coverage reads take ~25 min), each on the run's one width conformance at 8 seeds (`replica_conformance`).
With the first test they assert no failed cell but the listed ones (the seven mHC alpha lrs and the decoder router's),
on the derivation with the routed down-projections' P_eff declared (`tests.coverage_replica.declared`): cells reading
rows their open lr reaches are read from the run past its meeting, where it executes the asymptotic branch; undeclared,
that lr is open (`test_a_declared_p_eff_decides_the_routed_down_projections_lr_branch`). A listed cell fails, or its
miss's rows are undetermined across the dense reads' unlocated crossovers (no P_eff declared there: todo O21) and its
status is `UNREAD`'s."""
import re
from fractions import Fraction

import pytest

from tensor_engine import ADAM, finite_width
from tensor_engine.coverage import coverage
from tensor_engine.effective_positions import declared as declared_positions
from tensor_engine.verification import Outcome
from tests.coverage_replica import DIGEST, conformance, declared, derived, digest
from tests.known_misses import listed

pytestmark = pytest.mark.release
PARAMETERS = 83         # the replica's parameters: one test each
LISTED = set(listed("deepseek_v41 replica width coverage"))
W_DOWN = ("enc.0.moe.body.w_down", "dec.0.moe.body.w_down")
MISS_ROWS = ("own", "step", "delta")    # the quantities a listed lr miss's slope is read on
# a row measured across a dense read's step-one crossover that no declared P_eff locates (`finite_width.unlocated`)
UNLOCATED = re.compile(r"rests on \S+'s lr across its sign-coherence crossover, which is unlocated: P_eff undeclared")
# a listed cell's status while its miss's rows are unlocated: the update row still identifies the lr at step one
# (measured at 8 seeds; re-measured when todo O21 declares the dense reads' P_eff)
UNREAD = {(name, "lr"): status for name, status in (
    ("enc.0.attn.hc.alpha_pre", Outcome.UNDERPOWERED), ("enc.0.attn.hc.alpha_post", Outcome.ONSET),
    ("enc.0.moe.hc.alpha_pre", Outcome.ONSET), ("enc.0.moe.hc.alpha_post", Outcome.ONSET),
    ("dec.0.attn.hc.alpha_post", Outcome.ONSET), ("dec.0.moe.hc.alpha_pre", Outcome.UNDERPOWERED),
    ("dec.0.moe.hc.alpha_post", Outcome.ONSET), ("dec.0.moe.body.router.weight", Outcome.ONSET))}


def test_the_tests_cover_every_parameter_and_every_listed_cell():
    names = list(derived()[2])
    assert [names[index] for index in range(PARAMETERS)] == names
    assert {name for name, _ in LISTED} <= set(names) and UNREAD.keys() == LISTED


@pytest.mark.parametrize("index", range(PARAMETERS))
def test_a_parameter_fails_along_width_only_its_listed_cells(index, replica_conformance, record_property):
    result = conformance()     # first: a worker waiting on the run's measurement holds no derivation
    record_property(DIGEST, digest())
    _, _, rules = derived()
    name = list(rules)[index]
    cells = coverage(declared(), {name: rules[name]}, result, ("width",))
    failed = {(name, coefficient) for coefficient, by_axis in cells[name].items()
              if by_axis["width"].status is Outcome.FAILED}
    listed_here = {cell for cell in LISTED if cell[0] == name}
    assert failed <= listed_here
    for cell in listed_here - failed:      # unread: undetermined rows across unlocated crossovers, every one named
        found = cells[name][cell[1]]["width"]
        assert found.status is UNREAD[cell], (found.status, found.reason)
        rows = [check for check in found.checks if check.split()[0] in MISS_ROWS]
        assert {check.split()[0] for check in rows} == set(MISS_ROWS)
        # each row rests on an unlocated crossover (one suffices: none decides it), but an own row may instead not
        # evaluate (`validate`: an unsettled own change)
        assert all(" UNDETERMINED " in check and (UNLOCATED.search(check) or check.startswith("own") and
                   "its own change's derived exponent does not evaluate" in check) for check in rows), rows
    if name in W_DOWN:     # measured past its meeting, on the asymptotic branch its derived P_eff decides
        reason = cells[name]["lr"]["width"].reason
        assert "past its open lrs' meetings" in reason and "sit after" in reason, reason


def test_a_declared_p_eff_decides_the_routed_down_projections_lr_branch():
    """Undeclared, each routed down-projection's lr envelope is open along width, naming the P_eff declaration that
    places its sign-coherence crossover; at a declared P_eff (`finite_width.declare`) both width builds sit on the side
    `finite_width.report` reads, and that side's branch is the one executed (`finite_width.branch`)."""
    _, derivation, rules = derived()
    positions = declared_positions(16.0, "a test's declared P_eff")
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
    """The routed down-projections' P_eff from the replica's own counts (`tests.coverage_replica.declared`) places
    their sign-coherence meeting inside the measured width sweep (`validate.DEFAULT_RATIOS`), so conformance measures
    past it, from the first ratio at or past the meeting (`finite_width.past`, `validate._past_ratios`)."""
    from tensor_engine.validate import DEFAULT_RATIOS, _past_ratios
    traced, _, rules = derived()
    held = {"depth": 2, "experts": 1, "granularity": 1}
    for name in W_DOWN:
        at = finite_width.past(declared(), name, rules[name].lr, {"width": 1, **held}, "width", f"{name}.lr")
        assert DEFAULT_RATIOS[0] < at <= DEFAULT_RATIOS[-1]
        beyond = _past_ratios(DEFAULT_RATIOS, traced.bases["width"], at)
        assert finite_width.branch(declared(), name, rules[name].lr, {"width": beyond[-1], **held}, "width",
                                   f"{name}.lr", (beyond[0], beyond[-1]))[0] is not None
