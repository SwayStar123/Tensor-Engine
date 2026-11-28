"""The DeepSeek-V4.1 replica's conformance coverage along width (`tensor_engine.coverage`), release tier: one test per
parameter (its coverage reads take ~25 min), each on the run's one width conformance at 8 seeds (`replica_conformance`),
on the derivation with every sign read's P_eff declared (`tests.coverage_replica.declared`). With the first test they
assert exactly the listed failed cells (the seven mHC alpha lrs and the decoder router's): an unlisted failure fails
the gate, and so does a listed cell that no longer fails, naming the rows whose coverage was lost and the crossover
they rest on (`_gate`; a planted miss shows the gate fires). Rows the routed down-projections' open lr reaches are read
from the run past its meeting, where its derived P_eff decides the branch."""
import dataclasses
import math
from fractions import Fraction

import pytest

from tensor_engine import ADAM, finite_width
from tensor_engine.assumptions import BALANCED_EXPOSURE
from tensor_engine.coverage import coverage
from tensor_engine.effective_positions import INDEPENDENT_COTANGENTS, UNCORRELATED_INPUTS
from tensor_engine.effective_positions import declared as declared_positions
from tensor_engine.validate import DEFAULT_RATIOS, Check, _past_ratios
from tensor_engine.verification import Outcome
from tests.coverage_replica import DIGEST, conformance, declared, derived, digest
from tests.known_misses import listed

pytestmark = pytest.mark.release
PARAMETERS = 83         # the replica's parameters: one test each
LISTED = set(listed("deepseek_v41 replica width coverage"))
W_DOWN = ("enc.0.moe.body.w_down", "dec.0.moe.body.w_down")
MISS_ROWS = ("own", "step", "delta")    # the quantities a listed lr miss's slope is read on
ACROSS = "measured across a crossover of its derived exponent"      # `validate`'s reason for a straddled row
# the measured cost of the widest run (todo O21): ratios 4 .. 16 peak at 12.2 GB RSS of the 16 GB VM
MEMORY_CAP = "the 16 GB VM's memory (ratios 4 .. 16 peak at 12.2 GB; todo O21)"
# what the dense reads' meetings rest on (`finite_width.counted`), which the replica's attention, token lookups and depth
# do not establish
PREMISES = (f"the dense meetings rest on the stated {UNCORRELATED_INPUTS.name} and {INDEPENDENT_COTANGENTS.name}, "
            "which the replica does not establish")


def _past_every_meeting(result) -> str:
    """The width ratios that would sit past every sign read's declared meeting (`finite_width.report`), against the
    run's, for a coverage-lost reason."""
    traced, derivation, _ = derived()
    ends = [r.crossover[1] for r in finite_width.report(derivation, ADAM, finite_width.counted(derivation), "width",
                                                        DEFAULT_RATIOS, damping=0.0) if r.crossover is not None]
    assert ends and all(map(math.isfinite, ends)), ends
    at = max(ends)
    measured = sorted({result.ratios["width"], *(r.ratios["width"] for r in result.past.values())})
    return (f"the run measures width ratios {measured}; past every read's meeting (width ratio {at:.3g}) needs "
            f"{_past_ratios(DEFAULT_RATIOS, traced.bases['width'], at)}, beyond {MEMORY_CAP}; {PREMISES}")


def _gate(name: str, cells, result) -> list[str]:
    """Why ``name``'s width cells break the gate: an unlisted failure, or a listed cell that does not fail, naming each
    of its miss rows measured across a crossover (its coverage lost), else its status."""
    problems = []
    for coefficient, by_axis in cells[name].items():
        cell, listed_cell = by_axis["width"], (name, coefficient) in LISTED
        if cell.status is Outcome.FAILED and not listed_cell:
            problems.append(f"unlisted miss: {name} {coefficient}: {cell.reason}")
        elif cell.status is not Outcome.FAILED and listed_cell:
            lost = [check for check in cell.checks if check.split()[0] in MISS_ROWS and ACROSS in check]
            problems += [f"coverage lost: {check} rests on its crossover outside the measurable widths: "
                         f"{_past_every_meeting(result)}" for check in lost] or [
                f"listed miss {name} {coefficient} does not fail ({cell.status.name}): {cell.reason}"]
    return problems


def test_the_tests_cover_every_parameter_and_every_listed_cell():
    names = list(derived()[2])
    assert [names[index] for index in range(PARAMETERS)] == names
    assert {name for name, _ in LISTED} <= set(names)


@pytest.mark.parametrize("index", range(PARAMETERS))
def test_a_parameter_fails_along_width_only_its_listed_cells(index, replica_conformance, record_property):
    result = conformance()     # first: a worker waiting on the run's measurement holds no derivation
    record_property(DIGEST, digest())
    _, _, rules = derived()
    name = list(rules)[index]
    cells = coverage(declared(), {name: rules[name]}, result, ("width",))
    problems = _gate(name, cells, result)
    assert not problems, "\n".join(problems)
    if name in W_DOWN:     # measured past its meeting, on the asymptotic branch its derived P_eff decides
        reason = cells[name]["lr"]["width"].reason
        assert "past its open lrs' meetings" in reason and "sit after" in reason, reason
        (update,) = (c for c in result.past["width"]["width"] if isinstance(c, Check) and (c.quantity, c.name) ==
                     ("update", name))
        assert update.undetermined is None and math.isfinite(update.engine), update     # a decided numerical check
        assert {BALANCED_EXPOSURE, UNCORRELATED_INPUTS, INDEPENDENT_COTANGENTS} <= set(update.stated), update.stated


def test_the_gate_catches_a_planted_miss_on_an_unlisted_cell(replica_conformance):
    """An unlisted parameter's decided update row moved a full exponent off its derivation fails a cell reading it, and
    the gate names it as an unlisted miss."""
    result = conformance()
    _, _, rules = derived()
    opened = result.opened["width"]
    target = next(c for c in result["width"] if isinstance(c, Check) and c.quantity == "update"
                  and c.undetermined is None and math.isfinite(c.engine) and c.name in rules
                  and c.name not in {name for name, _ in LISTED} and ("update", c.name) not in opened)
    result["width"] = [dataclasses.replace(c, measured=c.engine + 1.0) if c is target else c for c in result["width"]]
    cells = coverage(declared(), {target.name: rules[target.name]}, result, ("width",))
    assert any(by_axis["width"].status is Outcome.FAILED for by_axis in cells[target.name].values())
    assert any(p.startswith(f"unlisted miss: {target.name} ") for p in _gate(target.name, cells, result))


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
