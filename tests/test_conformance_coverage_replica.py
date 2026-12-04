"""The DeepSeek-V4.1 replica's conformance coverage along width (`tensor_engine.coverage`), release tier: one test per
parameter (its coverage reads take ~25 min), each on the run's one width conformance at 8 seeds (`replica_conformance`),
on the derivation with no P_eff declared (`tests.coverage_replica.declared`). With the first test they assert exactly
the listed failed cells (the seven mHC alpha lrs and the decoder router's): an unlisted failure fails the gate, and so
does a listed cell that no longer fails, naming the rows whose coverage was lost and why (`_gate`, `Cell.lost`; a
planted miss shows the gate fires). No read's meeting is placed (only a user-declared P_eff places one): the routed
down-projections' lr stays open, and the gate reports their update rows' coverage lost (`Unresolved.UNLOCATED`)."""
import dataclasses
import math

import pytest

from tensor_engine import ADAM, finite_width
from tensor_engine.coverage import coverage
from tensor_engine.effective_positions import declared as declared_positions
from tensor_engine.validate import DEFAULT_RATIOS, Check, Unresolved
from tensor_engine.verification import Outcome
from tests.coverage_replica import DIGEST, conformance, declared, derived, digest
from tests.known_misses import listed

pytestmark = pytest.mark.release
PARAMETERS = 83         # the replica's parameters: one test each
LISTED = set(listed("deepseek_v41 replica width coverage"))
W_DOWN = ("enc.0.moe.body.w_down", "dec.0.moe.body.w_down")
# why a row lost across a first step's crossover, or to an open lr's, is not measured past it
UNPLACED = "no sign read's meeting is placed: no P_eff is declared for the replica's reads (todo O21)"
UNPLACED_KINDS = {Unresolved.FIRST_STEP_CROSSOVER, Unresolved.UNLOCATED}


def _gate(name: str, cells) -> list[str]:
    """Why ``name``'s width cells break the gate: a listed cell missing or not failing, an unlisted failure, or a cell
    not failing as listed with a row measured but not read in either sweep (`Cell.lost`: its coverage lost, so no
    crossover, straddle or roundoff drop hides a row). A status the derivation sets (unchecked, refused, a coefficient
    the theory leaves open or a rule it does not derive for the run) or an underpowered row passes."""
    problems = [f"listed cell {name} {coefficient} is not covered" for n, coefficient in sorted(LISTED)
                if n == name and coefficient not in cells[name]]
    for coefficient, by_axis in cells[name].items():
        cell, listed_cell = by_axis["width"], (name, coefficient) in LISTED
        lost = [f"coverage lost: {check} ({kind.value})"
                + (f": {UNPLACED}" if kind in UNPLACED_KINDS else "")
                for kind, check in cell.lost]
        if cell.status is Outcome.FAILED:
            problems += [] if listed_cell else [f"unlisted miss: {name} {coefficient}: {cell.reason}", *lost]
        else:
            problems += lost or ([f"listed miss {name} {coefficient} does not fail ({cell.status.name}): "
                                  f"{cell.reason}"] if listed_cell else [])
    return problems


def test_the_gate_fails_a_missing_listed_cell_and_an_unlisted_row_lost_across_a_crossover():
    """The gate fails a listed cell absent or not failing, an unlisted failure, and an unlisted cell losing a row of
    either sweep (`Cell.lost`, by kind, not by text); theory-open, unchecked, underpowered and refused cells pass."""
    from tensor_engine.coverage import READS, Cell
    from tensor_engine.sde import Undetermined
    from tensor_engine.validate import ModuleConformance, param_uses
    (listed_name, listed_coefficient), *_ = sorted(LISTED)
    assert f"listed cell {listed_name} {listed_coefficient} is not covered" in _gate(listed_name, {listed_name: {}})
    _, derivation, rules = derived()
    unlisted = next(name for name, rule in rules.items() if name not in {n for n, _ in LISTED}
                    and rule.eps is not None and not isinstance(rule.eps, Undetermined))
    for kind in Unresolved:     # the straddled meeting's included (`finite_width.branch`'s `StraddledCrossover`)
        row = f"update  {unlisted} UNDETERMINED measured -0.10: {kind.value}"
        cell = Cell(Outcome.UNDETERMINED, "", (row,), lost=((kind, row),))
        assert [p.split(":")[0] for p in _gate(unlisted, {unlisted: {"lr": {"width": cell}}})] == [
            "coverage lost"], kind
    open_cell = Cell(Outcome.UNDETERMINED, "the theory leaves the coefficient open")
    assert _gate(unlisted, {unlisted: {"lr": {"width": open_cell}}}) == []
    texted = Cell(Outcome.UNDETERMINED, "", (f"own     {unlisted} UNDETERMINED: {Unresolved.CROSSOVER.value}",))
    assert _gate(unlisted, {unlisted: {"lr": {"width": texted}}}) == []
    # a decided base damped row, the past sweep's mixed at roundoff: the cell judges the base row and carries the past
    decided = Check("damped", unlisted, -1.0, -1.0, 0.01, 8)
    mixed = Check("damped", unlisted, math.nan, math.nan, math.nan, 8, undetermined=Unresolved.MIXED_ROUNDOFF.value,
                  unresolved=frozenset({Unresolved.MIXED_ROUNDOFF}))
    uses = [op.output.name for op in param_uses(derivation.graph, unlisted)]
    unread = {(q, y): "not measured here" for qs in READS.values() for q in qs for y in (*uses, unlisted)}
    result, beyond = ModuleConformance(), ModuleConformance()
    for sweep, check, ratios in ((result, decided, DEFAULT_RATIOS), (beyond, mixed, (8, 16, 32))):
        sweep["width"], sweep.ratios["width"], sweep.level = [check], ratios, 0.01
        sweep.unchecked["width"] = {k: why for k, why in unread.items() if k != ("damped", unlisted)}
    result.opened["width"], result.past["width"] = frozenset(), beyond
    eps = coverage(derivation, {unlisted: rules[unlisted]}, result, ("width",))[unlisted]["eps"]["width"]
    assert eps.lost == ((Unresolved.MIXED_ROUNDOFF, str(mixed)),) and str(mixed) not in eps.checks, eps
    assert [p.split(":")[0] for p in _gate(unlisted, {unlisted: {"eps": {"width": eps}}})] == [
        "coverage lost"]
    assert _gate(unlisted, {unlisted: {"lr": {"width": Cell(Outcome.FAILED, "fails")}}}) == [
        f"unlisted miss: {unlisted} lr: fails"]
    assert _gate(listed_name, {listed_name: {listed_coefficient: {"width": Cell(Outcome.ONSET, "")}}}) == [
        f"listed miss {listed_name} {listed_coefficient} does not fail (ONSET): "]
    passing = {"one_minus_beta1": Outcome.UNCHECKED, "lr": Outcome.UNDERPOWERED, "eps": Outcome.REFUSED}
    assert _gate(unlisted, {unlisted: {c: {"width": Cell(status, "why")} for c, status in passing.items()}}) == []


class _Crossing:
    """A first-step crossing as `validate` renders one."""
    under = ()

    def __str__(self):
        return "a patched first-step crossing"


def test_an_update_row_losing_coverage_beside_another_reason_fails_the_gate(monkeypatch):
    """An update row with a reason a wider run would not resolve (its first step undetermined) beside a coverage loss
    (a first-step crossover) keeps the loss's kind, and the gate reports its coverage lost."""
    from tensor_engine import validate
    from tensor_engine.sde import Undetermined
    from tests import test_conformance_coverage as dense
    example, traced, _, rules, _, declared_d = dense._dense(2, 8)
    monkeypatch.setattr(validate, "first_update", lambda *args, **kwargs: Undetermined("a patched first step"))
    monkeypatch.setattr(validate, "first_step_crossings", lambda *args, **kwargs: [_Crossing()])
    result = validate.module_conformance(dense._Dense, example, traced, declared_d, rules, ADAM, seeds=2,
                                         allow_unobservable=True, axes=("width",))
    (update,) = (c for c in result["width"] if isinstance(c, Check) and (c.quantity, c.name) == ("update", "w.weight"))
    assert "a patched first step" in update.undetermined and "a patched first-step crossing" in update.undetermined
    assert validate.Unresolved.FIRST_STEP_CROSSOVER in update.unresolved
    cells = coverage(declared_d, {"w.weight": rules["w.weight"]}, result, ("width",))
    assert any(p.startswith("coverage lost: update") for p in _gate("w.weight", cells))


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
    problems = _gate(name, cells)
    if name in W_DOWN:     # no meeting placed: its lr stays open, no run past it, its update row's coverage lost
        assert not result.past
        assert problems and all(p.startswith("coverage lost: ") for p in problems), "\n".join(problems)
        assert any(f"update  {name} " in p and Unresolved.UNLOCATED.value in p and UNPLACED in p for p in problems)
    else:
        assert not problems, "\n".join(problems)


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
    assert any(p.startswith(f"unlisted miss: {target.name} ") for p in _gate(target.name, cells))


def test_only_a_declared_p_eff_decides_the_routed_down_projections_lr_branch():
    """A P_eff the user declares places each routed down-projection's meeting, so `finite_width.branch` executes the
    branch its builds sit on, conditional on that declaration; with none declared (the raw derivation, or the gate's
    `declared`) its lr envelope stays open and no run past a meeting is read."""
    _, derivation, rules = derived()
    positions = declared_positions(16.0, "a test's declared P_eff")
    reads = {r.param: r for r in finite_width.report(derivation, ADAM, positions, "width", (1, 2), damping=0.0)}
    declared_d = finite_width.declare(derivation, ADAM, positions, damping=0.0)
    ratios = {"width": 2, "depth": 2, "experts": 1, "granularity": 1}     # the measured build over the traced base
    for name in W_DOWN:
        assert reads[name].undetermined is None and reads[name].widths
        chosen, why = finite_width.branch(declared_d, name, rules[name].lr, ratios, "width", f"{name}.lr")
        assert chosen is not None and "declared positions law" in why
        for d in (derivation, declared()):
            assert finite_width.branch(d, name, rules[name].lr, ratios, "width", f"{name}.lr")[0] is None
        assert finite_width.past(declared(), name, rules[name].lr, ratios, "width", f"{name}.lr") is None
