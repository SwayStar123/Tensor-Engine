"""The DeepSeek-V4.1 replica's conformance coverage along width (`tensor_engine.coverage`), release tier: one test per
parameter (its coverage reads take ~25 min), each on the run's one width conformance at 8 seeds (`replica_conformance`),
on the derivation with every sign read's P_eff declared (`tests.coverage_replica.declared`). With the first test they
assert exactly the listed failed cells (the seven mHC alpha lrs and the decoder router's): an unlisted failure fails
the gate, and so does a listed cell that no longer fails, naming the rows whose coverage was lost and why
(`_gate`, `Cell.lost`; a planted miss shows the gate fires). The routed down-projections' lr meeting rests on cotangent
isotropy, which structure does not establish: their rows stay undetermined, the isotropic scenario reported only."""
import dataclasses
import functools
import math
from fractions import Fraction

import pytest

from tensor_engine import ADAM, finite_width
from tensor_engine.coverage import coverage
from tensor_engine.effective_positions import ISOTROPIC_COTANGENTS
from tensor_engine.effective_positions import declared as declared_positions
from tensor_engine.validate import DEFAULT_RATIOS, Check, Unresolved, _past_ratios
from tensor_engine.verification import Outcome
from tests.coverage_replica import DIGEST, conformance, declared, derived, digest
from tests.known_misses import listed

pytestmark = pytest.mark.release
PARAMETERS = 83         # the replica's parameters: one test each
LISTED = set(listed("deepseek_v41 replica width coverage"))
W_DOWN = ("enc.0.moe.body.w_down", "dec.0.moe.body.w_down")
# the measured cost of the widest run (todo O21): ratios 4 .. 16 peak at 12.2 GB RSS of the 16 GB VM
MEMORY_CAP = "the 16 GB VM's memory (ratios 4 .. 16 peak at 12.2 GB; todo O21)"


@functools.cache
def _meetings(scenario: bool = False) -> tuple[float | None, tuple | None, str]:
    """The width ratio past every sign read's meeting (`finite_width.report` of `finite_width.counted`'s laws; with
    ``scenario`` their `EffectivePositions.conditional` ones, reported only), the ratios from it and the premises the
    meetings rest on (None, None: a meeting with no upper end, undecided, or no read with a crossover)."""
    traced, derivation, _ = derived()
    laws = {name: (law.conditional or law) if scenario else law
            for name, law in finite_width.counted(derivation).items()}
    reads = [r for r in finite_width.report(derivation, ADAM, laws, "width", DEFAULT_RATIOS, damping=0.0)
             if r.crossover is not None]
    premises = ", ".join(dict.fromkeys(s.name for r in reads for s in r.law.positions.stated))
    ends = [r.crossover[1] for r in reads]
    if not ends or not all(map(math.isfinite, ends)):
        return None, None, premises
    return max(ends), _past_ratios(DEFAULT_RATIOS, traced.bases["width"], max(ends)), premises


def _past_every_meeting(result) -> str:
    """The width ratios that would sit past every sign read's meeting against the run's, for a coverage-lost reason."""
    at, needed, premises = _meetings()
    measured = sorted({result.ratios["width"], *(r.ratios["width"] for r in result.past.values())})
    if at is None:
        if_at, if_needed, if_premises = _meetings(scenario=True)
        scenario = "has no upper end either" if if_at is None else (
            f"places every meeting by width ratio {if_at:.3g}, past it {if_needed}")
        return (f"the run measures width ratios {measured}; a read's meeting has no upper end (undecided: "
                f"{premises}); its conditional scenario ({if_premises}; reported, deciding nothing) {scenario}")
    return (f"the run measures width ratios {measured}; past every read's meeting (width ratio {at:.3g}) needs "
            f"{needed}, beyond {MEMORY_CAP}; resting on {premises}")


def _gate(name: str, cells, result) -> list[str]:
    """Why ``name``'s width cells break the gate: a listed cell missing or not failing, an unlisted failure, or a cell
    not failing as listed with a row measured but not read in either sweep (`Cell.lost`: its coverage lost, so no
    crossover, straddle or roundoff drop hides a row). A status the derivation sets (unchecked, refused, a coefficient
    the theory leaves open or a rule it does not derive for the run) or an underpowered row passes."""
    problems = [f"listed cell {name} {coefficient} is not covered" for n, coefficient in sorted(LISTED)
                if n == name and coefficient not in cells[name]]
    for coefficient, by_axis in cells[name].items():
        cell, listed_cell = by_axis["width"], (name, coefficient) in LISTED
        lost = [f"coverage lost: {check} ({kind.value}) outside the measurable widths: {_past_every_meeting(result)}"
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
    from types import SimpleNamespace
    from tensor_engine.coverage import READS, Cell
    from tensor_engine.sde import Undetermined
    from tensor_engine.validate import ModuleConformance, param_uses
    run = SimpleNamespace(ratios={"width": DEFAULT_RATIOS}, past={})
    (listed_name, listed_coefficient), *_ = sorted(LISTED)
    assert f"listed cell {listed_name} {listed_coefficient} is not covered" in _gate(listed_name, {listed_name: {}}, run)
    _, derivation, rules = derived()
    unlisted = next(name for name, rule in rules.items() if name not in {n for n, _ in LISTED}
                    and rule.eps is not None and not isinstance(rule.eps, Undetermined))
    for kind in Unresolved:     # the straddled meeting's included (`finite_width.branch`'s `StraddledCrossover`)
        row = f"update  {unlisted} UNDETERMINED measured -0.10: {kind.value}"
        cell = Cell(Outcome.UNDETERMINED, "", (row,), lost=((kind, row),))
        assert [p.split(":")[0] for p in _gate(unlisted, {unlisted: {"lr": {"width": cell}}}, run)] == [
            "coverage lost"], kind
    open_cell = Cell(Outcome.UNDETERMINED, "the theory leaves the coefficient open")
    assert _gate(unlisted, {unlisted: {"lr": {"width": open_cell}}}, run) == []
    texted = Cell(Outcome.UNDETERMINED, "", (f"own     {unlisted} UNDETERMINED: {Unresolved.CROSSOVER.value}",))
    assert _gate(unlisted, {unlisted: {"lr": {"width": texted}}}, run) == []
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
    assert [p.split(":")[0] for p in _gate(unlisted, {unlisted: {"eps": {"width": eps}}}, result)] == [
        "coverage lost"]
    assert _gate(unlisted, {unlisted: {"lr": {"width": Cell(Outcome.FAILED, "fails")}}}, run) == [
        f"unlisted miss: {unlisted} lr: fails"]
    assert _gate(listed_name, {listed_name: {listed_coefficient: {"width": Cell(Outcome.ONSET, "")}}}, run) == [
        f"listed miss {listed_name} {listed_coefficient} does not fail (ONSET): "]
    passing = {"one_minus_beta1": Outcome.UNCHECKED, "lr": Outcome.UNDERPOWERED, "eps": Outcome.REFUSED}
    assert _gate(unlisted, {unlisted: {c: {"width": Cell(status, "why")} for c, status in passing.items()}}, run) == []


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
    assert any(p.startswith("coverage lost: update") for p in _gate("w.weight", cells, result))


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
    if name in W_DOWN:     # its lr's meeting rests on cotangent isotropy, not established: no verdict, no sweep past it
        (update,) = (c for c in result["width"] if isinstance(c, Check) and (c.quantity, c.name) == ("update", name))
        assert update.undetermined is not None and not result.past, update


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



def test_the_derived_p_eff_leaves_the_routed_down_projections_meeting_undecided():
    """The routed down-projections' P_eff from the replica's counts and structure alone (`tests.coverage_replica.
    declared`) is a routed member's correlated interval with no upper end: no width ratio is past their lr's meeting
    (`finite_width.past`) and no branch is decided (`finite_width.branch`), so their release rows stay undetermined.
    Their conditional scenario (isotropic cotangents, `EffectivePositions.conditional`) places the meeting inside the
    default sweep: reported, it schedules nothing."""
    traced, derivation, rules = derived()
    held = {"depth": 2, "experts": 1, "granularity": 1}
    counted = finite_width.counted(derivation)
    unbounded = {name for name, law in counted.items() if law.span == (0.0, 1.0)}
    reads = {op.output.name for op in derivation.graph.ops if op.param is not None and op.param.name in W_DOWN}
    assert reads and reads <= unbounded
    assert all(ISOTROPIC_COTANGENTS in counted[name].conditional.stated for name in unbounded)
    scenario = finite_width.declare(derivation, ADAM, {n: law.conditional or law for n, law in counted.items()},
                                    damping=0.0)
    for name in W_DOWN:
        what, lr = f"{name}.lr", rules[name].lr
        assert finite_width.past(declared(), name, lr, {"width": 1, **held}, "width", what) is None
        chosen, why = finite_width.branch(declared(), name, lr, {"width": DEFAULT_RATIOS[-1], **held}, "width", what)
        assert chosen is None and "undetermined" in why, why
        at = finite_width.past(scenario, name, lr, {"width": 1, **held}, "width", what)
        assert DEFAULT_RATIOS[0] < at <= DEFAULT_RATIOS[-1]
    at, needed, _ = _meetings()
    assert (at, needed) == (None, None) and _meetings(scenario=True)[0] is not None
