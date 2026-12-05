"""The DeepSeek-V4.1 replica's conformance coverage along width (`tensor_engine.coverage`), release tier: one test per
parameter (its coverage reads take ~25 min), each on the run's one width conformance at 8 seeds (`replica_conformance`),
on the derivation with every sign read's P_eff declared (`tests.coverage_replica.declared`). With the first test they
assert exactly the listed failed cells (the seven mHC alpha lrs, the decoder router's and `enc_collapse.fn.weight`'s
eps, by its damped row below its bound): an unlisted failure fails the gate, and so does a listed cell that no longer
fails, naming the rows whose coverage was lost and why (`_gate`, `Cell.lost`; a planted miss shows the gate fires).
Rows the routed down-projections' open lr reaches are read from the run past its meeting, where its derived P_eff
decides the branch."""
import dataclasses
import functools
import math
from fractions import Fraction

import pytest

from tensor_engine import ADAM, finite_width
from tensor_engine.assumptions import BALANCED_EXPOSURE
from tensor_engine.coverage import ON_USES, READS, _merged_rows, _outcome, coverage
from tensor_engine.effective_positions import INDEPENDENT_COTANGENTS, UNCORRELATED_INPUTS
from tensor_engine.effective_positions import declared as declared_positions
from tensor_engine.validate import DEFAULT_RATIOS, Check, Unresolved, _past_ratios, param_uses
from tensor_engine.verification import Outcome
from tests.coverage_replica import DIGEST, conformance, declared, derived, digest
from tests.known_misses import listed

pytestmark = pytest.mark.release
PARAMETERS = 83         # the replica's parameters: one test each
LISTED = listed("deepseek_v41 replica width coverage")     # cell -> the row it fails by, and on which side (or None)
W_DOWN = ("enc.0.moe.body.w_down", "dec.0.moe.body.w_down")
# the measured cost of the widest run (todo O21): ratios 4 .. 16 peak at 12.2 GB RSS of the 16 GB VM
MEMORY_CAP = "the 16 GB VM's memory (ratios 4 .. 16 peak at 12.2 GB; todo O21)"
# what the dense reads' meetings rest on (`finite_width.counted`), which the replica's attention, token lookups and depth
# do not establish
PREMISES = (f"the dense meetings rest on the stated {UNCORRELATED_INPUTS.name} and {INDEPENDENT_COTANGENTS.name}, "
            "which the replica does not establish")


@functools.cache
def _meetings() -> tuple[float, tuple]:
    """The width ratio past every sign read's declared meeting (`finite_width.report`), and the ratios from it."""
    traced, derivation, _ = derived()
    ends = [r.crossover[1] for r in finite_width.report(derivation, ADAM, finite_width.counted(derivation), "width",
                                                        DEFAULT_RATIOS, damping=0.0) if r.crossover is not None]
    assert ends and all(map(math.isfinite, ends)), ends
    return max(ends), _past_ratios(DEFAULT_RATIOS, traced.bases["width"], max(ends))


def _past_every_meeting(result) -> str:
    """The width ratios that would sit past every sign read's meeting against the run's, for a coverage-lost reason."""
    at, needed = _meetings()
    measured = sorted({result.ratios["width"], *(r.ratios["width"] for r in result.past.values())})
    return (f"the run measures width ratios {measured}; past every read's meeting (width ratio {at:.3g}) needs "
            f"{needed}, beyond {MEMORY_CAP}; {PREMISES}")


def _gate(name: str, cells, result) -> list[str]:
    """Why ``name``'s width cells break the gate: a listed cell missing, not failing, or failing other than by the row
    it is pinned to (`_unpinned`), an unlisted failure, or a cell not failing as listed with a row measured but not
    read in either sweep (`Cell.lost`: its coverage lost, so no
    crossover, straddle or roundoff drop hides a row). A status the derivation sets (unchecked, refused, a coefficient
    the theory leaves open or a rule it does not derive for the run) or an underpowered row passes."""
    problems = [f"listed cell {name} {coefficient} is not covered" for n, coefficient in sorted(LISTED)
                if n == name and coefficient not in cells[name]]
    for coefficient, by_axis in cells[name].items():
        cell, listed_cell = by_axis["width"], (name, coefficient) in LISTED
        lost = [f"coverage lost: {check} ({kind.value}) outside the measurable widths: {_past_every_meeting(result)}"
                for kind, check in cell.lost]
        if cell.status is Outcome.FAILED:
            problems += (_unpinned(name, coefficient, result) if listed_cell
                         else [f"unlisted miss: {name} {coefficient}: {cell.reason}", *lost])
        else:
            problems += lost or ([f"listed miss {name} {coefficient} does not fail ({cell.status.name}): "
                                  f"{cell.reason}"] if listed_cell else [])
    return problems


def _unpinned(name: str, coefficient: str, result) -> list[str]:
    """Why a failing listed cell pinned to a row (`Miss.value`: its quantity, and the side it fails on) does not fail as
    pinned: of the rows coverage judges it by, either sweep's (`coverage._merged_rows`), no such row failing on that
    side of its bound, or another failing."""
    if (pin := LISTED[name, coefficient]) is None:
        return []
    quantity, side = pin
    uses = [op.output.name for op in param_uses(derived()[1].graph, name)]
    keys = [(q, y) for q in READS[coefficient] for y in (uses if q in ON_USES else [name])]
    past = ({(c.quantity, c.name): c for c in result.past["width"]["width"]}, None) if "width" in result.past else None
    found, _, _ = _merged_rows(keys, {(c.quantity, c.name): c for c in result["width"]}, None, past,
                               result.opened.get("width", frozenset()), result.level)
    failing = [c for _, c, _ in found if _outcome(c, result.level) is Outcome.FAILED]
    pinned = [c for c in failing if c.quantity == quantity and isinstance(c, Check)
              and (c.measured < c.engine) == (side == "below")]
    cell = f"listed miss {name} {coefficient}"
    return ([] if pinned else [f"{cell} does not fail by its {quantity} row {side} its bound"]) + [
        f"{cell} also fails by its {c.quantity} row" for c in failing if c not in pinned]


def test_the_gate_fails_a_missing_listed_cell_and_an_unlisted_row_lost_across_a_crossover():
    """The gate fails a listed cell absent or not failing, an unlisted failure, and an unlisted cell losing a row of
    either sweep (`Cell.lost`, by kind, not by text); theory-open, unchecked, underpowered and refused cells pass."""
    from types import SimpleNamespace
    from tensor_engine.coverage import READS, Cell
    from tensor_engine.sde import Undetermined
    from tensor_engine.validate import ModuleConformance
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
    # a listed cell pinned to a row fails as listed only by that row, resolved and failing on the pinned side, and by
    # no other row reading it, in either sweep
    (pinned, coefficient), (quantity, side) = next((key, pin) for key, pin in LISTED.items() if pin is not None)
    assert side == "below"
    row = Check(quantity, pinned, 0.0, -1.0, 0.01, 8)
    other = dataclasses.replace(row, quantity="eps")
    edits = ({"measured": 1.0}, {"quantity": "eps"}, {"undetermined": "open"})     # above, another row, unresolved
    for rows, beyond, fails in (([row], [], False), ([row, other], [], True), ([row], [other], True),
                                *(([dataclasses.replace(row, **edit)], [], True) for edit in edits)):
        sweep, later = ModuleConformance(), ModuleConformance()
        sweep["width"], later["width"], sweep.level = rows, beyond, 0.01
        sweep.opened["width"], sweep.past["width"] = frozenset(), later
        problems = _gate(pinned, {pinned: {coefficient: {"width": Cell(Outcome.FAILED, "fails")}}}, sweep)
        assert bool(problems) == fails and all(f"listed miss {pinned} {coefficient}" in p for p in problems), (
            rows, problems)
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
