"""The DeepSeek-V4.1 replica's conformance coverage along width (`tensor_engine.coverage`), release tier: one test per
parameter (its coverage reads take ~25 min), each on the run's one width conformance at 8 seeds (`replica_conformance`),
on the derivation with every sign read's P_eff declared (`tests.coverage_replica.declared`). With the first test they
assert exactly the listed failed cells (the seven mHC alpha lrs and the decoder router's): an unlisted failure fails
the gate, and so does a listed cell that no longer fails, naming the rows whose coverage was lost and why
(`_gate`, `Cell.lost`; a planted miss shows the gate fires). The routed down-projections' lr executes the safe end of
its interval; the rows its update acts on read against that interval (`Check.spread`), its update row its rule's lr."""
import dataclasses
import functools
import math

import pytest

from tensor_engine import ADAM, finite_width, parameterize
from tensor_engine.assumptions import PLACED, SAFE_END
from tensor_engine.coefficient_interval import render
from tensor_engine.coverage import coverage
from tensor_engine.effective_positions import INDEPENDENT_COTANGENTS, UNCORRELATED_INPUTS
from tensor_engine.validate import DEFAULT_RATIOS, Check, Unresolved
from tensor_engine.verification import Outcome
from tests.coverage_replica import DIGEST, conformance, declared, derived, digest
from tests.known_misses import listed

pytestmark = pytest.mark.release
PARAMETERS = 83         # the replica's parameters: one test each
LISTED = set(listed("deepseek_v41 replica width coverage"))
W_DOWN = ("enc.0.moe.body.w_down", "dec.0.moe.body.w_down")
# the measured cost of the widest run (todo O21): ratios 4 .. 16 peak at 12.2 GB RSS of the 16 GB VM
MEMORY_CAP = "the 16 GB VM's memory (ratios 4 .. 16 peak at 12.2 GB; todo O21)"
# what the dense reads' meetings rest on (`finite_width.counted`), which the replica's attention, token lookups and depth
# do not establish
PREMISES = (f"the dense meetings rest on the stated {UNCORRELATED_INPUTS.name} and {INDEPENDENT_COTANGENTS.name}, "
            "which the replica does not establish")


@functools.cache
def _meeting() -> float:
    """The width ratio past every sign read's declared meeting (`finite_width.report`)."""
    _, derivation, _ = derived()
    ends = [r.crossover[1] for r in finite_width.report(derivation, ADAM, finite_width.counted(derivation), "width",
                                                        DEFAULT_RATIOS, damping=0.0) if r.crossover is not None]
    assert ends and all(map(math.isfinite, ends)), ends
    return max(ends)


def _past_every_meeting(result) -> str:
    """Why a lost row is not measured past every sign read's meeting, for a coverage-lost reason."""
    return (f"the run measures width ratios {result.ratios['width']}; past every read's meeting (width ratio "
            f"{_meeting():.3g}) is beyond {MEMORY_CAP}; {PREMISES}")


def _gate(name: str, cells, result) -> list[str]:
    """Why ``name``'s width cells break the gate: a listed cell missing or not failing, an unlisted failure, or a cell
    not failing as listed with a row measured but not read (`Cell.lost`: its coverage lost, so no crossover or
    roundoff drop hides a row). A status the derivation sets (unchecked, refused, a coefficient the theory leaves open
    or a rule it does not derive for the run) or an underpowered row passes."""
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
    """The gate fails a listed cell absent or not failing, an unlisted failure, and an unlisted cell losing a row
    (`Cell.lost`, by kind, not by text); theory-open, unchecked, underpowered and refused cells pass."""
    from types import SimpleNamespace
    from tensor_engine.coverage import READS, Cell
    from tensor_engine.sde import Undetermined
    from tensor_engine.validate import ModuleConformance, param_uses
    run = SimpleNamespace(ratios={"width": DEFAULT_RATIOS})
    (listed_name, listed_coefficient), *_ = sorted(LISTED)
    assert f"listed cell {listed_name} {listed_coefficient} is not covered" in _gate(listed_name, {listed_name: {}}, run)
    _, derivation, rules = derived()
    unlisted = next(name for name, rule in rules.items() if name not in {n for n, _ in LISTED}
                    and rule.eps is not None and not isinstance(rule.eps, Undetermined))
    for kind in Unresolved:
        row = f"update  {unlisted} UNDETERMINED measured -0.10: {kind.value}"
        cell = Cell(Outcome.UNDETERMINED, "", (row,), lost=((kind, row),))
        assert [p.split(":")[0] for p in _gate(unlisted, {unlisted: {"lr": {"width": cell}}}, run)] == [
            "coverage lost"], kind
    open_cell = Cell(Outcome.UNDETERMINED, "the theory leaves the coefficient open")
    assert _gate(unlisted, {unlisted: {"lr": {"width": open_cell}}}, run) == []
    texted = Cell(Outcome.UNDETERMINED, "", (f"own     {unlisted} UNDETERMINED: {Unresolved.CROSSOVER.value}",))
    assert _gate(unlisted, {unlisted: {"lr": {"width": texted}}}, run) == []
    # a damped row mixed at roundoff: measured, not read, so its eps cell loses its coverage
    mixed = Check("damped", unlisted, math.nan, math.nan, math.nan, 8, undetermined=Unresolved.MIXED_ROUNDOFF.value,
                  unresolved=frozenset({Unresolved.MIXED_ROUNDOFF}))
    uses = [op.output.name for op in param_uses(derivation.graph, unlisted)]
    unread = {(q, y): "not measured here" for qs in READS.values() for q in qs for y in (*uses, unlisted)}
    result = ModuleConformance()
    result["width"], result.ratios["width"], result.level = [mixed], DEFAULT_RATIOS, 0.01
    result.unchecked["width"] = {k: why for k, why in unread.items() if k != ("damped", unlisted)}
    eps = coverage(derivation, {unlisted: rules[unlisted]}, result, ("width",))[unlisted]["eps"]["width"]
    assert eps.lost == ((Unresolved.MIXED_ROUNDOFF, str(mixed)),) and str(mixed) in eps.checks, eps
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
    if name in W_DOWN:     # its lr executes the safe end of its interval; the rows its update acts on read at the
        # branch the declared P_eff places its builds at (`finite_width.placed`), else against that interval; its update
        # row reads its rule's lr
        reason = cells[name]["lr"]["width"].reason
        assert "the safe end of its interval" in reason, reason
        placed = finite_width.placed(declared(), name, rules[name].lr, "width", result.ratios["width"])
        mark = SAFE_END if placed is None else PLACED
        checks = {(c.quantity, c.name): c for c in result["width"] if isinstance(c, Check)}
        acted = [c for key, c in checks.items() if mark in c.stated]
        assert acted and all(mark not in checks[q, name].stated for q in ("update", "decay") if (q, name) in checks)
        assert placed is not None or any(c.spread[0] < 0 for c in acted), acted


def test_the_gate_catches_a_planted_miss_on_an_unlisted_cell(replica_conformance):
    """An unlisted parameter's decided update row moved a full exponent off its derivation fails a cell reading it, and
    the gate names it as an unlisted miss."""
    result = conformance()
    _, _, rules = derived()
    target = next(c for c in result["width"] if isinstance(c, Check) and c.quantity == "update"
                  and c.undetermined is None and math.isfinite(c.engine) and c.name in rules
                  and c.name not in {name for name, _ in LISTED})
    result["width"] = [dataclasses.replace(c, measured=c.engine + 1.0) if c is target else c for c in result["width"]]
    cells = coverage(declared(), {target.name: rules[target.name]}, result, ("width",))
    assert any(by_axis["width"].status is Outcome.FAILED for by_axis in cells[target.name].values())
    assert any(p.startswith(f"unlisted miss: {target.name} ") for p in _gate(target.name, cells, result))


def test_a_declared_p_eff_sets_no_step_coefficient():
    """The routed down-projections' step coefficients are the same with every sign read's P_eff declared
    (`tests.coverage_replica.declared`) as without, and their lr renders at its interval's safe end along width."""
    traced, _, rules = derived()
    declared_rules = parameterize(declared(), ADAM)
    for name in W_DOWN:
        for field in ("lr", "count_laws", "decay_slope", "eps", "weight_decay"):
            assert getattr(declared_rules[name], field) == getattr(rules[name], field), (name, field)
        found = render(rules[name], "lr", {**dict.fromkeys(traced.bases, 1), "width": 2}, f"{name}.lr")
        assert found.stated == (SAFE_END,) and found.value == found.low != found.high, found
