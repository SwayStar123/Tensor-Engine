"""Each release replica's conformance coverage along width (`tensor_engine.coverage`; the release models that are
frontier replicas, `tests.coverage_replica.MODELS`) that needs no replica measurement: the gate's logic on synthetic
inputs (`experiments.release.replica_gate.gate`), every replica gated and every parameter covered, the open lrs' P_eff
declaration, and the width targets' premises. The measured gate is `python -m experiments.release.replica_gate`."""
import dataclasses
import functools
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, finite_width
from tensor_engine.coverage import coverage
from tensor_engine.validate import DEFAULT_RATIOS, Check, PastSweep, Unresolved, _past_ratios
from tensor_engine.verification import Outcome
from experiments.release import replica_gate
from experiments.release.replica_gate import gate as _gate, held as _held, open_lrs, sweep_gate
from tests.coverage_replica import MODELS, counted, declared, derived

PARAMETERS = {"deepseek_v41": 83, "kimi_k3": 60}     # each model's parameters


def test_the_gate_fails_a_missing_listed_cell_and_an_unlisted_row_lost_across_a_crossover(monkeypatch):
    """The gate fails a listed cell (planted) absent or not failing, an unlisted failure, and an unlisted cell losing a
    row of either sweep (`Cell.lost`, by kind, not by text); theory-open, unchecked, underpowered and refused cells
    pass."""
    from types import SimpleNamespace
    from tensor_engine.coverage import READS, Cell
    from tensor_engine.sde import Undetermined
    from tensor_engine.validate import ModuleConformance, param_uses
    run = SimpleNamespace(ratios={"width": DEFAULT_RATIOS}, past={}, sweeps={})
    model = MODELS[0]
    _, derivation, rules = derived(model)
    listed_name, listed_coefficient = next(iter(rules)), "lr"
    monkeypatch.setattr(replica_gate, "listed_cells", lambda m: {(listed_name, listed_coefficient)})
    gate = functools.partial(_gate, model)
    assert f"listed cell {listed_name} {listed_coefficient} is not covered" in gate(listed_name, {listed_name: {}}, run)
    unlisted = next(name for name, rule in rules.items()
                    if name not in {n for n, _ in replica_gate.listed_cells(model)}
                    and rule.eps is not None and not isinstance(rule.eps, Undetermined))
    for kind in Unresolved:     # the straddled meeting's included (`finite_width.branch`'s `StraddledCrossover`)
        row = f"update  {unlisted} UNDETERMINED measured -0.10: {kind.value}"
        cell = Cell(Outcome.UNDETERMINED, "", (row,), lost=((kind, row),))
        assert [p.split(":")[0] for p in gate(unlisted, {unlisted: {"lr": {"width": cell}}}, run)] == [
            "coverage lost"], kind
    # a second sweep the runner's memory caps (`replica_gate`'s `past_widest`) leaves its rows lost, and says why, in
    # a listed failing cell too; refused, it fails the model's gate with no cell losing a row (a gradient-only meeting)
    capped = SimpleNamespace(ratios=run.ratios, past={}, sweeps={"width": PastSweep(
        (("w", "open lr", 32.0),), None, "its widest build, 128x, exceeds the 16x allowed")})
    straddled = Cell(Outcome.UNDETERMINED, "", (row,), lost=((Unresolved.STRADDLED, row),))
    problems = gate(unlisted, {unlisted: {"lr": {"width": straddled}}}, capped)
    assert len(problems) == 1 and problems[0].startswith("coverage lost") and "exceeds the 16x" in problems[0]
    failing = Cell(Outcome.FAILED, "planted", (row,), lost=((Unresolved.STRADDLED, row),))
    assert [p.split(":")[0] for p in gate(listed_name, {listed_name: {listed_coefficient: {"width": failing}}},
                                          capped)] == ["coverage lost"]
    (refused,) = sweep_gate(capped)
    assert refused.startswith("second sweep refused: its widest build, 128x, exceeds the 16x"), refused
    unplaced = SimpleNamespace(ratios=run.ratios, past={}, sweeps={"width": PastSweep(
        (("w", "open lr", 2.0),), (4.0, 8.0, 16.0), unplaced="selection tail of w along width at an unknown ratio")})
    assert len(sweep_gate(unplaced)) == 1 and sweep_gate(run) == []
    open_cell = Cell(Outcome.UNDETERMINED, "the theory leaves the coefficient open")
    assert gate(unlisted, {unlisted: {"lr": {"width": open_cell}}}, run) == []
    texted = Cell(Outcome.UNDETERMINED, "", (f"own     {unlisted} UNDETERMINED: {Unresolved.CROSSOVER.value}",))
    assert gate(unlisted, {unlisted: {"lr": {"width": texted}}}, run) == []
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
    assert [p.split(":")[0] for p in gate(unlisted, {unlisted: {"eps": {"width": eps}}}, result)] == [
        "coverage lost"]
    assert gate(unlisted, {unlisted: {"lr": {"width": Cell(Outcome.FAILED, "fails")}}}, run) == [
        f"unlisted miss: {unlisted} lr: fails"]
    assert gate(listed_name, {listed_name: {listed_coefficient: {"width": Cell(Outcome.ONSET, "")}}}, run) == [
        f"listed miss {listed_name} {listed_coefficient} does not fail (ONSET): "]
    passing = {"one_minus_beta1": Outcome.UNCHECKED, "lr": Outcome.UNDERPOWERED, "eps": Outcome.REFUSED}
    assert gate(unlisted, {unlisted: {c: {"width": Cell(status, "why")} for c, status in passing.items()}}, run) == []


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
    assert any(p.startswith("coverage lost: update") for p in _gate(MODELS[0], "w.weight", cells, result))


def test_every_release_replica_is_gated():
    assert set(PARAMETERS) == set(MODELS) and MODELS


@pytest.mark.parametrize("model", MODELS)
def test_the_tests_cover_every_parameter_and_every_listed_cell(model):
    names = list(derived(model)[2])
    assert [names[index] for index in range(PARAMETERS[model])] == names
    assert {name for name, _ in replica_gate.listed_cells(model)} <= set(names)


WIDTH_TARGETS = (8, 16, 32)     # the release demo's width targets over the base


def _run_readings(target) -> dict:
    """`build_readings` of ``target``'s build read as a run reads its own: its seed-0 draw (`UserModule._recorded`)
    traced as a `RunModule` and observed on one eager forward of its example (`observed.observed`)."""
    from tensor_engine.observed import observed
    from tensor_engine.validate import _held_multipliers, build_readings, run_reader
    instance, _, multipliers = target._recorded(0, False)
    inputs = target.example(instance)
    with _held_multipliers(multipliers):
        run, found = run_reader(target.build, target.example, target.traced, target.derivation, target.rules,
                                instance, inputs, target.scale)
        with torch.no_grad(), observed(found) as forward:
            instance(*inputs)
    run.forwards[0] = forward
    return build_readings(run, seeds=1, first_seed=0)


@functools.cache
def _evidence(model: str, ratio: int, planted: str | None = None) -> tuple[dict, frozenset, frozenset]:
    """``model``'s premise readings at ``ratio`` x the base width through a run's own reader (`_run_readings`, a base
    value's also at the base build, `transferable`; the example's ids declared the data): a test of that machinery,
    not evidence for a release run. The premises they hold, and each divisor's own rows held there (`divisor_rows`:
    evidence placing the build on a branch without its location). ``planted``: that check's reading refuting its
    first site (margins 0)."""
    from tensor_engine.validate import CheckReading, UserModule, divisor_rows, transferable
    from tests.coverage_replica import _example_of, _replicas
    traced, derivation, rules = derived(model)
    target = UserModule(_replicas()[model].build, _example_of(model), traced, derivation, rules,
                        inputs_are_data=True, scale={"width": traced.bases["width"] * ratio})
    readings = transferable(_run_readings(target), _run_readings(dataclasses.replace(target, scale=None)), True)
    if planted is not None:
        reading = readings[planted]
        site = min(reading.margins)
        readings[planted] = CheckReading({**reading.margins, site: (0.0,)}, reading.unmeasured, reading.partial)
        assert readings[planted].refuted == (site,)
        return readings, frozenset().union(*(r.held for r in readings.values())), frozenset()
    return readings, frozenset().union(*(r.held for r in readings.values())), divisor_rows(target).held


def _refusals(model: str, ratio: int, held: frozenset) -> dict[str, str]:
    """Per rule refusing a coefficient at ``ratio`` x the base width given ``held`` (`require_branch`), why."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.parameterization import COEFFICIENTS, require_branch
    traced, _, rules = derived(model)
    ratios = {axis: ratio if axis == "width" else 1 for axis in traced.build_axes}
    found = {}
    for name, rule in rules.items():
        try:
            require_branch(rule, ratios, COEFFICIENTS, held)
        except DerivationError as error:
            found[name] = str(error)
    return found


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("ratio", WIDTH_TARGETS)
def test_width_targets_apply_once_their_premises_hold(model, ratio):
    """At ``ratio`` x the base width (every other axis at its base) each premise check the derivation's located
    crossovers name holds (`_evidence`, on the example's ids declared the data), and with that evidence and each
    divisor's own rows every rule applies every coefficient (`require_branch`); without it some rule refuses."""
    readings, premises, rows = _evidence(model, ratio)
    assert all(r.confirmed for r in readings.values()), {check: (r.refuted, dict(r.unmeasured), dict(r.partial))
                                                         for check, r in readings.items()}
    assert _refusals(model, ratio, premises | rows) == {}
    assert _refusals(model, ratio, frozenset()), f"{model} at {ratio}x: no rule needs the build's evidence"


@pytest.mark.parametrize("model", MODELS)
def test_a_refuted_premise_refuses_the_locations_resting_on_it(model):
    """On the premises alone (the release harness's evidence), per premise check the derivation names, its first site
    refuted (planted on the real reading) leaves it unconfirmed: at the narrowest target exactly the rules with a
    location resting on that site refuse beyond those refusing with every premise held. A model naming no premise has
    no location resting on one."""
    _, _, rules = derived(model)
    ratio = WIDTH_TARGETS[0]
    readings, premises, _ = _evidence(model, ratio)
    resting = {p for rule in rules.values() for c in rule.past_crossover for p in c.premise}
    assert set().union(*(r.margins for r in readings.values())) == resting
    clean = set(_refusals(model, ratio, premises))
    for check in readings:
        planted, held, _ = _evidence(model, ratio, check)
        (site,) = planted[check].refuted
        expected = {name for name, rule in rules.items() if any(site in c.premise for c in rule.past_crossover)}
        assert expected and set(_refusals(model, ratio, held)) - clean == expected - clean == expected, (check, site)


def _open(model: str) -> tuple[str, ...]:
    """``model``'s open lrs (`open_lrs`), skipping a model without one (visibly: no lr branch to check)."""
    if not (found := open_lrs(model)):
        pytest.skip(f"{model} has no lr whose branches move apart along width")
    return found


@pytest.mark.parametrize("model", MODELS)
def test_a_declared_p_eff_decides_each_open_lrs_branch(model):
    """Undeclared, each open lr envelope (`open_lrs`) names the P_eff declaration that places its sign-coherence
    crossover; at the replica's own P_eff (`tests.coverage_replica.counted`, as `declared`) both width builds sit on
    the side `finite_width.report` reads, and that side's branch is the one executed (`finite_width.branch`)."""
    _, derivation, rules = derived(model)
    positions = counted(model)
    sides = {r.param: {w.side for w in r.widths}
             for r in finite_width.report(derivation, ADAM, positions, "width", (1, 2), damping=0.0)}
    declared_d = finite_width.declare(derivation, ADAM, positions, damping=0.0)
    ratios = {"width": 2, **_held(model)}     # the measured build over the traced base
    for name in _open(model):
        what, lr = f"{name}.lr", rules[name].lr
        chosen, why = finite_width.branch(derivation, name, lr, ratios, "width", what)
        assert chosen is None and "declare P_eff (finite_width.declare)" in why
        (side,) = sides[name]
        chosen, why = finite_width.branch(declared_d, name, lr, ratios, "width", what)
        ray = {"width": Fraction(1 if side == finite_width.AFTER else -1)}
        assert chosen.at(ray) == lr.at(ray) and f"sit {side}" in why


@pytest.mark.parametrize("model", MODELS)
def test_the_derived_p_eff_puts_the_width_sweep_across_each_open_lrs_crossover(model):
    """Each open lr's P_eff from the replica's own counts (`tests.coverage_replica.declared`) places its sign-coherence
    meeting inside the measured width sweep (`validate.DEFAULT_RATIOS`), so conformance measures past it, from the
    first ratio at or past the meeting (`finite_width.past`, `validate._past_ratios`)."""
    traced, _, rules = derived(model)
    held = _held(model)
    for name in _open(model):
        at = finite_width.past(declared(model), name, rules[name].lr, {"width": 1, **held}, "width", f"{name}.lr")
        assert DEFAULT_RATIOS[0] < at <= DEFAULT_RATIOS[-1]
        beyond = _past_ratios(DEFAULT_RATIOS, traced.bases["width"], at)
        assert finite_width.branch(declared(model), name, rules[name].lr, {"width": beyond[-1], **held}, "width",
                                   f"{name}.lr", (beyond[0], beyond[-1]))[0] is not None
