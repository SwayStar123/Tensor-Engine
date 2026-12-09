"""Each release replica's conformance coverage along width (`tensor_engine.coverage`; the release models that are
frontier replicas, `tests.coverage_replica.MODELS`), release tier: one test per parameter (a coverage read takes up to
~25 min), each on its model's one width conformance at 8 seeds (`replica_conformance`), on the derivation with every
sign read's P_eff declared (`tests.coverage_replica.declared`). With the first test they assert exactly the model's
listed failed cells (`tests.known_misses`, group "<model> replica width coverage"): an unlisted failure fails the gate,
and so does a listed cell that no longer fails, naming the rows whose coverage was lost and why (`_gate`, `Cell.lost`;
a planted miss shows the gate fires). Rows an open lr reaches (its branches move apart along width, `open_lrs`) are
read from the run past its meeting, where its derived P_eff decides the branch."""
import dataclasses
import functools
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, finite_width
from tensor_engine.assumptions import BALANCED_EXPOSURE
from tensor_engine.coverage import coverage
from tensor_engine.effective_positions import INDEPENDENT_COTANGENTS, ISOTROPIC_ACTION_COTANGENTS, UNCORRELATED_INPUTS
from tensor_engine.errors import OpenBranchConstants
from tensor_engine.exponents import joint
from tensor_engine.sde import Undetermined
from tensor_engine.validate import DEFAULT_RATIOS, Check, PastSweep, Unresolved, _past_ratios
from tensor_engine.verification import Outcome
from tests.coverage_replica import DEPTH, DIGEST, MODELS, counted, declared, derived, measured
from tests.known_misses import listed, replica_group

pytestmark = pytest.mark.release
PARAMETERS = {"deepseek_v41": 83, "kimi_k3": 60}     # each model's parameters: one test each
CASES = [(model, index) for model in MODELS for index in range(PARAMETERS[model])]


def _branched(result) -> set:
    """The parameters whose lr the run's past sweep executed on a branch its declared P_eff decides."""
    past = result.past.get("width")
    return set() if past is None else {name for name, coefficient in past.branches["width"] if coefficient == "lr"}


def _listed(model: str) -> set:
    return set(listed(replica_group(model)))


def _held(model: str) -> dict:
    """The measured builds' ratios on the axes width is not measured along: depth at its smallest stack."""
    traced, _, _ = derived(model)
    return {axis: DEPTH[axis][0] if axis in DEPTH else 1 for axis in traced.build_axes if axis != "width"}


@functools.cache
def open_lrs(model: str, widths: tuple[float, ...] = tuple(DEFAULT_RATIOS)) -> tuple[str, ...]:
    """The parameters whose derived lr's branches move apart along width at a build of ``widths`` (`exponents.joint`;
    the others held as measured), for the tests with no run; the run's own record (its past sweep's
    `ModuleConformance.branches`, at its ratios) is checked equal."""
    _, _, rules = derived(model)
    found = []
    for name, rule in rules.items():
        if rule.lr is None or isinstance(rule.lr, Undetermined):
            continue
        for width in widths:
            try:
                joint(rule.lr, {"width": width, **_held(model)}, f"{name}.lr")
            except OpenBranchConstants:
                found.append(name)
                break
    return tuple(found)
# what the sign reads' meetings rest on (`finite_width.counted`), which the replica's attention, token lookups and
# depth do not establish
PREMISES = (f"the dense meetings rest on the stated {UNCORRELATED_INPUTS.name} and {INDEPENDENT_COTANGENTS.name}, "
            f"the depth reads' on {ISOTROPIC_ACTION_COTANGENTS.name}, which the replica does not establish")


def _past_every_meeting(model: str, result) -> str:
    """The run's widths and its second sweep's choice (`ModuleConformance.sweeps`), for a coverage-lost reason."""
    measured = sorted({result.ratios["width"], *(r.ratios["width"] for r in result.past.values())})
    sweep = result.sweeps.get("width", "none: its first sweep crosses no located meeting")
    return f"the run measures width ratios {measured}; its second sweep: {sweep}; {PREMISES}"


def _gate(model: str, name: str, cells, result) -> list[str]:
    """Why ``name``'s width cells break the gate: a listed cell missing or not failing, an unlisted failure, or a cell
    not failing as listed with a row measured but not read in either sweep (`Cell.lost`: its coverage lost, so no
    crossover, straddle or roundoff drop hides a row). A status the derivation sets (unchecked, refused, a coefficient
    the theory leaves open or a rule it does not derive for the run) or an underpowered row passes. Lost coverage fails
    whatever the cell's status: a listed failure hides no other row."""
    listed_cells = _listed(model)
    problems = [f"listed cell {name} {coefficient} is not covered" for n, coefficient in sorted(listed_cells)
                if n == name and coefficient not in cells[name]]
    for coefficient, by_axis in cells[name].items():
        cell, listed_cell = by_axis["width"], (name, coefficient) in listed_cells
        lost = [f"coverage lost: {check} ({kind.value}) outside the measurable widths: "
                f"{_past_every_meeting(model, result)}"
                for kind, check in cell.lost]
        if cell.status is Outcome.FAILED:
            problems += lost if listed_cell else [f"unlisted miss: {name} {coefficient}: {cell.reason}", *lost]
        else:
            problems += lost or ([f"listed miss {name} {coefficient} does not fail ({cell.status.name}): "
                                  f"{cell.reason}"] if listed_cell else [])
    return problems


def _sweep_gate(model: str, result) -> list[str]:
    """Why the run's second sweep breaks the gate whatever cells it reaches: refused (its builds not integral, or wider
    than the runner builds, `coverage_replica.past_widest`), or its rows still crossing a meeting."""
    sweep = result.sweeps.get("width")
    return [] if sweep is None or not (sweep.refused or sweep.unplaced) else [
        f"second sweep {sweep}: {_past_every_meeting(model, result)}"]


def test_the_gate_fails_a_missing_listed_cell_and_an_unlisted_row_lost_across_a_crossover(monkeypatch):
    """The gate fails a listed cell (planted) absent or not failing, an unlisted failure, and an unlisted cell losing a
    row of either sweep (`Cell.lost`, by kind, not by text); theory-open, unchecked, underpowered and refused cells
    pass."""
    import sys
    from types import SimpleNamespace
    from tensor_engine.coverage import READS, Cell
    from tensor_engine.sde import Undetermined
    from tensor_engine.validate import ModuleConformance, param_uses
    run = SimpleNamespace(ratios={"width": DEFAULT_RATIOS}, past={}, sweeps={})
    model = MODELS[0]
    _, derivation, rules = derived(model)
    listed_name, listed_coefficient = next(iter(rules)), "lr"
    monkeypatch.setattr(sys.modules[__name__], "_listed", lambda m: {(listed_name, listed_coefficient)})
    gate = functools.partial(_gate, model)
    assert f"listed cell {listed_name} {listed_coefficient} is not covered" in gate(listed_name, {listed_name: {}}, run)
    unlisted = next(name for name, rule in rules.items() if name not in {n for n, _ in _listed(model)}
                    and rule.eps is not None and not isinstance(rule.eps, Undetermined))
    for kind in Unresolved:     # the straddled meeting's included (`finite_width.branch`'s `StraddledCrossover`)
        row = f"update  {unlisted} UNDETERMINED measured -0.10: {kind.value}"
        cell = Cell(Outcome.UNDETERMINED, "", (row,), lost=((kind, row),))
        assert [p.split(":")[0] for p in gate(unlisted, {unlisted: {"lr": {"width": cell}}}, run)] == [
            "coverage lost"], kind
    # a second sweep the runner's memory caps (`coverage_replica.past_widest`) leaves its rows lost, and says why, in
    # a listed failing cell too; refused, it fails the model's gate with no cell losing a row (a gradient-only meeting)
    capped = SimpleNamespace(ratios=run.ratios, past={}, sweeps={"width": PastSweep(
        (("w", "open lr", 32.0),), None, "its widest build, 128x, exceeds the 16x allowed")})
    straddled = Cell(Outcome.UNDETERMINED, "", (row,), lost=((Unresolved.STRADDLED, row),))
    problems = gate(unlisted, {unlisted: {"lr": {"width": straddled}}}, capped)
    assert len(problems) == 1 and problems[0].startswith("coverage lost") and "exceeds the 16x" in problems[0]
    failing = Cell(Outcome.FAILED, "planted", (row,), lost=((Unresolved.STRADDLED, row),))
    assert [p.split(":")[0] for p in gate(listed_name, {listed_name: {listed_coefficient: {"width": failing}}},
                                          capped)] == ["coverage lost"]
    (refused,) = _sweep_gate(model, capped)
    assert refused.startswith("second sweep refused: its widest build, 128x, exceeds the 16x"), refused
    unplaced = SimpleNamespace(ratios=run.ratios, past={}, sweeps={"width": PastSweep(
        (("w", "open lr", 2.0),), (4.0, 8.0, 16.0), unplaced="selection tail of w along width at an unknown ratio")})
    assert len(_sweep_gate(model, unplaced)) == 1 and _sweep_gate(model, run) == []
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
    assert {name for name, _ in _listed(model)} <= set(names)


@pytest.mark.parametrize("model, index", CASES)
def test_a_parameter_fails_along_width_only_its_listed_cells(model, index, replica_conformance, record_property):
    result, digest = measured(model)    # first: a worker waiting on the run's measurement holds no derivation
    record_property(f"{DIGEST} {model}", digest)
    _, _, rules = derived(model)
    name = list(rules)[index]
    cells = coverage(declared(model), {name: rules[name]}, result, ("width",))
    problems = _gate(model, name, cells, result)
    assert not problems, "\n".join(problems)
    if name in _branched(result):     # measured past its meeting, on the branch its declared P_eff decides
        reason = cells[name]["lr"]["width"].reason
        assert "past every meeting its first sweep crosses" in reason and "sit after" in reason, reason
        (update,) = (c for c in result.past["width"]["width"] if isinstance(c, Check) and (c.quantity, c.name) ==
                     ("update", name))
        assert update.undetermined is None and math.isfinite(update.engine), update     # a decided numerical check
        assert {BALANCED_EXPOSURE, UNCORRELATED_INPUTS, INDEPENDENT_COTANGENTS} <= set(update.stated), update.stated


@pytest.mark.parametrize("model", MODELS)
def test_the_gate_catches_a_planted_miss_on_an_unlisted_cell(model, replica_conformance, record_property):
    """An unlisted parameter's decided update row, its cells passing the gate as measured, moved a full exponent off its
    derivation fails a cell reading it, and the gate names that cell as an unlisted miss."""
    result, digest = measured(model)
    record_property(f"{DIGEST} {model}", digest)
    _, _, rules = derived(model)
    opened = result.opened["width"]

    def cells(name):
        return coverage(declared(model), {name: rules[name]}, result, ("width",))

    target = next(c for c in result["width"] if isinstance(c, Check) and c.quantity == "update"
                  and c.undetermined is None and math.isfinite(c.engine) and c.name in rules
                  and c.name not in {name for name, _ in _listed(model)} and ("update", c.name) not in opened
                  and _gate(model, c.name, cells(c.name), result) == [])
    result["width"] = [dataclasses.replace(c, measured=c.engine + 1.0) if c is target else c for c in result["width"]]
    planted = cells(target.name)
    failed = {coefficient for coefficient, by_axis in planted[target.name].items()
              if by_axis["width"].status is Outcome.FAILED}
    assert failed, planted
    problems = _gate(model, target.name, planted, result)
    named = {c for c in planted[target.name] if any(p.startswith(f"unlisted miss: {target.name} {c}: ") for p in problems)}
    assert named == failed, problems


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


@pytest.mark.parametrize("model", MODELS)
def test_the_open_lrs_are_the_runs_branched_lrs(model, replica_conformance, record_property):
    """The lrs whose branches move apart at the run's own second-sweep ratios are the ones it executed on a branch; a
    first sweep reaching an open lr runs a second sweep."""
    result, digest = measured(model)
    record_property(f"{DIGEST} {model}", digest)
    if open_lrs(model, tuple(result.ratios["width"])):
        assert "width" in result.past, f"{model}'s first sweep reaches an open lr but runs no second sweep"
    past = result.past.get("width")
    widths = () if past is None else tuple(past.ratios["width"])
    assert set(open_lrs(model, widths)) == _branched(result)


@pytest.mark.parametrize("model", MODELS)
def test_the_second_sweep_runs_past_every_meeting(model, replica_conformance, record_property):
    """The run's second sweep is neither refused nor left crossing a meeting (`_sweep_gate`): a runner too small for it
    fails here, whichever cells its rows reach."""
    result, digest = measured(model)
    record_property(f"{DIGEST} {model}", digest)
    problems = _sweep_gate(model, result)
    assert not problems, "\n".join(problems)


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
