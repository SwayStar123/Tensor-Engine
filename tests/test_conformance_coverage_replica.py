"""Each release replica's conformance coverage along width (`tensor_engine.coverage`; the release models that are
frontier replicas, `tests.coverage_replica.MODELS`), release tier: one test per parameter (a coverage read takes up to
~25 min), each on its model's one width conformance at 8 seeds (`replica_conformance`), on the derivation with every
sign read's P_eff declared (`tests.coverage_replica.declared`). With the first test they assert exactly the model's
listed failed cells (`tests.known_misses`, group "<model> replica width coverage"; a cell pinned to a row fails by that
row alone, `_unpinned`): an unlisted failure fails the gate, and so does a listed cell that no longer fails, naming the rows whose coverage was lost and why (`_gate`, `Cell.lost`;
a planted miss shows the gate fires). An lr whose branches move apart along width (`open_lrs`) executes the safe
end of its interval; the rows its update acts on read against that interval (`Check.spread`), its update row its
rule's lr."""
import dataclasses
import functools
import math

import pytest
import torch

from tensor_engine import ADAM, finite_width, parameterize
from tensor_engine.assumptions import PLACED, SAFE_END
from tensor_engine.coefficient_interval import render
from tensor_engine.coverage import ON_USES, READS, _merged_rows, _outcome, coverage
from tensor_engine.effective_positions import INDEPENDENT_COTANGENTS, ISOTROPIC_ACTION_COTANGENTS, UNCORRELATED_INPUTS
from tensor_engine.errors import OpenBranchConstants
from tensor_engine.exponents import joint
from tensor_engine.sde import Undetermined
from tensor_engine.validate import DEFAULT_RATIOS, Check, PastSweep, Unresolved, param_uses
from tensor_engine.verification import Outcome
from tests.coverage_replica import DEPTH, DIGEST, MODELS, declared, derived, measured
from tests.known_misses import listed, replica_group

pytestmark = pytest.mark.release
PARAMETERS = {"deepseek_v41": 83, "kimi_k3": 60}     # each model's parameters: one test each
CASES = [(model, index) for model in MODELS for index in range(PARAMETERS[model])]


def _listed(model: str) -> dict:
    """The model's listed cells: cell -> the row it fails by, and on which side (or None)."""
    return listed(replica_group(model))


def _held(model: str) -> dict:
    """The measured builds' ratios on the axes width is not measured along: depth at its smallest stack."""
    traced, _, _ = derived(model)
    return {axis: DEPTH[axis][0] if axis in DEPTH else 1 for axis in traced.build_axes if axis != "width"}


@functools.cache
def open_lrs(model: str, widths: tuple[float, ...] = tuple(DEFAULT_RATIOS)) -> tuple[str, ...]:
    """The parameters whose derived lr's branches move apart along width at a build of ``widths`` (`exponents.joint`;
    the others held as measured), for the tests with no run; the run records each executed at its interval's safe
    end (`ModuleConformance.transfers`)."""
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
    """Why ``name``'s width cells break the gate: a listed cell missing, not failing, or failing other than by the row
    it is pinned to (`_unpinned`), an unlisted failure, or a cell
    not failing as listed with a row measured but not read in either sweep (`Cell.lost`: its coverage lost, so no
    crossover, open coefficient or roundoff drop hides a row). A status the derivation sets (unchecked, refused, a
    coefficient the theory leaves open or a rule it does not derive for the run) or an underpowered row passes. Lost
    coverage fails whatever the cell's status: a listed failure hides no other row."""
    listed_cells = _listed(model)
    problems = [f"listed cell {name} {coefficient} is not covered" for n, coefficient in sorted(listed_cells)
                if n == name and coefficient not in cells[name]]
    for coefficient, by_axis in cells[name].items():
        cell, listed_cell = by_axis["width"], (name, coefficient) in listed_cells
        lost = [f"coverage lost: {check} ({kind.value}) outside the measurable widths: "
                f"{_past_every_meeting(model, result)}"
                for kind, check in cell.lost]
        if cell.status is Outcome.FAILED:
            problems += ([*_unpinned(model, name, coefficient, result), *lost] if listed_cell
                         else [f"unlisted miss: {name} {coefficient}: {cell.reason}", *lost])
        else:
            problems += lost or ([f"listed miss {name} {coefficient} does not fail ({cell.status.name}): "
                                  f"{cell.reason}"] if listed_cell else [])
    return problems


def _unpinned(model: str, name: str, coefficient: str, result) -> list[str]:
    """Why a failing listed cell pinned to a row (`Miss.value`: its quantity, and the side it fails on) does not fail as
    pinned: of the rows coverage judges it by, either sweep's (`coverage._merged_rows`), no such row failing on that
    side of its bound, or another failing."""
    if (pin := _listed(model)[name, coefficient]) is None:
        return []
    quantity, side = pin
    uses = [op.output.name for op in param_uses(derived(model)[1].graph, name)]
    keys = [(q, y) for q in READS[coefficient] for y in (uses if q in ON_USES else [name])]
    past = ({(c.quantity, c.name): c for c in result.past["width"]["width"]}, None) if "width" in result.past else None
    found, _, _ = _merged_rows(keys, {(c.quantity, c.name): c for c in result["width"]}, None, past, result.level)
    failing = [c for _, c, _ in found if _outcome(c, result.level) is Outcome.FAILED]
    pinned = [c for c in failing if c.quantity == quantity and isinstance(c, Check)
              and (c.measured < c.engine) == (side == "below")]
    cell = f"listed miss {name} {coefficient}"
    return ([] if pinned else [f"{cell} does not fail by its {quantity} row {side} its bound"]) + [
        f"{cell} also fails by its {c.quantity} row" for c in failing if c not in pinned]


def _sweep_gate(model: str, result) -> list[str]:
    """Why the run's second sweep breaks the gate whatever cells it reaches: refused (its builds not integral, or wider
    than the runner builds, `coverage_replica.past_widest`), or its rows still crossing a meeting."""
    sweep = result.sweeps.get("width")
    return [] if sweep is None or not (sweep.refused or sweep.unplaced) else [
        f"second sweep {sweep}: {_past_every_meeting(model, result)}"]


def test_the_gate_fails_a_missing_listed_cell_and_an_unlisted_row_lost_across_a_crossover(monkeypatch):
    """The gate fails a listed cell (planted) absent or not failing, an unlisted failure, and an unlisted cell losing a
    row of either sweep (`Cell.lost`, by kind, not by text); theory-open, unchecked, underpowered and refused cells
    pass; a listed cell pinned to a row fails it unless it fails by that row alone."""
    import sys
    from types import SimpleNamespace
    from tensor_engine.coverage import READS, Cell
    from tensor_engine.sde import Undetermined
    from tensor_engine.validate import ModuleConformance
    run = SimpleNamespace(ratios={"width": DEFAULT_RATIOS}, past={}, sweeps={})
    model = MODELS[0]
    _, derivation, rules = derived(model)
    listed_name, listed_coefficient = next(iter(rules)), "lr"
    real = _listed
    monkeypatch.setattr(sys.modules[__name__], "_listed", lambda m: {(listed_name, listed_coefficient): None})
    gate = functools.partial(_gate, model)
    assert f"listed cell {listed_name} {listed_coefficient} is not covered" in gate(listed_name, {listed_name: {}}, run)
    unlisted = next(name for name, rule in rules.items() if name not in {n for n, _ in _listed(model)}
                    and rule.eps is not None and not isinstance(rule.eps, Undetermined))
    for kind in Unresolved:
        row = f"update  {unlisted} UNDETERMINED measured -0.10: {kind.value}"
        cell = Cell(Outcome.UNDETERMINED, "", (row,), lost=((kind, row),))
        assert [p.split(":")[0] for p in gate(unlisted, {unlisted: {"lr": {"width": cell}}}, run)] == [
            "coverage lost"], kind
    # a second sweep the runner's memory caps (`coverage_replica.past_widest`) leaves its rows lost, and says why, in
    # a listed failing cell too; refused, it fails the model's gate with no cell losing a row (a gradient-only meeting)
    capped = SimpleNamespace(ratios=run.ratios, past={}, sweeps={"width": PastSweep(
        (("w", "sign_update_coherence", 32.0),), None, "its widest build, 128x, exceeds the 16x allowed")})
    crossed = Cell(Outcome.UNDETERMINED, "", (row,), lost=((Unresolved.CROSSOVER, row),))
    problems = gate(unlisted, {unlisted: {"lr": {"width": crossed}}}, capped)
    assert len(problems) == 1 and problems[0].startswith("coverage lost") and "exceeds the 16x" in problems[0]
    failing = Cell(Outcome.FAILED, "planted", (row,), lost=((Unresolved.CROSSOVER, row),))
    assert [p.split(":")[0] for p in gate(listed_name, {listed_name: {listed_coefficient: {"width": failing}}},
                                          capped)] == ["coverage lost"]
    (refused,) = _sweep_gate(model, capped)
    assert refused.startswith("second sweep refused: its widest build, 128x, exceeds the 16x"), refused
    unplaced = SimpleNamespace(ratios=run.ratios, past={}, sweeps={"width": PastSweep(
        (("w", "sign_update_coherence", 2.0),), (4.0, 8.0, 16.0),
        unplaced="selection tail of w along width at an unknown ratio")})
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
    result.past["width"] = beyond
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
    # a listed cell pinned to a row fails as listed only by that row, resolved and failing on the pinned side, and by
    # no other row reading it, in either sweep
    pinned_model, (pinned, coefficient), (quantity, side) = next(
        (m, key, pin) for m in MODELS for key, pin in real(m).items() if pin is not None)
    assert side == "below"
    monkeypatch.setattr(sys.modules[__name__], "_listed", real)
    row = Check(quantity, pinned, 0.0, -1.0, 0.01, 8)
    other = dataclasses.replace(row, quantity="eps")
    edits = ({"measured": 1.0}, {"quantity": "eps"}, {"undetermined": "open"})     # above, another row, unresolved
    for rows, beyond, fails in (([row], [], False), ([row, other], [], True), ([row], [other], True),
                                *(([dataclasses.replace(row, **edit)], [], True) for edit in edits)):
        sweep, later = ModuleConformance(), ModuleConformance()
        sweep["width"], later["width"], sweep.level = rows, beyond, 0.01
        sweep.past["width"] = later
        problems = _gate(pinned_model, pinned, {pinned: {coefficient: {"width": Cell(Outcome.FAILED, "fails")}}},
                         sweep)
        assert bool(problems) == fails and all(f"listed miss {pinned} {coefficient}" in p for p in problems), (
            rows, problems)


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
    if name in open_lrs(model, tuple(result.ratios["width"])):     # its lr executes the safe end of its
        # interval; the rows its update acts on read at the branch the declared P_eff places its builds
        # at (`finite_width.placed`), else against that interval; its update row reads its rule's lr
        reason = cells[name]["lr"]["width"].reason
        assert "the safe end of its interval" in reason, reason
        placed = finite_width.placed(declared(model), name, rules[name].lr, "width", result.ratios["width"])
        mark = SAFE_END if placed is None else PLACED
        checks = {(c.quantity, c.name): c for c in result["width"] if isinstance(c, Check)}
        acted = [c for key, c in checks.items() if mark in c.stated]
        assert acted and all(mark not in checks[q, name].stated for q in ("update", "decay") if (q, name) in checks)
        assert placed is not None or any(c.spread[0] < 0 for c in acted), acted


@pytest.mark.parametrize("model", MODELS)
def test_the_gate_catches_a_planted_miss_on_an_unlisted_cell(model, replica_conformance, record_property):
    """An unlisted parameter's decided update row, its cells passing the gate as measured, moved a full exponent off its
    derivation fails a cell reading it, and the gate names that cell as an unlisted miss."""
    result, digest = measured(model)
    record_property(f"{DIGEST} {model}", digest)
    _, _, rules = derived(model)

    def cells(name):
        return coverage(declared(model), {name: rules[name]}, result, ("width",))

    target = next(c for c in result["width"] if isinstance(c, Check) and c.quantity == "update"
                  and c.undetermined is None and math.isfinite(c.engine) and c.name in rules
                  and c.name not in {name for name, _ in _listed(model)}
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
def test_the_open_lrs_execute_their_intervals_safe_end(model, replica_conformance, record_property):
    """Each lr whose branches move apart at the run's width ratios (`open_lrs`) executed the safe end of its interval,
    which the run records (`ModuleConformance.transfers`)."""
    result, digest = measured(model)
    record_property(f"{DIGEST} {model}", digest)
    executed = {name for name, coefficient in result.transfers.get("width", {}) if coefficient == "lr"}
    assert set(open_lrs(model, tuple(result.ratios["width"]))) <= executed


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
def test_a_declared_p_eff_sets_no_step_coefficient(model):
    """Each open lr's parameter (`open_lrs`) has the same step coefficients with every sign read's P_eff declared
    (`tests.coverage_replica.declared`) as without, and its lr renders at its interval's safe end along width."""
    traced, _, rules = derived(model)
    declared_rules = parameterize(declared(model), ADAM)
    for name in _open(model):
        for field in ("lr", "count_laws", "decay_slope", "eps", "weight_decay"):
            assert getattr(declared_rules[name], field) == getattr(rules[name], field), (name, field)
        found = render(rules[name], "lr", {**dict.fromkeys(traced.bases, 1), "width": 2}, f"{name}.lr")
        assert found.stated == (SAFE_END,) and found.value == found.low != found.high, found
