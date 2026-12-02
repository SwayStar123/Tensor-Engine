"""The architecture fuzzer's referee, signatures, buckets, shrinker and rewrite comparison; its fixed-seed subset
(slow)."""
import os
import random
import time
from dataclasses import dataclass, replace
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch
from scipy import stats

from experiments.archfuzz import fixtures, gate, metamorphic, null, report, run, shrink, synth
from tensor_engine import Mono, parameterize, trace
from tensor_engine.errors import FrontendError
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import Check, Finding, zero_seed

# quick modules of the calibration run that pass under every judged optimizer and whose rewrites all agree
SUBSET = (6, 13, 29, 76, 80, 112, 144, 146, 173, 182, 195, 210)
def _checks(error: float, se: float = 0.01, seeds: int = gate.CONFIRM, name: str = "h") -> gate.Look:
    return gate.Look({("width", "forward", name): Check("forward", name, 0.0, error, se, seeds),
                      ("width", "forward", "quiet"): Check("forward", "quiet", -1.0, -1.0, se, seeds)})


def _never():
    raise AssertionError("measured without a suspect")


def test_a_run_without_a_suspect_passes_on_its_pilot_alone():
    verdict = gate.judge(_checks(0.1, seeds=gate.PILOT), _never, _never, 0.25)
    assert verdict.kind == "pass" and verdict.findings == () and verdict.checks == 2


def _zero(seeds: int, failed: str | None = "exactly zero", everywhere: bool = True) -> gate.Look:
    look = _checks(0.1, seeds=seeds)
    look["width", "delta", "z"] = Finding("delta", "z", "RMS [0.0, 0.0]", failed, everywhere)
    return look


def _held_slope(error: float, seeds: int = gate.CONFIRM) -> gate.Look:
    """A look whose zero suspect's row measures a slope of ``error`` (z's engine exponent 0)."""
    look = _checks(0.1, seeds=seeds)
    look["width", "delta", "z"] = Check("delta", "z", 0.0, error, 0.01, seeds)
    return look


def test_an_unexpected_zero_row_is_judged_by_its_held_out_row():
    """Zero again at the held-out seeds: a miss, no scale-up read. Zero at some ratios only: a failed deterministic check,
    a miss (as `measure`'s `DeterministicMiss`), not a pass. A slope: judged as any suspect (a miss failing at both
    windows, a pass within the band). Unmeasured: not judged."""
    verdict = gate.judge(_zero(gate.PILOT), lambda: _zero(gate.CONFIRM), _never, 0.25)
    assert verdict.kind == "miss" and [f.key for f in verdict.of("miss")] == [("width", "delta", "z")]
    assert (verdict.checks, verdict.ungated) == (2, 1)
    partly = _zero(gate.CONFIRM, "zero at ratios [2] only", everywhere=False)
    assert gate.judge(_zero(gate.PILOT), lambda: partly, _never, 0.25).kind == "miss"
    missed = gate.judge(_zero(gate.PILOT), lambda: _held_slope(-0.6), lambda: _held_slope(-0.6), 0.25)
    assert [(f.key, f.verdict) for f in missed.findings] == [(("width", "delta", "z"), "miss")]
    assert gate.judge(_zero(gate.PILOT), lambda: _held_slope(0.05), _never, 0.25).kind == "pass"
    assert gate.judge(_zero(gate.PILOT), lambda: _checks(0.1), _never, 0.25).kind == "underpowered"
    assert gate.judge(_zero(gate.PILOT, None, everywhere=False), _never, _never, 0.25).kind == "pass"


class _Result(dict):
    unobservable = ()


def test_measure_raises_a_failed_deterministic_check_and_keeps_an_unexpected_zero_row_for_the_judge(monkeypatch):
    """A zero at some ratios only (or a signal at rounding residue) has no slope to confirm: a `DeterministicMiss`. An
    unexpected zero row (zero at every ratio) stays in the look, for `judge` to confirm at held-out seeds."""
    def measured(found):
        monkeypatch.setattr(gate, "module_conformance", lambda *args, **kwargs: _Result(width=[found]))
        return gate.measure(SimpleNamespace(build=None, example=None, ratios={"width": (1, 2)}), None, None, None,
                            None, seeds=1, first_seed=0)
    with pytest.raises(gate.DeterministicMiss):
        measured(Finding("delta", "z", "RMS [0.0, 1.0]", "zero at ratios [1] only", False))
    zero = Finding("delta", "z", "RMS [0.0, 0.0]", "exactly zero", True)
    assert measured(zero) == {("width", "delta", "z"): zero}


def test_a_seed_zero_row_refused_by_validate_is_read_as_a_zero_row():
    """The message `validate` raises, not a copy of it, through `gate._ZERO`."""
    error = zero_seed("delta", "blocks.0.fc", [[0.0, 1e-3], [2e-3, 1e-3]], "width")
    zero = gate._ZERO.match(str(error))
    assert zero is not None and zero.groups() == ("delta", "blocks.0.fc", "width")


def test_a_miss_is_a_suspect_failing_at_both_windows_on_the_same_side():
    pilot = _checks(0.5, seeds=gate.PILOT)
    assert gate.judge(pilot, lambda: _checks(0.5), lambda: _checks(0.5), 0.25).kind == "miss"
    assert gate.judge(pilot, lambda: _checks(0.5), lambda: _checks(0.1), 0.25).kind == "finite_size"
    assert gate.judge(pilot, lambda: _checks(0.5), lambda: _checks(-0.5), 0.25).kind == "finite_size"
    assert gate.judge(pilot, lambda: _checks(0.1), _never, 0.25).kind == "pass"


def test_an_error_shrinking_at_the_doubled_sizes_is_drifting_not_a_miss():
    pilot = _checks(0.9, seeds=gate.PILOT)
    assert gate.judge(pilot, lambda: _checks(0.9), lambda: _checks(0.6), 0.25).kind == "drifting"
    assert gate.judge(pilot, lambda: _checks(0.9, se=0.1), lambda: _checks(0.8, se=0.1), 0.25).kind == "miss"


def test_noise_wider_than_the_band_is_underpowered_not_a_miss():
    pilot = _checks(0.5, seeds=gate.PILOT)
    assert gate.judge(pilot, lambda: _checks(0.3, se=0.2), _never, 0.25).kind == "underpowered"
    assert gate.judge(pilot, lambda: _checks(0.5), lambda: _checks(0.3, se=0.2), 0.25).kind == "underpowered"


def test_the_confirmation_level_splits_over_the_suspects_only():
    """One suspect among many quiet checks is tested at ALPHA, not ALPHA over every check."""
    pilot = _checks(0.5, seeds=gate.PILOT)
    pilot.update({("width", "grad", f"g{i}"): Check("grad", f"g{i}", 0.0, 0.0, 0.01, 4) for i in range(500)})
    error = 0.25 + 2.5 * 0.01       # beyond the band by 2.5 se: fails at 0.05, not at 0.05 / 502
    look = lambda: dict(pilot) | _checks(error)      # noqa: E731
    assert gate.judge(pilot, look, look, 0.25).kind == "miss"


def test_an_undetermined_check_is_counted_and_never_judged():
    pilot = _checks(0.0, seeds=gate.PILOT)
    pilot["width", "delta", "u"] = Check("delta", "u", float("nan"), 0.3, 0.01, gate.PILOT, undetermined="crossover")
    verdict = gate.judge(pilot, _never, _never, 0.25)
    assert (verdict.kind, verdict.checks, verdict.ungated) == ("pass", 2, 1)


def test_a_check_along_an_axis_the_null_does_not_cover_is_never_judged():
    pilot = _checks(0.0, seeds=gate.PILOT)
    pilot["heads", "forward", "h"] = Check("forward", "h", 0.0, 0.9, 0.01, gate.PILOT)
    assert "heads" not in gate.CALIBRATED_AXES
    verdict = gate.judge(pilot, _never, _never, 0.25)
    assert (verdict.kind, verdict.checks, verdict.ungated) == ("pass", 2, 1)


def test_a_check_of_a_quantity_the_null_does_not_cover_is_never_judged():
    pilot = _checks(0.0, seeds=gate.PILOT)
    pilot["width", "damped", "h"] = Check("damped", "h", 0.0, 0.9, 0.01, gate.PILOT)
    assert "damped" not in gate.CALIBRATED_QUANTITIES
    verdict = gate.judge(pilot, _never, _never, 0.25)
    assert (verdict.kind, verdict.checks, verdict.ungated) == ("pass", 2, 1)


def test_deterministic_looks_are_judged_without_dividing_by_their_zero_spread():
    """Standard errors of exactly zero: an equal error at the doubled sizes is a miss, any smaller one drifting."""
    pilot = _checks(0.9, seeds=gate.PILOT)
    assert gate.judge(pilot, lambda: _checks(0.9, se=0.0), lambda: _checks(0.9, se=0.0), 0.25).kind == "miss"
    assert gate.judge(pilot, lambda: _checks(0.9, se=0.0), lambda: _checks(0.8, se=0.0), 0.25).kind == "drifting"


def test_a_suspect_a_later_look_does_not_gate_is_not_judged():
    """Absent from the confirmation or the scale-up, or undetermined there: underpowered, never a crash or a miss."""
    pilot = _checks(0.5, seeds=gate.PILOT)
    quiet = {k: c for k, c in _checks(0.5).items() if k[2] == "quiet"}
    crossed = Check("forward", "h", float("nan"), 0.5, 0.01, gate.CONFIRM, undetermined="crossover")
    ungated = dict(_checks(0.5)) | {("width", "forward", "h"): crossed}
    assert gate.judge(pilot, lambda: quiet, _never, 0.25).kind == "underpowered"
    assert gate.judge(pilot, lambda: _checks(0.5), lambda: quiet, 0.25).kind == "underpowered"
    assert gate.judge(pilot, lambda: _checks(0.5), lambda: ungated, 0.25).kind == "underpowered"


def test_a_slope_that_is_not_a_number_at_both_sizes_is_a_miss_at_any_band():
    nan = float("nan")
    looks = [_checks(nan, seeds=seeds) for seeds in (gate.PILOT, gate.CONFIRM, gate.CONFIRM)]
    assert gate.judge(looks[0], lambda: looks[1], lambda: looks[2], 0.25).kind == "miss"
    assert gate.judge(looks[0], lambda: looks[1], lambda: looks[2], 3.0).kind == "miss"
    assert gate.judge(looks[0], lambda: looks[1], lambda: _checks(0.1), 0.25).kind == "finite_size"


def test_a_refusal_is_bucketed_by_its_message_template_and_a_crash_by_its_engine_frame():
    first = run.error_signature("trace", FrontendError("blocks.0.fc: operation 'foo' is not traced at width 32"))
    second = run.error_signature("trace", FrontendError("stem.1: operation 'bar' is not traced at width 64"))
    assert first == second and first[0] == "refusal"
    with pytest.raises(Exception) as caught:
        parameterize(None, None)
    kind, signature = run.error_signature("rules", caught.value)
    assert kind == "crash" and "parameterization.py" in signature
    assert run.error_signature("trace", KeyError("x")) == ("crash", "crash:trace:KeyError:outside the engine:<name>")


@pytest.mark.parametrize("message, expected", [
    ("delta getitem_1: unexpected zero RMS [0.0, 1e-5] along width", "delta <n>: unexpected zero RMS"),
    ("forward scales did not settle between solves; last state: {'a': 1}", "forward scales did not settle between "
     "solves; last state"),
    ("the derivation's scale at init is the user's", "the derivation's scale at init is the user's"),
    ("", "")])
def test_a_template_stops_at_the_payload_and_blanks_names_and_numbers(message, expected):
    assert run.template(message) == expected


def test_the_root_of_a_miss_is_the_earliest_forward_else_the_gradient_nearest_the_loss():
    graph = SimpleNamespace(tensors={name: SimpleNamespace(producer=SimpleNamespace(kind=kind))
                                     for name, kind in (("a", "linear"), ("b", "act"), ("c", "norm"))})
    derivation, traced = SimpleNamespace(graph=graph), SimpleNamespace(stacks={"blocks": "depth"})

    def finding(axis, quantity, name, error):
        return gate.Finding((axis, quantity, name), "miss", 0.0, error, 0.01)
    grads = [finding("width", "grad", "a", -0.6), finding("width", "grad", "c", -0.4)]
    assert run.signature(traced, derivation, grads) == "miss:grad:norm:width:-0.5"
    forward = [*grads, finding("depth", "forward", "b", 1.1), finding("depth", "forward", "c", 0.3)]
    assert run.signature(traced, derivation, forward, "drifting") == "drifting:forward:act:depth:+1.0"
    zero = gate.Failed(("width", "delta", "b"), "miss", "exactly zero")
    assert run.signature(traced, derivation, [zero]) == "zero_row:delta:act:width"


def _talk(send, pause):
    send(("stage", "trace"))
    send((None, {"kind": "ok"}))
    send(("stage", "derive"))
    time.sleep(pause)
    send(("adam", {"kind": "pass", "stage": "gate"}))


def _quit(send):
    send(("stage", "trace"))
    os._exit(1)


def test_a_child_that_runs_over_its_limit_is_stopped_and_one_that_dies_is_told_apart():
    assert run.supervised(_talk, (0,), 30) == ([("stage", "trace"), (None, {"kind": "ok"}), ("stage", "derive"),
                                                ("adam", {"kind": "pass", "stage": "gate"})], None)
    messages, ended = run.supervised(_talk, (30,), 10)     # the limit covers a loaded VM's child start, not the pause
    assert ended == "timeout" and messages[-1] == ("stage", "derive")
    assert run.supervised(_quit, (), 30) == ([("stage", "trace")], "died")


def test_the_stage_a_child_was_cut_in_is_a_timeout_or_a_crash_and_the_optimizers_after_it_are_skipped():
    messages = [("stage", "trace"), (None, {"kind": "ok"}), ("stage", "derive"), ("adam", {"kind": "pass"}),
                ("stage", "derive"), ("stage", "measure")]
    cut = run.assembled(messages, "timeout", ("adam", "muon", "sgd"))["optimizers"]
    assert [o["kind"] for o in cut.values()] == ["pass", "timeout", "skipped"]
    assert cut["muon"]["signature"] == "timeout:measure"
    died = run.assembled(messages[:1], "died", ("adam",))
    assert died["model"]["signature"] == "crash:trace:the process died" and died["optimizers"] == {}
    whole = run.assembled(messages[:4], None, ("adam",))
    assert whole == {"model": {"kind": "ok"}, "optimizers": {"adam": {"kind": "pass"}}}


def test_a_run_under_an_optimizer_the_null_does_not_cover_is_reported_uncalibrated(monkeypatch):
    """The same run, its optimizer outside the null: labelled uncalibrated, carrying the verdict it gets when covered."""
    case = null.FAMILIES["mlp"][0](16, 8, 4)
    traced = trace(case.build, case.example, None, case.layouts, axes=case.axes)
    monkeypatch.setattr(gate, "CALIBRATED_OPTIMIZERS", ("adam",))
    covered = run.optimizer_outcome(case, traced, "adam")
    monkeypatch.setattr(gate, "CALIBRATED_OPTIMIZERS", ("muon",))
    outcome = run.optimizer_outcome(case, traced, "adam")
    assert (outcome["kind"], outcome["verdict"]) == ("uncalibrated", covered["kind"])


def _row(family: str, half: str, miss_at=(), refused_at=()) -> dict:
    """A null row: Adam misses at ``miss_at``, every optimizer is refused at ``refused_at``, SOAP always."""
    def kind(name, band):
        if band in refused_at or name == "soap":
            return "refusal:measure:x"
        return "miss" if band in miss_at and name == "adam" else "pass"
    return {"family": family, "half": half,
            "kinds": {name: {str(band): kind(name, band) for band in null.CANDIDATES} for name in gate.OPTIMIZERS}}


def _rows(half: str, count: int = 12, **options) -> list[dict]:
    """``count`` rows per family, the first of each with ``options``."""
    return [_row(family, half, **(options if i == 0 else {})) for family in null.FAMILIES for i in range(count)]


def test_the_band_is_the_least_candidate_from_which_the_selection_strata_stay_within_alpha():
    """Weighted by family, and with no monotone threshold: a unit firing only at a larger band rules out the smaller."""
    low, mid = null.CANDIDATES[0], null.CANDIDATES[2]
    holdout = _rows("holdout")
    assert null.select(_rows("selection") + holdout)["band"] == low
    # 1 of 12 in each family at the least band: a weighted rate of 1/12
    assert null.select(_rows("selection", miss_at=(low,)) + holdout)["band"] == null.CANDIDATES[1]
    found = null.select(_rows("selection", miss_at=(mid,)) + holdout)
    assert found["band"] == null.CANDIDATES[3]
    assert found["selection_weighted_rate_by_band"][str(mid)] == pytest.approx(1 / 12)
    # the same fire in one family alone weighs its share: 1/4 of 1/12 stays within alpha
    one = [r for r in _rows("selection") if r["family"] != "cnn"] + [_row("cnn", "selection", miss_at=(low,))]
    one += [_row("cnn", "selection") for _ in range(11)]
    assert null.select(one + holdout)["band"] == low
    with pytest.raises(ValueError, match="no eligible selection unit"):
        null.select(_rows("selection", count=1, refused_at=null.CANDIDATES) + holdout)


def test_a_refusal_at_one_candidate_band_leaves_the_outcomes_at_the_others():
    """A miss at the least band stays a miss though a larger band's replay ends in a refusal; there the unit is
    ineligible, not passing."""
    low, mid = null.CANDIDATES[0], null.CANDIDATES[2]
    row = _row("mlp", "holdout", miss_at=(low,), refused_at=(mid,))
    assert null.fires(row, low) and not null.fires(row, mid)
    assert null.judged(row, low) == list(gate.CALIBRATED_OPTIMIZERS) and null.judged(row, mid) == []
    found = null.select(_rows("selection") + [row, *_rows("holdout")[1:]])
    assert found["band"] == low and found["holdout"]["mlp"][:2] == [1, 12]


def test_a_null_unit_keeps_each_bands_outcome_and_measures_a_raising_look_once(monkeypatch):
    """`null.unit` itself: a zero row at one candidate leaves the miss at another, and a look that raised is not
    measured again at the next band."""
    low, mid = null.CANDIDATES[0], null.CANDIDATES[2]
    task = next(u for u in null.units() if u[1] == "mlp")

    def referee(case, traced, derivation, rules, optimizer, *, band, **rest):
        if band == mid:
            raise gate.ZeroRow("delta", "h", "width")
        return SimpleNamespace(kind="miss" if band == low else "pass")
    monkeypatch.setattr(gate, "referee", referee)
    row = null.unit(task)
    adam = row["kinds"]["adam"]
    assert adam[str(low)] == "miss" and adam[str(mid)].startswith("zero_row:")
    assert {adam[str(b)] for b in null.CANDIDATES[3:]} == {"pass"}
    assert null.fires(row, low) and null.judged(row, mid) == []
    monkeypatch.undo()
    calls = []

    def measure(case, traced, derivation, rules, optimizer, **window):
        calls.append(optimizer.name)
        raise gate.ZeroRow("delta", "h", "width")
    monkeypatch.setattr(gate, "measure", measure)
    row = null.unit(task)
    assert sorted(calls) == sorted(gate.OPTIMIZERS)       # the pilot of each optimizer, once for all six bands
    assert all(kind.startswith("zero_row:") for kinds in row["kinds"].values() for kind in kinds.values())


def test_the_holdout_is_bounded_per_family_and_weighted_over_the_population():
    """Fires in one family alone cannot hide in a pooled count: each stratum has its own exact bound."""
    low = null.CANDIDATES[0]
    quiet = null.select(_rows("selection") + _rows("holdout"))
    each = 1 - (0.05 / 3) ** (1 / 12)       # zero fires in 12 units at level 0.05 / 3
    assert quiet["holdout"] == {family: [0, 12, pytest.approx(each)] for family in null.FAMILIES}
    assert quiet["holdout_weighted_upper_95"] == pytest.approx(each)
    cnn = [_row("cnn", "holdout", miss_at=(low,)) for _ in range(3)] + [_row("cnn", "holdout") for _ in range(9)]
    found = null.select(_rows("selection") + [r for r in _rows("holdout") if r["family"] != "cnn"] + cnn)
    exact = stats.beta.ppf(1 - 0.05 / 3, 3 + 1, 12 - 3)       # 3 fires in 12: far above the quiet strata's bound
    assert found["holdout"]["cnn"] == [3, 12, pytest.approx(exact)] and exact > 0.59
    assert found["holdout_weighted_upper_95"] == pytest.approx(0.75 * each + 0.25 * found["holdout"]["cnn"][2])
    unjudged = null.select(_rows("selection") + _rows("holdout", refused_at=null.CANDIDATES))
    assert unjudged["ineligible_units"] == {"selection": 0, "holdout": 3}
    assert unjudged["judged_runs_by_optimizer"]["soap"] == 0


def test_the_null_design_draws_each_familys_strata_without_replacement():
    drawn = null.units()
    assert null.units() == drawn and [index for index, *_ in drawn] == list(range(len(drawn)))
    assert len({(family, tuple(config.items())) for _, family, config, _ in drawn}) == len(drawn)
    for family, (_, _, counts, _) in null.FAMILIES.items():
        halves = [half for _, name, _, half in drawn if name == family]
        assert (halves.count("selection"), halves.count("holdout")) == counts
    assert sum(weight for _, weight, _, _ in null.FAMILIES.values()) == 1


@pytest.mark.parametrize("task", [next(u for u in null.units() if u[1] == family and u[3] == half)
                                  for family in null.FAMILIES for half in null.HALVES],
                         ids=lambda task: f"{task[1]}-{task[3]}")
def test_a_null_unit_of_each_stratum_does_not_fire_at_the_stored_band(task):
    """A slice of the calibration, rerun: the deployed procedure at `gate.BAND` on architectures of the null."""
    row = null.unit(task)
    assert not null.fires(row, gate.BAND), row
    assert null.judged(row, gate.BAND) == list(gate.CALIBRATED_OPTIMIZERS)


def test_power_counts_judged_controls_only():
    rows = [{"field": "lr", "shift": "1/2", "kind": kind} for kind in ("miss", "pass", "refusal", "crash")]
    cell = null.power(rows)["lr +-1/2"]
    assert (cell["fired"], cell["n"], cell["unjudged"]) == (1, 2, 2)
    assert null.power(rows)["init_std +-1"]["n"] == 0


@dataclass(frozen=True)
class _Rule:
    lr: Mono | None
    init_std: Mono | None


@pytest.mark.parametrize("draw", range(12))
def test_a_planted_control_moves_one_exponent_of_one_stepped_rule(draw):
    """Over the draws every field and shift is planted; a rule without an lr (frozen) is never the one moved."""
    rules = {"w": _Rule(Mono.of(width=-1), Mono.of(width=Fraction(-1, 2))), "frozen": _Rule(None, Mono.of(width=-1))}
    what, edit = null.plant(rules, ("width",), random.Random(draw))
    edited = edit(dict(rules))
    other = next(f for f in null.FIELDS if f != what["field"])
    assert what["param"] == "w" and edited["frozen"] is rules["frozen"]
    assert getattr(edited["w"], other) == getattr(rules["w"], other)
    assert getattr(edited["w"], what["field"]) == getattr(rules["w"], what["field"]) + Mono.of(
        width=Fraction(what["shift"]))


def test_the_draws_plant_every_field_and_shift():
    rules = {"w": _Rule(Mono.of(width=-1), Mono.of(width=Fraction(-1, 2)))}
    planted = {(what["field"], what["shift"])
               for what, _ in (null.plant(rules, ("width",), random.Random(draw)) for draw in range(100))}
    assert planted == {(field, str(shift)) for field in null.FIELDS for shift in null.SHIFTS}


def test_buckets_group_modules_by_signature_and_count_each_optimizer():
    miss = {"kind": "miss", "signature": "miss:forward:norm:width:+0.5"}
    records = [{"seed": 0, "constructs": ["norm:group"], "model": {"kind": "ok"},
                "optimizers": {"adam": miss, "sgd": miss}},
               {"seed": 1, "constructs": ["norm:group"], "model": {"kind": "ok"},
                "optimizers": {"adam": miss, "sgd": {"kind": "pass"}}},
               {"seed": 2, "constructs": ["attn"], "model": {"kind": "refusal", "signature": "refusal:trace:x"},
                "optimizers": {}}]
    buckets = report.buckets(records)
    assert list(buckets) == [miss["signature"], "refusal:trace:x"]
    assert buckets[miss["signature"]]["seeds"] == [0, 1]
    assert dict(buckets[miss["signature"]]["optimizers"]) == {"adam": 2, "sgd": 1}
    assert [report.module_class(r) for r in records] == ["miss", "miss", "refusal"]
    assert "| norm:group | 2 | 0 (0%" in report.construct_table(records)
    assert "| adam | 2 | 0 | 2 |" in report.optimizer_table(records)


def test_coverage_counts_each_stage_and_names_why_a_run_was_not_judged():
    ok = {"kind": "ok"}
    refused = {"kind": "refusal", "stage": "trace", "signature": "refusal:trace:FrontendError:graph check x"}
    runs = {"adam": {"kind": "pass", "stage": "gate", "checks": 6, "ungated": 1, "unobservable": 3},
            "soap": {"kind": "refusal", "stage": "measure",
                     "signature": "refusal:measure:UnsupportedMeasurementError:<n>: use-count: x"},
            "sgd": {"kind": "zero_row", "stage": "measure", "signature": "zero_row:delta:linear:width:mean"},
            "muon": {"kind": "refusal", "stage": "derive", "signature": "refusal:derive:CertificateValidationError:x"},
            "lion": {"kind": "skipped", "stage": "derive"}}
    records = [{"seed": 0, "constructs": [], "model": ok, "optimizers": runs},
               {"seed": 1, "constructs": [], "model": refused, "optimizers": {}}]
    table = report.coverage(records)
    assert "| adam | 2 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |" in table and "| muon | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |" in table
    assert "| soap | 2 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |" in table and "| lion | 2 | 1 | 0 | 0 | 0 | 0 | 1 | 0 |" in table
    why = report.causes(records)
    records[1]["optimizers"] = {"adam": {"kind": "crash", "stage": "synth", "signature": "not_equivalent:r"}}
    assert "| other | 0 | 1 |" in report.causes(records)
    for line in ("| frontend graph check fails | 1 | 0 |", "| solver certificate fails | 0 | 1 |",
                 "| use counts unsupported | 0 | 1 |", "| exactly zero row | 0 | 1 |"):
        assert line in why
    assert "1 measured runs: a median 30%" in report.unobserved(records)


def _still_fails_without(spec, key, fails) -> bool:
    try:
        return fails(synth.restricted(spec, set(synth.removable(spec)) - {key}))
    except synth.SpecError:     # that part cannot be dropped: the shrinker counts it as needed
        return False


def test_shrink_keeps_only_what_the_failure_needs():
    """A failure that needs one construct shrinks to a spec that still has it and nothing removable left to drop."""
    spec = next(s for s in map(synth.sample, range(100)) if len(synth.removable(s)) >= 4)
    tag = sorted(synth.constructs(synth.restricted(spec, set(synth.removable(spec)[:1]))))[0]
    fails = lambda candidate: tag in synth.constructs(candidate)      # noqa: E731
    small = shrink.shrink(spec, fails)
    assert fails(small) and len(synth.removable(small)) < len(synth.removable(spec))
    assert not any(_still_fails_without(small, key, fails) for key in synth.removable(small))


# seed 76's norm gain gradient reads +0.25 +- 0.093 along depth at CONFIRM seeds, on its band: the gate has no look the
# power rule sizes, so it stays inconclusive (findings 2026-11-29, todo: a powered confirmation look)
INCONCLUSIVE = pytest.mark.xfail(strict=True, raises=AssertionError, reason="the gate's fixed looks leave seed 76's "
                                 "calibrated depth row inconclusive (findings 2026-11-29)")


@pytest.mark.parametrize("seed", [pytest.param(seed, marks=INCONCLUSIVE) if seed == 76 else seed for seed in SUBSET])
def test_the_fixed_seed_subset_passes(seed):
    """These modules passed under every judged optimizer, and their rewrites agreed: a miss, crash or mismatch here
    is a regression or a new finding."""
    found = run.trial(seed)
    kinds = {name: found["optimizers"][name]["kind"] for name in gate.CALIBRATED_OPTIMIZERS}
    assert found["model"]["kind"] == "ok" and set(kinds.values()) == {"pass"}, kinds
    for record in metamorphic.trial(seed, optimizers=("adam", "sgd")):
        assert report.module_class(record) in ("pass", "refusal"), record


@pytest.mark.parametrize("fixture", fixtures.FIXTURES, ids=lambda f: f.name)
def test_a_fixture_builds_and_runs_and_its_rewrite_class_exists(fixture):
    """The fix leads' repros build and run; their outcomes are theirs to pin, with their fixes."""
    spec = synth.from_json(fixture.spec)
    case = synth.case(spec)
    model = case.build(**{axis: low for axis, (low, _) in case.axes.items()})
    assert torch.isfinite(model(*case.example(model))).all()
    assert fixture.rewrite is None or fixture.rewrite in {r.name for r in synth.rewrites(spec)}


def _half_power_off(rules):
    rules["fc2.weight"] = replace(rules["fc2.weight"],
                                  init_std=rules["fc2.weight"].init_std + Mono.of(width=Fraction(1, 2)))
    return rules


def test_the_referee_fires_on_planted_controls_and_not_on_the_null(monkeypatch):
    """Its detectors can fire: a zoo MLP passes under Adam, and misses with a hidden weight's init half a power off,
    or with an optimizer step that moves nothing (its updates' zero displacement, a deterministic finding)."""
    case = null.FAMILIES["mlp"][0](16, 32, 10)
    traced = trace(case.build, case.example, None, case.layouts, axes=case.axes)
    assert run.optimizer_outcome(case, traced, "adam")["kind"] == "pass"
    planted = run.optimizer_outcome(case, traced, "adam", edit=_half_power_off)
    assert planted["kind"] == "miss" and planted["signature"] == "miss:forward:linear:width:+0.5", planted
    real = EngineOptimizer.step

    def still(self):        # the step runs (its eps statistics recorded) at lr 0: nothing moves
        for group in self.param_groups:
            group["lr"] = 0.0
        return real(self)
    monkeypatch.setattr(EngineOptimizer, "step", still)
    still = run.optimizer_outcome(case, traced, "adam")
    assert still["kind"] == "miss" and still["signature"] == "miss:update:bias:width:deterministic", still


def test_each_optimizer_measures_its_own_looks_though_its_pilot_slopes_equal_anothers(monkeypatch):
    """A module's optimizers in the fuzzer's order (`run.stages`): equal init-time pilot slopes are no evidence of one
    measurement (each look runs its optimizer's step and deterministic checks), so every optimizer's suspect is
    confirmed on its own measurement."""
    calls = []

    def conformance(build, example, traced, derivation, rules, optimizer, *, seeds, **rest):
        calls.append((optimizer, seeds))
        error = 0.5 if seeds == gate.PILOT else 0.0        # a pilot suspect the confirmation clears
        checks = {"width": [Check("forward", "h", 0.0, error, 0.01, seeds)]}
        return SimpleNamespace(items=checks.items, unobservable=())
    monkeypatch.setattr(gate, "module_conformance", conformance)
    monkeypatch.setattr(run, "model", lambda spec: ({"kind": "ok"}, (SimpleNamespace(build=None, example=None,
                                                                                       ratios={"width": (1, 2)}),
                                                                      SimpleNamespace(graph=None))))
    monkeypatch.setattr(run.synth, "from_json", lambda spec_json: spec_json)
    monkeypatch.setattr(run, "derive_for", lambda graph, optimizer: None)
    monkeypatch.setattr(run, "parameterize", lambda derivation, optimizer: {})
    sent = []
    run.stages(sent.append, "spec", ("adam", "muon"), {})
    assert [(name, outcome["kind"]) for name, outcome in sent if name in ("adam", "muon")] == [("adam", "pass"),
                                                                                             ("muon", "pass")]
    assert calls == [(gate.OPTIMIZERS[name], seeds) for name in ("adam", "muon") for seeds in (gate.PILOT, gate.CONFIRM)]


def test_a_null_unit_records_a_deterministic_miss_as_the_referees_verdict(monkeypatch):
    """A failed deterministic check is the referee's miss (`run.optimizer_outcome`), recorded, not an abort."""
    def measure(case, traced, derivation, rules, optimizer, **window):
        raise gate.DeterministicMiss([("width", "planted finding")])
    monkeypatch.setattr(gate, "measure", measure)
    row = null.unit(next(u for u in null.units() if u[1] == "mlp"))
    assert {kind for kinds in row["kinds"].values() for kind in kinds.values()} == {"miss"}


def test_a_zero_row_is_never_confirmed_on_another_optimizers_looks():
    """Equal zero rows at init on the same seeds: each optimizer measures its own confirmation."""
    calls = []

    def zero_at_init(*args, seeds, first_seed, scale=1):
        calls.append((seeds, scale))
        look = _checks(0.1, seeds=seeds)
        look["width", "forward", "z"] = Finding("forward", "z", "RMS [0.0, 0.0]", "exactly zero", True)
        return look
    verdicts = [gate.referee(None, None, None, None, None, band=0.25, look=zero_at_init) for _ in range(2)]
    assert [v.kind for v in verdicts] == ["miss", "miss"]
    assert calls == [(gate.PILOT, 1), (gate.CONFIRM, 1)] * 2


def _identity(spec):
    """The rewrite that changes nothing: the same spec, every parameter its own counterpart."""
    def transfer(original, rewritten):
        rewritten.load_state_dict(original.state_dict())
        return {name: (name,) for name, _ in original.named_parameters()}
    return SimpleNamespace(name="identity", spec=spec, transfer=transfer)


@pytest.fixture(scope="module")
def written():
    """The first sampled spec that traces and renders rules under Adam: (spec, case, that writing)."""
    for seed in range(100):
        spec = synth.sample(seed)
        case = synth.case(spec)
        original = metamorphic.writing(case, ("adam",))
        if original[1] is not None and all("rules" in rules for rules in original[2].values()):
            return spec, case, original
    raise AssertionError("no sampled spec traces")


def test_a_module_compared_with_itself_has_equal_rules(written):
    spec, case, original = written
    record = metamorphic.compare(case, original, _identity(spec))
    assert record["model"] == {"kind": "ok"}
    assert {o["kind"] for o in record["optimizers"].values()} == {"pass"}


@pytest.mark.parametrize("field", ["eps", "lr", "init_std"])
def test_a_planted_rule_difference_fires_the_rewrite_comparison(written, field):
    """Its detector can fire: one coefficient of one rewritten parameter moved by half a power is a mismatch naming
    that coefficient (the identity's steps commute)."""
    spec, case, original = written

    def plant(rules):
        name = next(n for n in sorted(rules) if isinstance(getattr(rules[n], field), Mono))
        rules[name] = replace(rules[name], **{field: getattr(rules[name], field) + Mono.of(width=Fraction(1, 2))})
        return rules
    outcome = metamorphic.compare(case, original, _identity(spec), plant=plant)["optimizers"]["adam"]
    assert outcome["kind"] == "mismatch" and outcome["signature"] == "mismatch:identity"
    assert len(outcome["findings"]) == 1 and outcome["findings"][0].startswith(field + " ")


def test_a_rewrite_that_leaves_parameters_untransferred_is_the_generators_bug_not_a_finding(written):
    spec, case, original = written
    broken = _identity(spec)
    broken.transfer = lambda original, rewritten: {name: (name,) for name, _ in original.named_parameters()}
    record = metamorphic.compare(case, original, broken)
    assert record["model"]["signature"] == "not_equivalent:identity" and record["optimizers"] == {}
    assert "outputs differ" in record["model"]["detail"]


class _Scaled(torch.nn.Module):
    """y = (scale W) x: the same functions as a Linear, its weight in other units."""

    def __init__(self, width, scale, extra=False):
        super().__init__()
        self.fc, self.scale = torch.nn.Linear(4, width, bias=False), scale
        self.unused = torch.nn.Parameter(torch.zeros(1)) if extra else None

    def forward(self, x):
        return self.scale * self.fc(x)


def _toy(scale, extra=False) -> synth.Case:
    return synth.Case(lambda width: _Scaled(width, scale, extra), lambda model: (torch.randn(3, 4),), {"x": "BF"},
                      {"width": (8, 16)}, {"width": (1, 2, 4)})


def _rescaling(factor):
    def transfer(original, rewritten):
        rewritten.fc.weight.copy_(original.fc.weight * factor)
        return {"fc.weight": ("fc.weight",)}
    return transfer


def test_equivalence_needs_equal_outputs_mapped_gradients_and_every_parameter_at_every_traced_size():
    assert metamorphic.sizes(_toy(1)) == [{"width": 8}, {"width": 16}, {"width": 32}]
    assert metamorphic.established(_toy(1), _toy(1), _rescaling(1))[0] is None
    assert "outputs differ" in metamorphic.established(_toy(1), _toy(1), _rescaling(2))[0]
    # the same function in other units: its gradients (and so its rules) are not the original's carried over
    assert "gradients do not map" in metamorphic.established(_toy(1), _toy(2), _rescaling(0.5))[0]
    assert "unmapped" in metamorphic.established(_toy(1), _toy(1, extra=True), _rescaling(1))[0]


def test_the_rewritten_writing_is_traced_at_the_originals_init_carried_over():
    """One init law for both: the rewritten build's parameters are the transfer of an original build's."""
    carried = metamorphic.transported(_toy(1), _toy(2), _rescaling(0.5))
    torch.manual_seed(0)
    model = carried.build(width=8)
    torch.manual_seed(0)
    assert torch.equal(model.fc.weight, _toy(1).build(width=8).fc.weight * 0.5)


def test_one_rule_against_parts_that_disagree_is_a_split_and_matching_none_a_mismatch_either_way():
    rule = lambda eps: SimpleNamespace(**dict.fromkeys(metamorphic.COEFFICIENTS, 1) | {"eps": eps})   # noqa: E731
    parts = {"q": rule(2), "k": rule(2), "v": rule(3)}
    split, packed = {"qkv": ("q", "k", "v")}, {name: ("qkv",) for name in "qkv"}
    assert metamorphic.differences({"qkv": rule(2)}, parts, split) == ([], ["eps qkv: 2 != q 2, k 2, v 3"])
    assert metamorphic.differences({"qkv": rule(5)}, parts, split) == (["eps qkv: 5 != q 2, k 2, v 3"], [])
    assert metamorphic.differences({"qkv": rule(2)}, {name: rule(2) for name in "qkv"}, split) == ([], [])
    assert metamorphic.differences(parts, {"qkv": rule(2)}, packed) == ([], ["eps qkv: 2 != q 2, k 2, v 3"])
    assert metamorphic.differences(parts, {"qkv": rule(5)}, packed) == (["eps qkv: 5 != q 2, k 2, v 3"], [])


def test_a_failure_of_one_writing_alone_is_an_asymmetry():
    refused = {"kind": "refusal", "signature": "refusal:trace:x", "detail": "x"}
    assert metamorphic._one_sided("trace", refused, refused, "r") == refused
    outcome = metamorphic._one_sided("trace", {"kind": "ok"}, refused, "r")
    assert (outcome["kind"], outcome["signature"]) == ("asymmetry", "asymmetry:r:rewritten:refusal:trace:x")


def test_a_rewrite_whose_comparison_is_cut_is_a_timeout_record(monkeypatch):
    monkeypatch.setattr(run, "supervised", lambda target, args, limit: ([("stage", "original"), ("stage", "a->b")],
                                                                        "timeout"))
    (record,) = metamorphic.of_spec(synth.sample(0), ("adam",))
    assert (record["rewrite"], record["model"]["kind"]) == ("a->b", "timeout")
