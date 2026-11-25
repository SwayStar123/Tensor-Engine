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

from experiments.archfuzz import gate, metamorphic, null, report, run, shrink, synth
from tensor_engine import Mono, parameterize, trace
from tensor_engine.errors import FrontendError
from tensor_engine.validate import Check
from tests.known_misses import listed

# quick modules of the calibration run that pass under every judged optimizer and whose rewrites all agree
SUBSET = (6, 13, 29, 76, 80, 112, 144, 146, 173, 182, 195, 210)
GROUP = "architecture fuzzer"    # its listed misses (tests/known_misses.py), each pinned on a minimal module below


def _piece(kind: str, **options) -> synth.Piece:
    """The plainest piece of its kind, but for ``options``."""
    plainest = synth.OPTIONS[kind][1]
    return synth.Piece(kind, tuple((key, options.get(key, values[0])) for key, values in plainest.items()))


def _norm(kind: str, affine: bool = False, groups: int = 1) -> synth.Piece:
    return synth.Piece("norm", (("kind", kind), ("affine", affine), ("groups", groups)))


def _module(stem: str, *block: synth.Layer, axes=("width",), width=8, mid=None, final_norm=None, pool=None,
            head_bias=False, **stem_options) -> str:
    """A spec's JSON: a stem, the block's layers and a readout, nothing else."""
    options = {"positions": False, "segments": False, "bias": False} | stem_options
    head = synth.Piece("head", (("pool", pool), ("bias", head_bias), ("tied", False)))
    return synth.to_json(synth.Spec(
        stem=synth.Piece("stem", (("kind", stem), *options.items())), pre=(), mid=mid, block=block, post=(),
        final_norm=final_norm, head=head, stacked="depth" in axes, axes=axes, width=width, head_mode="count",
        head_size=2, bias_init="zero"))


def _residual(*pieces: synth.Piece, style: str = "res", norm=None) -> synth.Layer:
    return synth.Layer(style, norm, pieces)


DEEP = ("width", "depth")
# key -> (spec, optimizer, rewrite class): the modules `experiments.archfuzz.shrink` reduced the buckets to
REPROS: dict[str, tuple[str, str | None, str | None]] = {
    "post-norm stack, update along depth": (
        _module("series", _residual(_piece("linear"), style="post", norm=_norm("layer", True, 2)), axes=DEEP, width=16),
        "muon", None),
    "attention scores, update along width": (_module("tokens", _residual(_piece("attn"))), "sgd", None),
    "GLU at a fixed hidden width, update along width": (
        _module("image", _residual(_piece("glu")), axes=("width", "hidden"), mid="pool", bias=True), "muon", None),
    "ReLU MLP on an un-normed residual, forward along width": (
        _module("series", _residual(_piece("mlp", bias=True)), axes=("width", "hidden")), "adam", None),
    "normalised-stream stack": (
        _module("tokens", _residual(_piece("linear"), style="sphere"), axes=DEEP, width=16, pool="last",
                head_bias=True, positions=True), "adam", None),
    "normalised-stream layer before a residual MLP": (
        _module("patches", _residual(_piece("linear"), style="sphere"), _residual(_piece("mlp", zero=True))),
        "adam", None),
    "conv before BatchNorm, zero first step": (
        _module("image", final_norm=_norm("batch2d"), pool="gap"), "sgd", None),
    "zero-init gate before BatchNorm, zero first step": (
        _module("vector", _residual(_piece("gate", zero=True)), final_norm=_norm("batch1d", True)), "adafactor", None),
    "nn.MultiheadAttention in a stack": (
        _module("image", _residual(_piece("attn", form="mha")), axes=DEEP, mid="tokens"), None, None),
    "nn.MultiheadAttention in_proj eps": (
        _module("tokens", _residual(_piece("attn", form="mha"))), "adam", "attn:mha->handwritten"),
    "fused qkv, output projection": (
        _module("tokens", _residual(_piece("attn", fused=True))), "adam", "qkv:fused->separate"),
    "Linear as a kernel-1 Conv1d, graph check cannot run": (
        _module("tokens", _residual(_piece("linear")), width=16), None, "linear->conv1d"),
    "Linear as a kernel-1 Conv1d, graph check output differs": (
        _module("patches", _residual(_piece("linear")), width=16), None, "linear->conv1d"),
    "concat-then-linear as a sum, solver certificate": (
        _module("patches", _residual(_piece("concat")), axes=DEEP, pool="mean", bias=True), "adam",
        "concat+linear->sum"),
}


def _checks(error: float, se: float = 0.01, seeds: int = gate.CONFIRM, name: str = "h") -> gate.Look:
    return gate.Look({("width", "forward", name): Check("forward", name, 0.0, error, se, seeds),
                      ("width", "forward", "quiet"): Check("forward", "quiet", -1.0, -1.0, se, seeds)})


def _never():
    raise AssertionError("measured without a suspect")


def test_a_run_without_a_suspect_passes_on_its_pilot_alone():
    verdict = gate.judge(_checks(0.1, seeds=gate.PILOT), _never, _never, 0.25)
    assert verdict.kind == "pass" and verdict.findings == () and verdict.checks == 2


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
    messages, ended = run.supervised(_talk, (30,), 2)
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


class _ZeroStep(torch.nn.Module):
    """A conv before a BatchNorm, pooled and read out: under SGD its first step measures exactly zero."""

    def __init__(self, width):
        super().__init__()
        self.embed = torch.nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.norm, self.head = torch.nn.BatchNorm2d(width, affine=False), torch.nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.head(self.norm(self.embed(x)).mean((2, 3)))


def test_an_exactly_zero_row_is_told_apart_from_a_slope_and_from_a_crash():
    """`validate` raises a zero row as a plain error; the referee names its quantity, op and axis."""
    case = synth.Case(_ZeroStep, lambda model: (torch.randn(4, 3, 8, 8),), {"x": "BCHW"}, {"width": (8, 16)},
                      {"width": (2, 4, 8)})
    traced = trace(case.build, case.example, None, case.layouts, axes=case.axes)
    outcome = run.optimizer_outcome(case, traced, "sgd")
    assert (outcome["kind"], outcome["signature"]) == ("zero_row", "zero_row:delta:linear:width:mean"), outcome


def test_a_run_under_an_optimizer_the_null_does_not_cover_is_reported_uncalibrated(monkeypatch):
    case = null.FAMILIES["mlp"][0](16, 8, 4)
    traced = trace(case.build, case.example, None, case.layouts, axes=case.axes)
    monkeypatch.setattr(gate, "CALIBRATED_OPTIMIZERS", ("muon",))
    outcome = run.optimizer_outcome(case, traced, "adam")
    assert (outcome["kind"], outcome["verdict"]) == ("uncalibrated", "pass")


def _row(index: int, miss_at=(), refused=False) -> dict:
    kinds = {"refusal": "x"} if refused else {str(b): "miss" if b in miss_at else "pass" for b in null.CANDIDATES}
    return {"unit": index, "family": "mlp", "half": null.HALVES[index % 2],
            "kinds": {"adam": kinds, "soap": {"refusal": "x"}}}


def test_the_band_is_the_least_candidate_from_which_the_selection_half_stays_within_alpha():
    """No monotone threshold: a unit firing only at a larger band rules out every smaller one."""
    low, mid = null.CANDIDATES[0], null.CANDIDATES[2]
    quiet = [_row(i) for i in range(80)]
    assert null.select(quiet)["band"] == low
    twice = [_row(0, (low,)), _row(2, (low,)), _row(4, (low,)), *quiet[5:]]       # 3 of 40 at the least band
    assert null.select(twice)["band"] == null.CANDIDATES[1]
    late = [_row(0, (mid,)), _row(2, (mid,)), _row(4, (mid,)), *quiet[5:]]        # quiet below, firing at a larger band
    found = null.select(late)
    assert found["band"] == null.CANDIDATES[3] and found["selection_fires_by_band"][str(mid)] == 3


def test_the_holdout_is_scored_at_the_frozen_band_over_judged_units_only():
    band = null.CANDIDATES[0]
    rows = [_row(i) for i in range(80)] + [_row(81, (band,)), _row(83, refused=True)]
    found = null.select(rows)
    assert (found["holdout_units"], found["holdout_fires"], found["unjudged_units"]) == (41, 1, 1)
    assert found["judged_runs_by_optimizer"]["adam"] == 81 and found["judged_runs_by_optimizer"]["soap"] == 0
    assert 0.09 < found["holdout_upper_95"] < 0.12       # the binomial bound of 1 fire in 41 units


def test_the_null_draws_distinct_architectures_and_a_longer_draw_extends_a_shorter():
    drawn = null.units(60)
    assert null.units(20) == drawn[:20]
    assert len({(family, tuple(config.items())) for _, family, config in drawn}) == 60
    assert {family for _, family, _ in drawn} == set(null.FAMILIES)


@pytest.mark.parametrize("task", null.units(6))
def test_the_first_null_units_do_not_fire_at_the_stored_band(task):
    """A slice of the calibration, rerun: the deployed procedure at `gate.BAND` on architectures of the null."""
    row = null.unit(task)
    assert not null.fires(row, gate.BAND), row
    assert set(null.judged(row)) >= set(gate.CALIBRATED_OPTIMIZERS)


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


def _outcomes(spec: str, optimizer, rewrite) -> list[dict]:
    return shrink.outcomes(synth.from_json(spec), optimizer, rewrite)


@pytest.mark.parametrize("seed", SUBSET)
def test_the_fixed_seed_subset_passes(seed):
    """These modules passed under every judged optimizer, and their rewrites agreed: a miss, crash or mismatch here
    is a regression (or a new finding: list it in tests/known_misses.py with its repro)."""
    found = run.trial(seed)
    kinds = {name: found["optimizers"][name]["kind"] for name in gate.CALIBRATED_OPTIMIZERS}
    assert found["model"]["kind"] == "ok" and set(kinds.values()) == {"pass"}, kinds
    for record in metamorphic.trial(seed, optimizers=("adam", "sgd")):
        assert report.module_class(record) in ("pass", "refusal"), record


def test_the_listed_misses_are_the_repros():
    assert listed(GROUP).keys() == REPROS.keys()


@pytest.mark.parametrize("key", REPROS)
def test_a_listed_miss_still_reproduces_on_its_minimal_module(key):
    """The list only shrinks: a module whose outcome no longer starts with the pinned signature (a miss's size is not
    pinned; a rewrite's differing coefficients are) is closed, and its entry is deleted."""
    pinned = listed(GROUP)[key]
    signature, findings = pinned if isinstance(pinned, tuple) else (pinned, None)
    held = [o for o in _outcomes(*REPROS[key]) if o.get("signature", "").startswith(signature)]
    assert held, f"closed: remove {key!r} from tests/known_misses.py"
    assert findings is None or tuple(held[0]["findings"]) == findings, held[0]["findings"]


def _half_power_off(rules):
    rules["fc2.weight"] = replace(rules["fc2.weight"],
                                  init_std=rules["fc2.weight"].init_std + Mono.of(width=Fraction(1, 2)))
    return rules


def test_the_referee_fires_on_a_planted_control_and_not_on_the_null():
    """Its detector can fire: a zoo MLP passes under Adam, and misses with a hidden weight's init half a power off."""
    case = null.FAMILIES["mlp"][0](16, 32, 10)
    traced = trace(case.build, case.example, None, case.layouts, axes=case.axes)
    assert run.optimizer_outcome(case, traced, "adam")["kind"] == "pass"
    planted = run.optimizer_outcome(case, traced, "adam", edit=_half_power_off)
    assert planted["kind"] == "miss" and planted["signature"] == "miss:forward:bias:width:+0.5", planted


def test_a_later_optimizer_reuses_the_looks_its_init_time_suspects_already_have():
    """The same init-time suspects on the same seeds are one measurement: measured once, judged per optimizer; a
    suspect update is measured again."""
    calls = []

    def at_init(*args, seeds, first_seed, scale=1):
        calls.append((seeds, scale))
        return _checks(0.5, seeds=seeds)

    def stepped(*args, seeds, first_seed, scale=1):
        calls.append((seeds, scale))
        return gate.Look({("width", "delta", "h"): Check("delta", "h", 0.0, 0.5, 0.01, seeds)})
    looks = []
    verdicts = [gate.referee(None, None, None, None, None, band=0.25, earlier=looks, look=at_init) for _ in range(2)]
    assert [v.kind for v in verdicts] == ["miss", "miss"]
    assert calls == [(gate.PILOT, 1), (gate.CONFIRM, 1), (gate.CONFIRM, gate.SCALE_UP), (gate.PILOT, 1)]
    gate.referee(None, None, None, None, None, band=0.25, earlier=looks, look=stepped)
    assert len(calls) == 4 + 3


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
