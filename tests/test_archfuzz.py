"""The architecture fuzzer's referee, signatures, buckets, shrinker and rewrite comparison; its fixed-seed subset
(slow)."""
import json
import random
from dataclasses import dataclass, replace
from fractions import Fraction
from types import SimpleNamespace

import pytest

from experiments.archfuzz import gate, metamorphic, null, report, run, shrink, synth
from tensor_engine import Mono, parameterize, trace
from tensor_engine.errors import FrontendError
from tensor_engine.validate import Check

KNOWN = json.loads(shrink.KNOWN.read_text())
# the fixed-seed subset: quick modules of the calibration run, of every outcome kind
SUBSET = (2, 4, 6, 8, 13, 24, 27, 29, 40, 55, 101, 108, 153, 202)


def _checks(error: float, se: float = 0.01, seeds: int = gate.CONFIRM, name: str = "h") -> dict:
    return {("width", "forward", name): Check("forward", name, 0.0, error, se, seeds),
            ("width", "forward", "quiet"): Check("forward", "quiet", -1.0, -1.0, se, seeds)}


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
    pilot = _checks(0.5, seeds=gate.PILOT) | {("width", "grad", f"g{i}"): Check("grad", f"g{i}", 0.0, 0.0, 0.01, 4)
                                              for i in range(500)}
    error = 0.25 + 2.5 * 0.01       # beyond the band by 2.5 se: fails at 0.05, not at 0.05 / 502
    look = lambda: pilot | _checks(error)      # noqa: E731
    assert gate.judge(pilot, look, look, 0.25).kind == "miss"


def test_an_undetermined_check_is_counted_and_never_judged():
    pilot = _checks(0.0, seeds=gate.PILOT)
    pilot["width", "delta", "u"] = Check("delta", "u", float("nan"), 0.3, 0.01, gate.PILOT, undetermined="crossover")
    verdict = gate.judge(pilot, _never, _never, 0.25)
    assert (verdict.kind, verdict.checks, verdict.ungated) == ("pass", 2, 1)


def test_the_run_excess_is_the_least_band_without_a_miss():
    looks = _checks(0.5, seeds=gate.PILOT), _checks(0.4), _checks(0.5)
    excess = gate.run_excess(*looks)
    assert gate.judge(looks[0], lambda: looks[1], lambda: looks[2], excess).kind != "miss"
    assert gate.judge(looks[0], lambda: looks[1], lambda: looks[2], excess - gate.BAND_STEP).kind == "miss"
    assert 0.3 < excess < 0.4       # the confirmation's 0.4 less its margin


def test_a_suspect_a_later_look_does_not_gate_is_not_judged():
    """Absent from the confirmation or the scale-up, or undetermined there: underpowered, never a crash or a miss."""
    pilot = _checks(0.5, seeds=gate.PILOT)
    quiet = {k: c for k, c in _checks(0.5).items() if k[2] == "quiet"}
    ungated = _checks(0.5) | {("width", "forward", "h"): Check("forward", "h", float("nan"), 0.5, 0.01, gate.CONFIRM,
                                                                 undetermined="crossover")}
    assert gate.judge(pilot, lambda: quiet, _never, 0.25).kind == "underpowered"
    assert gate.judge(pilot, lambda: _checks(0.5), lambda: quiet, 0.25).kind == "underpowered"
    assert gate.judge(pilot, lambda: _checks(0.5), lambda: ungated, 0.25).kind == "underpowered"


def test_a_slope_that_is_not_a_number_at_both_sizes_is_a_miss_with_no_finite_excess():
    nan = float("nan")
    looks = [_checks(nan, seeds=seeds) for seeds in (gate.PILOT, gate.CONFIRM, gate.CONFIRM)]
    assert gate.judge(looks[0], lambda: looks[1], lambda: looks[2], 0.25).kind == "miss"
    assert gate.run_excess(*looks) == float("inf")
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


def test_after_a_timeout_the_remaining_optimizers_are_listed_skipped(monkeypatch):
    calls = []

    def outcome(case, traced, name, **options):
        calls.append(name)
        return {"kind": "timeout", "stage": "derive", "signature": "timeout:derive"} if name == "muon" else {
            "kind": "pass", "stage": "gate"}
    monkeypatch.setattr(run, "model", lambda spec: ({"kind": "ok"}, (None, None)))
    monkeypatch.setattr(run, "optimizer_outcome", outcome)
    record = run.trial(0, optimizers=("adam", "muon", "sgd"))
    assert calls == ["adam", "muon"]
    assert [o["kind"] for o in record["optimizers"].values()] == ["pass", "timeout", "timeout"]
    assert record["optimizers"]["sgd"]["detail"].startswith("skipped")


def test_a_time_limit_interrupts_and_restores_the_alarm():
    import signal
    import time
    with pytest.raises(run.Timeout):
        with run.time_limit(1):
            time.sleep(5)
    assert signal.alarm(0) == 0 and signal.getsignal(signal.SIGALRM) is signal.SIG_DFL


def test_the_band_is_the_calibration_halfs_quantile_and_the_held_out_half_counts_its_excesses():
    rows = [{"half": "calibration", "excess": e} for e in (0.01, 0.02, 0.31)]
    rows += [{"half": "held_out", "excess": e} for e in (0.05, 0.4, 0.2)] + [{"half": "held_out", "refusal": "x"}]
    found = null.calibrate(rows)
    assert (found["band"], found["false_positives"], found["held_out_runs"]) == (0.31, 1, 3)
    floor = null.calibrate([{"half": "calibration", "excess": 0.01}, {"half": "held_out", "excess": 0.2}])
    assert (floor["band"], floor["false_positives"]) == (null.SMALL_SIZES, 0)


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


def test_a_timeout_of_one_writing_is_a_timeout_and_the_originals_ends_the_modules_rewrites(monkeypatch):
    slow = {"kind": "timeout", "stage": "derive", "signature": "timeout:derive"}
    assert metamorphic._one_sided("derive", {"kind": "ok"}, slow, "r") == slow
    monkeypatch.setattr(metamorphic, "writing", lambda spec, optimizers: ({"kind": "ok"}, (None, None),
                                                                         {"adam": {"kind": "ok", "rules": {}},
                                                                          "muon": slow}))
    seed = next(s for s in range(50) if list(synth.rewrites(synth.sample(s))))
    (record,) = metamorphic.trial(seed, optimizers=("adam", "muon"))
    assert record["optimizers"] == {"adam": slow, "muon": slow} and json.dumps(record)


def test_a_generator_error_is_a_crash_record_not_an_aborted_run(monkeypatch):
    def broken(spec):
        raise KeyError("site")
    monkeypatch.setattr(synth, "rewrites", broken)
    (record,) = metamorphic.trial(0)
    assert record["model"]["kind"] == "crash" and record["optimizers"] == {}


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


def _failures(record: dict) -> set[str]:
    return {o["signature"] for o in (record["model"], *record["optimizers"].values()) if o["kind"] in shrink.LISTED}


@pytest.mark.parametrize("seed", SUBSET)
def test_the_fixed_seed_subset_fails_only_in_known_buckets(seed):
    """A miss, crash or rewrite mismatch outside `known.json` is a new engine bug (or a regression): file it as a
    finding, then list it."""
    known = {entry["signature"] for entry in KNOWN}
    assert _failures(run.trial(seed)) <= known
    for record in metamorphic.trial(seed, optimizers=("adam", "sgd")):
        assert _failures(record) <= known


@pytest.mark.parametrize("entry", [e for e in KNOWN if e.get("shrunk") and e["reproduces"]], ids=lambda e: e["signature"][:80])
def test_each_shrunk_known_bucket_still_reproduces_on_its_minimal_module(entry):
    """The list only shrinks: a repro that stopped failing is fixed, and its entry is deleted."""
    found = shrink.outcomes(synth.from_json(entry["spec"]), entry["optimizer"], entry.get("rewrite"))
    assert entry["signature"] in {o.get("signature") for o in found}, found


def _half_power_off(rules):
    rules["fc2.weight"] = replace(rules["fc2.weight"],
                                  init_std=rules["fc2.weight"].init_std + Mono.of(width=Fraction(1, 2)))
    return rules


def test_the_referee_fires_on_a_planted_control_and_not_on_the_null():
    """Its detector can fire: the zoo MLP passes under Adam, and misses with a hidden weight's init half a power off."""
    case = null.CASES["mlp"]
    traced = trace(case.build, case.example, None, case.layouts, axes=case.axes)
    assert run.optimizer_outcome(case, traced, "adam")["kind"] == "pass"
    planted = run.optimizer_outcome(case, traced, "adam", edit=_half_power_off)
    assert planted["kind"] == "miss" and planted["signature"] == "miss:forward:bias:width:+0.5", planted


def test_a_later_optimizer_reuses_the_looks_its_init_time_suspects_already_have(monkeypatch):
    """The same init-time suspects on the same seeds are one measurement: measured once, judged per optimizer; a
    suspect update is measured again."""
    calls = []

    def measure(*args, seeds, first_seed, scale=1):
        calls.append((seeds, scale))
        return _checks(0.5, seeds=seeds)
    monkeypatch.setattr(gate, "measure", measure)
    looks = []
    verdicts = [gate.referee(None, None, None, None, None, earlier=looks) for _ in range(2)]
    assert [v.kind for v in verdicts] == ["miss", "miss"]
    assert calls == [(gate.PILOT, 1), (gate.CONFIRM, 1), (gate.CONFIRM, gate.SCALE_UP), (gate.PILOT, 1)]

    def stepped(*args, seeds, first_seed, scale=1):
        calls.append((seeds, scale))
        return {("width", "delta", "h"): Check("delta", "h", 0.0, 0.5, 0.01, seeds)}
    monkeypatch.setattr(gate, "measure", stepped)
    gate.referee(None, None, None, None, None, earlier=looks)
    assert len(calls) == 4 + 3


def _identity(spec):
    """The rewrite that changes nothing: the same spec, every parameter its own counterpart."""
    def transfer(original, rewritten):
        rewritten.load_state_dict(original.state_dict())
        return {name: (name,) for name, _ in original.named_parameters()}
    return SimpleNamespace(name="identity", spec=spec, transfer=transfer)


@pytest.fixture(scope="module")
def traced_spec():
    """The first sampled spec that traces and renders rules under Adam, with that writing."""
    for seed in range(100):
        spec = synth.sample(seed)
        original = metamorphic.writing(spec, ("adam",))
        if original[1] is not None and all("rules" in rules for rules in original[2].values()):
            return spec, original
    raise AssertionError("no sampled spec traces")


def test_a_module_compared_with_itself_has_equal_rules(traced_spec):
    record = metamorphic.compare(traced_spec[1], _identity(traced_spec[0]))
    assert record["model"] == {"kind": "ok"}
    assert {o["kind"] for o in record["optimizers"].values()} == {"pass"}


@pytest.mark.parametrize("field", ["eps", "lr", "init_std"])
def test_a_planted_rule_difference_fires_the_rewrite_comparison(traced_spec, field):
    """Its detector can fire: one coefficient of one rewritten parameter moved by half a power is a mismatch naming
    that coefficient."""
    def plant(rules):
        name = next(n for n in sorted(rules) if isinstance(getattr(rules[n], field), Mono))
        rules[name] = replace(rules[name], **{field: getattr(rules[name], field) + Mono.of(width=Fraction(1, 2))})
        return rules
    record = metamorphic.compare(traced_spec[1], _identity(traced_spec[0]), plant=plant)
    outcome = record["optimizers"]["adam"]
    assert outcome["kind"] == "mismatch" and outcome["signature"] == "mismatch:identity"
    assert len(outcome["findings"]) == 1 and outcome["findings"][0].startswith(field + " ")


def test_a_rewrite_that_changes_the_function_is_the_generators_bug_not_a_finding(traced_spec):
    """Parameters left untransferred: the two builds differ, and the record says so before any rule is compared."""
    broken = _identity(traced_spec[0])
    broken.transfer = lambda original, rewritten: {name: (name,) for name, _ in original.named_parameters()}
    record = metamorphic.compare(traced_spec[1], broken)
    assert record["model"]["signature"] == "not_equivalent:identity" and record["optimizers"] == {}


def test_one_rule_split_over_parts_that_disagree_is_a_split_and_matching_none_a_mismatch():
    rule = lambda eps: SimpleNamespace(**dict.fromkeys(metamorphic.COEFFICIENTS, 1) | {"eps": eps})   # noqa: E731
    mapping = {"qkv": ("q", "k", "v")}
    parts = {"q": rule(2), "k": rule(2), "v": rule(3)}
    assert metamorphic.differences({"qkv": rule(2)}, parts, mapping) == ([], ["eps qkv: 2 != q 2, k 2, v 3"])
    assert metamorphic.differences({"qkv": rule(5)}, parts, mapping) == (["eps qkv: 5 != q 2, k 2, v 3"], [])
    assert metamorphic.differences({"qkv": rule(2)}, {name: rule(2) for name in "qkv"}, mapping) == ([], [])


def test_a_failure_of_one_writing_alone_is_an_asymmetry():
    refused = {"kind": "refusal", "signature": "refusal:trace:x", "detail": "x"}
    assert metamorphic._one_sided("trace", refused, refused, "r") == refused
    outcome = metamorphic._one_sided("trace", {"kind": "ok"}, refused, "r")
    assert (outcome["kind"], outcome["signature"]) == ("asymmetry", "asymmetry:r:rewritten:refusal:trace:x")


def test_the_stored_band_is_the_one_the_null_calibrates_and_no_held_out_run_fires():
    found = null.calibrate(null.null_runs())
    assert (found["band"], found["false_positives"]) == (gate.BAND, 0), found
