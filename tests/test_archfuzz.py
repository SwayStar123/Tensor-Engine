"""The architecture fuzzer's referee, signatures, buckets, shrinker and rewrite comparison; its fixed-seed subset
(slow)."""
import json
import random
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.archfuzz import gate, metamorphic, null, report, run, shrink, synth
from tensor_engine import Mono, parameterize, trace
from tensor_engine.errors import FrontendError
from tensor_engine.validate import Check

KNOWN = json.loads((Path(gate.__file__).parent / "known.json").read_text())
SUBSET = range(12)      # the fixed-seed subset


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


def test_a_refusal_is_bucketed_by_its_message_template_and_a_crash_by_its_engine_frame():
    first = run.error_signature("trace", FrontendError("blocks.0.fc: operation 'foo' is not traced at width 32"))
    second = run.error_signature("trace", FrontendError("stem.1: operation 'bar' is not traced at width 64"))
    assert first == second and first[0] == "refusal"
    try:
        parameterize(None, None)
    except Exception as error:
        kind, signature = run.error_signature("rules", error)
    assert kind == "crash" and "parameterization.py" in signature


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


def test_shrink_keeps_only_what_the_failure_needs():
    """A failure that needs one construct shrinks to a spec that still has it and nothing removable left to drop."""
    rng = random.Random(0)
    spec = next(s for s in map(synth.sample, range(100)) if len(synth.removable(s)) >= 4)
    tag = rng.choice(sorted(synth.constructs(synth.restricted(spec, set(synth.removable(spec)[:1])))))
    fails = lambda candidate: tag in synth.constructs(candidate)      # noqa: E731
    small = shrink.shrink(spec, fails)
    assert fails(small)
    for key in synth.removable(small):
        try:
            assert not fails(synth.restricted(small, set(synth.removable(small)) - {key}))
        except synth.SpecError:
            pass


FAILURES = ("miss", "crash", "mismatch", "asymmetry")     # the kinds a new signature of which is an engine finding


def _failures(record: dict) -> set[str]:
    return {o["signature"] for o in (record["model"], *record["optimizers"].values()) if o["kind"] in FAILURES}


@pytest.mark.parametrize("seed", SUBSET)
def test_the_fixed_seed_subset_fails_only_in_known_buckets(seed):
    """A miss, crash or rewrite mismatch outside `known.json` is a new engine bug (or a regression): file it as a
    finding, then list it."""
    known = {entry["signature"] for entry in KNOWN}
    assert _failures(run.trial(seed)) <= known
    for record in metamorphic.trial(seed):
        assert _failures(record) <= known


@pytest.mark.parametrize("entry", [e for e in KNOWN if e.get("shrunk")], ids=lambda e: e["signature"][:80])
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
    assert outcome["kind"] == "mismatch" and outcome["signature"] == f"mismatch:identity:{field}"
    assert len(outcome["findings"]) == 1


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
