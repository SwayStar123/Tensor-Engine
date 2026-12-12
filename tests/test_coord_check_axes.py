"""experiments/coord_check_axes.py and hdit_diffusion.py: the analysis on records of known slopes and predictions, the
record schema and provenance, resumability, the noise law, and a tiny real run of both arms against the engine's
rules."""
from __future__ import annotations

import ast
import dataclasses
import json
import math
import pickle
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats
from torch import nn

import experiments.coord_check_axes as c
import experiments.hdit_diffusion as hd
import experiments.hf_transfer as hf
import tensor_engine
from tensor_engine import ADAM, MUON, DerivationError, Graph, Undetermined, derive, derive_for, parameterize, validate
from tests import bands
from tests.softmax_change_audit import EMPIRICAL_RAY, joint_router

NO_CODE = {"commit": "0" * 40, "dirty": False}


def by_ratio(function, seeds=3, ratios=c.RATIOS):
    return {r: [function(r, s) for s in range(seeds)] for r in ratios}


def verdict(fit, predicted):
    return c.verdicts({"m": fit}, {"m": predicted})["m"].kind


def curve(log2_values):
    """A value function of the ratio (a power of two) with these log2 values at ratios 1, 2, 4, ..."""
    return lambda r, s: 2.0 ** log2_values[int(math.log2(r))]


def records_of(arm, condition, delta, init_rms=None, stacks=("down",), seeds=3, losses=(1.0,), settings=None,
               tree=None, ratios=c.RATIOS):
    """Records (all ``ratios``, ``seeds`` seeds) whose module values are ``delta[name](ratio, seed)``."""
    return [{"schema": c.SCHEMA, "arm": arm, "condition": list(condition), "ratio": r, "seed": s, "axes": {},
             "seconds": 2.0, "losses": list(losses), "stacks": list(stacks), "groups": {}, "param_rms": {},
             "multipliers": {"parametrized": [], "free_factors": 0},
             "init_rms": {n: f(r, s) for n, f in (init_rms or {"m": lambda r, s: 1.0}).items()},
             "delta": {n: f(r, s) for n, f in delta.items()},
             "settings": settings or c.settings_of(ratios=ratios), "code": {**NO_CODE, "tree": tree or c.tree_hash()}}
            for r in ratios for s in range(seeds)]


def prediction_of(delta, init_rms=None, zero_delta=(), zero_init=()):
    """A `Prediction` from {module: exponent} dicts (the init RMS of a module not named is predicted flat)."""
    init = init_rms or {n: 0.0 for n in delta}
    return c.Prediction({"delta": delta, "init_rms": {"m": 0.0, **init}},
                        {"delta": set(zero_delta), "init_rms": set(zero_init)})


# ---------------------------------------------------------------- slopes of known curves

def test_constant_exponent_is_recovered_by_the_mean_the_seeds_and_the_last_doubling():
    fit = c.fit_module(by_ratio(lambda r, s: 3.0 * r ** 0.1), varying=False)
    assert fit.status == "fit" and verdict(fit, 0.0) == c.PASS
    assert fit.slope == pytest.approx(0.1) and fit.last == pytest.approx(0.1)
    assert fit.seed_slopes == pytest.approx((0.1, 0.1, 0.1))
    steep = c.fit_module(by_ratio(lambda r, s: r ** -0.5), varying=False)
    assert steep.slope == pytest.approx(-0.5) and verdict(steep, 0.0) == c.FAIL


def test_a_fit_passes_against_the_prediction_not_against_zero():
    fit = c.fit_module(by_ratio(lambda r, s: r ** -1.0), varying=False)
    assert [verdict(fit, e) for e in (-1.0, -0.85, 0.0, -0.7, None)] == [c.PASS, c.PASS, c.FAIL, c.FAIL, c.FAIL]


def test_slope_of_each_doubling_on_a_transient_and_on_a_constant_exponent():
    ratios = (1, 2, 4, 8, 16, 32)
    transient = c.fit_module(by_ratio(curve([0.0, 0.8, 1.4, 1.8, 2.0, 2.1]), ratios=ratios), varying=False)
    assert transient.steps == pytest.approx((0.8, 0.6, 0.4, 0.2, 0.1)) and transient.last == pytest.approx(0.1)
    constant = c.fit_module(by_ratio(lambda r, s: r ** 0.5, ratios=ratios), varying=False)
    assert constant.steps == pytest.approx((0.5,) * 5) and constant.slope == pytest.approx(0.5)
    assert c.fit_module(by_ratio(lambda r, s: r ** 0.3, ratios=(1, 2, 4)), varying=False).last == pytest.approx(0.3)


def test_flattening_transient_fails_on_the_mean_but_its_last_doubling_is_flat():
    # log2 values 0, -0.6, -0.8, -0.8 at ratios 1, 2, 4, 8: least-squares slope -1.3 / 5, last doubling 0
    fit = c.fit_module({r: [2.0 ** y] * 3 for r, y in zip(c.RATIOS, (0.0, -0.6, -0.8, -0.8))}, varying=False)
    assert fit.slope == pytest.approx(-0.26) and fit.last == pytest.approx(0.0, abs=1e-12)
    assert verdict(fit, 0.0) == c.FAIL
    assert fit.steps == pytest.approx((-0.6, -0.2, 0.0), abs=1e-12)


def test_seeds_too_noisy_to_resolve_the_allowance_are_underpowered():
    # seed slopes 0, 0, 0.6: the mean slope is 0.2, within the allowance but not resolved by 3 seeds
    fit = c.fit_module(by_ratio(lambda r, s: r ** (0.6 if s == 2 else 0.0)), varying=False)
    assert fit.slope == pytest.approx(0.2)
    assert verdict(fit, 0.0) == c.UNDERPOWERED
    assert c.verdicts({"m": fit}, {"m": 0.0})["m"].seeds_needed > len(fit.seed_slopes)
    assert (min(fit.seed_slopes), max(fit.seed_slopes)) == pytest.approx((0.0, 0.6))
    assert verdict(c.fit_module(by_ratio(lambda r, s: r ** 0.5), varying=False), 0.0) == c.FAIL
    assert verdict(c.fit_module(by_ratio(lambda r, s: r ** (0.05 * s)), varying=False), 0.0) == c.PASS


def test_the_slope_band_is_the_allowance_plus_the_t_margin_of_the_seed_spread():
    """Seed slopes m - d, m, m + d (standard error d / sqrt 3, 2 df) against the exponent 0 at the level ERROR_RATE
    for one check: the check turns at FINITE_SIZE plus t * se, so the wrong exponent fires and the right one passes."""
    spread = 0.05
    margin = stats.t.ppf(1 - c.validate.ERROR_RATE / 2, 2) * spread / math.sqrt(3)
    assert 0 < margin < c.FINITE_SIZE
    edge = c.FINITE_SIZE + margin

    def at(mean):
        return c.fit_module(by_ratio(lambda r, s: r ** (mean + spread * (s - 1))), varying=False)

    assert [verdict(at(m), 0.0) for m in (edge - 0.03, -edge + 0.03, edge + 0.03, -edge - 0.03)] == [
        c.PASS, c.PASS, c.FAIL, c.FAIL]
    assert verdict(at(0.5), 0.5) == c.PASS and verdict(at(0.5), 0.0) == c.FAIL


def test_zero_and_non_finite_modules_are_not_fitted():
    assert c.fit_module(by_ratio(lambda r, s: 0.0), varying=False).status == "structural_zero"
    some = c.fit_module(by_ratio(lambda r, s: 0.0 if r == 8 else 1.0), varying=False)
    assert some.status == "zero_in_some_runs" and verdict(some, 0.0) == c.FAIL
    broken = c.fit_module(by_ratio(lambda r, s: math.nan if s == 1 else 1.0), varying=False)
    assert broken.status == "non_finite" and verdict(broken, 0.0) == c.FAIL


def test_blocks_of_a_stack_pool_by_rms_under_one_name():
    records = records_of("engine", ("depth_mid",), {"down.0.x": lambda r, s: 3.0, "down.1.x": lambda r, s: 4.0,
                                                   "other.0.x": lambda r, s: 1.0})
    table = c.pooled(records, "delta")
    assert set(table) == {"down.*.x", "other.0.x"}
    assert table["down.*.x"][1] == pytest.approx([math.sqrt((9 + 16) / 2)] * 3)
    assert c.canonical("down.12.attn.out_proj", ["down"]) == "down.*.attn.out_proj"
    assert c.canonical("down.0", ["down"]) == "down.*" and c.canonical("downy.0", ["down"]) == "downy.0"


def test_pooling_refuses_a_module_missing_from_some_runs():
    records = records_of("engine", ("depth_mid",), {"a": lambda r, s: 1.0, "b": lambda r, s: 1.0})
    del records[5]["delta"]["b"]
    with pytest.raises(ValueError, match="module 'b' is missing from some of the 12 runs"):
        c.pooled(records, "delta")
    assert set(c.pooled(records, "init_rms")) == {"m"}


# ---------------------------------------------------------------- the report

def lines_of(arm, delta, prediction, standard=None, **kwargs):
    records = records_of(arm, ("depth_mid",), delta, **kwargs)
    return "\n".join(c.condition_lines(arm, ("depth_mid",), records, prediction, standard))


def test_engine_arm_is_judged_against_the_predicted_exponent_of_each_module():
    delta = {"good": lambda r, s: r ** 0.05, "branch": lambda r, s: r ** -1.0, "bad": lambda r, s: r ** -1.0}
    prediction = prediction_of({"good": 0.0, "branch": -1.0, "bad": 0.0})
    text = lines_of("engine", delta, prediction, records_of("standard", ("depth_mid",), delta))
    assert ("3 modules, 0 structurally zero, 3 fitted, 1 not passing "
            "(off the prediction by > 0.2 plus their margin, or underpowered)") in text
    assert "failing: 1 (0 noise-limited): bad -1.00 (predicted +0.00)" in text
    assert "criterion: FAIL, 3 modules judged; failing change: bad (slope -1.00 vs predicted +0.00)" in text
    assert "branch -1.00 (predicted -1.00)" in text.split("worst:")[1].split("\n")[0]
    kept = {k: delta[k] for k in ("good", "branch")}
    passing = lines_of("engine", kept, prediction_of({"good": 0.0, "branch": -1.0}),
                       records_of("standard", ("depth_mid",), delta))
    assert "criterion: PASS, 2 modules judged" in passing and "failing: 0 (0 noise-limited): none" in passing
    standard = lines_of("standard", delta, prediction)
    assert "criterion" not in standard and "failing:" not in standard and "1 not passing" in standard


def test_a_change_where_the_engine_predicts_none_fails():
    text = lines_of("engine", {"x": lambda r, s: 1.0}, prediction_of({"x": None}), records_of(
        "standard", ("depth_mid",), {"x": lambda r, s: 1.0}))
    assert "criterion: FAIL" in text and "x (slope +0.00 where the engine predicts no change)" in text


def test_zero_modules_are_listed_and_must_be_predicted_and_zero_in_the_standard_arm():
    zero = {"dead": lambda r, s: 0.0, "live": lambda r, s: 1.0}
    live = {"dead": lambda r, s: 1.0, "live": lambda r, s: 1.0}
    both = {"delta": {"dead": None, "live": 0.0}}
    text = lines_of("engine", zero, prediction_of(both["delta"], zero_delta=["dead"]),
                    records_of("standard", ("depth_mid",), zero), init_rms={"live": lambda r, s: 1.0})
    assert "1 structurally zero" in text and "zero: dead" in text and "criterion: PASS, 2 modules judged" in text
    unpredicted = lines_of("engine", zero, prediction_of(both["delta"]), records_of("standard", ("depth_mid",), zero),
                           init_rms={"live": lambda r, s: 1.0})
    assert "criterion: FAIL" in unpredicted and "change: dead (zero, not predicted by the engine)" in unpredicted
    missing = lines_of("engine", zero, prediction_of(both["delta"], zero_delta=["dead"]),
                       records_of("standard", ("depth_mid",), live), init_rms={"live": lambda r, s: 1.0})
    assert "change: dead (zero, not zero in the standard arm)" in missing
    alone = lines_of("engine", zero, prediction_of(both["delta"], zero_delta=["dead"]),
                     init_rms={"live": lambda r, s: 1.0})
    assert "change: dead (zero, not zero in the standard arm)" in alone


def test_zero_init_rms_obeys_the_zero_check_and_the_other_slopes_are_descriptive():
    delta = {"a": lambda r, s: 1.0}
    init = {"a": lambda r, s: 0.0, "b": lambda r, s: r ** -0.5}
    standard = records_of("standard", ("depth_mid",), delta, init_rms=init)
    ok = lines_of("engine", delta, prediction_of({"a": 0.0}, {"a": 0.0, "b": -0.5}, zero_init=["a"]), standard,
                  init_rms=init)
    assert "criterion: PASS" in ok and "init rms: 2 modules, 1 structurally zero, 1 fitted, 0 not passing" in ok
    off = lines_of("engine", delta, prediction_of({"a": 0.0}, {"a": 0.0, "b": 0.0}, zero_init=["a"]), standard,
                   init_rms=init)
    assert "criterion: PASS" in off and "init rms: 2 modules, 1 structurally zero, 1 fitted, 1 not passing" in off
    unpredicted = lines_of("engine", delta, prediction_of({"a": 0.0}, {"a": 0.0, "b": -0.5}), standard, init_rms=init)
    assert "criterion: FAIL" in unpredicted and "init rms: a (zero, not predicted by the engine)" in unpredicted


def test_a_condition_with_no_judged_module_fails():
    text = lines_of("engine", {}, prediction_of({}), records_of("standard", ("depth_mid",), {}))
    assert "criterion: FAIL, 0 modules judged" in text and "no module judged" in text


def test_modules_without_a_prediction_are_refused():
    with pytest.raises(ValueError, match="no engine prediction for modules \\['extra'\\]"):
        lines_of("engine", {"extra": lambda r, s: 1.0}, prediction_of({}))


def test_report_lists_noise_limited_modules_diverged_runs_and_absent_focus_modules():
    delta = {"merge.proj": lambda r, s: r ** (0.6 if s == 2 else 0.0)}
    text = lines_of("engine", delta, prediction_of({"merge.proj": 0.0}), losses=(1.0, math.nan))
    assert "diverged runs (non-finite loss): r1 s0, r1 s1, r1 s2, r2 s0" in text and "r8 s2" in text
    assert "failing: 1 (1 noise-limited): merge.proj +0.20 (predicted +0.00) seeds [+0.00,+0.60] last +0.35" in text
    assert "focus: merge.proj +0.20 (predicted +0.00) seeds [+0.00,+0.60] last +0.35 noise-limited; " \
           "split.proj absent; split absent" in text
    healthy = lines_of("engine", delta, prediction_of({"merge.proj": 0.0}))
    assert "diverged runs (non-finite loss): none" in healthy


def long_lines(delta, ratios=(1, 2, 4, 8, 16, 32)):
    records = records_of("engine", ("width_outer",), delta, stacks=("mid",), ratios=ratios)
    return "\n".join(c.condition_lines("engine", ("width_outer",), records, prediction_of(
        {"merge.proj": 0.0, "split.proj": 0.0, "mid.*.attn.out_proj": 0.0, "mid.*.ff.down_proj": 0.0}), None))


def test_a_condition_at_more_than_four_ratios_lists_the_slope_of_each_doubling_of_the_focus_modules():
    delta = {"merge.proj": curve([0.0, 0.8, 1.4, 1.8, 2.0, 2.1]), "split.proj": lambda r, s: r ** 0.5,
             "mid.0.attn.out_proj": lambda r, s: 1.0, "mid.1.attn.out_proj": lambda r, s: 1.0}
    text = long_lines(delta)
    assert ("    slope per doubling (1>2 2>4 4>8 8>16 16>32): "
            "merge.proj +0.80 +0.60 +0.40 +0.20 +0.10 (predicted +0.00); "
            "split.proj +0.50 +0.50 +0.50 +0.50 +0.50 (predicted +0.00); "
            "mid.*.attn.out_proj +0.00 +0.00 +0.00 +0.00 +0.00 (predicted +0.00); "
            "mid.*.ff.down_proj absent") in text
    assert "last +0.10" in text.split("focus:")[1].split("\n")[0]
    zero = long_lines({"merge.proj": lambda r, s: 0.0, "split.proj": lambda r, s: 1.0 if r < 32 else 0.0})
    assert "merge.proj structural_zero; split.proj zero_in_some_runs; mid.*.attn.out_proj absent" in zero


def test_a_condition_at_four_ratios_or_fewer_has_no_per_doubling_line():
    flat = {n: lambda r, s: 1.0 for n in ("merge.proj", "split.proj", "mid.0.attn.out_proj")}
    assert "slope per doubling" not in long_lines(flat, ratios=c.RATIOS)
    assert "slope per doubling" not in long_lines(flat, ratios=(1, 2, 4))


def stub_analysis(monkeypatch):
    """`analysis_text` without the engine: the predictions are fixed to flat exponents."""
    monkeypatch.setattr(c, "build_hdit", lambda **axes: None)
    monkeypatch.setattr(c, "module_tensors", lambda traced, model: {})
    monkeypatch.setattr(validate, "expected_quantities", lambda graph: set())
    monkeypatch.setattr(c, "predict", lambda *args: prediction_of({"m": 0.0}))
    monkeypatch.setattr(c, "refusals", lambda engine, conditions, ratios: {})
    return (None, types.SimpleNamespace(graph=None), None)


@pytest.mark.parametrize("ratios", [c.RATIOS, (1, 2, 4, 8, 16, 32), (1, 4, 16)])
def test_analysis_reads_the_ratio_set_from_the_records(monkeypatch, ratios):
    engine = stub_analysis(monkeypatch)
    delta = {"m": lambda r, s: 1.0}
    records = (records_of("engine", ("depth_mid",), delta, ratios=ratios) +
               records_of("standard", ("depth_mid",), delta, ratios=ratios))
    text = c.analysis_text(records, engine)
    assert f"over ratios {ratios}, judged against" in text and f'"ratios": {list(ratios)}' in text
    assert "criterion: PASS, 1 modules judged" in text
    assert ("slope per doubling" in text) == (len(ratios) > 4)
    with pytest.raises(ValueError, match="incomplete"):
        c.analysis_text([r for r in records if (r["arm"], r["ratio"], r["seed"]) != ("engine", ratios[-1], 1)], engine)


def test_analysis_reports_a_refused_condition_and_refuses_engine_runs_there_or_missing_ones(monkeypatch):
    engine = stub_analysis(monkeypatch)
    delta = {"m": lambda r, s: 1.0}
    standard, ran = records_of("standard", ("depth_mid",), delta), records_of("engine", ("depth_mid",), delta)
    monkeypatch.setattr(c, "refusals", lambda engine, conditions, ratios: {("depth_mid",): "why"})
    assert "engine   depth_mid  refused, not run: why" in c.analysis_text(standard, engine)
    with pytest.raises(ValueError, match="engine runs where the engine refuses"):
        c.analysis_text(standard + ran, engine)
    monkeypatch.setattr(c, "refusals", lambda engine, conditions, ratios: {})
    with pytest.raises(ValueError, match="no engine runs"):
        c.analysis_text(standard, engine)


def test_analysis_refuses_records_of_two_ratio_sets(monkeypatch):
    engine = stub_analysis(monkeypatch)
    delta = {"m": lambda r, s: 1.0}
    narrow = records_of("engine", ("depth_mid",), delta)
    wide = records_of("standard", ("depth_mid",), delta, ratios=(1, 2, 4, 8, 16))
    with pytest.raises(ValueError, match="mixed provenance: 2 settings"):
        c.check_uniform(narrow + wide)
    with pytest.raises(ValueError, match="mixed provenance: 2 settings"):
        c.analysis_text(narrow + wide, engine)


def test_group_refuses_incomplete_runs():
    records = records_of("engine", ("depth_mid",), {"m": lambda r, s: 1.0})
    assert set(c.group(records, c.RATIOS)) == {("engine", ("depth_mid",))}
    with pytest.raises(ValueError, match="incomplete"):
        c.group(records[1:], c.RATIOS)
    with pytest.raises(ValueError, match="incomplete"):
        c.group(records + records[:1], c.RATIOS)
    with pytest.raises(ValueError, match="incomplete"):
        c.group(records, c.RATIOS + (16,))
    with pytest.raises(ValueError, match="incomplete"):
        c.group(records, c.RATIOS[:-1])


def test_probe_records_every_called_module_and_refuses_a_module_called_twice():
    class Twice(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = nn.Linear(2, 2)

        def forward(self, x):
            return self.inner(self.inner(x))

    class Once(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = nn.Linear(2, 2)

        def forward(self, x):
            return self.inner(x)

    with pytest.raises(RuntimeError, match="'inner' was called twice"):
        c.probe(Twice(), (torch.ones(1, 2),))
    model = Once()
    before = c.probe(model, (torch.ones(1, 2),))
    with torch.no_grad():
        model.inner.weight.add_(1.0)
    change = c.probe(model, (torch.ones(1, 2),), reference=before)
    assert set(before) == set(change) == {"inner"}
    assert torch.allclose(change["inner"], model.inner(torch.ones(1, 2)).detach() - before["inner"])
    assert len(model._forward_hooks) == len(model.inner._forward_hooks) == 0


# ---------------------------------------------------------------- provenance

def test_settings_are_json_normalised_and_cover_every_constant_of_a_run():
    settings = c.settings_of()
    assert json.loads(json.dumps(settings)) == settings
    assert settings == {"steps": c.STEPS, "lr": c.LR, "batch": c.BATCH, "betas": list(c.BETAS), "eps": c.EPS,
                        "probe_batch": c.PROBE_BATCH, "probe_seed": c.PROBE_SEED, "bases": hd.BASES,
                        "ratios": list(c.RATIOS)}
    assert c.settings_of(steps=3)["steps"] == 3 and c.settings_of(batch=2)["batch"] == 2
    assert c.settings_of(probe_batch=2)["probe_batch"] == 2 and c.settings_of(lr=1.0)["lr"] == 1.0
    assert c.settings_of(ratios=(1, 2, 4))["ratios"] == [1, 2, 4]


def test_code_state_records_commit_dirty_flag_and_the_tree():
    state = c.code_state()
    assert set(state) == {"commit", "dirty", "tree"} and len(state["commit"]) == 40
    assert isinstance(state["dirty"], bool) and state["tree"] == c.tree_hash()


def test_records_of_other_settings_or_another_tree_are_refused(monkeypatch):
    record = records_of("engine", ("depth_mid",), {"m": lambda r, s: 1.0})[0]
    c.check_same(record, c.settings_of(), "here")
    with pytest.raises(ValueError, match="here: settings"):
        c.check_same(record, c.settings_of(steps=2), "here")
    with pytest.raises(ValueError, match="here: settings"):
        c.check_same(record, c.settings_of(ratios=(1, 2, 4, 8, 16)), "here")
    other = {**record, "code": {**record["code"], "tree": "0" * 64}}
    with pytest.raises(ValueError, match="here: tensor_engine tree 000000000000 differs"):
        c.check_same(other, c.settings_of(), "here")


def test_analysis_refuses_mixed_settings_mixed_trees_and_a_tree_other_than_the_current_one():
    first = records_of("engine", ("depth_mid",), {"m": lambda r, s: 1.0})
    c.check_uniform(first)
    with pytest.raises(ValueError, match="no records"):
        c.check_uniform([])
    flat = {"m": lambda r, s: 1.0}
    for mixed in (first + records_of("standard", ("depth_mid",), flat, settings=c.settings_of(steps=2)),
                  first + records_of("standard", ("depth_mid",), flat, tree="1" * 64)):
        with pytest.raises(ValueError, match="mixed provenance"):
            c.analysis_text(mixed, None)
    with pytest.raises(ValueError, match="differs from the current"):
        c.analysis_text(records_of("engine", ("depth_mid",), {"m": lambda r, s: 1.0}, tree="1" * 64), None)


def test_sweep_runs_the_given_conditions_and_ratios_but_refused_engine_ones_and_records_the_ratio_set(monkeypatch, tmp_path):
    monkeypatch.setattr(
        c, "run_one", lambda images, engine, arm, condition, ratio, seed, **options: records_of(
            arm, condition, {"m": lambda r, s: 1.0}, seeds=seed + 1, ratios=(ratio,),
            settings=c.settings_of(**options))[-1])
    monkeypatch.setattr(c, "refusals", lambda engine, conditions, ratios: {("width_outer",): "why"})
    sweep = dict(conditions=[("width_outer",), ("width_outer", "width_mid")], seeds=1, log=lambda line: None)
    ratios = (1, 2, 4, 8, 16)
    assert c.run_sweep(None, tmp_path, None, ratios=ratios, **sweep) == 3 * len(ratios)
    records = c.load_records(tmp_path)
    assert {(r["arm"], tuple(r["condition"]), r["ratio"]) for r in records} == \
        {(arm, cond, r) for arm in c.ARMS for cond in sweep["conditions"] for r in ratios
         if (arm, cond) != ("engine", ("width_outer",))}
    assert all(r["settings"] == c.settings_of(ratios=ratios) for r in records)
    assert c.run_sweep(None, tmp_path, None, ratios=ratios, **sweep) == 0
    with pytest.raises(ValueError, match="settings"):
        c.run_sweep(None, tmp_path, None, ratios=ratios[:-1], **sweep)


def test_command_line_conditions_and_ratios():
    parser = c.build_parser()
    default = parser.parse_args(["run"])
    assert default.conditions == c.CONDITIONS and default.ratios == c.RATIOS and default.lr == c.LR
    args = parser.parse_args(["run", "--conditions", "width_outer", "--ratios", "1,2,4,8,16,32", "--lr", "0.015625"])
    assert args.conditions == [("width_outer",)] and args.ratios == (1, 2, 4, 8, 16, 32) and args.lr == 2 ** -6
    args = parser.parse_args(["run", "--conditions", "width_outer+width_mid,depth_mid", "--ratios", "2,3"])
    assert args.conditions == [("width_outer", "width_mid"), ("depth_mid",)] and args.ratios == (2, 3)
    for bad in (["--conditions", "width_mid+width_outer"], ["--conditions", "width"],
                ["--conditions", "width_outer,width_outer"], ["--ratios", "1"], ["--ratios", "1,2,x"],
                ["--ratios", "2,1"], ["--ratios", "1,1,2"], ["--ratios", "0,1"]):
        with pytest.raises(SystemExit):
            parser.parse_args(["run", *bad])


def test_the_run_command_needs_a_data_folder_and_the_others_do_not(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["coord_check_axes", "run"])
    monkeypatch.setattr(c, "run_sweep", lambda *args, **kwargs: pytest.fail("a sweep started without a data folder"))
    with pytest.raises(SystemExit):
        c.main()
    assert "--data" in capsys.readouterr().err
    assert c.build_parser().parse_args(["conformance"]).data is None


def test_old_schema_records_do_not_load(tmp_path):
    (tmp_path / "old.json").write_text(json.dumps({"schema": 2, "arm": "engine"}))
    with pytest.raises(ValueError, match="not a schema-3 record"):
        c.load_records(tmp_path)


# ---------------------------------------------------------------- module to engine tensor

@pytest.fixture(scope="module")
def traced():
    return hd.trace_hdit()


def test_every_module_output_maps_to_one_engine_tensor_through_its_fx_node(traced):
    model = hd.build_hdit(**hd.BASES)
    tensors = c.module_tensors(traced, model)
    assert tensors["merge.proj"] == "merge.proj.weight" and tensors["split.proj"] == "split.proj.weight"
    assert tensors["split"] == "lerp" and tensors["fourier"] == "cat"
    assert tensors["down.*.attn.out_proj"] == "down.0.attn.out_proj.weight"
    assert tensors["mid.*"] == "add_12" and tensors["mid.*.attn"] == "add_10"
    leaves = {name for name, module in model.named_modules() if isinstance(module, (nn.Linear, nn.RMSNorm))}
    assert "merge.proj" in leaves and "fourier" not in leaves and len(leaves) > 20
    for name in leaves:
        assert tensors[c.canonical(name, traced.stacks)] == traced.engine_name(f"{name}.weight")
    called = {name for name, m in model.named_modules() if name and not isinstance(m, nn.ModuleList)}
    assert {c.canonical(n, traced.stacks) for n in called} == set(tensors)


def test_a_module_whose_output_node_is_not_an_engine_tensor_is_refused(traced):
    broken = types.SimpleNamespace(tensor_nodes={t: n for t, n in traced.tensor_nodes.items() if n != "lerp"},
                                   stacks=traced.stacks)
    with pytest.raises(ValueError, match="not exactly one engine tensor: .*'split': 'lerp'"):
        c.module_tensors(broken, hd.build_hdit(**hd.BASES))


# ---------------------------------------------------------------- data

def unique_images(n):
    x = torch.zeros(n, 3, hd.IMAGE, hd.IMAGE, dtype=torch.uint8)
    x[:, 0, 0, 0] = torch.arange(n) % 256
    x[:, 0, 0, 1] = torch.arange(n) // 256
    return x


def ids(x):
    """The image index encoded by `unique_images`, from uint8 images."""
    raw = x[:, 0, 0, :2].long()
    return (raw[:, 0] + 256 * raw[:, 1]).tolist()


def test_splits_are_disjoint_seeded_and_in_range():
    images = hd.split_images(unique_images(300), unique_images(40), val_images=25, test_images=20)
    assert (len(images.train), len(images.val), len(images.test)) == (275, 25, 20)
    train, val = set(ids(images.train)), set(ids(images.val))
    assert not train & val and len(train | val) == 300
    assert len(set(ids(images.test))) == 20 and set(ids(images.test)) <= set(range(40))
    assert images.train.dtype == torch.uint8
    assert hd.pixels(images.train).min() >= -1 and hd.pixels(images.train).max() <= 1
    again = hd.split_images(unique_images(300), unique_images(40), val_images=25, test_images=20)
    assert ids(again.val) == ids(images.val) and ids(again.test) == ids(images.test)
    with pytest.raises(ValueError, match="leaves no training images"):
        hd.split_images(unique_images(10), unique_images(10), val_images=10)


def test_the_split_is_the_shared_hf_transfer_one():
    train, val, test = hf.split_indices(300, 40, 25, 20)
    images = hd.split_images(unique_images(300), unique_images(40), val_images=25, test_images=20)
    assert ids(images.train) == train.tolist() and ids(images.val) == val.tolist() and ids(images.test) == test.tolist()
    assert train.tolist() == np.random.default_rng(hf.SPLIT_SEED).permutation(300)[:-25].tolist()
    assert test.tolist() == np.random.default_rng(hf.TEST_SEED).permutation(40)[:20].tolist()
    with pytest.raises(ValueError, match="exceeds the 40 test images"):
        hf.split_indices(300, 40, 25, 41)


def test_loader_reads_the_cifar_batches_folder(tmp_path):
    train = unique_images(100)
    test = unique_images(30)
    for i in range(5):
        chunk = train[20 * i:20 * (i + 1)]
        (tmp_path / f"data_batch_{i + 1}").write_bytes(
            pickle.dumps({b"data": chunk.reshape(20, -1).numpy(), b"labels": [0] * 20}))
    (tmp_path / "test_batch").write_bytes(pickle.dumps({b"data": test.reshape(30, -1).numpy(), b"labels": [0] * 30}))
    loaded = hd.load_cifar(tmp_path, val_images=10, test_images=12)
    expected = hd.split_images(train, test, 10, 12)
    for part in ("train", "val", "test"):
        assert torch.equal(getattr(loaded, part), getattr(expected, part))


def lr_transfer_batch(x0, seed):
    """experiments/lr_transfer.py `hdit_task`'s batch formula, literally, on a CPU generator."""
    g = torch.Generator().manual_seed(seed)
    sigma = torch.exp(-1.2 + 1.2 * torch.randn(len(x0), 1, generator=g))
    eps = torch.randn(x0.shape, generator=g)
    noisy = (x0 + sigma[:, :, None, None] * eps) / torch.sqrt(1 + sigma[:, :, None, None] ** 2)
    return (noisy, torch.log(sigma) / 4), eps


def test_noise_law_is_the_lr_transfer_hdit_batch_with_the_same_draw_order():
    x0 = torch.rand(6, 3, 4, 4) * 2 - 1
    for seed in (0, 5):
        (noisy, c_noise), eps = hd.diffusion_batch(x0, torch.Generator().manual_seed(seed))
        (want_noisy, want_c), want_eps = lr_transfer_batch(x0, seed)
        assert torch.equal(eps, want_eps) and torch.equal(c_noise, want_c) and torch.equal(noisy, want_noisy)
    assert c_noise.shape == (6, 1) and noisy.shape == x0.shape


def test_noise_level_is_log_normal_with_the_registered_moments():
    n, mean, sd = 200_000, -1.2, 1.2
    (_, c_noise), _ = hd.diffusion_batch(torch.zeros(n, 1, 1, 1), torch.Generator().manual_seed(1))
    log_sigma = 4 * c_noise
    assert log_sigma.mean().item() == pytest.approx(mean, abs=bands.gaussian_mean(n, sd, tests=2))
    lo, hi = bands.std_ratio(n, tests=2)
    assert lo <= log_sigma.std().item() / sd <= hi


def test_batches_are_seeded_and_distinct_images_are_drawn_for_evaluation():
    images = hd.split_images(unique_images(300), unique_images(40), val_images=25, test_images=20)
    a, b = (hd.train_batch(images, np.random.default_rng(3), 8) for _ in range(2))
    assert torch.equal(a[0][0], b[0][0]) and torch.equal(a[1], b[1])
    other = hd.train_batch(images, np.random.default_rng(4), 8)
    assert not torch.equal(a[0][0], other[0][0])
    (v1, _), e1 = hd.eval_batch(images, "val", 10, 7)
    (v2, _), e2 = hd.eval_batch(images, "val", 10, 7)
    assert torch.equal(v1, v2) and torch.equal(e1, e2) and v1.shape == (10, 3, 32, 32)
    with pytest.raises(ValueError):
        hd.eval_batch(images, "val", 26, 7)


# ---------------------------------------------------------------- the engine path

@pytest.fixture(scope="module")
def engine():
    """The real 4-axis HDiT derivation (about 90 s), so the tests using it are slow."""
    return hd.hdit_engine()


@pytest.fixture(scope="module")
def images():
    return hd.split_images(unique_images(300), unique_images(40), val_images=25, test_images=20)


def toy_rules():
    """A cheap derivation and its Adam rules (the real HDiT derivation takes minutes)."""
    graph = Graph()
    d_in, width, d_out = graph.dim("in"), graph.dim("hidden", width=1), graph.dim("out")
    hidden = graph.act(graph.linear(graph.input("x", d_in), width, "W_in"), "relu")
    graph.loss(graph.linear(hidden, d_out, "W_out"))
    derivation = derive(graph)
    return derivation, parameterize(derivation, ADAM)


def test_engine_refuses_issues_and_undetermined_rules(monkeypatch):
    derivation, rules = toy_rules()
    assert hf.derived_rules(derivation, ADAM).keys() == rules.keys()
    issues = types.SimpleNamespace(issues=["missing rule"], unresolved=["missing rule"])
    with pytest.raises(RuntimeError, match="derivation issues"):
        hf.derived_rules(issues, ADAM)
    broken = {**rules, "W_in": dataclasses.replace(rules["W_in"], eps=Undetermined("no theory"))}
    monkeypatch.setattr(hf, "parameterize", lambda derived, optimizer: broken)
    with pytest.raises(RuntimeError, match="engine rules undetermined: .*W_in.eps"):
        hf.derived_rules(derivation, ADAM)
    # hdit_engine goes through the same check (its derivation is replaced: the real one takes minutes)
    monkeypatch.setattr(hd, "derive_for", lambda graph, optimizer: derivation)
    with pytest.raises(RuntimeError, match="undetermined"):
        hd.hdit_engine()
    monkeypatch.setattr(hd, "derive_for", lambda graph, optimizer: issues)
    with pytest.raises(RuntimeError, match="derivation issues"):
        hd.hdit_engine()


def test_experiments_use_only_the_public_api():
    for module in (c, hd):
        for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] != "tensor_engine" or alias.name == "tensor_engine"
                           for alias in node.names), module.__name__
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "tensor_engine":
                if node.module == "tensor_engine":
                    assert {alias.name for alias in node.names} <= set(tensor_engine.__all__), module.__name__
                else:
                    assert node.module == "tensor_engine.model_zoo.hdit", node.module


def conformance_result(exceeding):
    result = validate.ModuleConformance()
    result["width_outer"] = [validate.Check("forward", "merge.proj.weight", -0.5, -0.51, se=0.01, seeds=3),
                             validate.Check("delta", "lerp", 0.0, 1.0 if exceeding else 0.1, se=0.01, seeds=3),
                             validate.Check("forward", "time_in.weight", 0.0, 0.0, se=0.01, seeds=3)]
    result.unobservable = [validate.Unobservable("width_outer", "grad", "cos_shift", "offset", "a sum"),
                           validate.Unobservable("depth_mid", "grad", "cos_shift", "offset", "a sum")]
    return result


@pytest.mark.parametrize("exceeding", [False, True])
def test_conformance_report_focuses_merge_and_split_lists_unobservables_and_gives_a_verdict(
        monkeypatch, exceeding, traced):
    monkeypatch.setattr(c, "hdit_engine", lambda: (traced, None, None))
    called = {}

    def conformance(*args, **kwargs):
        called.update(kwargs)
        return conformance_result(exceeding)

    monkeypatch.setattr(validate, "module_conformance", conformance)
    text = c.conformance_text()
    stacks = set(traced.stacks.values())
    assert stacks and set(called["ratios"]) == set(traced.build_axes)
    assert all(min(called["ratios"][axis]) * traced.bases[axis] >= 2 for axis in stacks)    # a stack from 2 blocks
    assert "width_outer: 3 checks, " + ("1" if exceeding else "0") + " off by more than 0.4 + k se" in text
    assert "focus forward merge.proj.weight engine -0.50 measured -0.51 se 0.010 error -0.01" in text
    assert "focus delta   lerp" in text and "time_in.weight" not in text
    assert "unobservable, not checked (1): grad cos_shift" in text
    assert f"conformance at ratios {called['ratios']}: {'FAIL' if exceeding else 'PASS'}" in text


# ---------------------------------------------------------------- the tiny real run

WIDTHS = ("width_outer", "width_mid")          # a condition the engine arm runs at (both merge.proj branches move alike)
OUTER = ("width_outer",)                       # one it refuses (`test_tiny_run_skips_the_engine_arm_where_it_refuses`)


@pytest.fixture(scope="module")
def tiny(engine, images, tmp_path_factory):
    out = tmp_path_factory.mktemp("coord")
    options = dict(seeds=1, steps=1, batch=2, probe_batch=2, log=lambda line: None)
    done = c.run_sweep(images, out, engine, conditions=[WIDTHS, OUTER], ratios=(1, 2), **options)
    done += c.run_sweep(images, out, engine, conditions=[("depth_mid",)], ratios=c.RATIOS, **options)
    return out, done, options


def tiny_record(out, arm, condition, ratio):
    return next(r for r in c.load_records(out) if (r["arm"], r["condition"], r["ratio"]) == (arm, condition, ratio))


@pytest.mark.slow
def test_tiny_run_writes_one_schema_checked_file_per_run_with_its_provenance(tiny):
    out, done, _ = tiny
    assert done == len(list(out.glob("*.json"))) == 2 * 2 + 2 + 2 * 4
    records = c.load_records(out)
    assert {(r["arm"], tuple(r["condition"]), r["ratio"]) for r in records} == \
        {(a, WIDTHS, r) for a in c.ARMS for r in (1, 2)} | {("standard", OUTER, r) for r in (1, 2)} | \
        {(a, ("depth_mid",), r) for a in c.ARMS for r in c.RATIOS}
    record = tiny_record(out, "engine", list(WIDTHS), 2)
    assert record["axes"] == {"width_outer": 64, "width_mid": 128, "depth_outer": 1, "depth_mid": 1}
    assert len(record["losses"]) == 1 and record["delta"].keys() == record["init_rms"].keys()
    assert all(math.isfinite(v) for v in record["delta"].values()) and any(v > 0 for v in record["delta"].values())
    assert all(r["settings"] == c.settings_of(steps=1, batch=2, probe_batch=2,
                                              ratios=c.RATIOS if r["condition"] == ["depth_mid"] else (1, 2))
               for r in records)
    assert all(r["code"] == c.code_state() for r in records)
    assert c.record_path(out, "engine", WIDTHS, 2, 0).exists()
    (out / "bad.json").write_text("{}")
    with pytest.raises(ValueError, match="not a schema"):
        c.load_records(out)
    (out / "bad.json").unlink()


@pytest.mark.slow
def test_tiny_run_skips_the_engine_arm_where_it_refuses(tiny, engine, images, tmp_path):
    with pytest.raises(DerivationError) as raised:
        c.build_arm(engine, "engine", c.axes_at(OUTER, 2), 0)
    reason = f"{type(raised.value).__name__} at ratio 2: {raised.value}"
    assert c.refusals(engine, [WIDTHS, OUTER, ("depth_mid",)], (1, 2)) == {OUTER: reason}
    out = tmp_path / "two_seeds"        # the slope check needs a standard error: a second seed beside the tiny run's
    shutil.copytree(tiny[0], out)
    options = {**tiny[2], "seeds": 2}
    assert c.run_sweep(images, out, engine, conditions=[WIDTHS, OUTER], ratios=(1, 2), **options) == 2 * 2 + 2
    text = c.analysis_text([r for r in c.load_records(out) if r["condition"] != ["depth_mid"]], engine)
    assert f"engine   width_outer  refused, not run: {reason}" in text
    assert "standard width_outer  (" in text and "engine   width_outer+width_mid  (" in text


@pytest.mark.slow
def test_sweep_is_resumable_and_refuses_other_settings_or_trees(tiny, engine, images, monkeypatch, tmp_path):
    out, _, options = tiny
    before = {p.name: p.stat().st_mtime_ns for p in out.glob("*.json")}
    assert c.run_sweep(images, out, engine, conditions=[WIDTHS], ratios=(1, 2), **options) == 0
    assert {p.name: p.stat().st_mtime_ns for p in out.glob("*.json")} == before
    with pytest.raises(ValueError, match="settings"):
        c.run_sweep(images, out, engine, conditions=[WIDTHS], ratios=(1, 2), **{**options, "steps": 2})
    with pytest.raises(ValueError, match="settings"):
        c.run_sweep(images, out, engine, conditions=[("width_outer",)], ratios=(1, 2, 4), **options)
    monkeypatch.setattr(c, "tree_hash", lambda: "f" * 64)
    with pytest.raises(ValueError, match="tensor_engine tree"):
        c.run_sweep(images, out, engine, conditions=[WIDTHS], ratios=(1, 2), **options)
    monkeypatch.undo()
    assert {p.name: p.stat().st_mtime_ns for p in out.glob("*.json")} == before
    resumed = tmp_path / "records"
    shutil.copytree(out, resumed)
    original = tiny_record(resumed, "standard", list(WIDTHS), 2)
    victim = c.record_path(resumed, "standard", WIDTHS, 2, 0)
    victim.unlink()
    assert c.run_sweep(images, resumed, engine, conditions=[WIDTHS], ratios=(1, 2), **options) == 1
    again = tiny_record(resumed, "standard", list(WIDTHS), 2)
    assert again["delta"] == original["delta"] and again["losses"] == original["losses"]


@pytest.mark.slow
@pytest.mark.parametrize("arm", c.ARMS)
def test_a_run_is_deterministic_in_both_arms(tiny, engine, images, arm):
    out, _, options = tiny
    options = {k: v for k, v in options.items() if k not in ("seeds", "log")}
    again = c.run_one(images, engine, arm, WIDTHS, 2, 0, **options)
    original = tiny_record(out, arm, list(WIDTHS), 2)
    for field in ("delta", "init_rms", "losses", "param_rms", "groups", "multipliers", "axes"):
        assert again[field] == original[field], field


@pytest.mark.slow
def test_engine_arm_holds_the_derived_lr_eps_betas_and_init_and_standard_does_not(tiny, engine):
    out, _, _ = tiny
    traced, derivation, rules = engine
    engine_record = tiny_record(out, "engine", list(WIDTHS), 2)
    standard_record = tiny_record(out, "standard", list(WIDTHS), 2)
    ratios = traced.ratios(engine_record["axes"])
    assert engine_record["groups"] and engine_record["groups"].keys() == standard_record["groups"].keys()
    for name, group in engine_record["groups"].items():
        rule = rules[traced.engine_name(name)]
        assert group["lr"] == pytest.approx(c.LR * rule.lr.value(ratios)), name
        assert group["eps"] == pytest.approx(c.EPS * rule.eps.value(ratios)), name
        assert group["betas"] == pytest.approx(
            [1 - (1 - beta) * factor.value(ratios)
             for beta, factor in zip(c.BETAS, (rule.one_minus_beta1, rule.one_minus_beta2))]), name
    assert {g["lr"] for g in engine_record["groups"].values()} - {c.LR}
    assert {g["eps"] for g in engine_record["groups"].values()} - {c.EPS}
    assert all(g == {"lr": c.LR, "eps": c.EPS, "betas": list(c.BETAS)} for g in standard_record["groups"].values())
    assert engine_record["init_rms"] != standard_record["init_rms"]


@pytest.mark.slow
def test_engine_arm_initialises_parameters_at_the_rule_std_times_the_base_and_zero_init_stays_zero(tiny, engine):
    out, _, _ = tiny
    traced, _, rules = engine
    engine_record = tiny_record(out, "engine", list(WIDTHS), 2)
    ratios = traced.ratios(engine_record["axes"])
    model = hd.build_hdit(**engine_record["axes"])
    checked = []
    for name, parameter in model.named_parameters():
        engine_name = traced.engine_name(name)
        kind, base = traced.base_init[engine_name]
        measured = engine_record["param_rms"][name]
        if rules[engine_name].init_std is None or (kind == "const" and base == 0):
            assert measured == 0.0, name
        elif kind == "normal" and parameter.numel() >= 1000:
            assert measured == pytest.approx(base * rules[engine_name].init_std.value(ratios), rel=0.1), name
            checked.append(name)
    assert "time_in.weight" in checked and "merge.proj.weight" in checked and len(checked) >= 5
    # a moved init checked (on this ray the standard init moves alike, 1/sqrt(fan_in): no comparison with it)
    assert rules[traced.engine_name("merge.proj.weight")].init_std.value(ratios) == pytest.approx(2 ** -0.5)


@pytest.mark.slow
def test_no_multiplier_is_applied_under_the_default_gauge_and_the_records_say_so(tiny, engine):
    out, _, _ = tiny
    traced, derivation, rules = engine
    assert derivation.factors == {} and not traced.free_modules
    for axes in (hd.BASES, {**hd.BASES, "width_outer": 64, "depth_mid": 4}):
        ratios = traced.ratios(axes)
        assert all(rule.multiplier.value(ratios) == 1 for rule in rules.values())
    records = c.load_records(out)
    assert records and all(r["multipliers"] == {"parametrized": [], "free_factors": 0} for r in records)


def test_prediction_leaves_every_row_undetermined_on_an_excluded_ray():
    d = derive_for(joint_router(), MUON)
    tensors = {"router": "p", "embedding": "embed"}
    record = c.predict(d, tensors, validate.expected_quantities(d.graph), EMPIRICAL_RAY)
    for quantity in ("delta", "init_rms"):
        assert set(record.undetermined[quantity]) == set(tensors)
        assert record.exponent[quantity] == dict.fromkeys(tensors)
        assert not record.zero[quantity]


@pytest.mark.slow
def test_prediction_along_a_joint_ray_is_the_derivation_evaluated_on_that_ray(engine):
    traced, derivation, _ = engine
    tensors = c.module_tensors(traced, hd.build_hdit(**hd.BASES))
    expected = validate.expected_quantities(derivation.graph)

    def nonzero(condition):
        delta = c.predict(derivation, tensors, expected, condition).exponent["delta"]
        return {m: e for m, e in delta.items() if e not in (0.0, None)}

    branches = {"mid.*.attn.out_proj", "mid.*.ff.down_proj"}
    assert nonzero(("depth_mid",)) == {m: -1.0 for m in branches}
    assert nonzero(("width_outer",)) == {}          # the writers are bounded at merge's change, not its init
    assert nonzero(("depth_mid", "width_outer")) == {m: -1.0 for m in branches}
    assert nonzero(("width_mid",)) == {} and nonzero(("width_outer", "width_mid")) == {}
    outer = {"down.*.attn.out_proj", "down.*.ff.down_proj", "up.*.attn.out_proj", "up.*.ff.down_proj"}
    assert nonzero(("depth_outer",)) == {m: -1.0 for m in outer}
    assert nonzero(("depth_outer", "depth_mid")) == {m: -1.0 for m in outer | branches}
    prediction = c.predict(derivation, tensors, expected, ("width_outer",))
    assert prediction.exponent["init_rms"]["merge.proj"] == -0.5
    # the joint ray's crossed-fan init, not the per-axis product (which would give -1/2 here too)
    diagonal = c.predict(derivation, tensors, expected, ("width_outer", "width_mid"))
    assert diagonal.exponent["init_rms"]["merge.proj"] == 0.0
    # the zero-initialised output layer blocks every first-step change but its own
    assert prediction.zero["delta"] == set(tensors) - {"patch_out", "patch_out.proj"}
    zero_init = {f"{block}.*.{inner}" for block in ("down", "mid", "up")
                 for inner in ("attn.norm.linear", "attn.out_proj", "ff.norm.linear", "ff.down_proj")}
    assert prediction.zero["init_rms"] == zero_init | {"mapping.down_proj", "patch_out", "patch_out.proj"}
    assert prediction.exponent["delta"]["fourier"] is None
    assert [m for m, e in prediction.exponent["delta"].items() if e is None] == ["fourier"]


@pytest.mark.slow
def test_analysis_runs_on_real_records_with_zero_modules_checked_against_the_engine(tiny, engine, images,
                                                                                    tmp_path):
    out = tmp_path / "two_seeds"        # the slope check needs a standard error: a second seed beside the tiny run's
    shutil.copytree(tiny[0], out)
    options = dict(steps=1, batch=2, probe_batch=2, log=lambda line: None)
    c.run_sweep(images, out, engine, conditions=[("depth_mid",)], ratios=c.RATIOS, seeds=2, **options)
    records = [r for r in c.load_records(out) if r["condition"] == ["depth_mid"]]
    text = c.analysis_text(records, engine)
    assert "trace check=False: the graph-equals-model check did not run" in text
    assert "engine   depth_mid" in text and "standard depth_mid" in text and "criterion: " in text
    traced, derivation, _ = engine
    tensors = c.module_tensors(traced, hd.build_hdit(**hd.BASES))
    prediction = c.predict(derivation, tensors, validate.expected_quantities(derivation.graph), ("depth_mid",))
    zeros = {}
    for arm in c.ARMS:
        rs = [r for r in records if r["arm"] == arm]
        vary = c.varying_copies(rs, "delta")
        fits = {n: c.fit_module(by, varying=n in vary) for n, by in c.pooled(rs, "delta").items()}
        zeros[arm] = {n for n, f in fits.items() if f.status == "structural_zero"}
        assert f"zero: {'; '.join(sorted(zeros[arm]))}" in text
    assert "fourier" in zeros["engine"] and zeros["engine"] <= prediction.zero["delta"]
    assert zeros["engine"] == zeros["standard"]
    assert "change: fourier" not in text
