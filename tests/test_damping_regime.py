import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments import damping_regime
from experiments import unit_scores_widths
from experiments._context import default_dtype
from tensor_engine import torch_ops


def test_innovation_ratio_has_a_proportional_null_and_detects_a_built_direction():
    retained = torch.tensor([1.0, -2.0, 3.0])
    null_ratio, threshold, null_detected = damping_regime.calibrated_innovation(4 * retained, retained)
    built_ratio, built_threshold, built_detected = damping_regime.calibrated_innovation(
        4 * retained + torch.tensor([2.0, 1.0, 0.0]), retained)

    assert null_ratio <= threshold
    assert not null_detected
    assert built_ratio > built_threshold
    assert built_detected


def test_calibrated_innovation_marks_zero_retained_energy_undefined():
    assert damping_regime.calibrated_innovation(torch.ones(3), torch.zeros(3)) == (
        None, None, damping_regime.NOT_EVALUATED)
    assert damping_regime.calibrated_innovation(torch.zeros(3), torch.zeros(3)) == (
        None, None, damping_regime.NOT_EVALUATED)


def test_calibrated_innovation_marks_a_zero_current_gradient_undefined():
    result = damping_regime.calibrated_innovation(torch.zeros(3), torch.ones(3))

    assert result == (None, None, damping_regime.NOT_EVALUATED)
    assert damping_regime.innovation_ratio(torch.zeros(3), torch.ones(3)) is None


def test_zero_innovation_gradient_still_validates_tensor_metadata():
    with pytest.raises(ValueError, match="matching gradient and retained tensors"):
        damping_regime.calibrated_innovation(torch.zeros(2), torch.ones(3))


def test_run_emits_calibrated_innovation_decisions():
    case = damping_regime.CASES["attention"]()
    derivation = damping_regime.derive_for(case.graph, damping_regime.ADAM)
    rules = damping_regime.parameterize(derivation, damping_regime.ADAM)

    result = damping_regime.run(case, derivation, rules, damping_regime.ADAM, 1, 0, 2, 0.02, 1.0)

    assert result["innovation:W_q"][0] <= result["innovation_threshold:W_q"][0]
    assert result["innovation_detected:W_q"][0] is False
    assert result["innovation:W_q"][1] > result["innovation_threshold:W_q"][1]
    assert result["innovation_detected:W_q"][1] is True
    group_names = [group["name"] for group in damping_regime.param_groups(
        damping_regime.GraphModel(case.graph, derivation, rules,
                                  damping_regime.Shape(case.base, {"width": 1.0}, case.depth)),
        0.02, 1.0, optimizer=damping_regime.ADAM)]
    for name in group_names:
        ratio = result[f"group_ratio:{name}"][0]
        assert np.isfinite(ratio)
        expected = "epsilon" if ratio < 1 else "gradient" if ratio > 1 else "boundary"
        assert result[f"group_regime:{name}"][0] == expected


def test_run_does_not_evaluate_a_zero_first_gradient(monkeypatch):
    case = damping_regime.CASES["attention"]()
    derivation = damping_regime.derive_for(case.graph, damping_regime.ADAM)
    rules = damping_regime.parameterize(derivation, damping_regime.ADAM)
    monkeypatch.setattr(damping_regime, "loss_fn", lambda logits, targets: logits[0].sum() * 0)

    result = damping_regime.run(case, derivation, rules, damping_regime.ADAM, 1, 0, 1, 0.02, 1.0)

    assert result["innovation:W_q"] == [None]
    assert result["innovation_threshold:W_q"] == [None]
    assert result["innovation_detected:W_q"] == [damping_regime.NOT_EVALUATED]


def test_damping_observer_bias_corrects_each_active_moment_at_its_own_age():
    first = torch.nn.Parameter(torch.zeros(2))
    second = torch.nn.Parameter(torch.zeros(2))
    observer = damping_regime.DampingObserver()
    optimizer = damping_regime.EngineOptimizer(
        [{"params": [first, second], "lr": 0.1, "eps": 2.0, "direction": "adam", "name": "pair"}],
        betas=(0.5, 0.75),
    )
    optimizer.register_step_post_hook(observer)
    first.grad = torch.tensor([3.0, 4.0])
    optimizer.step()
    optimizer.param_groups[0]["betas"] = (0.5, 0.25)
    first.grad = torch.tensor([1.0, 2.0])
    second.grad = torch.tensor([8.0, 4.0])
    optimizer.step()

    observation = observer.latest[id(optimizer.param_groups[0])]
    corrected = sum((optimizer.state[p]["v"].double() /
                     (1 - optimizer.state[p]["v_beta_product"])).sum().item() for p in (first, second))
    assert observation.ratio == pytest.approx((corrected / 4) ** 0.5 / 2)
    assert observation.entries == 4
    assert [optimizer.state[first]["t"], optimizer.state[second]["t"]] == [2, 1]


def test_damping_observer_requires_executed_bias_correction():
    group = {"name": "weight", "transform": damping_regime.ADAM.transform, "eps": 1.0}
    with pytest.raises(RuntimeError, match="executed moment states"):
        damping_regime.DampingObserver().observe(group, [{"v": torch.ones(2), "t": 1}])


def test_damping_observer_records_an_inactive_group():
    active = torch.nn.Parameter(torch.zeros(2))
    inactive = torch.nn.Parameter(torch.zeros(2))
    observer = unit_scores_widths.DampingHistory()
    optimizer = damping_regime.EngineOptimizer([
        {"params": [active], "lr": 0.1, "eps": 2.0, "direction": "adam", "name": "active"},
        {"params": [inactive], "lr": 0.1, "eps": 2.0, "direction": "adam", "name": "inactive"},
    ])
    optimizer.register_step_post_hook(observer)
    active.grad = torch.ones(2)

    optimizer.step()

    assert observer.history["inactive"] == [{"ratio": None, "regime": "inactive"}]
    first_active = observer.history["active"][0]
    assert first_active["ratio"] == pytest.approx(0.5)
    assert first_active["regime"] == "epsilon"

    active.grad = None
    inactive.grad = torch.ones(2)
    optimizer.step()

    assert observer.latest[id(optimizer.param_groups[0])].status == "inactive"
    assert observer.history["active"][1] == {"ratio": None, "regime": "inactive"}
    second_active = observer.history["inactive"][1]
    assert second_active["ratio"] == pytest.approx(0.5)
    assert second_active["regime"] == "epsilon"


def test_unit_scores_adam_result_records_every_named_group_and_step(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    assert unit_scores_widths.main([
        "--opt", "adam", "--ratios", "1", "--steps", "2", "--seeds", "1", "--eps", "1",
    ]) is None

    result = json.loads(next((tmp_path / "results").glob("unit_scores_widths_adam_*.json")).read_text())
    damping = result["runs"]["1.0"][0]["damping"]
    graph = unit_scores_widths.unit(lambda: unit_scores_widths.attention_graph(scale_heads=False), "scores")()
    optimizer, derivation, rules = unit_scores_widths.rules_for("adam", graph, False)
    model = damping_regime.GraphModel(graph, derivation, rules, damping_regime.Shape(
        unit_scores_widths.BASE, damping_regime._Ones({"width": 1.0}), {}))
    expected = [group["name"] for group in damping_regime.param_groups(
        model, unit_scores_widths.LR["adam"], 1.0, optimizer=optimizer)]
    for name in expected:
        observations = damping[name]
        assert [observation["regime"] for observation in observations] == [
            "epsilon" if observation["ratio"] < 1 else
            "gradient" if observation["ratio"] > 1 else "boundary"
            for observation in observations
        ]
        assert np.isfinite(observations[0]["ratio"]), name
        assert np.isfinite(observations[1]["ratio"]), name
    assert result["configuration"] == {
        "optimizer": "adam", "naive": False, "eps": 1.0, "steps": 2, "seeds": 1, "ratios": [1.0],
    }
    assert result["analysis"] == "exploratory"
    assert result["registered"] == {}


@pytest.mark.parametrize("arguments,writes_result", [
    (["--opt", "sgd"], False),
    (["--opt", "adam", "--naive"], True),
    (["--opt", "adam", "--ratios", "1", "2", "4"], True),
    (["--opt", "adam", "--seeds", "9"], True),
    (["--opt", "adam", "--steps", "3"], True),
    (["--opt", "adam", "--eps", "0.5"], True),
])
def test_unit_scores_noncanonical_runs_are_explicitly_exploratory(
        monkeypatch, tmp_path, capsys, arguments, writes_result):
    def cheap_run(graph, derivation, rules, optimizer, ratio, seed, steps, lr, eps, tokens, targets):
        return {"scores": [1.0] * (3 * steps + 1), "damping": {}}

    monkeypatch.setattr(unit_scores_widths, "finite_run", cheap_run)
    monkeypatch.chdir(tmp_path)

    unit_scores_widths.main(arguments)

    assert "exploratory configuration; registered classifications not evaluated" in capsys.readouterr().out
    results = list((tmp_path / "results").glob("unit_scores_widths_adam_*.json"))
    assert bool(results) == writes_result
    if writes_result:
        result = json.loads(results[0].read_text())
        assert result["analysis"] == "exploratory"
        assert result["registered"] == {}


def test_unit_scores_exact_registered_configuration_is_registered():
    canonical = unit_scores_widths.REGISTERED_CONFIGURATION

    assert unit_scores_widths.analysis_label(canonical, canonical) == "registered"


def test_unit_scores_registered_artifact_persists_registered_metadata(monkeypatch, tmp_path, capsys):
    def cheap_run(graph, derivation, rules, optimizer, ratio, seed, steps, lr, eps, tokens, targets):
        return {"scores": [1.0] * (3 * steps + 1), "damping": {}}

    monkeypatch.setattr(unit_scores_widths, "finite_run", cheap_run)
    monkeypatch.chdir(tmp_path)

    unit_scores_widths.main([
        "--opt", "adam", "--ratios", "1", "2", "4", "8", "16", "32", "64",
        "--steps", "4", "--seeds", "10", "--eps", "1",
    ])

    assert "registered configuration; regime classifications saved" in capsys.readouterr().out
    result = json.loads(next((tmp_path / "results").glob("unit_scores_widths_adam_*.json")).read_text())
    assert result["analysis"] == "registered"
    assert result["configuration"] == unit_scores_widths.REGISTERED_CONFIGURATION
    assert result["registered"] == unit_scores_widths.REGISTERED


def test_noncanonical_optimizer_settings_are_exploratory(monkeypatch, tmp_path, capsys):
    def empty_runs(case, d, rules, ratios, seeds, seed0, steps, opt_name, lr, eps):
        return {ratio: [{"g:W_q": [1.0] * steps}] for ratio in ratios}

    monkeypatch.setattr(damping_regime, "_configuration_runs", empty_runs)
    monkeypatch.setattr(damping_regime, "engine_columns", lambda *args: {})
    monkeypatch.setattr(damping_regime, "damping", lambda *args: SimpleNamespace(__str__=lambda self: ""))
    monkeypatch.chdir(tmp_path)

    status = damping_regime.main([
        "--case", "attention", "--ratios", "1", "2", "4", "--seeds", "1", "--steps", "1", "--lr", "0.1",
    ])

    assert status == 0
    assert "exploratory configuration; registered classifications not evaluated" in capsys.readouterr().out


def test_active_non_adam_group_is_not_observable():
    parameter = torch.nn.Parameter(torch.zeros(2))
    observer = damping_regime.DampingObserver()
    optimizer = damping_regime.EngineOptimizer([
        {"params": [parameter], "lr": 0.1, "eps": 1.0, "direction": "muon", "name": "weight"},
    ])
    optimizer.register_step_post_hook(observer)
    parameter.grad = torch.ones(2)

    optimizer.step()

    observation = observer.latest[id(optimizer.param_groups[0])]
    assert observation.status == "not_observable"
    assert observation.ratio is None


def test_mixed_transform_run_observes_only_defined_damping_statistics():
    case = damping_regime.CASES["attention"]()
    derivation = damping_regime.derive_for(case.graph, damping_regime.MUON)
    rules = damping_regime.parameterize(derivation, damping_regime.MUON)

    result = damping_regime.run(case, derivation, rules, damping_regime.MUON, 1, 0, 1, 0.02, 1.0)

    assert "group_ratio:W_q__0" not in result
    assert "group_regime:W_q__0" not in result
    assert "ratio:W_q" not in result
    assert np.isfinite(result["group_ratio:ln_attn__0"][0])
    assert result["group_regime:ln_attn__0"][0] in ("epsilon", "gradient", "boundary")


@pytest.mark.parametrize("option,value", [
    ("--ratios", ("1", "2", "4")),
    ("--seeds", ("9",)),
    ("--seed0", ("1",)),
    ("--steps", ("9",)),
])
def test_noncanonical_configuration_is_only_exploratory(monkeypatch, tmp_path, capsys, option, value):
    def empty_runs(case, d, rules, ratios, seeds, seed0, steps, opt_name, lr, eps):
        return {ratio: [{"g:W_q": [1.0] * steps}] for ratio in ratios}

    monkeypatch.setattr(damping_regime, "_configuration_runs", empty_runs)
    monkeypatch.setattr(damping_regime, "engine_columns", lambda *args: {})
    monkeypatch.setattr(damping_regime, "damping", lambda *args: SimpleNamespace(__str__=lambda self: ""))
    monkeypatch.chdir(tmp_path)
    arguments = ["--case", "attention", option, *value]

    status = damping_regime.main(arguments)

    output = capsys.readouterr().out
    assert status == 0
    assert "exploratory configuration; registered classifications not evaluated" in output
    assert "== registered predictions" not in output
    assert "PASS" not in output
    assert "EXPECTED-FAIL" not in output


@pytest.mark.parametrize("case", damping_regime.REGISTERED_CASES)
def test_registered_configuration_requires_case_and_every_registered_dimension(case):
    canonical = {"case": case, **damping_regime.REGISTERED_CONFIGURATION}

    assert damping_regime.analysis_label(canonical, canonical) == "registered"
    for key, value in {
        "case": "deepseek_v4", "optimizer": "muon", "lr": 0.1, "eps": 0.5,
        "ratios": [1, 2, 4], "seeds": 9, "seed0": 1, "steps": 9,
    }.items():
        assert damping_regime.analysis_label({**canonical, key: value}, canonical) == "exploratory"


def test_deepseek_default_configuration_is_exploratory(monkeypatch, tmp_path):
    def empty_runs(case, d, rules, ratios, seeds, seed0, steps, opt_name, lr, eps):
        return {ratio: [{"g:collapse.base": [1.0] * steps}] for ratio in ratios}

    monkeypatch.setattr(damping_regime, "_configuration_runs", empty_runs)
    monkeypatch.setattr(damping_regime, "engine_columns", lambda *args: {})
    monkeypatch.setattr(damping_regime, "damping", lambda *args: SimpleNamespace(__str__=lambda self: ""))
    monkeypatch.setattr(damping_regime, "derive_for", lambda *args: SimpleNamespace())
    monkeypatch.setattr(damping_regime, "parameterize", lambda *args: {})
    monkeypatch.setitem(damping_regime.CASES, "deepseek_v4", lambda: SimpleNamespace(
        graph=None, gauge=None, params=("collapse.base",)))
    monkeypatch.chdir(tmp_path)

    assert damping_regime.main(["--case", "deepseek_v4"]) == 0
    result = json.loads(next((tmp_path / "results").glob("damping_regime_deepseek_v4_*.json")).read_text())
    assert result["analysis"] == "exploratory"
    assert result["configuration"]["case"] == "deepseek_v4"
    assert result["registered"] == {}


def test_registered_artifact_contains_only_regime_classification(monkeypatch, tmp_path):
    def empty_runs(case, d, rules, ratios, seeds, seed0, steps, opt_name, lr, eps):
        return {ratio: [{"g:W_q": [1.0] * steps}] for ratio in ratios}

    monkeypatch.setattr(damping_regime, "_configuration_runs", empty_runs)
    monkeypatch.setattr(damping_regime, "engine_columns", lambda *args: {})
    monkeypatch.setattr(damping_regime, "damping", lambda *args: SimpleNamespace(__str__=lambda self: ""))
    monkeypatch.chdir(tmp_path)

    assert damping_regime.main(["--case", "attention"]) == 0
    result = json.loads(next((tmp_path / "results").glob("damping_regime_attention_*.json")).read_text())
    assert result["analysis"] == "registered"
    assert result["registered"] == {
        "statistic": "sqrt(mean(v_hat)) / eps", "boundary": 1.0,
        "below": "epsilon", "above": "gradient", "equal": "boundary",
    }


def test_main_restores_process_global_torch_state():
    dtype = torch.get_default_dtype()
    encodings = dict(torch_ops.ENCODINGS)

    assert damping_regime.main([
        "--case", "attention", "--ratios", "1", "2", "4", "--seeds", "1", "--steps", "1", "--lr", "0.1",
    ]) == 0

    assert torch.get_default_dtype() == dtype
    assert torch_ops.ENCODINGS == encodings


def test_one_hot_encoding_follows_computation_dtype():
    with default_dtype(torch.float64):
        encoded = torch_ops.ENCODINGS["one_hot"].build(torch.tensor([[0, 1]]), 2)

    assert encoded.dtype == torch.float64
