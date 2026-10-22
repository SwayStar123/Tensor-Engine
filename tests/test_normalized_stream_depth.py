import math
from types import SimpleNamespace

import pytest
import torch

from experiments import normalized_stream_depth as experiment
from tensor_engine.model_zoo.models import prenorm_mlp_stack


@pytest.mark.parametrize("arm", experiment.ARMS)
def test_rules_are_asserted_for_each_arm(monkeypatch, arm):
    experiment.build_case(8, 4, 0, arm)
    parameterize = experiment.parameterize

    def wrong_rules(*args, **kwargs):
        rules = parameterize(*args, **kwargs)
        rule = rules["W_a"]
        rules["W_a"] = SimpleNamespace(init_std=experiment.Mono(), lr=rule.lr, eps=rule.eps)
        return rules

    monkeypatch.setattr(experiment, "parameterize", wrong_rules)
    with pytest.raises(AssertionError, match="W_a"):
        experiment.build_case(8, 4, 0, arm)


@pytest.mark.parametrize("arm", experiment.ARMS)
def test_embedding_and_readout_stay_frozen(arm):
    model, x, groups, _ = experiment.build_case(8, 4, 0, arm)
    frozen = {group["name"]: group for group in groups
              if group["name"].rsplit("__", 1)[0] in {"W_e", "W_out"}}
    assert {name.rsplit("__", 1)[0] for name in frozen} == {"W_e", "W_out"}
    before = {}
    for name, group in frozen.items():
        assert group["lr"] == 0
        before[name] = [param.detach().clone() for param in group["params"]]
    optimizer = experiment.EngineOptimizer(groups, betas=(0.9, 0.99))
    experiment._one_step(model, x, optimizer)
    for name, group in frozen.items():
        for old, param in zip(before[name], group["params"], strict=True):
            assert torch.equal(old.view(torch.uint8), param.detach().view(torch.uint8))


def test_depth_independent_rates_only_rescale_block_groups():
    _, _, half, _ = experiment.build_case(8, 4, 0, "alpha_half")
    _, _, independent, _ = experiment.build_case(8, 4, 0, "depth_independent_rates")
    half = {group["name"]: group for group in half}
    independent = {group["name"]: group for group in independent}
    assert half.keys() == independent.keys()
    assert {name.rsplit("__", 1)[0] for name in half} == {"W_e", "W_out", "step", "W_a", "W_b"}
    for name, group in half.items():
        factor = math.sqrt(4) if name.rsplit("__", 1)[0] in {"step", "W_a", "W_b"} else 1
        assert independent[name]["lr"] == group["lr"] * factor


@pytest.mark.parametrize("arm", experiment.ARMS)
def test_run_case_moves_and_responds_to_learning_rate(arm):
    full = experiment.run_case(8, 4, 0, arm)
    half = experiment.run_case(8, 4, 0, arm, lr_factor=0.5)
    for result in (full, half):
        for name in ("movement_1", "own_change"):
            assert math.isfinite(result[name]) and result[name] > 0
        assert math.isfinite(result["local_coherence_over_L"])
        assert "coherence_over_L" not in result
    assert full["movement_1"] != pytest.approx(half["movement_1"])


@pytest.mark.parametrize("options, message", [
    ({"seeds": 0}, "seeds must be at least 1"),
    ({"depths": [4]}, "depths must be at least two distinct"),
    ({"depths": [4, 4]}, "depths must be at least two distinct"),
    ({"base_lr": 0}, "base_lr must be finite and positive"),
    ({"base_lr": -1}, "base_lr must be finite and positive"),
])
def test_measurement_rejects_invalid_inputs(options, message):
    with pytest.raises(ValueError, match=message):
        experiment.measurement(**options)


@pytest.mark.parametrize("options", [{"gain": True}, {"final_gain": True},
                                      {"gain": True, "final_gain": True}])
def test_normalized_stream_rejects_gains(options):
    with pytest.raises(ValueError, match="normalized stream does not support gain or final_gain"):
        prenorm_mlp_stack(stream="normalized", **options)


def test_output_identifies_base_learning_rate(capsys):
    base_lr = 0.0123
    results = experiment.measurement(widths=[8], depths=[2, 4], seeds=1, base_lr=base_lr)
    experiment.print_rules(base_lr)
    experiment.print_measurement(results)
    lines = capsys.readouterr().out.splitlines()
    rules = [line for line in lines if line.startswith("RULE ")]
    summaries = [line for line in lines if line.startswith("SUMMARY ")]
    assert rules and summaries
    assert all("base_lr=0.0123" in line for line in rules + summaries)


def test_movement_fits_distinguishes_finite_correction_from_power_law():
    depths = [16, 32, 64, 128, 256]
    finite = [0.8 + 0.4 / math.sqrt(depth) for depth in depths]
    power = [1.2 * depth ** -0.08 for depth in depths]
    finite_fit = experiment.movement_fits(depths, finite)
    power_fit = experiment.movement_fits(depths, power)
    assert finite_fit["finite_holdout_error"] < finite_fit["power_holdout_error"] * 0.01
    assert finite_fit["finite_limit"] == pytest.approx(0.8)
    assert power_fit["power_holdout_error"] < power_fit["finite_holdout_error"] * 0.01
    assert power_fit["power_exponent"] == pytest.approx(-0.08)


def test_bootstrap_fits_resamples_seed_trajectories():
    depths = [16, 32, 64, 128, 256]
    rows = []
    for depth in depths:
        center = 0.8 + 0.4 / math.sqrt(depth)
        samples = [center - 0.002, center, center + 0.002]
        rows.append({"depth": depth, "samples": {"movement_1": samples}})
    result = experiment.bootstrap_fits(rows, resamples=100, seed=4)
    assert result["finite_win_fraction"] == 1.0
    assert result["power_win_fraction"] == 0.0


def test_drift_fit_printer_is_separate(capsys):
    results = [{"width": 64, "arm": "alpha_half", "base_lr": 0.05,
                "fits": {"finite_limit": 0.125, "finite_holdout_error": 0.003}}]
    experiment.print_drift_fits(results)
    assert capsys.readouterr().out == (
        "FIT arm=alpha_half n=64 base_lr=0.05 finite_limit=0.125 "
        "finite_holdout_error=0.003\n")
