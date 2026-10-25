import copy
import subprocess
import sys

import pytest
import torch

from experiments.pretrained_base_coord import (analyse, finetune_build, parameter_coordinates, pretrain_build,
                                                validate_configuration, validate_results)


def test_parameter_coordinates_preserve_sparse_entries():
    delta = torch.tensor([[0.0, 0.0], [0.0, 4.0]])

    coordinates = parameter_coordinates(delta)

    assert coordinates.tolist() == [0.0, 0.0, 0.0, 4.0]
    assert coordinates.median().item() == 0.0
    assert coordinates.max().item() == 4.0


def test_coordinate_analysis_applies_engine_exponent_threshold():
    widths = [32, 64]
    seeds = [0, 1, 2]
    results = {
        seed: {
            width: {"metrics": {"hidden block": {"coordinate_median": width ** -0.5,
                                                   "expected": -0.5}}}
            for width in widths
        }
        for seed in seeds
    }

    report = analyse(results, widths, seeds)["hidden block"]

    assert report["slopes"] == pytest.approx([-0.5, -0.5, -0.5])
    assert report["ci95"] == pytest.approx([-0.5, -0.5])
    assert report["accept"] is True

    results[2][64]["metrics"]["hidden block"]["coordinate_median"] = 1.0
    assert analyse(results, widths, seeds)["hidden block"]["accept"] is False


def test_coordinate_analysis_rejects_missing_or_empty_metrics():
    results, widths, seeds, _ = production_grid()
    results[1][64]["metrics"].pop("hidden block")
    with pytest.raises(ValueError, match="incomplete metrics"):
        analyse(results, widths, seeds)

    results, widths, seeds, _ = production_grid()
    for seed in seeds:
        for width in widths:
            results[seed][width]["metrics"] = {}
    with pytest.raises(ValueError, match="at least one metric"):
        analyse(results, widths, seeds)


def production_grid():
    widths = [32, 64]
    seeds = [0, 1, 2]
    contract = {"metrics": {"parameter weight", "hidden block"}, "scales": {"block", "ln_f"},
                "pretrain_optimizer": "muon", "pretrain_directions": {"muon"},
                "pretrain_groups": 2, "adam_groups": 3}
    record = {"metrics": {name: {"rms": 0.5, "coordinate_median": 0.25,
                                  "coordinate_max": 1.0, "expected": -0.5}
                          for name in contract["metrics"]},
              "pretrain_scales": {"block": 1.0, "ln_f": 0.75}, "pretrain_updated": True,
              "finetune_updated": True, "pretrain_update": 0.1,
              "pretrain_optimizer": "muon", "pretrain_directions": ["muon"],
              "pretrain_groups": 2, "adam_groups": 3}
    results = {seed: {width: copy.deepcopy(record) for width in widths} for seed in seeds}
    return results, widths, seeds, {width: copy.deepcopy(contract) for width in widths}


def test_production_grid_validation_accepts_complete_measurements():
    results, widths, seeds, contracts = production_grid()

    validate_results(results, widths, seeds, contracts)


@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        (lambda record: record.update(pretrain_updated=False), "no base pretraining update"),
        (lambda record: record.update(finetune_updated=False), "no adapter fine-tuning update"),
        (lambda record: record.update(pretrain_optimizer="hyperp"), "wrong pretraining optimizer"),
        (lambda record: record.update(pretrain_directions=["adam"]), "wrong pretraining directions"),
        (lambda record: record.update(pretrain_groups=1), "wrong pretrain_groups"),
        (lambda record: record.update(adam_groups=1), "wrong adam_groups"),
        (lambda record: record["metrics"].pop("hidden block"), "incomplete metrics"),
        (lambda record: record.update(metrics={}), "incomplete metrics"),
        (lambda record: record["metrics"]["hidden block"].update(coordinate_median=float("nan")),
         "invalid coordinate_median"),
        (lambda record: record["metrics"]["hidden block"].update(rms=0.0), "invalid rms"),
        (lambda record: record["pretrain_scales"].pop("ln_f"), "incomplete pretraining scales"),
        (lambda record: record["pretrain_scales"].update(block=float("inf")),
         "invalid pretraining scale"),
    ],
)
def test_production_grid_validation_rejects_corrupt_cells(corrupt, message):
    results, widths, seeds, contracts = production_grid()
    corrupt(results[1][64])

    with pytest.raises(ValueError, match=message):
        validate_results(results, widths, seeds, contracts)


@pytest.mark.parametrize(("seeds", "widths"), [([0, 1], [32, 64]), ([0, 1, 2], [32])])
def test_production_grid_validation_rejects_incomplete_design(seeds, widths):
    results, _, _, contracts = production_grid()

    with pytest.raises(ValueError, match="production runs require"):
        validate_results(results, widths, seeds, contracts)


def test_pretraining_model_has_no_adapters_and_finetuning_freezes_base():
    base = pretrain_build(32, 1)
    adapted = finetune_build(32, 1)

    assert all(".A." not in name and ".B." not in name for name, _ in base.named_parameters())
    adapter_flags = [(".A." in name or ".B." in name, parameter.requires_grad)
                     for name, parameter in adapted.named_parameters()]
    assert any(is_adapter and trainable for is_adapter, trainable in adapter_flags)
    assert all(trainable == is_adapter for is_adapter, trainable in adapter_flags)


@pytest.mark.parametrize(("option", "message"),
                         [("--pretrain-steps", "pretrain-steps"), ("--finetune-steps", "finetune-steps")])
def test_cli_rejects_nonpositive_training_steps_before_writing(tmp_path, option, message):
    out = tmp_path / "result.json"
    command = [sys.executable, "-m", "experiments.pretrained_base_coord", "--arm", "muon",
               option, "0", "--out", str(out)]

    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)

    assert completed.returncode == 2
    assert message in completed.stderr
    assert not out.exists()


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [("--widths", "32", "at least two widths"), ("--widths", "32,32", "distinct positive"),
     ("--widths", "0,32", "distinct positive"), ("--seeds", "0,1", "exactly three distinct"),
     ("--seeds", "0,1,1", "exactly three distinct"), ("--batch", "0", "must be positive")],
)
def test_cli_rejects_invalid_design_before_writing(tmp_path, option, value, message):
    out = tmp_path / "result.json"
    command = [sys.executable, "-m", "experiments.pretrained_base_coord", "--arm", "muon",
               option, value, "--out", str(out)]

    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)

    assert completed.returncode == 2
    assert message in completed.stderr
    assert not out.exists()


@pytest.mark.parametrize(("option", "value"), [("--widths", "32"), ("--seeds", "0,1"), ("--batch", "0")])
def test_smoke_rejects_invalid_requested_design_before_writing(tmp_path, option, value):
    out = tmp_path / "result.json"
    command = [sys.executable, "-m", "experiments.pretrained_base_coord", "--arm", "muon", "--smoke",
               option, value, "--out", str(out)]

    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)

    assert completed.returncode == 2
    assert not out.exists()


@pytest.mark.parametrize(("option", "value"), [("--widths", ""), ("--seeds", "one")])
def test_cli_rejects_malformed_integer_lists_before_writing(tmp_path, option, value):
    out = tmp_path / "result.json"
    command = [sys.executable, "-m", "experiments.pretrained_base_coord", "--arm", "muon",
               option, value, "--out", str(out)]

    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)

    assert completed.returncode == 2
    assert "comma-separated list" in completed.stderr or "at least one integer" in completed.stderr
    assert "Traceback" not in completed.stderr
    assert not out.exists()
