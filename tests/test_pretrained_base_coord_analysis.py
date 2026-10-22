import copy

import pytest
import torch

from experiments.pretrained_base_coord import analyse, parameter_coordinates, validate_results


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
              "pretrain_scales": {"block": 1.0, "ln_f": 0.75}, "updated": True,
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
        (lambda record: record.update(updated=False), "produced no update"),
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
