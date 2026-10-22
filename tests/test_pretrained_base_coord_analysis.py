import pytest
import torch

from experiments.pretrained_base_coord import analyse, parameter_coordinates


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
