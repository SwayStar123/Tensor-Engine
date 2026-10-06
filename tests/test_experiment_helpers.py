import copy

import torch

from experiments.anytime_eval import scale_level, set_alpha
from experiments.reporting import quadratic_optimum
from tensor_engine.torch_optim import EngineOptimizer


def test_quadratic_optimum_flags_extrapolation_and_keeps_grid_best():
    optimum = quadratic_optimum([0.5, 2 / 3, 0.8], [1.2, 1.1, 1.05])
    assert optimum.grid == 0.8
    assert optimum.fit is not None and optimum.fit > 0.8
    assert optimum.flag == "extrapolated"
    assert quadratic_optimum([0.5, 0.8], [1.0, 0.9]).flag == "fewer than 3 points"


def test_anytime_level_half_level_one_is_shipped_optimizer_bit_for_bit():
    """The level experiment's default overrides leave the shipped CPU update path unchanged."""
    parameter = torch.nn.Parameter(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    altered = torch.nn.Parameter(parameter.detach().clone())
    group = {"lr": 1.0, "sphere": True, "per": "matrix", "side": "out", "direction": "adam"}
    shipped = EngineOptimizer([{**group, "params": [parameter]}], lr_free=True, anytime=True)
    experiment = EngineOptimizer([{**copy.copy(group), "params": [altered]}], lr_free=True, anytime=True)
    set_alpha(experiment, 0.5)
    for step in range(3):
        gradient = torch.tensor([[0.2 + step, -0.3], [0.4, 0.1 - step]])
        parameter.grad = gradient.clone()
        altered.grad = gradient.clone()
        shipped.step()
        experiment.step()
        scale_level(experiment, 1.0)
        assert torch.equal(parameter, altered)
