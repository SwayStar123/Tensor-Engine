import pytest
import torch
from torch import nn

from experiments import sphere_step_rank as S
from tensor_engine.calculus import Identity
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine import SGD


def _optimizer(cls, parameter, sphere):
    return cls([{"optimizer": SGD, 
        "params": [parameter],
        "betas": (0.9, 0.99),
        "lr": 0.25,
        "transform": Identity(),
        "sphere": sphere,
        "step": "normalized",
        "per": "matrix",
        "out_ndim": 1,
        "side": "in",
        "name": "matrix",
    }], momentum=None)


def test_spectral_counterfactual_rescales_only_normalized_sphere_groups():
    parameter = nn.Parameter(torch.randn(4, 3))
    spectral = _optimizer(S.SpectralSphereOptimizer, parameter, True)
    group = spectral.param_groups[0]
    gradient = torch.diag(torch.tensor([4.0, 2.0, 1.0])).new_zeros(4, 3)
    gradient[:3, :3] = torch.diag(torch.tensor([4.0, 2.0, 1.0]))
    radius = torch.tensor(6.0)
    direction = spectral._direction(group, {"t": 1, "radius": radius}, gradient, parameter.detach())
    assert torch.linalg.matrix_norm(direction, ord=2).item() == pytest.approx(6 / 3**0.5)

    unconstrained = nn.Parameter(torch.randn(4, 3))
    counterfactual = _optimizer(S.SpectralSphereOptimizer, unconstrained, False)
    shipped = _optimizer(EngineOptimizer, nn.Parameter(unconstrained.detach().clone()), False)
    state_a = {"t": 1}
    state_b = {"t": 1}
    actual = counterfactual._direction(counterfactual.param_groups[0], state_a, gradient, unconstrained.detach())
    expected = shipped._direction(shipped.param_groups[0], state_b, gradient, unconstrained.detach())
    assert torch.equal(actual, expected)
