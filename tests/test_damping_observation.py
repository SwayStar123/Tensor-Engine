import pytest
import torch

from experiments.damping_observation import DampingObserver
from tensor_engine import ADAM
from tensor_engine.torch_optim import EngineOptimizer


def test_damping_observer_bias_corrects_each_active_moment_at_its_executed_age():
    first = torch.nn.Parameter(torch.zeros(2))
    second = torch.nn.Parameter(torch.zeros(2))
    observer = DampingObserver()
    optimizer = EngineOptimizer(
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
    group = {"name": "weight", "transform": ADAM.transform, "eps": 1.0}

    with pytest.raises(RuntimeError, match="executed moment states"):
        DampingObserver().observe(group, [{"v": torch.ones(2), "t": 1}])


def test_damping_observer_distinguishes_inactive_and_not_observable_groups():
    active = torch.nn.Parameter(torch.zeros(2))
    inactive = torch.nn.Parameter(torch.zeros(2))
    observer = DampingObserver()
    optimizer = EngineOptimizer([
        {"params": [active], "lr": 0.1, "eps": 1.0, "direction": "muon", "name": "active"},
        {"params": [inactive], "lr": 0.1, "eps": 1.0, "direction": "adam", "name": "inactive"},
    ])
    optimizer.register_step_post_hook(observer)
    active.grad = torch.ones(2)

    optimizer.step()

    assert observer.latest[id(optimizer.param_groups[0])].status == "not_observable"
    assert observer.latest[id(optimizer.param_groups[1])].status == "inactive"
