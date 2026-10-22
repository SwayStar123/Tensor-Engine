import pytest
import torch

from experiments.damping_observation import DampingObservation, DampingObserver, validate_damping_history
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

    observation = observer.latest["pair"]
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

    assert observer.latest["active"].status == "not_observable"
    assert observer.latest["inactive"].status == "inactive"


@pytest.mark.parametrize("gradient", [torch.zeros(2), torch.tensor([3.0, 4.0])], ids=["zero-moment", "nonzero-moment"])
def test_zero_epsilon_is_explicitly_not_evaluated(gradient):
    parameter = torch.nn.Parameter(torch.zeros(2))
    observer = DampingObserver()
    optimizer = EngineOptimizer(
        [{"params": [parameter], "lr": 0.1, "eps": 0.0, "direction": "adam", "name": "weight"}],
        betas=(0.0, 0.0),
    )
    optimizer.register_step_post_hook(observer)
    parameter.grad = gradient

    optimizer.step()

    observation = observer.latest["weight"]
    assert (observation.status, observation.ratio, observation.entries, observation.classification) == (
        "not_evaluated", None, 2, "NOT_EVALUATED")


def test_partially_active_group_uses_only_currently_active_entries():
    first = torch.nn.Parameter(torch.zeros(2))
    second = torch.nn.Parameter(torch.zeros(2))
    observer = DampingObserver()
    optimizer = EngineOptimizer(
        [{"params": [first, second], "lr": 0.1, "eps": 2.0, "direction": "adam", "name": "pair"}],
        betas=(0.0, 0.0),
    )
    optimizer.register_step_post_hook(observer)
    first.grad = torch.ones(2)
    second.grad = torch.full((2,), 1000.0)
    optimizer.step()
    first.grad = torch.tensor([3.0, 4.0])
    second.grad = None

    optimizer.step()

    observation = observer.latest["pair"]
    assert observation.ratio == pytest.approx(((9 + 16) / 2) ** 0.5 / 2)
    assert observation.entries == 2
    assert optimizer.state[second]["t"] == 1


@pytest.mark.parametrize(
    "history,match",
    [
        ([{"a": DampingObservation("observed", 0.5, 1)}], "missing groups.*b"),
        ([{"a": DampingObservation("observed", 0.5, 1), "b": DampingObservation("inactive")}],
         "step 1, parameter group 'b': inactive"),
        ([{"a": DampingObservation("observed", 0.5, 1), "b": DampingObservation("not_observable")}],
         "step 1, parameter group 'b': not_observable"),
        ([{"a": DampingObservation("observed", 0.5, 1), "b": DampingObservation("not_evaluated", entries=1)}],
         "step 1, parameter group 'b': not_evaluated"),
        ([{"a": DampingObservation("observed", 0.5, 1), "b": DampingObservation("observed", 2.0, 1),
           "extra": DampingObservation("observed", 1.0, 1)}], "extra groups.*extra"),
    ],
)
def test_history_validation_rejects_malformed_group_step_grid(history, match):
    with pytest.raises(RuntimeError, match=match):
        validate_damping_history(history, ["a", "b"], 1)


def test_history_validation_rejects_a_missing_step():
    with pytest.raises(RuntimeError, match="has 1 steps; expected 2"):
        validate_damping_history([{"weight": DampingObservation("observed", 1.0, 2)}], ["weight"], 2)


def test_history_validation_accepts_real_observations_from_every_step():
    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = EngineOptimizer(
        [{"params": [parameter], "lr": 0.1, "eps": 1.0, "direction": "adam", "name": "weight"}],
        betas=(0.0, 0.0),
    )
    observer = DampingObserver()
    history = []
    for gradient in (torch.ones(2), torch.full((2,), 2.0)):
        parameter.grad = gradient
        optimizer.step()
        history.append(observer.sample(optimizer))

    validate_damping_history(history, ["weight"], 2)
    assert [step["weight"].ratio for step in history] == pytest.approx([1.0, 2.0])
