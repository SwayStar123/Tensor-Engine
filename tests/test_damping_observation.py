import json

import pytest
import torch

from experiments.damping_observation import DampingObservation, DampingObserver, damping_history_json, validate_damping_history
from tensor_engine import ADAM, MUON
from tensor_engine.calculus import Assignment
from tensor_engine.torch_optim import EngineOptimizer


def test_damping_observer_bias_corrects_each_active_moment_at_its_executed_age():
    first = torch.nn.Parameter(torch.zeros(2))
    second = torch.nn.Parameter(torch.zeros(2))
    observer = DampingObserver()
    optimizer = EngineOptimizer(
        [{"optimizer": ADAM, "betas": (0.5, 0.75), "params": [first, second], "lr": 0.1, "eps": 2.0, "direction": "adam", "name": "pair"}],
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
    mixed = Assignment([(lambda param, _geometry: param.name == "active", MUON, None),
                        (lambda _param, _geometry: True, ADAM, None)], "active_muon")
    optimizer = EngineOptimizer([
        {"optimizer": mixed, "betas": (0.9, 0.99), "params": [active], "lr": 0.1, "eps": 1.0, "direction": "muon", "name": "active"},
        {"optimizer": mixed, "betas": (0.9, 0.99), "params": [inactive], "lr": 0.1, "eps": 1.0, "direction": "adam", "name": "inactive"},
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
        [{"optimizer": ADAM, "betas": (0.0, 0.0), "params": [parameter], "lr": 0.1, "eps": 0.0, "direction": "adam", "name": "weight"}],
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
        [{"optimizer": ADAM, "betas": (0.0, 0.0), "params": [first, second], "lr": 0.1, "eps": 2.0, "direction": "adam", "name": "pair"}],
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
        [{"optimizer": ADAM, "betas": (0.0, 0.0), "params": [parameter], "lr": 0.1, "eps": 1.0, "direction": "adam", "name": "weight"}],
    )
    observer = DampingObserver()
    history = []
    for gradient in (torch.ones(2), torch.full((2,), 2.0)):
        parameter.grad = gradient
        optimizer.step()
        history.append(observer.sample(optimizer))

    validate_damping_history(history, ["weight"], 2)
    assert [step["weight"].ratio for step in history] == pytest.approx([1.0, 2.0])


@pytest.mark.parametrize(
    "observation,match",
    [
        (DampingObservation("observed", -0.5, 1), "step 1, parameter group 'a': negative ratio"),
        (DampingObservation("observed", 0.5, 0), "step 1, parameter group 'a': entries 0 is not a positive integer"),
        (DampingObservation("observed", 0.5, -2), "entries -2 is not a positive integer"),
        (DampingObservation("observed", 0.5, 1.5), "entries 1.5 is not a positive integer"),
        (DampingObservation("observed", 0.5, True), "entries True is not a positive integer"),
    ],
)
def test_history_validation_rejects_invalid_ratio_or_entries(observation, match):
    with pytest.raises(RuntimeError, match=match):
        validate_damping_history([{"a": observation}], ["a"], 1)


# Regression pin of the classifier's convention (`DampingObservation.classification`): sqrt(v_hat) / eps = 1, the entry
# equal to the damping, is the boundary; not an engine coefficient.
@pytest.mark.parametrize(
    "ratio,expected",
    [(0.999999, "epsilon_dominant"), (1.0, "boundary"), (1.000001, "gradient_dominant"),
     (0.0, "epsilon_dominant")],
)
def test_preregistered_boundary_classes(ratio, expected):
    observation = DampingObservation("observed", ratio, 1)
    validate_damping_history([{"a": observation}], ["a"], 1)
    assert observation.classification == expected


def test_history_json_round_trips_status_ratio_entries_and_classification_per_group_and_step():
    history = [
        {"low": DampingObservation("observed", 0.5, 3), "edge": DampingObservation("observed", 1.0, 2),
         "high": DampingObservation("observed", 4.0, 1), "off": DampingObservation("inactive"),
         "other": DampingObservation("not_observable"), "zero": DampingObservation("not_evaluated", entries=5)},
    ]

    loaded = json.loads(json.dumps(damping_history_json(history)))

    assert loaded == [{
        "low": {"status": "observed", "ratio": 0.5, "entries": 3, "classification": "epsilon_dominant"},
        "edge": {"status": "observed", "ratio": 1.0, "entries": 2, "classification": "boundary"},
        "high": {"status": "observed", "ratio": 4.0, "entries": 1, "classification": "gradient_dominant"},
        "off": {"status": "inactive", "ratio": None, "entries": 0, "classification": "NOT_EVALUATED"},
        "other": {"status": "not_observable", "ratio": None, "entries": 0, "classification": "NOT_EVALUATED"},
        "zero": {"status": "not_evaluated", "ratio": None, "entries": 5, "classification": "NOT_EVALUATED"},
    }]
