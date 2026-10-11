"""Batch/duration transfer for transforms that normalise after momentum."""
import math
import statistics
from dataclasses import replace

import pytest
import torch

from tensor_engine import MUON, Mono, TrainingScale, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

from tensor_engine.model_zoo.models import mlp


GRAPH = mlp(biases=False)
DERIVATION = derive_for(GRAPH, MUON)
BASE = {"in": 3, "hidden": 3, "out": 3}


def _noise_with_decay_run(seed, batch, tokens, old_beta_rule=False):
    """Finite-horizon pure noise with coupled decay, through the shipped coefficient and group path."""
    torch.manual_seed(seed)
    rules = parameterize(DERIVATION, MUON, training=TrainingScale())
    if old_beta_rule:
        rules["W_h1"] = replace(rules["W_h1"], one_minus_beta=Mono.of(batch=1, tokens=-1))
    shape = Shape(BASE, {"width": 1, "batch": batch / 4, "tokens": tokens / 512}, {})
    model = GraphModel(GRAPH, DERIVATION, rules, shape).double()
    groups = param_groups(model, 0.01, 1e-10, optimizer=MUON, base_weight_decay=0.1)
    group = next(group for group in groups if group["name"] == "W_h1__0")
    weight = group["params"][0]
    weight.data.zero_()
    beta_factor = rules["W_h1"].one_minus_beta.value(shape.ratios)
    optimizer = EngineOptimizer([group], momentum=1 - 0.1 * beta_factor)
    tail = []
    for step in range(tokens // batch):
        weight.grad = torch.randn(batch, *weight.shape, dtype=weight.dtype).mean(dim=0)
        optimizer.step()
        if step >= tokens // batch // 2:
            tail.append(float(weight.square().mean().detach()))
    return statistics.fmean(tail)


def _discrepancy(left, right):
    return abs(math.log(statistics.fmean(left) / statistics.fmean(right)))


@pytest.mark.slow
def test_fixed_beta_finite_horizon_energy_regression_and_held_out_old_rule_controls():
    """Shipped-path finite-horizon regression with a factor-two tolerance, no calibrated rate."""
    conditions = ((4, 512), (16, 512), (4, 2048))

    def sample(condition, seeds, old=False):
        batch, tokens = condition
        return [_noise_with_decay_run(seed, batch, tokens, old) for seed in seeds]

    reference = sample(conditions[0], range(3))
    held_out_reference = sample(conditions[0], range(3, 6))
    tolerance = math.log(2)
    for condition in conditions[1:]:
        transfer = sample(condition, range(3))
        assert _discrepancy(transfer, reference) < tolerance
        old_rule_transfer = sample(condition, range(3, 6), old=True)
        assert _discrepancy(old_rule_transfer, held_out_reference) > tolerance


def test_negative_controls_execute_on_held_out_seeds(monkeypatch):
    calls = []

    def run(seed, batch, tokens, old_beta_rule=False):
        calls.append((seed, batch, tokens, old_beta_rule))
        return 4.0 if old_beta_rule else 1.0

    monkeypatch.setattr(__name__ + "._noise_with_decay_run", run)
    test_fixed_beta_finite_horizon_energy_regression_and_held_out_old_rule_controls()
    assert {call for call in calls if call[3]} == {
        (seed, batch, tokens, True)
        for seed in range(3, 6)
        for batch, tokens in ((16, 512), (4, 2048))
    }
    assert len(calls) == 18
