"""Batch/duration transfer for transforms that normalise after momentum."""
import math
import statistics
from dataclasses import replace

import pytest
import torch
from scipy.stats import t

from tensor_engine import MUON, Mono, TrainingScale, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

from .models import mlp


GRAPH = mlp(biases=False)
DERIVATION = derive_for(GRAPH, MUON)
BASE = {"in": 16, "hidden": 16, "out": 16}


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


def _welch_log_test(reference, transfer):
    """Test the shared-geometric-mean null without assuming equal variances."""
    left = [math.log(value) for value in reference]
    right = [math.log(value) for value in transfer]
    left_var = statistics.variance(left) / len(left)
    right_var = statistics.variance(right) / len(right)
    standard_error = math.sqrt(left_var + right_var)
    statistic = (statistics.fmean(right) - statistics.fmean(left)) / standard_error
    degrees = (left_var + right_var) ** 2 / (
        left_var**2 / (len(left) - 1) + right_var**2 / (len(right) - 1)
    )
    ratio = math.exp(statistics.fmean(right) - statistics.fmean(left))
    return ratio, float(2 * t.sf(abs(statistic), degrees))


@pytest.mark.slow
def test_fixed_beta_primary_batch_null_and_held_out_old_rule_controls():
    """The predeclared batch test uses Holm's .025 cutoff; duration is secondary."""
    conditions = ((4, 512), (16, 512), (4, 2048))

    def sample(condition, seeds, old=False):
        batch, tokens = condition
        return [_noise_with_decay_run(seed, batch, tokens, old) for seed in seeds]

    reference = sample(conditions[0], range(3))
    held_out_reference = sample(conditions[0], range(3, 6))
    batch_ratio, batch_p = _welch_log_test(reference, sample(conditions[1], range(3)))
    duration_ratio, duration_p = _welch_log_test(reference, sample(conditions[2], range(3)))
    assert 0.6 < batch_ratio < 0.75
    assert batch_p < 0.025
    assert 0.9 < duration_ratio < 1.1
    assert duration_p > 0.05

    old_batch_ratio, old_batch_p = _welch_log_test(
        held_out_reference, sample(conditions[1], range(3, 6), old=True)
    )
    old_duration_ratio, old_duration_p = _welch_log_test(
        held_out_reference, sample(conditions[2], range(3, 6), old=True)
    )
    assert old_batch_ratio < 0.3
    assert old_batch_p < 0.01
    assert old_duration_ratio > 4
    assert old_duration_p < 0.01


def test_negative_controls_execute_on_held_out_seeds(monkeypatch):
    calls = []

    def run(seed, batch, tokens, old_beta_rule=False):
        calls.append((seed, batch, tokens, old_beta_rule))
        scale = 1 + seed / 100
        if old_beta_rule:
            return scale * (0.2 if batch == 16 else 4.5)
        if batch == 16:
            return scale * 0.67
        return scale

    monkeypatch.setattr(__name__ + "._noise_with_decay_run", run)
    test_fixed_beta_primary_batch_null_and_held_out_old_rule_controls()
    assert {call for call in calls if call[3]} == {
        (seed, batch, tokens, True)
        for seed in range(3, 6)
        for batch, tokens in ((16, 512), (4, 2048))
    }
    assert len(calls) == 18
