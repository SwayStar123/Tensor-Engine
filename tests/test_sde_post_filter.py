"""Batch/duration transfer for transforms that normalise after momentum."""
import math
import statistics
from dataclasses import replace

import pytest
import torch

from tensor_engine import MUON, Mono, TrainingScale, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

from .models import mlp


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
def test_fixed_beta_factors_preserve_post_filter_finite_horizon_noise_and_old_rule_fails():
    """A held-out transfer check with the actual statistic calibrated at familywise alpha = 0.05."""
    conditions = ((4, 512), (16, 512), (4, 2048))
    ensemble = 3
    calibration_replicates = 19

    def sample(start, condition, old=False):
        batch, tokens = condition
        return [_noise_with_decay_run(seed, batch, tokens, old) for seed in range(start, start + ensemble)]

    # Each replicate is the same family maximum tested below, under the fixed-beta transfer null.
    # The maximum of 19 independent replicates is a predeclared rank cutoff at alpha = 1 / 20.
    null = []
    seed = 0
    for _ in range(calibration_replicates):
        reference = sample(seed, conditions[0])
        batch = sample(seed + ensemble, conditions[1])
        duration = sample(seed + 2 * ensemble, conditions[2])
        null.append(max(_discrepancy(batch, reference), _discrepancy(duration, reference)))
        seed += 3 * ensemble
    cutoff = max(null)

    reference = sample(seed, conditions[0])
    batch = sample(seed + ensemble, conditions[1])
    duration = sample(seed + 2 * ensemble, conditions[2])
    assert max(_discrepancy(batch, reference), _discrepancy(duration, reference)) < cutoff

    old_batch = sample(seed + 3 * ensemble, conditions[1], old=True)
    old_duration = sample(seed + 4 * ensemble, conditions[2], old=True)
    assert _discrepancy(old_batch, reference) > cutoff
    assert _discrepancy(old_duration, reference) > cutoff
