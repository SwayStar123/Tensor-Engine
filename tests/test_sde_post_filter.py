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


def _paired_log_effect(reference, transfer, confidence=0.95):
    """Return a geometric-mean ratio, paired-t p-value, and effect interval."""
    if len(reference) != len(transfer) or len(reference) < 2:
        raise ValueError("paired effects require equal sample counts of at least two")
    differences = [math.log(right / left) for left, right in zip(reference, transfer)]
    mean = statistics.fmean(differences)
    standard_error = statistics.stdev(differences) / math.sqrt(len(differences))
    degrees = len(differences) - 1
    critical = float(t.ppf((1 + confidence) / 2, degrees))
    statistic = math.copysign(math.inf, mean) if standard_error == 0 else mean / standard_error
    interval = (math.exp(mean - critical * standard_error), math.exp(mean + critical * standard_error))
    return math.exp(mean), float(2 * t.sf(abs(statistic), degrees)), interval


def test_paired_log_test_has_declared_operating_point_false_positive_rate():
    """Check the paired detector's size at the predeclared 12-pair operating point."""
    generator = torch.Generator().manual_seed(8172)
    repetitions = 50_000
    pairs = 12
    # Shared variation represents seed difficulty; independent terms represent condition noise.
    shared = torch.randn(repetitions, pairs, generator=generator, dtype=torch.double)
    left = shared + 0.5 * torch.randn(repetitions, pairs, generator=generator, dtype=torch.double)
    right = shared + 0.5 * torch.randn(repetitions, pairs, generator=generator, dtype=torch.double)
    differences = right - left
    statistic = differences.mean(1) / (differences.std(1) / math.sqrt(pairs))
    false_positive_rate = float((statistic.abs() > t.ppf(0.975, pairs - 1)).double().mean())
    assert 0.047 < false_positive_rate < 0.053


@pytest.mark.slow
def test_fixed_beta_primary_batch_null_and_held_out_old_rule_controls():
    """Test paired transfer effects against a predeclared factor-1.25 margin."""
    conditions = ((4, 512), (16, 512), (4, 2048))

    def sample(condition, seeds, old=False):
        batch, tokens = condition
        return [_noise_with_decay_run(seed, batch, tokens, old) for seed in seeds]

    seeds = range(12)
    held_out_seeds = range(12, 24)
    reference = sample(conditions[0], seeds)
    held_out_reference = sample(conditions[0], held_out_seeds)
    _, batch_p, batch_interval = _paired_log_effect(
        reference, sample(conditions[1], seeds)
    )
    duration_ratio, _, duration_interval = _paired_log_effect(
        reference, sample(conditions[2], seeds)
    )
    # A factor of 1.25 is the largest acceptable energy error: it is small relative
    # to the fourfold scale changes under test and gives reciprocal bounds [0.8, 1.25].
    assert batch_interval[1] < 0.8
    assert batch_p < 0.025
    assert 0.8 < duration_interval[0] <= duration_ratio <= duration_interval[1] < 1.25

    _, old_batch_p, old_batch_interval = _paired_log_effect(
        held_out_reference, sample(conditions[1], held_out_seeds, old=True)
    )
    _, old_duration_p, old_duration_interval = _paired_log_effect(
        held_out_reference, sample(conditions[2], held_out_seeds, old=True)
    )
    assert old_batch_interval[1] < 0.8
    assert old_batch_p < 0.01
    assert old_duration_interval[0] > 1.25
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
        for seed in range(12, 24)
        for batch, tokens in ((16, 512), (4, 2048))
    }
    assert len(calls) == 72
