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


def _paired_log_effect(reference, transfer):
    """Return the geometric mean of paired ratios."""
    if len(reference) != len(transfer) or len(reference) < 2:
        raise ValueError("paired effects require equal sample counts of at least two")
    return math.exp(statistics.fmean(math.log(right / left) for left, right in zip(reference, transfer)))


def test_paired_log_effect_uses_within_seed_ratios():
    assert _paired_log_effect([1, 10, 100], [2, 20, 200]) == pytest.approx(2)


@pytest.mark.slow
def test_fixed_beta_batch_discrepancy_and_duration_measurement_with_old_rule_controls():
    """Record shipped-path effects without an unvalidated inferential detector."""
    conditions = ((4, 512), (16, 512), (4, 2048))

    def sample(condition, seeds, old=False):
        batch, tokens = condition
        return [_noise_with_decay_run(seed, batch, tokens, old) for seed in seeds]

    seeds = range(12)
    held_out_seeds = range(12, 24)
    reference = sample(conditions[0], seeds)
    held_out_reference = sample(conditions[0], held_out_seeds)
    batch_ratio = _paired_log_effect(reference, sample(conditions[1], seeds))
    duration_ratio = _paired_log_effect(reference, sample(conditions[2], seeds))
    assert batch_ratio == pytest.approx(0.680, abs=0.005)
    assert duration_ratio == pytest.approx(1.054, abs=0.005)

    old_batch_ratio = _paired_log_effect(
        held_out_reference, sample(conditions[1], held_out_seeds, old=True)
    )
    old_duration_ratio = _paired_log_effect(
        held_out_reference, sample(conditions[2], held_out_seeds, old=True)
    )
    assert old_batch_ratio == pytest.approx(0.187, abs=0.005)
    assert old_duration_ratio == pytest.approx(4.930, abs=0.01)


def test_negative_controls_execute_on_held_out_seeds(monkeypatch):
    calls = []

    def run(seed, batch, tokens, old_beta_rule=False):
        calls.append((seed, batch, tokens, old_beta_rule))
        scale = 1 + seed / 100
        if old_beta_rule:
            return scale * (0.187 if batch == 16 else 4.93)
        if batch == 16:
            return scale * 0.68
        return scale * (1.054 if tokens == 2048 else 1)

    monkeypatch.setattr(__name__ + "._noise_with_decay_run", run)
    test_fixed_beta_batch_discrepancy_and_duration_measurement_with_old_rule_controls()
    assert {call for call in calls if call[3]} == {
        (seed, batch, tokens, True)
        for seed in range(12, 24)
        for batch, tokens in ((16, 512), (4, 2048))
    }
    assert len(calls) == 72
