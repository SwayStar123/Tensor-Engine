"""Batch/duration transfer for transforms that normalise after momentum."""
import math
import statistics

import pytest
import torch

from tensor_engine.calculus import Orthogonal
from tensor_engine.sde import TrainingScale, schedule
from tensor_engine.torch_optim import EngineOptimizer


def _quadratic_noise_run(seed, batch, tokens, beta_factor=1.0):
    """Stationary energy for a noisy quadratic whose curvature is coupled weight decay."""
    torch.manual_seed(seed)
    weight = torch.zeros(3, 3, dtype=torch.float64)
    factors = schedule(update_power=0, normalises_after_filter=True)
    ratios = {"batch": batch / 4, "tokens": tokens / 512}
    lr_factor = factors.lr.value(ratios)
    optimizer = EngineOptimizer([{
        "params": [weight],
        "lr": 0.01 * lr_factor,
        "weight_decay": 0.1 * factors.weight_decay.value(ratios),
        "transform": Orthogonal(momentum=1 - 0.1 * beta_factor),
    }], momentum=None, eps=1e-10)
    tail = []
    for step in range(tokens // batch):
        # The sample loss is <noise, W>; coupled decay supplies the positive quadratic curvature.
        weight.grad = torch.randn(batch, 3, 3, dtype=weight.dtype).mean(dim=0)
        optimizer.step()
        if step >= tokens // batch // 2:
            tail.append(float(weight.square().mean()))
    return statistics.fmean(tail)


@pytest.mark.slow
def test_fixed_beta_factors_preserve_post_filter_noisy_quadratic_and_old_rule_fails():
    """Three-seed shipped-path check, with the detector threshold calibrated from the reference seeds."""
    seeds = range(3)
    reference = [_quadratic_noise_run(seed, 4, 512) for seed in seeds]
    null = 4 * statistics.pstdev(math.log(x) for x in reference)

    def discrepancy(batch, tokens, beta_factor=1.0):
        values = [_quadratic_noise_run(seed, batch, tokens, beta_factor) for seed in seeds]
        return abs(math.log(statistics.fmean(values) / statistics.fmean(reference)))

    assert discrepancy(16, 512) < null
    assert discrepancy(4, 2048) < null

    old = schedule(update_power=0).one_minus_beta
    assert discrepancy(16, 512, old.value({"batch": 4, "tokens": 1})) > null
    assert discrepancy(4, 2048, old.value({"batch": 1, "tokens": 4})) > null
