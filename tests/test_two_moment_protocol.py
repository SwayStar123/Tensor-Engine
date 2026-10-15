import dataclasses

import pytest
import torch

from experiments.two_moment_protocol import (BUDGETS, calibrate, estimate, shipped_path,
                                              synthetic_samples)


def test_estimators_are_unbiased_at_their_own_standard_error():
    batch, duration = 16, 512
    samples = synthetic_samples(batch, duration, 781, repetitions=4096)
    result = estimate(*samples, batch)
    force_truth = torch.full_like(result.force, 16 / duration)
    noise_truth = torch.ones_like(result.noise)
    assert torch.all((result.force - force_truth).abs() <= 3 * result.force_se)
    assert torch.all((result.noise - noise_truth).abs() <= 3 * result.noise_se)
    forcing_truth = 16 / duration + 1 / batch
    half1, half2, independent = samples
    full = (half1 + half2) / 2
    difference = (half1 - half2) / 2
    forcing_repetitions = (full * independent + difference.square()).mean(-1)
    forcing_se = forcing_repetitions.std(0, unbiased=True) / forcing_repetitions.shape[0] ** 0.5
    assert torch.all((result.forcing - forcing_truth).abs() <= 3 * forcing_se)


def test_shipped_optimizer_groups_equal_rendered_engine_rule():
    for batch, duration in BUDGETS:
        _, optimizer, rendered = shipped_path(batch, duration)
        for group in optimizer.param_groups:
            expected = rendered[group["name"]]
            assert group["lr"] == expected["lr"]
            assert group["eps"] == expected["eps"]
            assert group["betas"] == expected["betas"]


@pytest.mark.slow
def test_calibrated_null_bound_and_planted_power():
    result = calibrate()
    assert result.false_alarm_rate <= 0.25
    assert result.power >= 0.75
    assert result.skew_power >= 0.75
    assert dataclasses.asdict(result)["margin"] > 0
