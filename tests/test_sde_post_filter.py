"""Batch/duration transfer for transforms that normalise after momentum."""
import math
import pytest
from experiments.sde_post_filter import noise_with_decay_run, paired_log_effect, predicted_tail_energy


# Rounded above the prospectively calibrated 99th-percentile order statistic, 0.0644448.
FROZEN_ABSOLUTE_LOG_MARGIN = 0.065


def test_paired_log_effect_uses_within_seed_ratios():
    assert paired_log_effect([1, 10, 100], [2, 20, 200]) == pytest.approx(2)


def test_filter_recursion_predicts_nonunit_finite_horizon_ratios():
    reference = predicted_tail_energy(4, 512)
    assert predicted_tail_energy(16, 512) / reference == pytest.approx(0.684, abs=0.002)
    assert predicted_tail_energy(4, 2048) / reference == pytest.approx(1.091, abs=0.002)


@pytest.mark.slow
def test_calibrated_fixed_beta_transfer_with_old_rule_controls():
    conditions = ((4, 512), (16, 512), (4, 2048))

    def sample(condition, seeds, old=False):
        batch, tokens = condition
        return [noise_with_decay_run(seed, batch, tokens, old) for seed in seeds]

    seeds = range(12)
    held_out_seeds = range(12, 24)
    reference = sample(conditions[0], seeds)
    held_out_reference = sample(conditions[0], held_out_seeds)
    batch_ratio = paired_log_effect(reference, sample(conditions[1], seeds))
    duration_ratio = paired_log_effect(reference, sample(conditions[2], seeds))
    assert batch_ratio == pytest.approx(0.680, abs=0.005)
    assert duration_ratio == pytest.approx(1.054, abs=0.005)

    old_batch_ratio = paired_log_effect(
        held_out_reference, sample(conditions[1], held_out_seeds, old=True)
    )
    old_duration_ratio = paired_log_effect(
        held_out_reference, sample(conditions[2], held_out_seeds, old=True)
    )
    assert old_batch_ratio == pytest.approx(0.187, abs=0.005)
    assert old_duration_ratio == pytest.approx(4.930, abs=0.01)
    assert abs(math.log(batch_ratio)) > FROZEN_ABSOLUTE_LOG_MARGIN
    assert abs(math.log(duration_ratio)) < FROZEN_ABSOLUTE_LOG_MARGIN
    assert abs(math.log(old_batch_ratio)) > FROZEN_ABSOLUTE_LOG_MARGIN
    assert abs(math.log(old_duration_ratio)) > FROZEN_ABSOLUTE_LOG_MARGIN

    null_effects = []
    for start in (30_000, 30_024, 30_048):
        left = sample(conditions[0], range(start, start + 12))
        right = sample(conditions[0], range(start + 12, start + 24))
        null_effects.append(paired_log_effect(left, right))
    assert all(abs(math.log(effect)) < FROZEN_ABSOLUTE_LOG_MARGIN for effect in null_effects)
