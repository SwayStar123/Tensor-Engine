import math

import pytest
import torch

import experiments.two_moment_protocol as protocol
from experiments.two_moment_protocol import (
    Alternative,
    SeedResult,
    calibrate,
    decide,
    estimate,
    exact_binomial_upper,
    fit_axes,
    observe,
)


def _normal_samples(batch, repetitions, means, seed=781):
    generator = torch.Generator().manual_seed(seed)

    def arm(size):
        return {name: mean + torch.randn(repetitions, coordinates, generator=generator,
                                         dtype=torch.float64) / math.sqrt(size)
                for name, (coordinates, mean) in means.items()}

    return arm(batch // 2), arm(batch // 2), arm(batch)


def test_all_estimators_have_their_analytic_expectations():
    batch, repetitions = 16, 12_000
    means = {"wide": (7, 0.2), "narrow": (3, -0.35)}
    result = estimate(*_normal_samples(batch, repetitions, means), batch)
    for name, (coordinates, mean) in means.items():
        variance = 1 / batch
        force_se = math.sqrt((variance ** 2 + 2 * mean ** 2 * variance) / (repetitions * coordinates))
        noise_se = math.sqrt(2 / (repetitions * coordinates))
        forcing_se = math.sqrt((3 * variance ** 2 + 2 * mean ** 2 * variance) /
                               (repetitions * coordinates))
        assert abs(result.force[name] - mean ** 2) <= 4 * force_se
        assert abs(result.noise[name] - 1) <= 4 * noise_se
        assert abs(result.forcing[name] - (mean ** 2 + variance)) <= 4 * forcing_se
        assert abs(result.skew_numerator[name]) <= 4 / math.sqrt(repetitions * coordinates)


def test_joint_noise_is_full_cross_coordinate_covariance():
    repetitions, batch = 20_000, 8
    generator = torch.Generator().manual_seed(91)
    common = torch.randn(repetitions, 1, generator=generator, dtype=torch.float64)
    a = torch.tensor([1.0, -1.0], dtype=torch.float64) / math.sqrt(2)
    b = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float64) / math.sqrt(6)
    difference = {"a": common * a / math.sqrt(batch), "b": common * b / math.sqrt(batch)}
    zero = {name: torch.zeros_like(value) for name, value in difference.items()}
    result = estimate(difference, {k: -v for k, v in difference.items()}, zero, batch)
    assert torch.allclose(result.joint_noise[("a", "b")], torch.outer(a, b), atol=0.025)


def test_raw_skew_numerator_is_unbiased_for_centered_exponential_noise():
    repetitions, batch, coordinates = 80_000, 8, 2
    generator = torch.Generator().manual_seed(5)

    def arm(size):
        draws = torch.empty(repetitions, coordinates, size, dtype=torch.float64)
        draws.exponential_(1, generator=generator).sub_(1)
        return {"g": draws.mean(-1)}

    result = estimate(arm(batch // 2), arm(batch // 2), arm(batch), batch)
    assert result.skew_numerator["g"] == pytest.approx(2 / batch ** 2, abs=0.004)


def test_fixed_state_shipped_path_feeds_the_validated_estimator():
    result = observe(4, 16, seed=3, repetitions=3)
    repeated = estimate(result.half1, result.half2, result.independent, 4)
    assert result.updates == 4
    assert torch.equal(result.observation_delta, torch.zeros_like(result.observation_delta))
    for name in result.estimates.force:
        assert result.estimates.force[name] == repeated.force[name]
        assert result.estimates.noise[name] == repeated.noise[name]


def test_crossed_fit_identifies_batch_and_duration_separately():
    batches, durations = (4, 8), (16, 32)
    values = torch.tensor([[b ** 2 * d ** -3, b ** -1 * d ** 4]
                           for b in batches for d in durations], dtype=torch.float64)
    assert fit_axes(values, batches, durations).tolist() == pytest.approx([2, -3, -1, 4])


def test_regime_safeguard_handles_both_sides_and_crossing():
    slopes = torch.zeros(3, 2, dtype=torch.float64)
    below = (torch.full((3, 2, 1), 0.2), torch.full((3, 2, 1), 0.4))
    above = (torch.full((3, 2, 1), 1.6), torch.full((3, 2, 1), 1.8))
    crossing = (below[0].clone(), below[1].clone())
    crossing[0][:, 1] = 1.6
    crossing[1][:, 1] = 1.8
    assert decide(slopes, 0.1, below).status == "conditional"
    assert decide(slopes, 0.1, above).status == "conditional"
    assert decide(slopes, 0.1, crossing).status == "unresolved"


def test_disjoint_held_out_decisions_have_honest_power_and_binomial_bound(monkeypatch):
    seen = []

    def result(seed, batches, durations, repetitions, alternative=None):
        seen.append((seed, alternative.statistic if alternative else None))
        slopes = torch.zeros(8, dtype=torch.float64)
        if alternative:
            slopes[protocol.STATISTICS.index(alternative.statistic) * 2 + 1] = alternative.duration_exponent
        bounds = torch.full((4, 2), 0.2, dtype=torch.float64)
        return SeedResult(slopes, bounds, bounds + 0.1)

    monkeypatch.setattr(protocol, "seed_result", result)
    report = calibrate(range(100, 109), range(200, 218), repetitions=2)
    assert report.false_alarms == 0
    assert report.null_trials == 6
    assert report.false_alarm_upper == pytest.approx(1 - 0.05 ** (1 / 6))
    assert report.powers == {name: 1.0 for name in protocol.STATISTICS}
    assert report.selective_powers == {name: 1.0 for name in protocol.STATISTICS}
    null_seeds = [seed for seed, alternative in seen if alternative is None]
    assert null_seeds == list(range(100, 109)) + list(range(200, 218))


def test_selective_power_excludes_regime_unresolved_rejections(monkeypatch):
    def result(seed, batches, durations, repetitions, alternative=None):
        slopes = torch.zeros(8, dtype=torch.float64)
        if alternative:
            slopes[protocol.STATISTICS.index(alternative.statistic) * 2 + 1] = 2
        lower = torch.full((4, 2), 0.5, dtype=torch.float64)
        upper = torch.full((4, 2), 1.5, dtype=torch.float64)
        return SeedResult(slopes, lower, upper)

    monkeypatch.setattr(protocol, "seed_result", result)
    report = calibrate(range(100, 109), range(200, 209), repetitions=2)
    assert report.powers == {name: 0.0 for name in protocol.STATISTICS}
    assert report.selective_powers == {name: 0.0 for name in protocol.STATISTICS}


def test_optimizer_update_perturbation_changes_fixed_state_observation(monkeypatch):
    baseline = observe(4, 16, seed=7, repetitions=2)
    original = protocol.shipped_path

    def zero_learning_rate(batch, duration):
        model, optimizer = original(batch, duration)
        for group in optimizer.param_groups:
            group["lr"] = 0.0
        return model, optimizer

    monkeypatch.setattr(protocol, "shipped_path", zero_learning_rate)
    perturbed = observe(4, 16, seed=7, repetitions=2)
    assert torch.equal(perturbed.parameter_delta, torch.zeros_like(perturbed.parameter_delta))
    assert baseline.parameter_delta[:4].tolist() == pytest.approx(
        [0.0221624371, -0.0340002500, -0.0343649919, 0.0216505687], abs=1e-8)


def test_validation_errors_name_the_failed_contract():
    sample = {"a": torch.zeros(3, 2), "b": torch.zeros(3, 5)}
    with pytest.raises(ValueError, match="exactly match physical optimizer groups"):
        estimate(sample, {"a": sample["a"]}, sample, 2)
    with pytest.raises(ValueError, match="divisible"):
        observe(4, 17, 1)
    assert exact_binomial_upper(0, 24) > 0.05
    with pytest.raises(ValueError, match="unknown statistic"):
        Alternative("missing")
