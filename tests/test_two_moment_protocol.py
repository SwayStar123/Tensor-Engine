import math

import pytest
import torch
from scipy.stats import t

from experiments.two_moment_protocol import decide, estimate, exact_binomial_upper, trajectory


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
    half1, half2, independent = _normal_samples(batch, repetitions, means)
    result = estimate(half1, half2, independent, batch)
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
    # The shared direction in a is orthogonal to the all-ones direction.
    a_direction = torch.tensor([1.0, -1.0], dtype=torch.float64) / math.sqrt(2)
    b_direction = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float64) / math.sqrt(6)
    difference = {"a": common * a_direction / math.sqrt(batch),
                  "b": common * b_direction / math.sqrt(batch)}
    zero = {name: torch.zeros_like(value) for name, value in difference.items()}
    result = estimate(difference, {k: -v for k, v in difference.items()}, zero, batch)
    truth = torch.outer(a_direction, b_direction)
    assert torch.allclose(result.joint_noise[("a", "b")], truth, atol=0.025)
    assert result.joint_noise[("a", "b")][0, 0].abs() > 0.2


def test_raw_skew_numerator_is_unbiased_for_centered_exponential_noise():
    repetitions, batch, coordinates = 80_000, 8, 2
    generator = torch.Generator().manual_seed(5)

    def arm(size):
        draws = torch.empty(repetitions, coordinates, size, dtype=torch.float64)
        draws.exponential_(1, generator=generator).sub_(1)
        return {"g": draws.mean(-1)}

    result = estimate(arm(batch // 2), arm(batch // 2), arm(batch), batch)
    assert result.skew_numerator["g"] == pytest.approx(2 / batch ** 2, abs=0.004)


def test_estimator_rejects_mismatched_physical_groups():
    sample = {"a": torch.zeros(3, 2), "b": torch.zeros(3, 5)}
    with pytest.raises(ValueError, match="exactly match physical optimizer groups"):
        estimate(sample, {"a": sample["a"]}, sample, 2)


def test_shipped_trajectory_observes_backward_and_optimizer_updates():
    run = trajectory(8, 256, seed=3, steps=2)
    assert set(run.gradients) == set(run.updates)
    assert {value.shape[1] for value in run.gradients.values()} == {8, 12}
    for name in run.gradients:
        assert run.gradients[name].abs().sum() > 0, name
        assert run.updates[name].abs().sum() > 0, name
        assert run.gradients[name].shape == run.updates[name].shape


def test_decision_uses_student_t_and_handles_edges_and_regimes():
    slopes = torch.tensor([[0.0], [0.1], [-0.1]], dtype=torch.float64)
    result = decide(slopes, margin=1.0)
    expected_radius = t.ppf(0.975, 2) * slopes.std(unbiased=True).item() / math.sqrt(3)
    assert result.intervals[:, 1].item() == pytest.approx(expected_radius)
    assert result.status == "conditional"
    assert decide(torch.full((3, 1), 1.1), 1.0).status == "falsified"
    assert decide(torch.tensor([[0.8], [1.0], [1.2]]), 1.0).status == "unresolved"
    assert decide(torch.zeros(3, 1), 1.0, torch.tensor([[0.8], [1.0], [1.2]])).status == "unresolved"
    assert decide(torch.full((3, 1), float("nan")), 1.0).status == "unresolved"


def test_nominal_false_alarm_claim_requires_an_exact_binomial_bound():
    assert exact_binomial_upper(0, 24) > 0.05
    assert exact_binomial_upper(0, 59) <= 0.05
