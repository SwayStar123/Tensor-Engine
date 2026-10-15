import math

import pytest
import torch
from scipy.stats import t

import experiments.two_moment_protocol as protocol
from experiments.two_moment_protocol import (
    decide,
    estimate,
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
    values = torch.tensor([[2 * math.log(b) - 3 * math.log(d) + 4,
                            -math.log(b) + 4 * math.log(d) - 2]
                           for b in batches for d in durations], dtype=torch.float64)
    assert fit_axes(values, batches, durations).tolist() == pytest.approx([2, -3, -1, 4])


def _regime_bounds(full):
    full = torch.tensor(full, dtype=torch.float64).unsqueeze(1)
    difference = torch.ones_like(full)
    independent = {"group": torch.ones_like(full)}
    result = estimate({"group": full + difference}, {"group": full - difference}, independent, 2)
    return (torch.stack(tuple(result.regime_lower.values())).reshape(1, 1, 1),
            torch.stack(tuple(result.regime_upper.values())).reshape(1, 1, 1))


def test_observation_level_regime_intervals_handle_both_sides_and_crossing():
    slopes = torch.zeros(2, 2, dtype=torch.float64)
    below = tuple(value.expand(2, -1, -1) for value in _regime_bounds([0, 0, 0, 0]))
    above = tuple(value.expand(2, -1, -1) for value in _regime_bounds([2, 2, 2, 2]))
    crossing = tuple(value.expand(2, -1, -1) for value in _regime_bounds([0, 2, 0, 2]))
    expected_radius = float(t.ppf(0.975, 3)) / math.sqrt(3)
    assert crossing[0][0, 0, 0].item() == pytest.approx(-expected_radius)
    assert crossing[1][0, 0, 0].item() == pytest.approx(expected_radius)
    assert decide(slopes, 0.1, below).status == "conditional"
    assert decide(slopes, 0.1, above).status == "conditional"
    assert decide(slopes, 0.1, crossing).status == "unresolved"


def test_rendered_group_learning_rate_controls_shipped_update_and_observation(monkeypatch):
    baseline = observe(4, 4, seed=7, repetitions=2)
    render = protocol.param_groups
    selected = None

    def doubled_first_group(*args, **kwargs):
        nonlocal selected
        groups = render(*args, **kwargs)
        selected = groups[0]["name"]
        groups[0]["lr"] *= 2
        return groups

    monkeypatch.setattr(protocol, "param_groups", doubled_first_group)
    perturbed = observe(4, 4, seed=7, repetitions=2)
    assert torch.allclose(perturbed.parameter_delta[selected], 2 * baseline.parameter_delta[selected])
    for name in baseline.parameter_delta:
        if name != selected:
            assert torch.equal(perturbed.parameter_delta[name], baseline.parameter_delta[name])
    assert perturbed.estimates.force[selected] != baseline.estimates.force[selected]


def test_validation_errors_name_the_failed_contract():
    sample = {"a": torch.zeros(3, 2), "b": torch.zeros(3, 5)}
    with pytest.raises(ValueError, match="exactly match physical optimizer groups"):
        estimate(sample, {"a": sample["a"]}, sample, 2)
    with pytest.raises(ValueError, match="divisible"):
        observe(4, 17, 1)
