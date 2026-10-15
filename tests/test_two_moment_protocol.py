import math

import pytest
import torch
from scipy.stats import t

import experiments.two_moment_protocol as protocol
from experiments.two_moment_protocol import (
    Estimates,
    Observation,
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
    values = torch.tensor([[7 * b ** 2 * d ** -3,
                            -0.2 * b ** -1 * d ** 4]
                           for b in batches for d in durations], dtype=torch.float64)
    slopes = fit_axes(values, batches, durations)
    rescaled = fit_axes(13 * values, batches, durations)
    sign_reversed = fit_axes(-10 * values, batches, durations)
    assert slopes.flatten().tolist() == pytest.approx([2, -3, -1, 4])
    assert rescaled.flatten().tolist() == pytest.approx([2, -3, -1, 4])
    assert sign_reversed.flatten().tolist() == pytest.approx([2, -3, -1, 4])


def test_crossed_fit_rejects_zero_and_sign_changing_estimands():
    batches, durations = (4, 8), (16, 32)
    values = torch.tensor([[1.0], [-1.0], [0.0], [2.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match=r"constant-sign estimands: \['force\[g\]'\]"):
        fit_axes(values, batches, durations, ("force[g]",))


def _regime_bounds(full):
    full = torch.tensor(full, dtype=torch.float64).unsqueeze(1)
    difference = torch.ones_like(full)
    independent = {"group": torch.ones_like(full)}
    result = estimate({"group": full + difference}, {"group": full - difference}, independent, 2)
    return (torch.stack(tuple(result.regime_lower.values())).reshape(1, 1, 1),
            torch.stack(tuple(result.regime_upper.values())).reshape(1, 1, 1))


def test_observation_level_regime_intervals_handle_both_sides_and_crossing():
    slopes = torch.zeros(2, 1, 2, dtype=torch.float64)
    below = tuple(value.expand(2, -1, -1) for value in _regime_bounds([0, 0, 0, 0]))
    above = tuple(value.expand(2, -1, -1) for value in _regime_bounds([2, 2, 2, 2]))
    crossing = tuple(value.expand(2, -1, -1) for value in _regime_bounds([0, 2, 0, 2]))
    expected_radius = float(t.ppf(0.975, 3)) / math.sqrt(3)
    assert crossing[0][0, 0, 0].item() == pytest.approx(-expected_radius)
    assert crossing[1][0, 0, 0].item() == pytest.approx(expected_radius)
    assert decide(slopes, 0.1, below).status == "conditional"
    assert decide(slopes, 0.1, above).status == "conditional"
    assert decide(slopes, 0.1, crossing).status == "unresolved"
    opposite = (torch.cat((below[0], above[0]), dim=-1),
                torch.cat((below[1], above[1]), dim=-1))
    assert decide(slopes, 0.1, opposite).status == "conditional"


def _synthetic_observation(batch, duration):
    scalar = lambda value: torch.tensor(value, dtype=torch.float64)
    force = {"left": scalar(3 * batch * duration ** -2),
             "right": scalar(5 * batch ** -1 * duration ** 2)}
    joint = {(left, right): scalar(2 * batch ** 0.5 * duration).reshape(1, 1)
             for left in force for right in force}
    forcing = {name: 2 * value for name, value in force.items()}
    skew = {name: -4 * value for name, value in force.items()}
    zeros = {name: scalar(0) for name in force}
    estimates = Estimates(force, zeros, joint, forcing, skew, zeros, zeros, zeros, zeros)
    bounds = torch.tensor([1.0, 1.0], dtype=torch.float64)
    return Observation(estimates, {}, {}, {}, bounds, bounds + 1, 0, {}, scalar(0))


def test_seed_result_preserves_groups_and_detects_opposing_violations(monkeypatch):
    monkeypatch.setattr(protocol, "observe",
                        lambda batch, duration, seed, repetitions: _synthetic_observation(batch, duration))
    results = [protocol.seed_result(seed) for seed in range(3)]
    first = results[0]
    left = first.statistic_names.index("force[left]")
    right = first.statistic_names.index("force[right]")
    assert first.slopes[left].tolist() == pytest.approx([1, -2])
    assert first.slopes[right].tolist() == pytest.approx([-1, 2])
    slopes = torch.stack([result.slopes for result in results])
    lower = torch.stack([result.regime_lower for result in results])
    upper = torch.stack([result.regime_upper for result in results])
    decision = decide(slopes, 0.25, (lower, upper))
    assert decision.status == "falsified"
    assert decision.rejected[left].tolist() == [True, True]
    assert decision.rejected[right].tolist() == [True, True]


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
