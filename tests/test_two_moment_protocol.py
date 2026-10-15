import math

import pytest
import torch
import experiments.two_moment_protocol as protocol
from experiments.two_moment_protocol import Estimates, Observation, decide, estimate, fit_axes, observe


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
    result = estimate(*_normal_samples(batch, repetitions, means), batch, 64)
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
    result = estimate(difference, {k: -v for k, v in difference.items()}, zero, batch, 32)
    assert torch.allclose(result.joint_noise[("a", "b")], torch.outer(a, b), atol=0.025)
    assert result.standard_errors["joint_noise[a,b]"] > 0


def test_fixed_state_shipped_path_feeds_the_validated_estimator():
    result = observe(4, 16, seed=3, repetitions=3)
    repeated = estimate(result.half1, result.half2, result.independent, 4, 16)
    assert result.updates == 4
    assert torch.equal(result.observation_delta, torch.zeros_like(result.observation_delta))
    for name in result.estimates.force:
        assert result.estimates.force[name] == repeated.force[name]
        assert result.estimates.noise[name] == repeated.noise[name]


def test_log_fit_propagates_uncertainty_and_unidentified_sign_is_nan():
    batches, durations = (4, 8), (16, 32)
    values = torch.tensor([7 * b ** 2 * d ** -3 for b in batches for d in durations],
                          dtype=torch.float64)
    errors = values.abs() * 0.01
    slopes, slope_se = fit_axes(values, errors, 20, batches, durations, ("force[g]",))
    assert slopes.flatten().tolist() == pytest.approx([2, -3])
    assert bool((slope_se > 0).all())
    uncertain = errors.clone()
    uncertain[0] = values[0]
    unresolved, unresolved_se = fit_axes(values, uncertain, 20, batches, durations, ("force[g]",))
    assert torch.isnan(unresolved).all()
    assert torch.isnan(unresolved_se).all()


def _synthetic_observation(batch, duration, seed, violation=0.0):
    scalar = lambda value: torch.tensor(value, dtype=torch.float64)
    groups = ("left", "right")
    seed_tilt = (seed - 1) * 0.001
    force = {name: scalar(duration ** (-1 + seed_tilt + (violation if name == "left" else -violation)))
             for name in groups}
    joint = {(left, right): scalar(1.0).reshape(1, 1) for left in groups for right in groups}
    forcing = {name: scalar(batch ** (-1 + seed_tilt)) for name in groups}
    skew = {name: scalar(batch ** (-2 + seed_tilt)) for name in groups}
    names = ([f"force[{name}]" for name in groups] +
             [f"joint_noise[{left},{right}]" for left in groups for right in groups] +
             [f"forcing[{name}]" for name in groups] +
             [f"skew_numerator[{name}]" for name in groups])
    ses = {name: scalar(1e-8) for name in names}
    zeros = {name: scalar(0) for name in groups}
    regime = torch.tensor([[-2.0, 2.0], [-3.0, 3.0]], dtype=torch.float64)
    estimates = Estimates(force, zeros, joint, forcing, skew, ses, regime, 30)
    return Observation(estimates, {}, {}, {}, regime, 0, {}, scalar(0))


def _decision(results):
    return decide(torch.stack([r.slopes for r in results]), 0.05,
                  torch.stack([r.regime for r in results]))


def test_rule_normalization_accepts_exact_data_and_detects_opposing_violations(monkeypatch):
    monkeypatch.setattr(protocol, "observe", lambda batch, duration, seed, repetitions, training:
                        _synthetic_observation(batch, duration, seed))
    conforming = [protocol.seed_result(seed) for seed in range(3)]
    decision = _decision(conforming)
    assert decision.status == "unresolved"
    left = conforming[0].statistic_names.index("force[left]")
    right = conforming[0].statistic_names.index("force[right]")
    assert decision.slopes[left].tolist() == pytest.approx([0, 0], abs=0.02)
    assert not bool(decision.rejected[left].any())

    monkeypatch.setattr(protocol, "observe", lambda batch, duration, seed, repetitions, training:
                        _synthetic_observation(batch, duration, seed, violation=0.4))
    violated = [protocol.seed_result(seed) for seed in range(3)]
    decision = _decision(violated)
    assert decision.status == "falsified"
    assert decision.rejected[left].tolist() == [False, True]
    assert decision.rejected[right].tolist() == [False, True]


def test_regime_point_contrasts_are_reported_without_inference():
    slopes = torch.zeros(2, 1, 2, dtype=torch.float64)
    regime = torch.tensor([[[[-2.0, 2.0], [-3.0, 3.0]]],
                           [[[-2.0, 2.0], [-3.0, 3.0]]]], dtype=torch.float64)
    resolved = decide(slopes, 0.1, regime)
    assert resolved.status == "unresolved"
    half1 = {"group": torch.tensor([[2.0], [0.0], [2.0], [0.0]], dtype=torch.float64)}
    half2 = {"group": torch.tensor([[0.0], [2.0], [0.0], [2.0]], dtype=torch.float64)}
    independent = {"group": torch.ones(4, 1, dtype=torch.float64)}
    estimated = estimate(half1, half2, independent, batch=4, duration=16)
    assert estimated.regime[0, 0] + 1 == pytest.approx(4 * (estimated.regime[1, 0] + 1))


def _asymmetric_observation(batch, duration, seed, wrong_scaling=False):
    repetitions, coordinates = 6_000, 2
    generator = torch.Generator().manual_seed(seed * 10_000 + batch * 100 + duration)

    def arm(size):
        tokens = torch.empty(repetitions, size, coordinates, dtype=torch.float64)
        tokens.exponential_(1, generator=generator)
        samples = (tokens - 1).mean(1)
        if wrong_scaling:
            samples *= math.sqrt(batch / 4)
        return {"group": samples}

    estimates = estimate(arm(batch // 2), arm(batch // 2), arm(batch), batch, duration)
    return Observation(estimates, {}, {}, {}, estimates.regime, 0, {}, torch.tensor(0.0))


def test_skew_null_is_estimated_from_asymmetric_iid_tokens_and_wrong_scaling_is_rejected(monkeypatch):
    monkeypatch.setattr(protocol, "observe", lambda batch, duration, seed, repetitions, training:
                        _asymmetric_observation(batch, duration, seed))
    conforming = [protocol.seed_result(seed, batches=(4, 8), durations=(16, 32))
                  for seed in range(5)]
    skew = conforming[0].statistic_names.index("skew_numerator[group]")
    decision = _decision(conforming)
    assert decision.slopes[skew].tolist() == pytest.approx([0, 0], abs=0.12)
    assert not bool(decision.rejected[skew].any())

    monkeypatch.setattr(protocol, "observe", lambda batch, duration, seed, repetitions, training:
                        _asymmetric_observation(batch, duration, seed, wrong_scaling=True))
    violated = [protocol.seed_result(seed, batches=(4, 8), durations=(16, 32))
                for seed in range(5)]
    wrong = _decision(violated)
    assert wrong.rejected[skew].tolist() == [True, False]


def test_seed_interval_uses_total_empirical_variation_once():
    generator = torch.Generator().manual_seed(410)
    covered = 0
    trials, seeds = 400, 8
    between_seed_sd, within_seed_sd = 0.2, 0.15
    regime = torch.ones(seeds, 1, 2, 1, dtype=torch.float64)
    for _ in range(trials):
        latent = between_seed_sd * torch.randn(seeds, 1, 2, generator=generator,
                                                dtype=torch.float64)
        measurement = within_seed_sd * torch.randn(seeds, 1, 2, generator=generator,
                                                    dtype=torch.float64)
        slopes = latent + measurement
        decision = decide(slopes, 0.0, regime)
        covered += int(bool(((decision.intervals[..., 0] <= 0) &
                             (decision.intervals[..., 1] >= 0)).all()))
        expected_radius = protocol.t.ppf(1 - 0.05 / 4, seeds - 1)
        expected_radius *= slopes.std(0, unbiased=True) / math.sqrt(seeds)
        assert torch.allclose((decision.intervals[..., 1] - decision.intervals[..., 0]) / 2,
                              expected_radius)
    assert covered / trials >= 0.93


@pytest.mark.slow
def test_default_crossed_grid_runs_through_seed_result_and_decide():
    results = [protocol.seed_result(seed) for seed in (0, 1)]
    decision = _decision(results)
    skew = results[0].statistic_names.index("skew_numerator[W_in__0]")
    assert torch.isnan(results[0].slopes[skew]).all()
    assert decision.intervals.shape == (*results[0].slopes.shape, 2)
    assert bool(torch.isfinite(results[0].regime).all())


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
        estimate(sample, {"a": sample["a"]}, sample, 2, 8)
    with pytest.raises(ValueError, match="divisible"):
        observe(4, 17, 1)
    with pytest.raises(ValueError, match="at least one physical optimizer group"):
        estimate({}, {}, {}, 2, 8)
    with pytest.raises(ValueError, match="at least two repetitions"):
        estimate({"a": torch.zeros(1, 2)}, {"a": torch.zeros(1, 2)},
                 {"a": torch.zeros(1, 2)}, 2, 8)
