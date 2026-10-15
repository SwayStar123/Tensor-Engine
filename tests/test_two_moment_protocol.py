import math

import pytest
import torch
import experiments.two_moment_protocol as protocol
from experiments.two_moment_protocol import Estimates, Observation, estimate, fit_axes, observe, summarize_slopes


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


def test_named_scalar_probes_are_explicitly_rotation_blind():
    repeated_x = torch.tensor([[1.0, 0.0]] * 4, dtype=torch.float64)
    repeated_y = torch.tensor([[0.0, 1.0]] * 4, dtype=torch.float64)
    zero = {"group": torch.zeros_like(repeated_x)}
    along_x = estimate({"group": 2 * repeated_x}, zero,
                       {"group": repeated_x}, 4, 16)
    along_y = estimate({"group": 2 * repeated_y}, zero,
                       {"group": repeated_y}, 4, 16)
    names_x, values_x = protocol._statistics(along_x)
    names_y, values_y = protocol._statistics(along_y)
    force = names_x.index("rotation_blind_force_rms_squared[group]")
    joint = names_x.index("rotation_blind_joint_noise_rms[group,group]")
    assert names_x == names_y
    assert values_x[force] == values_y[force]
    assert values_x[joint] == values_y[joint]
    assert not torch.equal(along_x.joint_noise[("group", "group")],
                           along_y.joint_noise[("group", "group")])


def test_fixed_state_shipped_path_feeds_the_validated_estimator():
    result = observe(4, 16, seed=3, repetitions=3)
    repeated = estimate(result.half1, result.half2, result.independent, 4, 16)
    assert result.updates == 4
    assert torch.equal(result.observation_delta, torch.zeros_like(result.observation_delta))
    for name in result.estimates.force:
        assert result.estimates.force[name] == repeated.force[name]
        assert result.estimates.noise[name] == repeated.noise[name]


def test_log_fit_recovers_exponents_and_unidentified_sign_is_nan():
    batches, durations = (4, 8), (16, 32)
    values = torch.tensor([7 * b ** 2 * d ** -3 for b in batches for d in durations],
                          dtype=torch.float64)
    slopes = fit_axes(values, batches, durations)
    assert slopes.flatten().tolist() == pytest.approx([2, -3])
    uncertain = values.clone()
    uncertain[0] = 0
    unresolved = fit_axes(uncertain, batches, durations)
    assert torch.isnan(unresolved).all()


def _synthetic_observation(batch, duration, seed, violation=0.0):
    scalar = lambda value: torch.tensor(value, dtype=torch.float64)
    groups = ("left", "right")
    seed_tilt = (seed - 1) * 0.001
    force = {name: scalar(duration ** (-1 + seed_tilt + (violation if name == "left" else -violation)))
             for name in groups}
    joint = {(left, right): scalar(1.0).reshape(1, 1) for left in groups for right in groups}
    forcing = {name: scalar(batch ** (-1 + seed_tilt)) for name in groups}
    skew = {name: scalar(batch ** (-2 + seed_tilt)) for name in groups}
    zeros = {name: scalar(0) for name in groups}
    regime = torch.tensor([[-2.0, 2.0], [-3.0, 3.0]], dtype=torch.float64)
    estimates = Estimates(force, zeros, joint, forcing, skew, regime)
    return Observation(estimates, {}, {}, {}, regime, 0, {}, scalar(0))


def test_rule_normalization_recovers_known_exponents(monkeypatch):
    monkeypatch.setattr(protocol, "observe", lambda batch, duration, seed, repetitions, training:
                        _synthetic_observation(batch, duration, seed, violation=0.4))
    result = protocol.seed_result(1)
    left = result.statistic_names.index("rotation_blind_force_rms_squared[left]")
    right = result.statistic_names.index("rotation_blind_force_rms_squared[right]")
    assert result.slopes[left].tolist() == pytest.approx([0, 0.4])
    assert result.slopes[right].tolist() == pytest.approx([0, -0.4])


def test_signal_dominated_normalization_uses_each_statistics_stated_law(monkeypatch):
    training = {
        "left": protocol.TrainingScale(
            mean_gradient=protocol.Mono.of(tokens="1/4"),
            token_noise=protocol.Mono.of(batch="-1/3", tokens="-1/5"),
            first_moment="signal",
            second_moment="signal",
            axis_ranges=(("batch", 1, 2), ("tokens", 1, 2)),
        ),
        "right": protocol.TrainingScale(
            mean_gradient=protocol.Mono.of(batch="1/4"),
            token_noise=protocol.Mono.of(batch="-1/5", tokens="-1/3"),
            first_moment="signal",
            second_moment="signal",
            axis_ranges=(("batch", 1, 2), ("tokens", 1, 2)),
        ),
    }
    batches, durations = (4, 8), (16, 32)

    def synthetic(batch, duration, seed, repetitions, selected_training):
        ratios = {"batch": batch / batches[0], "tokens": duration / durations[0]}
        a = {name: scale.moments()[0].value(ratios) for name, scale in selected_training.items()}
        b = {name: scale.moments()[1].value(ratios) for name, scale in selected_training.items()}
        sigma = {name: scale.token_noise.value(ratios) for name, scale in selected_training.items()}
        scalar = lambda value: torch.tensor(value, dtype=torch.float64)
        force = {name: scalar(a[name] ** 2) for name in training}
        joint = {(left, right): scalar(sigma[left] * sigma[right]).reshape(1, 1)
                 for left in training for right in training}
        forcing = {name: scalar(b[name] ** 2) for name in training}
        skew = {name: scalar(sigma[name] ** 3 / ratios["batch"] ** 2) for name in training}
        zeros = {name: scalar(0) for name in training}
        regime = torch.zeros(2, len(training), dtype=torch.float64)
        estimates = Estimates(force, zeros, joint, forcing, skew, regime)
        return Observation(estimates, {}, {}, {}, regime, 0, {}, scalar(0))

    monkeypatch.setattr(protocol, "observe", synthetic)
    result = protocol.seed_result(1, batches=batches, durations=durations, training=training)
    assert result.statistic_names == (
        "rotation_blind_force_rms_squared[left]",
        "rotation_blind_force_rms_squared[right]",
        "rotation_blind_joint_noise_rms[left,left]",
        "rotation_blind_joint_noise_rms[left,right]",
        "rotation_blind_joint_noise_rms[right,left]",
        "rotation_blind_joint_noise_rms[right,right]",
        "rotation_blind_forcing_coordinate_mean[left]",
        "rotation_blind_forcing_coordinate_mean[right]",
        "skew_contrast[left]",
        "skew_contrast[right]",
    )
    for name, slopes in zip(result.statistic_names, result.slopes):
        assert slopes.tolist() == pytest.approx([0, 0], abs=1e-12), name


def test_slope_summary_is_explicitly_uncalibrated_observed_range():
    slopes = torch.tensor([[[1.0, -2.0]], [[3.0, 4.0]]], dtype=torch.float64)
    report = summarize_slopes(slopes)
    assert report.slopes.flatten().tolist() == pytest.approx([2.0, 1.0])
    assert report.uncalibrated_intervals.flatten().tolist() == pytest.approx([1.0, 3.0, -2.0, 4.0])
    assert "uncalibrated" in report.interval_label
    assert report.interpretation == (
        "A nonzero observed slope is a finite-grid descriptive result with no calibrated interpretation."
    )


def test_regime_point_contrasts_are_reported_without_inference():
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


def test_skew_normalization_recovers_iid_and_alternative_exponents(monkeypatch):
    monkeypatch.setattr(protocol, "observe", lambda batch, duration, seed, repetitions, training:
                        _asymmetric_observation(batch, duration, seed))
    conforming = protocol.seed_result(2, batches=(4, 8), durations=(16, 32))
    skew = conforming.statistic_names.index("skew_contrast[group]")
    assert conforming.slopes[skew].tolist() == pytest.approx([0, 0], abs=0.12)

    monkeypatch.setattr(protocol, "observe", lambda batch, duration, seed, repetitions, training:
                        _asymmetric_observation(batch, duration, seed, wrong_scaling=True))
    alternative = protocol.seed_result(2, batches=(4, 8), durations=(16, 32))
    assert alternative.slopes[skew].tolist() == pytest.approx([1.5, 0], abs=0.12)


@pytest.mark.slow
def test_default_crossed_grid_runs_through_seed_result_and_summary():
    results = [protocol.seed_result(seed) for seed in (0, 1)]
    report = summarize_slopes(torch.stack([result.slopes for result in results]))
    repeated = protocol.seed_result(0)
    torch.testing.assert_close(repeated.slopes, results[0].slopes, equal_nan=True)
    assert report.uncalibrated_intervals.shape == (*results[0].slopes.shape, 2)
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


def test_seed_pairs_initialization_and_token_streams_across_grid_conditions(monkeypatch):
    initializations = []
    token_streams = []
    original_shipped_path = protocol.shipped_path
    original_tokens = protocol._tokens

    def recorded_path(*args, **kwargs):
        model, optimizer = original_shipped_path(*args, **kwargs)
        initializations.append(torch.cat([parameter.detach().flatten() for parameter in model.parameters()]))
        return model, optimizer

    def recorded_tokens(size, generator):
        tokens = original_tokens(size, generator)
        token_streams.append(torch.cat(tokens, dim=1))
        return tokens

    monkeypatch.setattr(protocol, "shipped_path", recorded_path)
    monkeypatch.setattr(protocol, "_tokens", recorded_tokens)
    observe(4, 16, seed=11, repetitions=2)
    first_streams = [value.clone() for value in token_streams]
    token_streams.clear()
    observe(8, 16, seed=11, repetitions=2)
    second_streams = [value.clone() for value in token_streams]
    token_streams.clear()
    observe(4, 32, seed=11, repetitions=2)

    assert torch.equal(initializations[0], initializations[1])
    assert torch.equal(initializations[0], initializations[2])
    assert torch.equal(torch.cat(first_streams[:4]), torch.cat(second_streams[:2]))
    assert torch.equal(torch.cat(first_streams[:4]), torch.cat(token_streams[:4]))
    for repetition in range(2):
        for arm in range(3):
            first = first_streams[4 + 3 * repetition + arm]
            second = second_streams[2 + 3 * repetition + arm]
            assert torch.equal(first, second[:first.shape[0]])
    assert not torch.equal(second_streams[2], second_streams[3])


def test_validation_errors_name_the_failed_contract():
    sample = {"a": torch.zeros(3, 2), "b": torch.zeros(3, 5)}
    with pytest.raises(ValueError, match="exactly match physical optimizer groups"):
        estimate(sample, {"a": sample["a"]}, sample, 2, 8)
    with pytest.raises(ValueError, match="divisible"):
        observe(4, 17, 1)
    for duration in (0, -4):
        with pytest.raises(ValueError, match=f"duration {duration} must be positive"):
            observe(4, duration, 1)
    with pytest.raises(ValueError, match="at least one physical optimizer group"):
        estimate({}, {}, {}, 2, 8)
    with pytest.raises(ValueError, match="at least two repetitions"):
        estimate({"a": torch.zeros(1, 2)}, {"a": torch.zeros(1, 2)},
                 {"a": torch.zeros(1, 2)}, 2, 8)
