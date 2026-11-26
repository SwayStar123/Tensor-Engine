import math

import pytest
import torch
import experiments.two_moment_protocol as protocol
from tensor_engine import Mono
from tests import bands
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
    band = bands.z(4 * len(means))
    for name, (coordinates, mean) in means.items():
        variance = 1 / batch
        force_se = math.sqrt((variance ** 2 + 2 * mean ** 2 * variance) / (repetitions * coordinates))
        noise_se = math.sqrt(2 / (repetitions * coordinates))
        forcing_se = math.sqrt((3 * variance ** 2 + 2 * mean ** 2 * variance) /
                               (repetitions * coordinates))
        assert abs(result.force[name] - mean ** 2) <= band * force_se
        assert abs(result.noise[name] - 1) <= band * noise_se
        assert abs(result.forcing[name] - (mean ** 2 + variance)) <= band * forcing_se
        # d^2 (full - independent) has mean 0 for any mean (the mean cancels) and variance
        # E[d^4] Var(full - independent) = 3 variance^2 * 2 variance.
        skew_se = math.sqrt(6 * variance ** 3 / (repetitions * coordinates))
        assert abs(result.skew_numerator[name]) <= band * skew_se
        # Without the independent term the estimator is biased by mean * variance; it must be detectable.
        assert abs(mean) * variance > 8 * skew_se


def test_joint_noise_is_full_cross_coordinate_covariance():
    repetitions, batch = 20_000, 8
    generator = torch.Generator().manual_seed(91)
    common = torch.randn(repetitions, 1, generator=generator, dtype=torch.float64)
    a = torch.tensor([1.0, -1.0], dtype=torch.float64) / math.sqrt(2)
    b = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float64) / math.sqrt(6)
    difference = {"a": common * a / math.sqrt(batch), "b": common * b / math.sqrt(batch)}
    zero = {name: torch.zeros_like(value) for name, value in difference.items()}
    result = estimate(difference, {k: -v for k, v in difference.items()}, zero, batch, 32)
    expected = torch.outer(a, b)                    # the estimate is mean(common^2) times it: one Gaussian second moment
    atol = expected.abs().max().item() * bands.second_moment_rel(repetitions, 3)
    assert torch.allclose(result.joint_noise[("a", "b")], expected, rtol=0, atol=atol)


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
    mixed = values.clone()
    mixed[0] = -mixed[0]
    assert torch.isnan(fit_axes(mixed, batches, durations)).all()


def _scalar(value):
    return torch.tensor(value, dtype=torch.float64)


def _synthetic_observation(batch, duration, seed, violation=0.0):
    groups = ("left", "right")
    seed_tilt = (seed - 1) * 0.001
    force = {name: _scalar(duration ** (-1 + seed_tilt + (violation if name == "left" else -violation)))
             for name in groups}
    joint = {(left, right): _scalar(1.0).reshape(1, 1) for left in groups for right in groups}
    forcing = {name: _scalar(batch ** (-1 + seed_tilt)) for name in groups}
    skew = {name: _scalar(batch ** (-2 + seed_tilt)) for name in groups}
    zeros = {name: _scalar(0) for name in groups}
    regime = torch.tensor([[-2.0, 2.0], [-3.0, 3.0]], dtype=torch.float64)
    estimates = Estimates(force, zeros, joint, forcing, skew, regime)
    return Observation(estimates, {}, {}, {}, _scalar(0))


def test_rule_normalization_recovers_known_exponents(monkeypatch):
    # Default matched-horizon law (gamma_D = -1/2): force factor D^-1 and forcing factor B^-1, which the synthetic raw
    # force (duration^-1) and forcing (batch^-1) follow up to the injected violation.
    def synthetic(batch, duration, seed, repetitions, training, reference):
        return _synthetic_observation(batch, duration, seed, violation=0.4)

    monkeypatch.setattr(protocol, "observe", synthetic)
    result = protocol.seed_result(1)
    left = result.statistic_names.index("rotation_blind_force_rms_squared[left]")
    right = result.statistic_names.index("rotation_blind_force_rms_squared[right]")
    assert result.slopes[left].tolist() == pytest.approx([0, 0.4])
    assert result.slopes[right].tolist() == pytest.approx([0, -0.4])


# Hand-stated raw laws x^p t^q (x = batch / 4, t = duration / 16) implied by the TrainingScales below.
# "left": A = t^(1/4), sigma = x^(-1/3) t^(-1/5), signal-dominated, so a = b = A.
# "right": A = x^-2 t^-2, sigma = x^(-1/5) t^(-1/3), noise-dominated, so a = sigma / sqrt(D)
# = x^(-1/5) t^(-5/6) and b = sigma / sqrt(B) = x^(-7/10) t^(-1/3).
# Force ~ a^2, forcing ~ b^2, joint noise ~ sigma sigma', skew ~ sigma^3 / x^2.
STATED_LAWS = {
    "rotation_blind_force_rms_squared[left]": (0, 1 / 2),
    "rotation_blind_force_rms_squared[right]": (-2 / 5, -5 / 3),
    "rotation_blind_joint_noise_rms[left,left]": (-2 / 3, -2 / 5),
    "rotation_blind_joint_noise_rms[left,right]": (-8 / 15, -8 / 15),
    "rotation_blind_joint_noise_rms[right,left]": (-8 / 15, -8 / 15),
    "rotation_blind_joint_noise_rms[right,right]": (-2 / 5, -2 / 3),
    "rotation_blind_forcing_coordinate_mean[left]": (0, 1 / 2),
    "rotation_blind_forcing_coordinate_mean[right]": (-7 / 5, -2 / 3),
    "skew_contrast[left]": (-3, -3 / 5),
    "skew_contrast[right]": (-13 / 5, -1),
}


def test_normalization_uses_each_statistics_stated_law(monkeypatch):
    training = {
        "left": protocol.TrainingScale(
            mean_gradient=Mono.of(tokens="1/4"),
            token_noise=Mono.of(batch="-1/3", tokens="-1/5"),
            axis_ranges=(("batch", 1, 2), ("tokens", 1, 2)),
            mean_noise_ratio=2.0,
        ),
        "right": protocol.TrainingScale(
            mean_gradient=Mono.of(batch="-2", tokens="-2"),
            token_noise=Mono.of(batch="-1/5", tokens="-1/3"),
            axis_ranges=(("batch", 1, 2), ("tokens", 1, 2)),
            mean_noise_ratio=0.5,
        ),
    }
    batches, durations = (4, 8), (16, 32)
    # Each statistic departs from its stated law by a distinct known power of (x, t).
    departure = {name: (0.02 * k, -0.01 * k) for k, name in enumerate(STATED_LAWS, 1)}

    def raw(name, x, t):
        (p, q), (dp, dq) = STATED_LAWS[name], departure[name]
        return _scalar(x ** (p + dp) * t ** (q + dq))

    def synthetic(batch, duration, seed, repetitions, selected_training, reference):
        x, t = batch / batches[0], duration / durations[0]
        force = {g: raw(f"rotation_blind_force_rms_squared[{g}]", x, t) for g in training}
        joint = {(g, h): raw(f"rotation_blind_joint_noise_rms[{g},{h}]", x, t).reshape(1, 1)
                 for g in training for h in training}
        forcing = {g: raw(f"rotation_blind_forcing_coordinate_mean[{g}]", x, t) for g in training}
        skew = {g: raw(f"skew_contrast[{g}]", x, t) for g in training}
        zeros = {g: _scalar(0) for g in training}
        estimates = Estimates(force, zeros, joint, forcing, skew, torch.zeros(2, 2, dtype=torch.float64))
        return Observation(estimates, {}, {}, {}, _scalar(0))

    monkeypatch.setattr(protocol, "observe", synthetic)
    result = protocol.seed_result(1, batches=batches, durations=durations, training=training)
    assert result.statistic_names == tuple(STATED_LAWS)
    for name, slopes in zip(result.statistic_names, result.slopes):
        assert slopes.tolist() == pytest.approx(list(departure[name]), abs=1e-12), name


def test_slope_summary_is_the_mean_and_observed_range():
    slopes = torch.tensor([[[1.0, -2.0]], [[3.0, 4.0]]], dtype=torch.float64)
    report = summarize_slopes(slopes)
    assert report.slopes.flatten().tolist() == pytest.approx([2.0, 1.0])
    assert report.uncalibrated_intervals.flatten().tolist() == pytest.approx([1.0, 3.0, -2.0, 4.0])


def test_regime_point_contrasts_are_reported_without_inference():
    half1 = {"group": torch.tensor([[2.0], [0.0], [2.0], [0.0]], dtype=torch.float64)}
    half2 = {"group": torch.tensor([[0.0], [2.0], [0.0], [2.0]], dtype=torch.float64)}
    independent = {"group": torch.ones(4, 1, dtype=torch.float64)}
    estimated = estimate(half1, half2, independent, batch=4, duration=16)
    # force F = 1, noise N = batch * mean(difference^2) = 4: D F/N - 1 = 3, B F/N - 1 = 0.
    assert estimated.regime.flatten().tolist() == pytest.approx([3.0, 0.0])


def test_regime_with_nonpositive_noise_names_the_group():
    same = {"quiet": torch.ones(3, 2, dtype=torch.float64)}
    with pytest.raises(ValueError, match="quiet"):
        estimate(same, same, same, 4, 16)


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
    return Observation(estimates, {}, {}, {}, _scalar(0))


def _skew_slopes_within_band(seeds, expected):
    """Each axis's mean skew slope over ``seeds`` within its band of ``expected`` (4 banded assertions per test)."""
    results = [protocol.seed_result(seed, batches=(4, 8), durations=(16, 32)) for seed in seeds]
    skew = results[0].statistic_names.index("skew_contrast[group]")
    per_seed = torch.stack([result.slopes for result in results])[:, skew]
    mean = per_seed.mean(0)
    return [abs(mean[axis].item() - expected[axis]) < bands.mean(per_seed[:, axis].tolist(), tests=4)
            for axis in range(2)]


def test_skew_normalization_recovers_iid_and_alternative_exponents(monkeypatch):
    def conforming(batch, duration, seed, repetitions, training, reference):
        return _asymmetric_observation(batch, duration, seed)

    def wrong_scaling(batch, duration, seed, repetitions, training, reference):
        return _asymmetric_observation(batch, duration, seed, wrong_scaling=True)

    seeds = range(1, 17)
    monkeypatch.setattr(protocol, "observe", conforming)
    assert all(_skew_slopes_within_band(seeds, [0, 0]))
    monkeypatch.setattr(protocol, "observe", wrong_scaling)
    assert all(_skew_slopes_within_band(seeds, [1.5, 0]))


@pytest.mark.slow
def test_default_crossed_grid_runs_through_seed_result_and_summary():
    results = [protocol.seed_result(seed) for seed in (0, 1)]
    report = summarize_slopes(torch.stack([result.slopes for result in results]))
    repeated = protocol.seed_result(0)
    torch.testing.assert_close(repeated.slopes, results[0].slopes, equal_nan=True)
    assert report.uncalibrated_intervals.shape == (*results[0].slopes.shape, 2)
    assert bool(torch.isfinite(results[0].regime).all())


def test_rendered_group_learning_rates_control_the_shipped_training(monkeypatch):
    baseline = observe(4, 4, seed=7, repetitions=2)
    longer = observe(4, 16, seed=7, repetitions=2)
    render = protocol.param_groups

    def frozen(*args, **kwargs):
        groups = render(*args, **kwargs)
        for group in groups:
            group["lr"] = 0.0
        return groups

    monkeypatch.setattr(protocol, "param_groups", frozen)
    still = observe(4, 4, seed=7, repetitions=2)
    still_longer = observe(4, 16, seed=7, repetitions=2)
    for name in baseline.estimates.force:
        assert baseline.estimates.force[name] != longer.estimates.force[name]
        assert still.estimates.force[name] == still_longer.estimates.force[name]
        assert still.estimates.force[name] != baseline.estimates.force[name]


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
    uneven = {"a": torch.zeros(3, 2), "b": torch.zeros(4, 2)}
    with pytest.raises(ValueError, match="same repetition count"):
        estimate(uneven, uneven, uneven, 2, 8)
    ones = {"a": torch.ones(3, 2)}
    with pytest.raises(ValueError, match="batch 3 must be a positive even integer"):
        estimate(ones, ones, ones, 3, 8)
    for duration in (0, -4):
        with pytest.raises(ValueError, match=f"duration {duration} must be positive"):
            estimate(ones, ones, ones, 2, duration)
    with pytest.raises(ValueError, match="at least two repetitions"):
        estimate({"a": torch.zeros(1, 2)}, {"a": torch.zeros(1, 2)},
                 {"a": torch.zeros(1, 2)}, 2, 8)
