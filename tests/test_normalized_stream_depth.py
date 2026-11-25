import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.special import ndtr

from experiments import normalized_stream_common as common
from experiments import normalized_stream_depth as experiment
from experiments import normalized_stream_drift_theory as theory
from experiments import normalized_stream_sign_step as sign_step
from tensor_engine.model_zoo.models import prenorm_mlp_stack
from tests import bands
from tests.normalized_stream_shared import derive_arm, shared_derivation  # noqa: F401


@pytest.mark.parametrize("arm", experiment.ARMS)
def test_rules_are_asserted_for_each_arm(monkeypatch, arm):
    experiment.build_case(8, 4, 0, arm)
    parameterize = experiment.parameterize

    def wrong_rules(*args, **kwargs):
        rules = parameterize(*args, **kwargs)
        rule = rules["W_a"]
        rules["W_a"] = SimpleNamespace(init_std=experiment.Mono(), lr=rule.lr, eps=rule.eps)
        return rules

    monkeypatch.setattr(experiment, "parameterize", wrong_rules)
    with pytest.raises(AssertionError, match="W_a"):
        experiment.build_case(8, 4, 0, arm)


@pytest.mark.usefixtures("shared_derivation")
@pytest.mark.parametrize("arm", experiment.ARMS)
def test_embedding_and_readout_stay_frozen(arm):
    model, x, groups, _ = experiment.build_case(8, 4, 0, arm)
    frozen = {group["name"]: group for group in groups
              if group["name"].rsplit("__", 1)[0] in {"W_e", "W_out"}}
    assert {name.rsplit("__", 1)[0] for name in frozen} == {"W_e", "W_out"}
    before = {}
    for name, group in frozen.items():
        assert group["lr"] == 0
        before[name] = [param.detach().clone() for param in group["params"]]
    optimizer = experiment.EngineOptimizer(groups)
    experiment._one_step(model, x, optimizer)
    for name, group in frozen.items():
        for old, param in zip(before[name], group["params"], strict=True):
            assert torch.equal(old.view(torch.uint8), param.detach().view(torch.uint8))


@pytest.mark.usefixtures("shared_derivation")
def test_depth_independent_rates_only_rescale_block_groups():
    _, _, half, _ = experiment.build_case(8, 4, 0, "alpha_half")
    _, _, independent, _ = experiment.build_case(8, 4, 0, "depth_independent_rates")
    half = {group["name"]: group for group in half}
    independent = {group["name"]: group for group in independent}
    assert half.keys() == independent.keys()
    assert {name.rsplit("__", 1)[0] for name in half} == {"W_e", "W_out", "step", "W_a", "W_b"}
    for name, group in half.items():
        factor = math.sqrt(4) if name.rsplit("__", 1)[0] in {"step", "W_a", "W_b"} else 1
        assert independent[name]["lr"] == group["lr"] * factor


@pytest.mark.usefixtures("shared_derivation")
@pytest.mark.parametrize("arm", experiment.ARMS)
def test_run_case_moves_and_responds_to_learning_rate(arm):
    full = experiment.run_case(8, 4, 0, arm)
    half = experiment.run_case(8, 4, 0, arm, lr_factor=0.5)
    for result in (full, half):
        for name in ("movement_1", "own_change"):
            assert math.isfinite(result[name]) and result[name] > 0
        assert math.isfinite(result["local_coherence_over_L"])
        assert "coherence_over_L" not in result
    assert full["movement_1"] != pytest.approx(half["movement_1"])


@pytest.mark.usefixtures("shared_derivation")
def test_run_case_movement_is_the_final_state_change():
    """The first step's movement of h_L, not h_L - h_0."""
    result = experiment.run_case(8, 4, 0, "alpha_half", base_lr=0.05)
    assert result["movement_1"] == pytest.approx(experiment.movement_profile(8, 4, 0, 0.05)[-1] * 0.05)


@pytest.mark.usefixtures("shared_derivation")
def test_paired_movements_and_ratio_of_means():
    seeds = range(3)
    rates = (0.05, 0.005, 0.0005)
    moves = experiment.paired_movements(16, 4, seeds, rates)
    for row, lr in zip(moves, rates, strict=True):
        assert row == pytest.approx([experiment.movement_profile(16, 4, seed, lr)[-1] * lr for seed in seeds])
    assert common.ratio_of_means(moves[0], moves[2])[0] == pytest.approx(moves[0].sum() / moves[2].sum())


def test_ratio_of_means_matches_the_textbook_delta_method():
    numerator, denominator = np.array([1.0, 2.0, 9.0]), np.array([1.0, 2.0, 3.0])
    ratio, error = common.ratio_of_means(numerator, denominator)
    assert ratio == pytest.approx(2.0)
    # the mean of ratios (5/3) differs from the ratio of means
    covariance = np.cov(numerator, denominator)
    variance = (covariance[0, 0] - 2 * ratio * covariance[0, 1] + ratio ** 2 * covariance[1, 1]) / 3
    assert error == pytest.approx(variance ** 0.5 / denominator.mean())
    with pytest.raises(ValueError, match="equal length"):
        common.ratio_of_means(numerator, denominator[:2])


def test_inverse_width_fit_recovers_the_limit_and_the_coefficient():
    widths = [128, 256, 512, 1024]
    exact = experiment.inverse_width_fit(widths, [0.01 + 2 / n for n in widths], [0.1] * 4)
    assert (exact["a"], exact["b"]) == pytest.approx((0.01, 2.0))
    assert exact["chi2"] == pytest.approx(0, abs=1e-9)
    constant = experiment.inverse_width_fit(widths, [0.5] * 4, [0.1, 0.2, 0.3, 0.4])
    assert (constant["a"], constant["b"]) == pytest.approx((0.5, 0.0))
    widths, values, errors = [1, 2, 4, 8], [1.0, 0.2, 0.9, 0.1], [0.5, 1.0, 0.25, 2.0]
    noisy = experiment.inverse_width_fit(widths, values, errors)
    slope, intercept = np.polyfit(1 / np.array(widths), values, 1, w=1 / np.array(errors))
    assert (noisy["a"], noisy["b"]) == pytest.approx((intercept, slope))
    assert noisy["chi2"] > 0 and noisy["a_se"] > 0 and noisy["b_se"] > 0


@pytest.mark.parametrize("options, message", [
    ({"seeds": 0}, "seeds must be at least 1"),
    ({"depths": [4]}, "depths must be at least two distinct"),
    ({"depths": [4, 4]}, "depths must be at least two distinct"),
    ({"base_lr": 0}, "base_lr must be finite and positive"),
    ({"base_lr": -1}, "base_lr must be finite and positive"),
])
def test_measurement_rejects_invalid_inputs(options, message):
    with pytest.raises(ValueError, match=message):
        experiment.measurement(**options)


@pytest.mark.parametrize("options", [{"gain": True}, {"final_gain": True},
                                      {"gain": True, "final_gain": True}])
def test_normalized_stream_rejects_gains(options):
    with pytest.raises(ValueError, match="normalized stream does not support gain or final_gain"):
        prenorm_mlp_stack(stream="normalized", **options)


def test_output_identifies_base_learning_rate(capsys):
    base_lr = 0.0123
    results = experiment.measurement(widths=[8], depths=[2, 4], seeds=1, base_lr=base_lr)
    experiment.print_rules(base_lr)
    experiment.print_measurement(results)
    lines = capsys.readouterr().out.splitlines()
    rules = [line for line in lines if line.startswith("RULE ")]
    summaries = [line for line in lines if line.startswith("SUMMARY ")]
    assert rules and summaries
    assert all("base_lr=0.0123" in line for line in rules + summaries)


def test_movement_fits_distinguishes_finite_correction_from_power_law():
    depths = [16, 32, 64, 128, 256]
    finite = [0.8 + 0.4 / math.sqrt(depth) for depth in depths]
    power = [1.2 * depth ** -0.08 for depth in depths]
    finite_fit = experiment.movement_fits(depths, finite)
    power_fit = experiment.movement_fits(depths, power)
    assert finite_fit["finite_holdout_error"] < finite_fit["power_holdout_error"] * 0.01
    assert finite_fit["finite_limit"] == pytest.approx(0.8)
    assert power_fit["power_holdout_error"] < power_fit["finite_holdout_error"] * 0.01
    assert power_fit["power_exponent"] == pytest.approx(-0.08)


def test_bootstrap_fits_resamples_seed_trajectories():
    depths = [16, 32, 64, 128, 256]
    rows = []
    for depth in depths:
        center = 0.8 + 0.4 / math.sqrt(depth)
        samples = [center - 0.002, center, center + 0.002]
        rows.append({"depth": depth, "samples": {"movement_1": samples}})
    result = experiment.bootstrap_fits(rows, resamples=100, seed=4)
    assert result["finite_win_fraction"] == 1.0
    assert result["power_win_fraction"] == 0.0


def test_drift_measurement_prints_fits_after_the_summaries(capsys):
    results = [{"width": 64, "arm": "alpha_half", "base_lr": 0.05, "movement_ratio": 0.8,
                "rows": [{"depth": 16, "means": {"movement_1": 0.2}, "sds": {"movement_1": 0.01}},
                         {"depth": 64, "means": {"movement_1": 0.16}, "sds": {"movement_1": 0.02}}],
                "fits": {"finite_limit": 0.125, "finite_holdout_error": 0.003}}]
    experiment.print_measurement(results)
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2] == "SUMMARY arm=alpha_half n=64 base_lr=0.05 movement_ratio_64_16=0.8"
    assert lines[-1] == "FIT arm=alpha_half n=64 base_lr=0.05 finite_limit=0.125 finite_holdout_error=0.003"


def _record(width, depths, means, spread=0.001, base_lr=0.05, seed=0):
    """Measurement record whose per-depth seed samples average to `means` with independent zero-mean noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for depth, mean in zip(depths, means, strict=True):
        samples = (mean + spread * rng.permutation([-2.0, -1.0, 0.0, 1.0, 2.0])).tolist()
        rows.append({"depth": depth, "means": {"movement_1": float(np.mean(samples))},
                     "samples": {"movement_1": samples}})
    return {"width": width, "base_lr": base_lr, "rows": rows}


DEPTHS = [16, 32, 64, 128, 256]


def test_analyse_drift_declares_a_finite_correction_across_two_widths():
    means = [0.8 + 0.4 / math.sqrt(depth) for depth in DEPTHS]
    verdicts = experiment.analyse_drift([_record(64, DEPTHS, means, seed=1), _record(512, DEPTHS, means, seed=2)],
                                        resamples=100, seed=3)
    assert [verdict["verdict"] for verdict in verdicts] == ["finite-depth correction"] * 2
    assert all(verdict["bootstrap"]["finite_win_fraction"] >= 0.9 for verdict in verdicts)


def test_analyse_drift_rejects_a_finite_win_that_the_bootstrap_cannot_support():
    means = [0.8 + 0.4 / math.sqrt(depth) for depth in DEPTHS]
    verdicts = experiment.analyse_drift([_record(64, DEPTHS, means, 0.15, seed=1),
                                         _record(512, DEPTHS, means, 0.15, seed=2)], resamples=200, seed=3)
    for verdict in verdicts:
        assert verdict["fits"]["finite_holdout_error"] <= 0.5 * verdict["fits"]["power_holdout_error"]
        assert verdict["bootstrap"]["finite_win_fraction"] < 0.9
        assert verdict["verdict"] == "inconclusive"


def test_analyse_drift_reports_a_width_effect():
    means = [0.8 + 0.4 / math.sqrt(depth) for depth in DEPTHS]
    verdicts = experiment.analyse_drift([_record(64, DEPTHS, means),
                                         _record(512, DEPTHS, [m + 0.2 for m in means])], resamples=50)
    assert [verdict["verdict"] for verdict in verdicts] == ["width effect"] * 2


def test_analyse_drift_reports_genuine_depth_dependence():
    means = [0.9 * depth ** -0.2 for depth in DEPTHS]
    record = _record(64, DEPTHS, means)
    [verdict] = experiment.analyse_drift([record], resamples=100)
    # the fit (the largest depth held out) reads exact means, a sample's mean of rounded terms: its slope moves by at most
    # the log-depths' least-squares weights times the means' relative rounding, (samples + 2) ulps
    dx = np.log(DEPTHS[:-1]) - np.log(DEPTHS[:-1]).mean()
    rounding = (len(record["rows"][0]["samples"]["movement_1"]) + 2) * np.finfo(float).eps
    assert verdict["fits"]["power_exponent"] == pytest.approx(-0.2, abs=np.abs(dx).sum() / (dx ** 2).sum() * rounding)
    assert verdict["bootstrap"]["power_win_fraction"] >= 0.9
    assert verdict["verdict"] == "genuine depth dependence"


def test_analyse_drift_needs_two_widths_to_declare_a_finite_correction():
    means = [0.8 + 0.4 / math.sqrt(depth) for depth in DEPTHS]
    [verdict] = experiment.analyse_drift([_record(64, DEPTHS, means)], resamples=100)
    assert verdict["bootstrap"]["finite_win_fraction"] == 1
    assert verdict["verdict"] == "inconclusive"


@pytest.mark.usefixtures("shared_derivation")
def test_width_limit_movement_requires_and_uses_base_lr():
    with pytest.raises(TypeError):
        experiment.width_limit_movement(4)
    small = experiment.width_limit_movement(4, 0.05, virtual=32, sample=64)
    large = experiment.width_limit_movement(4, 0.5, virtual=32, sample=64)
    assert large > 3 * small


@pytest.mark.usefixtures("shared_derivation")
def test_width_limit_movement_matches_the_one_layer_closed_form():
    """The TP calculator at L = 1 against ``_one_layer_movement``, which is exact in lr (no O(lr^2) allowance): the
    only error is the calculator's seed noise, per-seed sd 4-5% at lr = 0.05 and not shrinking with ``virtual``
    (seeds 0-7 at virtual 512, 2048, 8192 gave z = -0.6, -1.5, +0.3), so 16 seeds give an SE near 1.1%."""
    lr = 0.05
    values = np.array([experiment.width_limit_movement(1, lr, seed) for seed in range(16)])
    error = values.std(ddof=1) / len(values) ** 0.5
    assert abs(values.mean() - _one_layer_movement(lr)) < 3 * error
    assert error < 0.02 * _one_layer_movement(lr)


def test_width_limit_comparison_uses_the_measured_series_lr(monkeypatch):
    calls = []
    monkeypatch.setattr(experiment, "width_limit_movement",
                        lambda depth, base_lr, seed: calls.append((depth, base_lr, seed)) or 0.1 * (seed + 1))
    record = {"base_lr": 0.05, "rows": [{"depth": 16, "means": {"movement_1": 0.15}},
                                        {"depth": 32, "means": {"movement_1": 0.14}}]}
    comparison = experiment.compare_width_limit(record, seeds=2)
    assert calls == [(16, 0.05, 0), (16, 0.05, 1), (32, 0.05, 0), (32, 0.05, 1)]
    assert comparison[0] == pytest.approx({"depth": 16, "measured": 0.15, "tp_mean": 0.15, "tp_sd": 0.1 * 2 ** 0.5 / 2})


@pytest.mark.parametrize("arm, other", [("alpha_half", "alpha_one"), ("alpha_one", "depth_independent_rates")])
def test_shared_derivation_equals_a_fresh_one_and_follows_the_arm(arm, other):
    def observed(result):
        graph, derivation, rules = result
        return repr((derivation.issues, derivation.forward, derivation.delta, derivation.grad, derivation.params,
                     derivation.scales, derivation.factors, rules, [op.output.name for op in graph.ops]))

    first, second = derive_arm(arm), derive_arm(arm)
    assert first[1] is not second[1]
    assert observed(first) == observed(second) == observed(experiment._derive(arm))
    assert observed(derive_arm(other)) == observed(experiment._derive(other)) != observed(first)


def test_verdict_calibration_fires_correctly_on_clean_nulls_and_not_on_noise():
    means = [0.8 + 0.4 / math.sqrt(depth) for depth in DEPTHS]
    clean = experiment.verdict_calibration(DEPTHS, means, [1e-6] * len(DEPTHS), 4, trials=5, resamples=50)
    assert clean["finite-depth correction"]["finite-depth correction"] == 1.0
    assert clean["genuine depth dependence"]["genuine depth dependence"] == 1.0
    noisy = experiment.verdict_calibration(DEPTHS, means, [0.2] * len(DEPTHS), 3, trials=20, resamples=50)
    assert all(row["inconclusive"] > 0.5 for row in noisy.values())
    assert all(sum(row.values()) == pytest.approx(1.0) for row in noisy.values())


def test_verdict_calibration_accepts_supplied_laws():
    means = [0.8 + 0.4 / depth for depth in DEPTHS]
    law = experiment.inverse_depth_law(DEPTHS, means)
    assert law == pytest.approx(means)
    result = experiment.verdict_calibration(DEPTHS, means, [1e-6] * len(DEPTHS), 4, trials=3, resamples=50,
                                            laws={"1/L": law})
    assert list(result) == ["1/L"]
    assert sum(result["1/L"].values()) == pytest.approx(1.0)


def _slope_derivative(corrections=theory.DEPTH_CORRECTIONS, h=1e-4):
    f = theory.movement_slope_depth_limit
    return (f(h, corrections=corrections) - f(-h, corrections=corrections)) / (2 * h)


def test_movement_slope_recursion_has_its_depth_limit_and_half_power_correction():
    limit = theory.movement_slope_depth_limit()
    coefficient = _slope_derivative()
    assert limit == pytest.approx(2.41112, abs=1e-5)
    assert coefficient == pytest.approx(3.17665, abs=1e-4)
    depths = np.array([1024.0, 2048.0, 4096.0])
    s = depths ** -0.5
    excess = [theory.movement_slope_recursion(int(depth))[-1] - limit for depth in depths]
    fitted, inverse_depth = np.linalg.lstsq(np.c_[s, s * s], excess, rcond=None)[0]
    assert fitted == pytest.approx(coefficient, abs=2e-4)
    assert 2.5 < inverse_depth < 3.3
    shares = [_slope_derivative((name,)) for name in theory.DEPTH_CORRECTIONS]
    assert sum(shares) == pytest.approx(coefficient, abs=1e-6)
    with pytest.raises(ValueError, match="unknown corrections"):
        theory.movement_slope_depth_limit(corrections=("width",))


@pytest.mark.usefixtures("shared_derivation")
@pytest.mark.parametrize("n, depth, seeds, rel", [(1024, 4, 2, 0.12), (512, 16, 3, 0.08)])
def test_movement_slope_recursion_matches_the_shipped_path(n, depth, seeds, rel):
    """Small lr, every stream state. rel is about 2.5 standard errors of the seed mean: the measured seed sd of m is
    about 6% at L=4, n=1024 and 3% at L=16, n=512. Dropping the Z-dot terms lowers m by 57% at L=4 and 55% at L=16."""
    predicted = theory.movement_slope_recursion(depth)
    measured = np.mean([experiment.movement_profile(n, depth, seed, 0.005) for seed in range(seeds)], axis=0)
    assert measured[0] == 0
    assert measured[1:] == pytest.approx(predicted[1:], rel=rel)


def test_first_step_zdot_coefficients_are_linear_in_depth():
    """c_k = -4 sqrt(2) s^3 k / (pi rho^2): exact within the first-order recursion because A^2 + B^2 = 1."""
    depth = 9
    s = depth ** -0.5
    rho2 = (1 - s) ** 2 + s ** 2
    _, c = theory._first_step_variances(depth)
    assert c == pytest.approx(-4 * np.sqrt(2) * s ** 3 * np.arange(depth + 1) / (np.pi * rho2), abs=1e-15)


def _layer_kink_integrals(variance, c, s, lr):
    """E[(relu(U') - relu(U)) Q] - lr E[1[U>0] D Q] and E(relu(U') - relu(U))^2 - lr^2 E[1[U>0] D^2], U' = U + lr D on
    active units (D = N + sqrt(2) c Q - s sqrt(2/pi) sign Q) and U + lr N on inactive ones; U integrated exactly."""

    def density(x):
        return np.exp(-x * x / 2) / np.sqrt(2 * np.pi)

    def active(w):   # E[relu(U + w) - U - w; U > 0] and E[(relu(U + w) - U)^2 - w^2; U > 0]
        if w >= 0:
            return 0.0, 0.0
        inside = ndtr(-w) - 0.5
        return density(w) + w * ndtr(w) - density(0) - w / 2, inside + w * density(w) - w * w * inside

    def inactive(w):   # E[relu(U + w); U < 0] and E[relu(U + w)^2; U < 0]
        if w <= 0:
            return 0.0, 0.0
        inside = ndtr(w) - 0.5
        first = density(w) - density(0) + w * inside
        return first, inside - w * density(w) + 2 * w * (density(w) - density(0)) + w * w * inside

    def given_q(q, which):
        shift = np.sqrt(2) * c * q - s * np.sqrt(2 / np.pi) * np.sign(q)

        def terms(noise):
            return active(lr * (noise + shift))[which] + inactive(lr * noise)[which]
        if variance == 0:
            value = terms(0.0)
        else:
            sd = np.sqrt(variance)
            value = quad(lambda x: terms(x) * density(x / sd) / sd, -12 * sd, 12 * sd, points=[-shift],
                         limit=400, epsabs=1e-15, epsrel=1e-12)[0]
        return value * (q if which == 0 else 1) * density(q)

    return [sum(quad(given_q, lo, hi, args=(which,), limit=200, epsabs=1e-15)[0] for lo, hi in ((-12, 0), (0, 12)))
            for which in (0, 1)]


@pytest.mark.parametrize("variance, c, s", [(4.0, -0.3, 0.25), (0.0, 0.0, 0.5), (1.5, -0.1, 1.0)])
def test_kink_terms_are_the_small_lr_limits_of_the_layer_integrals(variance, c, s):
    """The u-space coefficient shift is sqrt(2) E[K Q] / lr^2 and the noise shift 2 E[K-part of the square] / lr^3
    as lr -> 0 (their O(lr) remainders are about 1e-5 relative at lr = 1e-3)."""
    gamma, noise = theory._kink_terms(np.array([variance]), np.array([c]), s)
    lr = 1e-3
    stein, square = _layer_kink_integrals(variance, c, s, lr)
    assert np.sqrt(2) * stein / lr ** 2 == pytest.approx(gamma[0], rel=2e-4)
    assert 2 * square / lr ** 3 == pytest.approx(noise[0], rel=2e-4)


def _one_layer_movement(lr):
    """Width-limit first-step movement of h_1 at L = 1 (s = rho = 1, h_1 = u), exact in lr > 0 under the Z-dot rules:
    the branch b' = xi' + kappa G - lr beta' sign G with xi' Gaussian (variance E z'^2, covariance E z z' with b), the
    step da = -lr sign(Z - H) sign G, h_1' = Norm(u' + da (u' - H))."""
    p0 = 1 / np.sqrt(2 * np.pi)
    e = lr * np.sqrt(2 / np.pi)                    # an active unit's pre-activation moves by -e sign Q
    tail, first = 1 - ndtr(e), p0 * np.exp(-e * e / 2)
    second = e * first + tail                      # int_e^inf u^k phi(u) du for k = 0, 1, 2
    shifted = first - e * tail                     # E[relu(U - e); U > 0]
    square = (second - 2 * e * first + e * e * tail + 0.5 + 2 * e * p0 + e * e / 2) / 2
    cross = (second - e * first + 0.5 + e * p0) / 2
    kappa = p0 * (shifted - p0 - e / 2)            # E[z' Q], the Z-dot coefficient on G
    beta = (shifted + p0 + e / 2) / 2              # E[1[U>0] z']
    sign_mean = np.sqrt(2 / np.pi)
    sigma = np.sqrt(square + kappa ** 2 + lr ** 2 * beta ** 2 - 2 * lr * beta * kappa * sign_mean)
    s_u = (kappa * sign_mean - lr * beta) / sigma                  # E[sign G u']
    z_v = np.sqrt(2) * cross / sigma - lr * s_u / np.sqrt(np.pi)   # E[Z v']
    tilt = 2 * (kappa * sign_mean - lr * beta) * sign_mean * cross / sigma ** 2 + s_u / np.sqrt(np.pi)
    return np.sqrt(2 - 2 * z_v / np.sqrt(1 - 2 * lr * tilt + 2 * lr ** 2))


def test_kink_coefficient_matches_a_direct_one_layer_computation():
    slope = theory.movement_slope_recursion(1)[-1]
    assert _one_layer_movement(1e-4) / 1e-4 == pytest.approx(slope, rel=1e-5)   # the kink term is 3.5e-6 here

    def relative(lr):
        return (_one_layer_movement(lr) / (lr * slope) - 1) / lr
    assert 2 * relative(1e-3) - relative(2e-3) == pytest.approx(theory.movement_kink_coefficient(1)[-1], abs=1e-4)


def test_kink_coefficient_is_the_exact_derivative_and_has_its_depth_limit():
    depth = 8
    variance, c = theory._first_step_variances(depth)
    gamma, noise = theory._kink_terms(variance[:-1], c[:-1], depth ** -0.5)
    shifted = [theory._first_step_variances(depth, lambda l, *_: (h * gamma[l], h * noise[l], 0.0))[0][-1]
               for h in (-1, 0.3, 1)]
    # quadratic in the kink scale: the value at 0.3 is fixed by those at -1, 0, 1
    slope, curvature = (shifted[2] - shifted[0]) / 2, (shifted[2] + shifted[0]) / 2 - variance[-1]
    assert shifted[1] == pytest.approx(variance[-1] + 0.3 * slope + 0.09 * curvature, rel=1e-12)
    assert theory.movement_kink_coefficient(depth)[-1] == pytest.approx(slope / (2 * variance[-1]), rel=1e-12)
    depths = np.array([1024.0, 2048.0, 4096.0])
    s = depths ** -0.5
    values = [theory.movement_kink_coefficient(int(L))[-1] for L in depths]
    limit = np.linalg.solve(np.c_[np.ones(3), s, s * s], values)[0]
    assert limit == pytest.approx(theory.movement_kink_depth_limit(), abs=2e-4)


LRS = (0.0025, 0.005, 0.01, 0.02, 0.04)


def _interpolated_coefficients(movement, step=5e-3, points=8):
    """(slope, k, j) of movement(lr) = lr slope (1 + k lr + j lr^2 + ...): movement^2 / lr^2 interpolated at lr = step,
    ..., points step (at smaller rates the closed forms lose digits to cancellation; this grid is stable to 1e-5)."""
    lrs = step * np.arange(1, points + 1)
    values = np.array([movement(lr) ** 2 for lr in lrs]) / lrs ** 2
    c0, c1, c2 = np.polynomial.polynomial.polyfit(lrs, values, points - 1)[:3]
    k = c1 / (2 * c0)
    return np.sqrt(c0), k, (c2 / c0 - k * k) / 2


def _one_layer_flip_free_movement(lr):
    """Width-limit first-step movement of h_1 at L = 1 with the init ReLU mask kept after the step (Z-dot rules, exact
    in lr): b' = (Z - lr Y) / sqrt 2, Y = sqrt(2/pi) N' + (sqrt 2 / pi) G + sign(G) / sqrt(pi) (N' fresh: the W_a step
    through W_b; G: its Stein term; sign G: the W_b step), u' = Norm b', v' = u' - lr sign((Z - H) G) (u' - H)."""
    tilt = 1 / np.pi + 2 / np.pi ** 2              # E[Z sign(Z - H) sign(G) Y]
    scale = np.sqrt(1 + lr * lr * (3 / np.pi + 6 / np.pi ** 2))      # RMS of Z - lr Y
    overlap = (1 + lr * lr * tilt) / scale         # E[Z v']
    square = 1 + 2 * lr * lr + 4 * lr * lr * tilt / scale ** 2 + 2 * lr * lr * tilt / scale    # E v'^2
    return np.sqrt(2 - 2 * overlap / np.sqrt(square))


def test_flip_curvature_is_the_one_layer_gap_between_the_exact_and_flip_free_steps():
    """At L = 1 (N = 0, c = 0) the flips' lr^2 term (+0.0325) is almost all the mean-relu shift (+0.0326; the kinks'
    square adds -0.0002); the flip-free j is the final normalisation's -(3/8) slope^2 = -2.1175 and -0.1961 more."""
    slope, k, j = _interpolated_coefficients(_one_layer_movement)
    _, k_free, j_free = _interpolated_coefficients(_one_layer_flip_free_movement)
    assert slope == pytest.approx(theory.movement_slope_recursion(1)[-1], rel=1e-9)
    assert k == pytest.approx(theory.movement_kink_coefficient(1)[-1], abs=1e-5)
    assert k_free == pytest.approx(0, abs=1e-6)
    assert j - j_free == pytest.approx(theory.movement_flip_curvature(1), abs=1e-4)
    assert j_free == pytest.approx(-3 / 8 * slope ** 2 - 0.1961, abs=1e-4)
    assert theory.movement_flip_curvature(16) == pytest.approx(theory.movement_flip_curvature(16, 5e-4),
                                                                    abs=1e-6)


def test_flip_free_monte_carlo_matches_the_one_layer_closed_form():
    """The instrument for the flip-free j at L >= 2: n = 256 networks with the init masks kept, +-lr averaged ratio of
    mean squared movements at lr = 0.0025 (its lr^4 remainder is below 1e-4 of the signal). At 1000 seeds, n = 512 it
    gives -2.3124 +- 0.0042 against the closed form's -2.3136; dropping the -0.196 beyond the chord is 15 SE here."""
    _, _, j_free = _interpolated_coefficients(_one_layer_flip_free_movement)
    lr = 0.0025
    samples = sign_step.kink_samples(256, 1, range(200), [lr], flips=False)
    ratio, error = common.ratio_of_means((samples[1] + samples[2]) / 2, samples[0])
    assert abs((ratio - 1) / (2 * lr * lr) - j_free) < 3 * error / (2 * lr * lr)
    assert error / (2 * lr * lr) < 0.015


def _seed_mean(values):
    values = np.asarray(values)
    return values.mean(axis=0), values.std(axis=0, ddof=1) / len(values) ** 0.5


def test_width_limit_sign_step_matches_the_one_layer_closed_forms():
    """The exact-in-lr particle evaluator against the L = 1 closed forms above, ten samples of 1e5 particles: m(lr) /
    m(0.001) at lr = 0.1, 0.3 with and without flips (per-sample sd 2e-4, 1.2e-3), and k, j_flip, j_x (sd 4e-4, 2e-4,
    6e-3). Without flips the lr = 0.3 ratio moves by 0.005, 13 SE here."""
    samples = range(10)
    lrs = np.array([0.0, 0.001, 0.1, 0.3])
    for flips, movement in ((True, _one_layer_movement), (False, _one_layer_flip_free_movement)):
        squares = np.array([theory.width_limit_sign_step(1, lrs, 100_000, seed, flips) for seed in samples])
        mean, error = _seed_mean(np.sqrt(squares[:, 2:] / squares[:, 1:2]) * lrs[1] / lrs[2:])
        exact = [movement(lr) / lr / (movement(lrs[1]) / lrs[1]) for lr in lrs[2:]]
        assert np.all(np.abs(mean - exact) < 3 * error), flips
        assert np.all(error < [1e-4, 6e-4])
    slope, k, j = _interpolated_coefficients(_one_layer_movement)
    _, _, j_free = _interpolated_coefficients(_one_layer_flip_free_movement)
    runs = [theory.width_limit_lr_coefficients(1, 100_000, seed) for seed in samples]
    for name, exact in (("k", k), ("j_flip", j - j_free), ("j_x", j_free + 3 / 8 * slope ** 2)):
        mean, error = _seed_mean([run[name] for run in runs])
        assert abs(mean - exact) < 3 * error, name
        assert error < 0.01 * abs(exact), name


@pytest.mark.parametrize("depth", [2, 3])
def test_flip_curvature_matches_the_exact_in_lr_width_limit(depth):
    """The recursion's k and j_flip (perturbative, O(L^2)) against the exact-in-lr particle evaluator (no shared
    modelling code), 16 samples of 1e5 particles. Per-sample sd of j_flip is about 1.4% of it; at 200 samples L = 2
    gives 0.10400 +- 0.00005 against 0.10397. The recursion without its mean-relu term or with the kinks taken at the
    first-order input moments is excluded."""
    runs = [theory.width_limit_lr_coefficients(depth, 100_000, seed) for seed in range(16)]
    for name, predicted in (("k", theory.movement_kink_coefficient(depth)[-1]),
                            ("j_flip", theory.movement_flip_curvature(depth))):
        mean, error = _seed_mean([run[name] for run in runs])
        assert abs(mean - predicted) < 3 * error, name
        assert error < 0.005 * abs(predicted), name
    for terms in (("kinked_inputs",), ("mean_relu",)):
        assert abs(mean - theory.movement_flip_curvature(depth, terms=terms)) > 10 * error, terms
    with pytest.raises(ValueError, match="unknown terms"):
        theory.movement_flip_curvature(depth, terms=("width",))


@pytest.mark.usefixtures("shared_derivation")
def test_sign_step_movements_is_the_shipped_first_step():
    n, depth, seed = 32, 3, 1
    params = sign_step.parameters(experiment.build_case(n, depth, seed, "alpha_half")[0])
    for lr in (0.05, 0.3):
        assert sign_step.sign_step_movements(params, depth, [lr])[0] == pytest.approx(
            experiment.movement_profile(n, depth, seed, lr)[-1], rel=1e-10)
    flipped = params | {"W_out__0": -params["W_out__0"]}
    assert sign_step.sign_step_movements(params, depth, [-0.3]) == pytest.approx(
        sign_step.sign_step_movements(flipped, depth, [0.3]), rel=1e-12)
    tangent = sign_step.linear_movement(params, depth)[-1]
    assert sign_step.sign_step_movements(params, depth, [1e-7], flips=False)[0] == pytest.approx(tangent, rel=1e-6)
    masked, free = (sign_step.sign_step_movements(params, depth, [0.3], flips) for flips in (False, True))
    assert not np.allclose(masked, free, rtol=1e-3)


@pytest.mark.usefixtures("shared_derivation")
def test_init_parameters_have_the_build_case_layout_and_law():
    built = sign_step.parameters(experiment.build_case(16, 2, 0, "alpha_half")[0])
    drawn = sign_step.init_parameters(16, 2, 0)
    assert {name: value.shape for name, value in drawn.items()} == {name: value.shape for name, value in built.items()}
    assert all(torch.equal(drawn[f"step__{l}"], built[f"step__{l}"]) for l in range(2))
    weights = sign_step.init_parameters(512, 1, 3)["W_a__0"]
    built = sign_step.parameters(experiment.build_case(512, 1, 3, "alpha_half")[0])
    for matrix in (weights, built["W_a__0"], built["W_b__0"]):
        assert float(matrix.std()) * 512 ** 0.5 == pytest.approx(1, abs=0.01)   # sd of the estimate: 0.0014
    assert not torch.equal(weights, sign_step.init_parameters(512, 1, 4)["W_a__0"])


@pytest.mark.parametrize("depth, seeds", [(2, 400), (3, 500), (4, 600)])
def test_kink_coefficient_matches_a_finite_width_monte_carlo(depth, seeds):
    """The recursion's k at N != 0, c != 0 against the exact first step of n = 256 networks (``sign_step_movements``,
    shares no code with the recursion), +-lr averaged, fitted as a quadratic in lr. The bootstrap SE (0.04 to 0.05) is
    calibrated at L = 2, 3: seed batches of 400 have sd 0.042, 0.054 against mean SE 0.041, 0.054; at L = 4 the SE runs
    about 13% low (batch sd 0.068 against 0.059).
    At 4000 seeds n = 256 gives z +0.6, +0.4, -2.7 at L = 2, 3, 4; n = 512 and 1024 give -0.0 and -1.1 at L = 4.
    Dropping either kink term moves k by 0.2 to 0.46, at least 4 SE here."""
    fit = sign_step.symmetric_kink_fit(sign_step.kink_samples(256, depth, range(seeds), LRS), LRS)
    assert abs(fit["k"] - theory.movement_kink_coefficient(depth)[-1]) < 3 * fit["k_se"]
    assert fit["k_se"] < 0.055


@pytest.mark.usefixtures("shared_derivation")
@pytest.mark.parametrize("n, depth, seed", [(64, 4, 0), (128, 16, 3)])
def test_linear_movement_is_the_small_lr_limit_of_the_shipped_step(n, depth, seed):
    """At lr = 1e-7 the shipped step's kink term is below 1e-7 relative."""
    params = sign_step.parameters(experiment.build_case(n, depth, seed, "alpha_half")[0])
    shipped = experiment.movement_profile(n, depth, seed, 1e-7)
    assert sign_step.linear_movement(params, depth)[1:] == pytest.approx(shipped[1:], rel=1e-6)
    replaced = sign_step.linear_movement(params, depth, sign_step.REPLACEMENTS)
    assert not np.allclose(replaced[1:], shipped[1:], rtol=1e-3)
    factors = [sign_step.linear_movement(params, depth, names)
               for names in (("branch_rms",), ("branch_rms_relu", "branch_rms_wb"), ("branch_rms_relu",))]
    assert factors[1] == pytest.approx(factors[0], rel=1e-12)
    assert not np.allclose(factors[2][1:], factors[0][1:], rtol=1e-3)
    with pytest.raises(ValueError, match="unknown replacements"):
        sign_step.linear_movement(params, depth, ("width",))


def test_finite_width_offsets_match_the_tangent_rms_replacements():
    """The layer-local delta method against ``linear_movement``'s tangent RMS replacements, n = 128, L = 4, 2000 seeds;
    branch factor moments exact at n = 128 (leading order is 7% lower), covariances at leading order. At 4000 seeds the
    drops 9.9 +- 0.5 and 3.7 +- 0.3 stand +1.0 and +1.8 SE above. The gradient's branch term is not asserted: at L = 16
    it is 0.24 +- 0.035 (n units, about 10%) low at n = 128 and 512 alike, in its active-unit factor
    (docs/research/normalized_stream.md). The gradient's stream RMS rescales every lower gradient, so its replacement
    changes no sign."""
    n, depth, seeds = 128, 4, 2000
    cases = {"branch_tangent": ("branch_rms", "tangent"), "stream_tangent": ("stream_rms", "tangent"),
             "stream_gradient": ("stream_rms", "gradient")}
    moves = np.zeros((len(cases) + 1, seeds))
    for seed in range(seeds):
        params = sign_step.init_parameters(n, depth, seed)
        moves[0, seed] = sign_step.linear_movement(params, depth)[-1]
        for row, (name, where) in enumerate(cases.values(), 1):
            moves[row, seed] = sign_step.linear_movement(params, depth, (name,), (where,))[-1]
    assert np.array_equal(moves[0], moves[3])
    drops = n * (moves[0] ** 2 - moves[1:3] ** 2) / theory.movement_slope_recursion(depth)[-1] ** 2
    predicted = theory.finite_width_offsets(depth, n)
    for name, drop in zip(("branch_tangent", "stream_tangent"), drops, strict=True):
        assert abs(drop.mean() - predicted[name]) < 3 * drop.std(ddof=1) / seeds ** 0.5, name


@pytest.fixture(scope="module")
def branch_rms_samples():
    return sign_step.branch_rms_samples(128, 2, range(400), [])


def test_branch_factor_moments_match_the_network_and_split_additively(branch_rms_samples):
    """The exact factor moments at n = 128 against the per-layer X, Y of networks (400 seeds, L = 2; 800 samples per
    factor, SE about 0.4 in these n units); at leading order the X and Y replacements add up to the full one."""
    n = 128
    for name, (first, second) in theory.branch_factor_inverse_moments(n).items():
        for power, exact in ((0.5, first), (1.0, second)):
            values = n * (branch_rms_samples[name].ravel() ** -power - 1)
            assert abs(values.mean() - exact) < 3 * values.std(ddof=1) / values.size ** 0.5, (name, power)
    parts = np.add(theory._branch_factor_moments(None, "X"), theory._branch_factor_moments(None, "Y"))
    assert parts == pytest.approx(theory._branch_factor_moments(None, "XY"), rel=1e-12)
    assert theory._branch_factor_moments(None, "XY") == pytest.approx((21 / 8, 7 / 4, 7 / 4), rel=1e-12)


def test_control_variate_drop_removes_the_branch_factor_noise(branch_rms_samples):
    """Synthetic drops linear in each layer's X^-1/2 plus small noise: the control-variate mean recovers the constant
    with an SE far below the raw one."""
    n, depth, seeds = 128, 2, 400
    samples = branch_rms_samples.copy()
    exact = 1 + theory.branch_factor_inverse_moments(n)["X"][0] / n
    rng = np.random.default_rng(0)
    drop = 2.0 + 50 * (samples["X"] ** -0.5 - exact).sum(axis=1) + 0.01 * rng.standard_normal(seeds)
    slope = theory.movement_slope_recursion(depth)[-1]
    samples["moves"] = np.stack([np.full(seeds, 3.0), np.sqrt(9 - drop * slope ** 2 / n)])
    mean, error = sign_step.control_variate_drop(samples, 1, n, depth)
    raw = drop.std(ddof=1) / seeds ** 0.5
    assert abs(mean - 2.0) < bands.z() * error             # 400 seeds: the t quantile is the normal's
    assert error < raw / 20


def test_kink_fit_recovers_the_kink_and_curvature_coefficients():
    rates = np.array([0.0005, 0.005, 0.01, 0.02, 0.05])
    k, j = -0.5, -4.0
    rng = np.random.default_rng(0)
    scale = 1 + 0.05 * rng.standard_normal(64)               # per-seed slope, shared by the rates (paired)
    jitter = 1 + 1e-6 * rng.standard_normal((len(rates), 64))
    moves = rates[:, None] * (1 + k * rates + j * rates ** 2)[:, None] * scale * jitter
    fit = experiment.kink_fit(moves, rates, resamples=200)
    reference = 1 + k * rates[0] + j * rates[0] ** 2        # y = (k + j (lr + lr_0)) / reference
    assert (fit["k"], fit["j"]) == pytest.approx((k / reference, j / reference), rel=1e-4)
    small = (k + j * (rates[1:3] + rates[0])) / reference
    assert small.min() - 1e-6 <= fit["k_small"] <= small.max() + 1e-6
    assert 0 < fit["k_se"] < 1e-3


def _run_main(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["normalized_stream_depth", *args])
    experiment.main()
    return capsys.readouterr().out.splitlines()


@pytest.mark.usefixtures("shared_derivation")
def test_main_runs_each_mode_on_a_tiny_stack(monkeypatch, capsys, tmp_path):
    """Default (rules and the three arms), --structured, --drift with --out, then --analyse and --tp-compare on it."""
    tiny = ["--n", "8", "--depths", "2", "4", "--seeds", "1"]
    lines = _run_main(monkeypatch, capsys, *tiny)
    assert sum(line.startswith("RULE ") for line in lines) == 6
    assert sum(line.startswith("SUMMARY ") for line in lines) == len(experiment.ARMS)
    assert sum(line.startswith("STRUCTURED ") for line in _run_main(monkeypatch, capsys, "--structured")) == 12
    out = tmp_path / "drift.json"
    lines = _run_main(monkeypatch, capsys, *tiny, "--drift", "--out", str(out))
    assert [line.split()[0] for line in lines if not line.startswith("RULE ")] == ["arm=alpha_half"] * 2 + ["SUMMARY"]
    [record] = json.loads(out.read_text())
    assert [row["depth"] for row in record["rows"]] == [2, 4] and len(record["rows"][0]["samples"]["movement_1"]) == 1
    # two depths leave no held-out fit
    assert _run_main(monkeypatch, capsys, "--analyse", str(out)) == ["VERDICT n=8 base_lr=0.5 inconclusive"]
    compared = _run_main(monkeypatch, capsys, "--tp-compare", str(out))
    assert [line.split()[3] for line in compared] == ["L=2", "L=4"]


@pytest.mark.parametrize("args, message", [
    (["--out", "x.json"], "--out needs --drift"),
    (["--drift", "--structured"], "argument --structured: not allowed with argument --drift"),
])
def test_main_rejects_meaningless_combinations(monkeypatch, capsys, args, message):
    monkeypatch.setattr(sys, "argv", ["normalized_stream_depth", *args])
    with pytest.raises(SystemExit):
        experiment.main()
    assert message in capsys.readouterr().err
