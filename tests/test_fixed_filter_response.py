import math

import pytest
import torch

import experiments.fixed_filter_response as experiment
from experiments.fixed_filter_response import (BATCHES, HAC_LAG, ProcessEstimate, integrated_covariance,
                                                measure_process, normalized_split_skew, response, slopes,
                                                traced_projections, run_measurement)

CALIBRATION_SEEDS = range(3)
HELD_OUT_SEEDS = range(3, 6)


def _batch_means(batch, repetitions, generator, asymmetric):
    shape = (repetitions, batch, 1)
    if asymmetric:
        tokens = torch.empty(shape, dtype=torch.float64).exponential_(1, generator=generator) - 1
    else:
        tokens = torch.randn(shape, dtype=torch.float64, generator=generator)
    return tokens.mean(1)


def test_split_skew_scalar_estimator_null_and_alternative():
    batch, repetitions = 16, 40_000
    results = []
    for asymmetric in (False, True):
        generator = torch.Generator().manual_seed(817 + asymmetric)
        arms = [_batch_means(size, repetitions, generator, asymmetric)
                for size in (batch // 2, batch // 2, batch)]
        results.append(float(normalized_split_skew(*arms, batch)))
    assert results == pytest.approx([0.0, 2 / math.sqrt(batch)], abs=0.035)


def _slope(values):
    x = torch.tensor([math.log(batch) for batch in BATCHES], dtype=torch.float64)
    design = torch.stack((torch.ones_like(x), x), 1)
    return float((torch.linalg.pinv(design) @ torch.tensor(values, dtype=torch.float64).log())[1])


def test_split_skew_multiseed_batch_slope_calibration():
    repetitions = 8192
    by_seed = []
    null_by_seed = []
    for seed in (*CALIBRATION_SEEDS, *HELD_OUT_SEEDS):
        alternatives = []
        nulls = []
        for batch in BATCHES:
            for asymmetric, destination in ((False, nulls), (True, alternatives)):
                generator = torch.Generator().manual_seed(100_003 + 101 * seed + batch + asymmetric)
                arms = [_batch_means(size, repetitions, generator, asymmetric)
                        for size in (batch // 2, batch // 2, batch)]
                destination.append(float(normalized_split_skew(*arms, batch)))
        by_seed.append(alternatives)
        null_by_seed.append(nulls)
    expected = [2 / math.sqrt(batch) for batch in BATCHES]
    for seed_set in (CALIBRATION_SEEDS, HELD_OUT_SEEDS):
        alternative = torch.tensor([by_seed[seed] for seed in seed_set]).mean(0).tolist()
        null = torch.tensor([null_by_seed[seed] for seed in seed_set]).mean(0).tolist()
        assert alternative == pytest.approx(expected, abs=0.1)
        assert null == pytest.approx([0.0] * len(BATCHES), abs=0.08)
        assert _slope(alternative) == pytest.approx(-0.5, abs=0.08)
        assert alternative[2] - abs(null[2]) > 0.3


def test_traced_backward_preserves_scalar_gradient_statistic():
    batch = 4
    token_batches = [torch.tensor(values, dtype=torch.float64) for values in
                     ([1, -1], [2, 0], [-2, 1], [3, -1], [1, 0, -1, 2], [0, 2, -1, 1])]
    projected = traced_projections(batch, 0, token_batches)
    direct = torch.tensor([values.mean() for values in token_batches])
    assert projected.tolist() == pytest.approx(direct.tolist(), abs=1e-12)
    traced_statistic = normalized_split_skew(projected[:2, None], projected[2:4, None],
                                             projected[4:, None], batch)
    direct_statistic = normalized_split_skew(direct[:2, None], direct[2:4, None], direct[4:, None], batch)
    assert float(traced_statistic) == pytest.approx(float(direct_statistic), abs=1e-12)


def _ar_acquirer(seed, response_power, covariance_power, steps=6000, rho=0.8):
    calls = 0
    def acquire(batch, force):
        nonlocal calls
        generator = torch.Generator().manual_seed(seed + calls)
        calls += 1
        innovations = torch.randn(steps + 200, 3, generator=generator, dtype=torch.float64)
        series = torch.zeros_like(innovations)
        innovation_scale = batch ** (covariance_power / 2)
        mean = batch ** response_power * force
        for index in range(1, len(series)):
            series[index] = rho * series[index - 1] + (1 - rho) * mean + innovation_scale * innovations[index]
        return series[200:]
    return acquire


@pytest.mark.parametrize("powers", [(0.0, 0.0), (0.35, 0.6)])
def test_same_grid_process_calibration_recovers_batch_powers(powers):
    estimates = [measure_process(batch, _ar_acquirer(90 + batch, *powers), 0.2) for batch in BATCHES]
    assert slopes(estimates).tolist() == pytest.approx(list(powers), abs=0.1)


def test_hac_cutoff_is_calibrated_and_stable():
    rho = 0.8
    sample = _ar_acquirer(122, 0, 0, steps=30_000, rho=rho)(4, 0)
    expected = 1 / (1 - rho) ** 2
    estimates = [float(integrated_covariance(sample, lag)) for lag in (HAC_LAG, 2 * HAC_LAG)]
    assert estimates == pytest.approx([expected, expected], rel=0.13)
    assert estimates[0] == pytest.approx(estimates[1], rel=0.08)


def test_estimator_errors_name_the_contract():
    sample = torch.zeros(4, 2)
    with pytest.raises(ValueError, match="positive even integer"):
        normalized_split_skew(sample, sample, sample, 3)
    with pytest.raises(ValueError, match="max_lag"):
        integrated_covariance(sample, 4)
    with pytest.raises(ValueError, match="force must be positive"):
        response(sample, sample, 0)
    with pytest.raises(ValueError, match="exactly one point"):
        slopes([ProcessEstimate(1, 1)])


@pytest.mark.parametrize("batches", [[4], [4, 4]])
def test_slopes_rejects_unidentified_batch_grid(batches):
    estimates = [ProcessEstimate(2, 3) for _ in batches]
    with pytest.raises(ValueError, match="at least two distinct points"):
        slopes(estimates, batches)


@pytest.mark.parametrize("batches", [[0, 4], [float("inf"), 4]])
def test_slopes_rejects_invalid_batch_sizes(batches):
    estimates = [ProcessEstimate(2, 3) for _ in batches]
    with pytest.raises(ValueError, match="finite and positive"):
        slopes(estimates, batches)


def test_shipped_skew_transports_asymmetric_token_law():
    def projected(sizes, repetitions, generator):
        return [(torch.empty(repetitions, size, 1, dtype=torch.float64)
                 .exponential_(1, generator=generator) - 1).mean(1) for size in sizes]

    value = experiment._shipped_skew(16, 32, 7, 20_000, projected)
    assert value == pytest.approx(2 / math.sqrt(16), abs=0.04)


def test_fixed_filter_rendering_reports_only_explicit_underdetermination(monkeypatch):
    for optimizer in (experiment.MUON, experiment.LION):
        missing = experiment.rendered_configuration(4, 32, optimizer)["undetermined"]
        assert all("fixed-beta stationary response and integrated covariance are underived" in item["reason"]
                   for item in missing)
    monkeypatch.setattr(experiment, "_shipped_setup",
                        lambda *args: (_ for _ in ()).throw(ValueError("malformed group")))
    with pytest.raises(ValueError, match="malformed group"):
        experiment.rendered_configuration(4, 32)


def test_shipped_measurement_separates_response_null_and_covariance_arms(monkeypatch):
    calls = []

    def acquire(batch, duration, seed, force, lag, data_seed=None):
        calls.append((batch, seed, force, data_seed))
        source = data_seed or seed + 91_003
        values = torch.tensor([source % 17, source % 11 + 1, source % 7 + 3,
                               source % 5 + 6, source % 3 + 10], dtype=torch.float64)
        return (values + force)[:, None], float(integrated_covariance(values, lag))

    monkeypatch.setattr(experiment, "_shipped_run", acquire)
    monkeypatch.setattr(experiment, "_shipped_skew", lambda *args: float(args[2]))
    monkeypatch.setattr(experiment, "rendered_configuration", lambda *args: [{"lr": 0.25}])
    batches = (4, 6, 8, 10)
    report = run_measurement(batches=batches, duration=100, seeds=(1, 2, 3),
                             held_out=(4, 5, 6), repetitions=2, lags=(0, 1))
    for row in report["rows"]:
        seed = row["seed"]
        zero = acquire(row["batch"], 100, seed, 0.0, 0, seed + 1_000_003)[0]
        assert row["integrated_covariance"] == pytest.approx(float(integrated_covariance(zero, 0)))
        assert row["filter_tails"]["1"] == pytest.approx(float(integrated_covariance(zero, 1)))
        null_a = acquire(row["batch"], 100, seed, 0.0, 0, seed + 2_000_003)[0]
        null_b = acquire(row["batch"], 100, seed, 0.0, 0, seed + 3_000_003)[0]
        assert row["response_null"] == pytest.approx(float(response(null_a, null_b, 0.1)))
    assert len({row["response_null"] for row in report["rows"]}) > 1
    held_out = [row for row in report["rows"] if row["role"] == "held_out"]
    for row in held_out:
        limit = report["response_null_limits"][str(row["batch"])]
        assert row["response_outside_calibrated_null"] == (abs(row["response"]) > limit)
    for batch, seed, force, data_seed in calls[:5]:
        assert batch in batches
        assert seed in range(1, 7)
        assert force in (-0.1, 0.0, 0.1)
        if force:
            assert data_seed is None


@pytest.mark.parametrize("kwargs, message", [
    ({"batches": (4, 6, 8)}, "four distinct"),
    ({"batches": (4, 6, 8, 9)}, "positive even"),
    ({"duration": 16}, "stationary tail"),
    ({"lags": ()}, "unique nonnegative"),
    ({"seeds": (1, 2), "held_out": (4, 5, 6)}, "at least three"),
])
def test_measurement_grid_rejects_before_acquisition(monkeypatch, kwargs, message):
    monkeypatch.setattr(experiment, "_shipped_run", lambda *args, **kw: pytest.fail("acquired before validation"))
    arguments = {"batches": (4, 6, 8, 10), "duration": 100, "seeds": (1, 2, 3),
                 "held_out": (4, 5, 6), "repetitions": 2, "lags": (0, 1)}
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        run_measurement(**arguments)
