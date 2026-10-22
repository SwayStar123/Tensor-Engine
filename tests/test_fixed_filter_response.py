import math

import pytest
import torch

import experiments.fixed_filter_response as experiment
from experiments.fixed_filter_response import (BATCHES, HAC_LAG, ProcessEstimate, integrated_covariance,
                                                measure_process, normalized_split_skew, response, slopes,
                                                run_measurement)
from tensor_engine.torch_optim import EngineOptimizer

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


def test_hac_cutoff_distinguishes_inadequate_and_stable_windows():
    rho = 0.9
    sample = _ar_acquirer(122, 0, 0, steps=30_000, rho=rho)(4, 0)
    expected = 1 / (1 - rho) ** 2
    inadequate = float(integrated_covariance(sample, 2))
    adequate = [float(integrated_covariance(sample, lag)) for lag in (HAC_LAG, 2 * HAC_LAG)]
    assert inadequate < 0.4 * expected
    assert adequate == pytest.approx([expected, expected], rel=0.15)
    assert adequate[0] == pytest.approx(adequate[1], rel=0.08)


def test_estimator_errors_name_the_contract():
    sample = torch.zeros(4, 2)
    with pytest.raises(ValueError, match="positive even integer"):
        normalized_split_skew(sample, sample, sample, 3)
    with pytest.raises(ValueError, match="max_lag"):
        integrated_covariance(sample, 4)
    with pytest.raises(ValueError, match="force must be finite and positive"):
        response(sample, sample, 0)
    with pytest.raises(ValueError, match="exactly one point"):
        slopes([ProcessEstimate(1, 1)])


@pytest.mark.parametrize("max_lag", [True, 1.0])
def test_integrated_covariance_rejects_noninteger_lag(max_lag):
    with pytest.raises(ValueError, match="max_lag must be an integer"):
        integrated_covariance(torch.zeros(4, 2), max_lag)


@pytest.mark.parametrize("batch", [4.0, True])
def test_normalized_split_skew_rejects_noninteger_batch(batch):
    sample = torch.zeros(4, 2)
    with pytest.raises(ValueError, match="positive even integer"):
        normalized_split_skew(sample, sample, sample, batch)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0])
def test_normalized_split_skew_rejects_invalid_scale(bad):
    sample = torch.zeros(4, 2)
    with pytest.raises(ValueError, match="finite and positive"):
        normalized_split_skew(sample, sample, sample, 4, bad)


@pytest.mark.parametrize("sample", [torch.ones(4, 2, dtype=torch.int64),
                                    torch.full((4, 2), float("nan"))])
def test_normalized_split_skew_rejects_invalid_samples(sample):
    with pytest.raises(ValueError, match="finite floating"):
        normalized_split_skew(sample, sample.float(), sample.float(), 4)


@pytest.mark.parametrize("sample", [torch.ones(4, 2, dtype=torch.int64),
                                    torch.full((4, 2), float("nan")),
                                    torch.full((4, 2), float("inf"))])
def test_integrated_covariance_rejects_invalid_samples(sample):
    with pytest.raises(ValueError, match="finite floating"):
        integrated_covariance(sample, 1)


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
    tokens = []

    def controlled_data(model, size, generator):
        values = torch.empty(size, dtype=torch.float64).exponential_(1, generator=generator) - 1
        tokens.append(values)
        x = torch.ones(size, 3, dtype=torch.float64)
        return x, model(x).detach() - values[:, None]

    arms, token_sd = experiment._shipped_skew_arms(16, 256, 7, 400, controlled_data)
    measured = torch.cat([arm.flatten() for arm in arms])
    direct = torch.stack([values.mean() for values in tokens[:1200]])
    scale = (measured @ direct) / direct.square().sum()
    assert measured.tolist() == pytest.approx((scale * direct).tolist(), abs=1e-12)
    singleton = torch.stack(tokens[-400:])[:, 0]
    assert token_sd == pytest.approx(float(abs(scale) * singleton.std()), rel=1e-12)
    direct_arms = [scale * direct[index * 400:(index + 1) * 400, None] for index in range(3)]
    expected = normalized_split_skew(*direct_arms, 16, float(abs(scale) * singleton.std()))
    assert float(normalized_split_skew(*arms, 16, token_sd)) == pytest.approx(float(expected), abs=1e-12)


@pytest.mark.parametrize("sample", [torch.ones(4, 2, dtype=torch.int64),
                                    torch.full((4, 2), float("nan")),
                                    torch.full((4, 2), float("inf"))])
def test_response_rejects_invalid_samples(sample):
    valid = torch.zeros(4, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="finite floating"):
        response(sample, valid, 0.2)
    with pytest.raises(ValueError, match="finite floating"):
        response(valid, sample, 0.2)


@pytest.mark.parametrize("force", [0.0, -1.0, float("nan"), float("inf")])
def test_response_rejects_invalid_force(force):
    sample = torch.zeros(4, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="finite and positive"):
        response(sample, sample, force)


def test_fixed_filter_rendering_reports_only_explicit_underdetermination(monkeypatch):
    for optimizer in (experiment.MUON, experiment.LION):
        missing = experiment.rendered_configuration(4, 32, optimizer)["undetermined"]
        assert all("fixed-beta stationary response and integrated covariance are underived" in item["reason"]
                   for item in missing)
    monkeypatch.setattr(experiment, "_shipped_setup",
                        lambda *args: (_ for _ in ()).throw(ValueError("malformed group")))
    with pytest.raises(ValueError, match="malformed group"):
        experiment.rendered_configuration(4, 32)


def test_shipped_measurement_separates_response_and_covariance_arms(monkeypatch):
    calls = []

    def acquire(batch, duration, seed, force, lag, parameter_name, data_seed=None):
        calls.append((batch, seed, force, data_seed))
        source = data_seed or seed + 91_003
        values = torch.tensor([source % 17, source % 11 + 1, source % 7 + 3,
                               source % 5 + 6, source % 3 + 10], dtype=torch.float64)
        return (values + force)[:, None], float(integrated_covariance(values, lag))

    monkeypatch.setattr(experiment, "_shipped_run", acquire)
    monkeypatch.setattr(experiment, "_shipped_skew", lambda *args: float(args[2]))
    monkeypatch.setattr(experiment, "rendered_configuration", lambda *args: [{"lr": 0.25}])
    batches = (4, 6, 8, 10)
    report = run_measurement(batches=batches, duration=120, seeds=(1, 2, 3),
                             held_out=(4, 5, 6), repetitions=2, lags=(1, 0))
    acquired = list(calls)
    force = 120 ** -0.5
    assert [(call[2], call[3]) for call in acquired] == [
        pair for row in report["rows"]
        for pair in ((force, None), (-force, None), (0.0, row["seed"] + 1_000_003))]
    for row in report["rows"]:
        seed = row["seed"]
        zero = acquire(row["batch"], 120, seed, 0.0, 0, "output.weight", seed + 1_000_003)[0]
        assert row["integrated_covariance"] == pytest.approx(float(integrated_covariance(zero, 1)))
        assert row["filter_tails"]["0"] == pytest.approx(float(integrated_covariance(zero, 0)))
        permutation = torch.randperm(len(zero), generator=torch.Generator().manual_seed(seed + row["batch"]))
        assert row["shuffled_covariance"] == pytest.approx(float(integrated_covariance(zero[permutation], 1)))
        assert "covariance_null" not in row
        assert row["response"] == pytest.approx(1.0)
    for batch, seed, force, data_seed in acquired:
        assert batch in batches
        assert seed in range(1, 7)
        assert (force == pytest.approx(120 ** -0.5)
                or force == pytest.approx(-(120 ** -0.5))
                or force == 0.0)
        if force:
            assert data_seed is None


def test_rendered_configuration_uses_duration_ratio():
    short = experiment.rendered_configuration(4, 512)[0]
    reference = experiment.rendered_configuration(4, 1024)[0]
    long = experiment.rendered_configuration(4, 2048)[0]
    assert [short["lr"], reference["lr"], long["lr"]] == pytest.approx(
        [0.005, 0.003535533905932738, 0.0025])
    assert [short["betas"][0], reference["betas"][0], long["betas"][0]] == pytest.approx(
        [0.975, 0.9875, 0.99375])


def test_shipped_run_snapshots_explicitly_selected_parameter():
    def reconstruct(parameter_name):
        torch.manual_seed(19)
        model, groups = experiment._shipped_groups(4, 64)
        optimizer = EngineOptimizer(groups)
        parameter = dict(model.named_parameters())[parameter_name]
        group = next(group for group in optimizer.param_groups if group["name"] == parameter_name)
        direction = parameter.detach().flatten().clone()
        direction /= direction.norm()
        generator = torch.Generator().manual_seed(19 + 91_003)
        updates = []
        for _ in range(16):
            before = {name: current.detach().clone() for name, current in model.named_parameters()}
            optimizer.zero_grad()
            x, target = experiment._data(4, generator)
            (model(x) - target).square().mean().backward()
            optimizer.step()
            delta = parameter.detach().flatten() - before[parameter_name].flatten()
            updates.append(delta @ direction / group["lr"])
            with torch.no_grad():
                for name, current in model.named_parameters():
                    current.copy_(before[name])
        tail = torch.stack(updates)[8:]
        return tail[:, None], float(integrated_covariance(tail, 0))

    actual = {}
    for parameter_name in ("input.weight", "output.weight"):
        expected_series, expected_covariance = reconstruct(parameter_name)
        series, covariance = experiment._shipped_run(4, 64, 19, 0.0, 0, parameter_name)
        torch.testing.assert_close(series, expected_series)
        assert covariance == pytest.approx(expected_covariance)
        actual[parameter_name] = series
    assert not torch.allclose(actual["input.weight"], actual["output.weight"])
    with pytest.raises(ValueError, match="unknown probed parameter"):
        experiment._shipped_run(4, 64, 19, 0.0, 0, "missing.weight")


@pytest.mark.parametrize("kwargs, message", [
    ({"batches": (4, 6, 8)}, "four distinct"),
    ({"batches": (4, 6, 8, 9)}, "positive even"),
    ({"batches": (True, 4, 6, 8)}, "positive even"),
    ({"lags": (0, 6)}, "stationary tail"),
    ({"duration": 100}, "divisible"),
    ({"duration": 120.0}, "positive integer"),
    ({"duration": True}, "positive integer"),
    ({"repetitions": 2.0}, "integer at least two"),
    ({"repetitions": True}, "integer at least two"),
    ({"lags": ()}, "unique nonnegative"),
    ({"lags": (False, 1)}, "unique nonnegative"),
    ({"lags": (0.0, 1)}, "unique nonnegative"),
    ({"seeds": (1, 2), "held_out": (4, 5, 6)}, "at least three"),
    ({"seeds": (1, 1, 1), "held_out": (4, 5, 6)}, "distinct integers"),
    ({"seeds": (1, 2, 3), "held_out": (4, 4, 4)}, "distinct integers"),
    ({"seeds": (1, 2, 3.0), "held_out": (4, 5, 6)}, "distinct integers"),
    ({"seeds": (1, 2, True), "held_out": (4, 5, 6)}, "distinct integers"),
])
def test_measurement_grid_rejects_before_acquisition(monkeypatch, kwargs, message):
    monkeypatch.setattr(experiment, "_shipped_run", lambda *args, **kw: pytest.fail("acquired before validation"))
    arguments = {"batches": (4, 6, 8, 10), "duration": 120, "seeds": (1, 2, 3),
                 "held_out": (4, 5, 6), "repetitions": 2, "lags": (0, 1)}
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        run_measurement(**arguments)
