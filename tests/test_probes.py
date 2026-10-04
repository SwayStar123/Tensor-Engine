import math

import pytest
import torch
from torch import nn

from tensor_engine.probes import (
    OnlineNoiseScale,
    attention_effective_keys,
    capture_gradients,
    effective_positions,
    gradient_noise_scale,
    muon_effective_rank,
    position_correlation_beta,
    soap_rotated_spread,
)


def test_capture_from_real_forward_backward_and_groups():
    model = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 1)).double()
    snapshots = []
    for seed in range(4):
        torch.manual_seed(seed)
        model.zero_grad()
        model(torch.randn(2, 3, dtype=torch.float64)).sum().backward()
        snapshots.append(capture_gradients(model))
    groups = [
        {"name": "first", "params": list(model[0].parameters()), "metric": "identity"},
        {"name": "last", "params": list(model[2].parameters()), "metric": "identity"},
    ]
    result = gradient_noise_scale(model, snapshots, groups, small_batch_size=2)
    assert set(result) == {"first", "last", "overall"}
    assert result["overall"].big_batch_size == 8


def test_noise_scale_gaussian_known_covariance():
    torch.manual_seed(4)
    model = nn.Linear(64, 1, bias=False).double()
    parameter = model.weight
    mean = torch.ones_like(parameter)
    # tr(Sigma)/|G|^2 = 64/64 = 1.  Eighty independent microbatches
    # give an estimator standard deviation of about 0.16 here.
    gradients = [{parameter: mean + torch.randn_like(mean)} for _ in range(80)]
    estimate = gradient_noise_scale(model, gradients)["all"]
    assert estimate.noise_scale == pytest.approx(1.0, abs=0.32)
    assert estimate.signal == pytest.approx(64.0, rel=0.08)
    assert estimate.variance >= 0


def test_adam_metric_uses_second_moment_state():
    model = nn.Linear(2, 1, bias=False).double()
    optimizer = torch.optim.Adam(model.parameters(), eps=0.0)
    parameter = model.weight
    optimizer.state[parameter]["exp_avg_sq"] = torch.tensor([[1.0, 16.0]], dtype=torch.float64)
    gradients = [
        {parameter: torch.tensor([[2.0, 0.0]], dtype=torch.float64)},
        {parameter: torch.tensor([[0.0, 8.0]], dtype=torch.float64)},
    ]
    result = gradient_noise_scale(model, gradients, optimizer)["0"]
    # P=diag(1, 1/4): small norm=10, big norm=5 -> signal=0,
    # noise=10.  A nonpositive signal honestly produces undefined (+inf) ratio.
    assert result.noise == pytest.approx(10.0)
    assert math.isinf(result.noise_scale)


def test_muon_metric_is_explicitly_undefined():
    model = nn.Linear(2, 2, bias=False)
    gradients = [{model.weight: torch.eye(2)}, {model.weight: torch.ones(2, 2)}]
    with pytest.raises(ValueError, match="not a fixed quadratic metric"):
        gradient_noise_scale(model, gradients, [{"params": model.parameters(), "metric": "muon"}])


def test_online_noise_variance():
    model = nn.Linear(4, 1, bias=False).double()
    parameter = model.weight
    gradients = [{parameter: torch.ones_like(parameter) + 0.2 * torch.randn_like(parameter)} for _ in range(8)]
    estimate = gradient_noise_scale(model, gradients)["all"]
    online = OnlineNoiseScale(0.2)
    online.update(estimate)
    first_variance = online.variance
    online.update(estimate)
    assert online.variance == pytest.approx(((0.8**2) + 0.2**2) * first_variance)
    assert online.stationary_variance_factor == pytest.approx(1 / 9)


def test_effective_positions_known_cases():
    independent = list(torch.eye(6, dtype=torch.float64))
    aligned = [torch.ones(7, dtype=torch.float64) for _ in range(6)]
    assert effective_positions(independent) == pytest.approx(6.0)
    assert effective_positions(aligned) == pytest.approx(1.0)


def test_uniform_attention_has_all_keys_effective_per_head():
    probabilities = torch.full((2, 3, 5, 7), 1 / 7)
    assert torch.allclose(attention_effective_keys(probabilities), torch.full((3,), 7.0, dtype=torch.float64))


def test_muon_rank_r_gradient():
    gradient = torch.diag(torch.tensor([3.0, 3.0, 3.0, 0.0, 0.0]))
    assert muon_effective_rank(gradient) == pytest.approx(3.0)


def test_soap_rotated_decay_known_power_law():
    n, decay = 64, 0.7
    energy = torch.arange(1, n + 1, dtype=torch.float64).pow(-decay)
    gradient = torch.diag(energy.sqrt())
    basis = torch.eye(n, dtype=torch.float64)
    left, right = soap_rotated_spread(gradient, basis, basis)
    assert left.decay == pytest.approx(decay, abs=1e-12)
    assert right.decay == pytest.approx(decay, abs=1e-12)
    assert left.participation == pytest.approx(float(energy.sum().square() / energy.square().sum()))


def test_position_beta_independent_and_aligned():
    independent = list(torch.eye(8, dtype=torch.float64))
    aligned = [torch.ones(4, dtype=torch.float64) for _ in range(8)]
    assert position_correlation_beta(independent) == pytest.approx(1.0)
    assert position_correlation_beta(aligned) == pytest.approx(0.0)
