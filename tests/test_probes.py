import math

import pytest
import torch
from scipy import stats
from torch import nn

from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine.validate import ERROR_RATE
from tensor_engine.assumptions import CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE
from tensor_engine.calculus import MUON, SGD, Chain, Elementwise, Identity, transform_named
from tensor_engine.probes import (
    attention_effective_keys,
    capture_gradients,
    effective_positions,
    gradient_noise_scale,
    linear_effective_positions,
    linear_lookup_use,
    muon_effective_rank,
    optimizer_response_fraction,
    position_correlation_beta,
    soap_rotated_spread,
)
from tensor_engine.torch_optim import EngineOptimizer
from tests import bands
from tensor_engine import ADAM


def _z(comparisons: int) -> float:
    """The Gaussian two-sided quantile at ERROR_RATE split over ``comparisons`` (one run's family-wise rate)."""
    return float(stats.norm.isf(ERROR_RATE / (2 * comparisons)))


def _mccandlish(gradients, diagonal, b=1):
    """Signal and noise from the textbook formulas, written independently of the probe."""
    n = len(gradients)
    small = sum(float((g.square() * diagonal).sum()) for g in gradients) / n
    mean = sum(gradients) / n
    big = float((mean.square() * diagonal).sum())
    total = b * n
    return (total * big - b * small) / (total - b), b * total * (small - big) / (total - b)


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
    # the overall estimate is the sum of the groups', and has its own finite uncertainty
    assert result["overall"].signal == pytest.approx(result["first"].signal + result["last"].signal)
    assert result["overall"].noise == pytest.approx(result["first"].noise + result["last"].noise)
    assert math.isfinite(result["overall"].noise_variance)
    for group in ("first", "last"):
        flat = [torch.cat([g[p].flatten() for p in groups[0 if group == "first" else 1]["params"]])
                for g in snapshots]
        signal, noise = _mccandlish(flat, 1.0, b=2)
        assert result[group].signal == pytest.approx(signal)
        assert result[group].noise == pytest.approx(noise)


def test_group_names_must_be_distinct():
    model = nn.Linear(2, 1, bias=False)
    gradients = [{model.weight: torch.ones(1, 2)}] * 3
    groups = [{"name": "overall", "params": [model.weight], "metric": "identity"}]
    with pytest.raises(ValueError, match="unique"):
        gradient_noise_scale(model, gradients, groups)


def test_noise_scale_gaussian_known_covariance():
    torch.manual_seed(4)
    model = nn.Linear(64, 1, bias=False).double()
    parameter = model.weight
    mean = torch.ones_like(parameter)
    # tr(Sigma)/|G|^2 = 64/64 = 1, |G|^2 = 64; each within z of its reported (jackknife) standard deviation, which
    # `test_reported_variance_matches_the_estimators_spread` calibrates
    gradients = [{parameter: mean + torch.randn_like(mean)} for _ in range(80)]
    estimate = gradient_noise_scale(model, gradients)["all"]
    z = _z(2)
    assert abs(estimate.noise_scale - 1.0) < z * math.sqrt(estimate.variance)
    assert abs(estimate.signal - 64.0) < z * math.sqrt(estimate.signal_variance)
    assert estimate.variance > 0


def test_reported_variance_matches_the_estimators_spread():
    torch.manual_seed(7)
    model = nn.Linear(16, 1, bias=False).double()
    parameter = model.weight
    mean = torch.ones_like(parameter)
    estimates = [gradient_noise_scale(model, [{parameter: mean + torch.randn_like(mean)} for _ in range(40)])["all"]
                 for _ in range(60)]
    _assert_variance_reported_matches_spread([e.noise_scale for e in estimates], [e.variance for e in estimates])


def _assert_variance_reported_matches_spread(values, variances):
    """The root mean reported variance within z standard errors of the replicates' standard deviation, relative errors
    sqrt((kurtosis - 1) / (4 R)) for the spread of R replicates and sd(v) / (2 mean(v) sqrt(R)) for the reported root
    mean variance, independent."""
    x, v = torch.tensor(values, dtype=torch.float64), torch.tensor(variances, dtype=torch.float64)
    count = len(x)
    kurtosis = float(((x - x.mean()) ** 4).mean() / x.var(unbiased=False) ** 2)
    spread_error = math.sqrt((kurtosis - 1) / (4 * count))
    reported_error = float(v.std() / (2 * v.mean() * math.sqrt(count)))
    reported = math.sqrt(float(v.mean()))
    assert abs(reported / float(x.std()) - 1) < _z(1) * math.hypot(spread_error, reported_error)


def test_the_variance_calibration_fires_on_a_misreported_variance():
    """The same replicates with every reported variance doubled (a root-2 error in sd) fail the calibration."""
    generator = torch.Generator().manual_seed(0)
    values = torch.randn(60, generator=generator, dtype=torch.float64)
    variances = torch.ones(60, dtype=torch.float64) + 0.05 * torch.randn(60, generator=generator, dtype=torch.float64)
    _assert_variance_reported_matches_spread(values.tolist(), variances.tolist())
    with pytest.raises(AssertionError):
        _assert_variance_reported_matches_spread(values.tolist(), (2 * variances).tolist())


def test_adam_metric_uses_second_moment_state():
    model = nn.Linear(2, 1, bias=False).double()
    optimizer = torch.optim.AdamW(model.parameters(), eps=0.0)
    parameter = model.weight
    optimizer.state[parameter]["exp_avg_sq"] = torch.tensor([[1.0, 16.0]], dtype=torch.float64)
    gradients = [
        {parameter: torch.tensor([[2.0, 2.0]], dtype=torch.float64)},
        {parameter: torch.tensor([[2.0, -2.0]], dtype=torch.float64)},
    ]
    result = gradient_noise_scale(model, gradients, optimizer)["0"]
    # P = diag(1, 1/4): small norm = 5, big norm = 4 -> signal 3, noise 2.  The Euclidean metric would
    # give small norm 8 against big norm 4 and a vanishing signal.
    assert result.signal == pytest.approx(3.0)
    assert result.noise == pytest.approx(2.0)
    assert result.noise_scale == pytest.approx(2 / 3)


def test_engine_optimizer_adam_metric_is_bias_corrected():
    torch.manual_seed(0)
    model = nn.Linear(4, 3, bias=False).double()
    weight = model.weight
    optimizer = EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [weight], "lr": 0.1, "direction": "adam"}])
    for _ in range(5):
        weight.grad = torch.randn_like(weight)
        optimizer.step()
    gradients = [{weight: torch.randn_like(weight)} for _ in range(6)]
    state, group = optimizer.state[weight], optimizer.param_groups[0]
    corrected = state["v"] / (1 - 0.99 ** state["t"])
    diagonal = 1 / (corrected.sqrt() + group["eps"])
    signal, noise = _mccandlish([g[weight] for g in gradients], diagonal)
    result = gradient_noise_scale(model, gradients, optimizer)["0"]
    assert result.signal == pytest.approx(signal)
    assert result.noise == pytest.approx(noise)


def test_a_mixture_numerator_keeps_its_inner_diagonal_metric():
    """AdEMAMix divides its numerator (fast plus slow EMA) by Adam's sqrt(v_hat) + eps: the same diagonal metric, read
    off its derived ratio form, not its name."""
    from tensor_engine.filter_transforms import ADEMAMIX
    torch.manual_seed(0)
    model = nn.Linear(4, 3, bias=False).double()
    weight = model.weight
    optimizer = EngineOptimizer([{"optimizer": ADEMAMIX, "transform": ADEMAMIX.transform, "betas": (0.9, 0.99),
                                  "eps": DEFAULT_EPS, "params": [weight], "lr": 0.1}])
    for _ in range(5):
        weight.grad = torch.randn_like(weight)
        optimizer.step()
    gradients = [{weight: torch.randn_like(weight)} for _ in range(6)]
    state, group = optimizer.state[weight], optimizer.param_groups[0]
    corrected = state["inner"]["v"] / (1 - 0.99 ** state["t"])
    signal, noise = _mccandlish([g[weight] for g in gradients], 1 / (corrected.sqrt() + group["eps"]))
    result = gradient_noise_scale(model, gradients, optimizer)["0"]
    assert (result.signal, result.noise) == (pytest.approx(signal), pytest.approx(noise))


def test_sgd_transform_and_torch_sgd_are_euclidean():
    model = nn.Linear(3, 1, bias=False).double()
    gradients = [{model.weight: torch.randn(1, 3, dtype=torch.float64)} for _ in range(5)]
    reference = gradient_noise_scale(model, gradients)["all"]
    sgd = torch.optim.SGD(model.parameters(), lr=0.1)
    assert gradient_noise_scale(model, gradients, sgd)["0"].noise == pytest.approx(reference.noise)
    group = [{"optimizer": SGD, "params": [model.weight], "direction": "sgd"}]
    assert gradient_noise_scale(model, gradients, group)["0"].noise == pytest.approx(reference.noise)


@pytest.mark.parametrize("direction", ["muon", "shampoo", "soap", "lion"])
def test_non_diagonal_or_nonlinear_transforms_are_refused(direction):
    model = nn.Linear(2, 2, bias=False)
    gradients = [{model.weight: torch.eye(2)}, {model.weight: torch.ones(2, 2)}, {model.weight: -torch.eye(2)}]
    group = {"optimizer": Chain(transform_named(direction)), "params": [model.weight], "transform": transform_named(direction)}
    with pytest.raises(UnsupportedMeasurementError, match="not a fixed diagonal quadratic metric"):
        gradient_noise_scale(model, gradients, [group])
    # a caller may choose the metric explicitly
    result = gradient_noise_scale(model, gradients, [dict(group, metric="identity")])
    assert math.isfinite(result["0"].noise)


def test_engine_optimizer_muon_is_refused():
    model = nn.Linear(2, 2, bias=False)
    optimizer = EngineOptimizer([{"optimizer": MUON, "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [model.weight], "lr": 0.1, "direction": "muon"}])
    gradients = [{model.weight: torch.eye(2)}, {model.weight: torch.ones(2, 2)}]
    with pytest.raises(UnsupportedMeasurementError, match="muon update is not a fixed diagonal quadratic metric"):
        gradient_noise_scale(model, gradients, optimizer)


def test_unrecognised_torch_optimizer_is_refused():
    model = nn.Linear(2, 1, bias=False)
    gradients = [{model.weight: torch.ones(1, 2)}, {model.weight: -torch.ones(1, 2)}]
    with pytest.raises(UnsupportedMeasurementError, match="cannot infer the metric"):
        gradient_noise_scale(model, gradients, torch.optim.Adagrad(model.parameters()))


def test_muon_metric_is_explicitly_undefined():
    model = nn.Linear(2, 2, bias=False)
    gradients = [{model.weight: torch.eye(2)}, {model.weight: torch.ones(2, 2)}]
    with pytest.raises(UnsupportedMeasurementError, match="not a fixed quadratic metric"):
        gradient_noise_scale(model, gradients, [{"params": model.parameters(), "metric": "muon"}])


def test_adam_metric_needs_state():
    model = nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters())
    gradients = [{model.weight: torch.ones(1, 2)}, {model.weight: -torch.ones(1, 2)}]
    with pytest.raises(ValueError, match="second-moment state"):
        gradient_noise_scale(model, gradients, optimizer)


def test_effective_positions_known_cases():
    independent = list(torch.eye(6, dtype=torch.float64))
    aligned = [torch.ones(7, dtype=torch.float64) for _ in range(6)]
    assert effective_positions(independent) == pytest.approx(6.0)
    assert effective_positions(aligned) == pytest.approx(1.0)


def test_effective_positions_of_one_use_follows_its_definition():
    # G = (2, 1), w = 5.  Use 0 = (1, 0): S_qq = 1, gamma = 2.  Use 1 = (1, 1): S_qq = 2, gamma = 3.
    uses = [torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0])]
    assert effective_positions(uses, query=0) == pytest.approx(5 / 4)
    assert effective_positions(uses, query=1) == pytest.approx(10 / 9)
    assert effective_positions(uses) == pytest.approx((5 / 4 + 10 / 9) / 2)


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_effective_positions_rejects_nonfinite_use_gradients(invalid):
    with pytest.raises(UnsupportedMeasurementError, match="use gradient 1 is non-finite"):
        effective_positions([torch.ones(2), torch.tensor([invalid, 0.0])])


def test_effective_positions_rejects_empty_and_nonfinite_reductions():
    with pytest.raises(ValueError, match="no use gradients"):
        effective_positions([])
    with pytest.raises(UnsupportedMeasurementError, match="total-gradient energy is non-finite"):
        effective_positions([torch.tensor([1e308], dtype=torch.float64)])


def test_effective_positions_reports_an_incoherent_use():
    assert torch.isinf(effective_positions([torch.zeros(2), torch.tensor([1.0, 0.0])]))


def test_linear_effective_positions_averages_squared_conditional_coherence():

    values = torch.eye(4, dtype=torch.float64)
    signals = torch.tensor([[1.0], [-1.0], [2.0], [-2.0]], dtype=torch.float64)
    covariance = values @ values.T / values.shape[1]
    conditional_gamma = covariance @ signals
    assert conditional_gamma.mean() == 0
    conditional_w = (signals * conditional_gamma).sum()
    conditional_sqq = values.square().mean(-1, keepdim=True)
    coherence = conditional_gamma.square() / (conditional_sqq * conditional_w)
    expected = coherence.mean().reciprocal()
    unconditional_coherence = conditional_gamma.mean().square() / (
        conditional_sqq.mean() * conditional_w
    )
    mean_of_reciprocals = coherence.reciprocal().mean()
    assert expected == pytest.approx(4.0)
    assert unconditional_coherence == 0
    assert mean_of_reciprocals == pytest.approx(6.25)
    assert expected != pytest.approx(unconditional_coherence)
    assert expected != pytest.approx(mean_of_reciprocals)
    assert linear_effective_positions([[(values, signals)]]).forward == pytest.approx(expected)


def test_linear_effective_positions_has_an_explicit_conditional_state_axis():

    state_1 = (torch.eye(2), torch.tensor([[1.0], [0.0]]))
    state_2 = (torch.ones(2, 2), torch.ones(2, 1))
    result = linear_effective_positions([[state_1], [state_2]]).forward
    per_state = [linear_effective_positions([[state]]).forward for state in (state_1, state_2)]
    pooled = linear_effective_positions([[(torch.cat([state_1[0], state_2[0]]),
                                           torch.cat([state_1[1], state_2[1]]))]]).forward
    assert result == pytest.approx(4 / 3)
    assert result != pytest.approx(sum(per_state) / 2)
    assert result != pytest.approx(pooled)


def test_linear_effective_positions_weights_entries_not_fx_uses():
    short_values = torch.tensor([[1.0, 0.0]])
    short_signals = torch.tensor([[1.0, 2.0]])
    long_values = torch.tensor([[0.0, 1.0], [1.0, 1.0], [2.0, -1.0]])
    long_signals = torch.tensor([[2.0, 0.0], [1.0, -1.0], [-1.0, 2.0]])
    uses = [(short_values, short_signals), (long_values, long_signals)]
    joined = [(torch.cat((short_values, long_values)), torch.cat((short_signals, long_signals)))]

    split = linear_effective_positions([uses])
    concatenated = linear_effective_positions([joined])
    assert torch.equal(split.gradients[0], torch.tensor([[0.0, 4.0], [5.0, -3.0]], dtype=torch.float64))
    assert float(split.forward) == pytest.approx(680 / 319)
    assert float(split.backward) == pytest.approx(1000 / 569)
    assert float(split.forward) == pytest.approx(float(concatenated.forward))
    assert float(split.backward) == pytest.approx(float(concatenated.backward))


def test_linear_effective_positions_per_use_averages_coherence_before_inverting():
    coherent = (torch.ones(2, 2), torch.ones(2, 1))
    partial = (torch.eye(2), torch.tensor([[1.0], [0.0]]))
    result = linear_effective_positions([[coherent], [partial]])
    assert float(result.uses[0][0]) == pytest.approx(4 / 3)
    assert float(result.uses[0][0]) != pytest.approx((1.0 + 2.0) / 2)
    assert float(result.uses[0][1]) == pytest.approx(8 / 5)
    assert float(result.uses[0][1]) != pytest.approx((1.0 + 4.0) / 2)


def test_linear_effective_positions_includes_zero_coherence_states():
    zero = (torch.ones(2, 2), torch.zeros(2, 1))
    coherent = (torch.ones(2, 2), torch.ones(2, 1))
    assert linear_effective_positions([[zero], [coherent]]).forward == pytest.approx(2.0)


def test_optimizer_response_aggregates_checkpoint_row_statistics():
    values = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    signals = torch.eye(2)
    tested = torch.tensor([[1.0, 0.0], [1.0, -1.0]])
    result = optimizer_response_fraction(
        [(values, signals, tested)], Identity(), betas=(0.0, 0.0)
    )
    update = signals.T @ values
    a_hat = tested.square().mean(-1)
    r_hat = update.square().mean(-1)
    A_hat = (tested * update).mean(-1)
    expected = A_hat.square().sum() / (a_hat * r_hat).sum()
    assert result == pytest.approx(expected)
    assert result != pytest.approx((A_hat.square() / (a_hat * r_hat)).mean())


def test_optimizer_response_averages_states_not_pooled_energy():
    aligned = (torch.eye(2), torch.eye(2), torch.eye(2))
    orthogonal = (10 * torch.eye(2), torch.eye(2), torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
    result = optimizer_response_fraction([aligned, orthogonal], Identity(), betas=(0.0, 0.0))
    assert result == pytest.approx(0.5 * (optimizer_response_fraction([aligned], Identity(), betas=(0.0, 0.0))
                                          + optimizer_response_fraction([orthogonal], Identity(), betas=(0.0, 0.0))))
    assert optimizer_response_fraction([orthogonal], Identity(), betas=(0.0, 0.0)) == pytest.approx(0.0)
    assert result == pytest.approx(0.5)


def test_optimizer_response_rejects_a_zero_energy_state():
    zero = (torch.zeros(2, 2), torch.eye(2), torch.eye(2))
    with pytest.raises(UnsupportedMeasurementError, match="state 0 has zero input or update energy"):
        optimizer_response_fraction([zero], Identity(), betas=(0.0, 0.0))


def test_optimizer_response_requires_one_tested_value_per_update_row():
    state = (torch.ones(2, 3), torch.ones(2, 1), torch.ones(2, 3))
    with pytest.raises(ValueError, match="state 0 tested values do not match update rows"):
        optimizer_response_fraction([state], Identity())


def test_sign_transform_states_gaussian_coherence_assumption():
    assert Elementwise().assumes == (CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE,)


STATES, MIX = 512, 0.1
RESOLUTION = 0.35       # the relative error the incoherent response's band must resolve (its 1 / width, against 0.2)


@pytest.mark.parametrize("width", [64, 256, 1024])
def test_optimizer_response_detects_nonlinear_rademacher_incoherence(width):
    generator = torch.Generator().manual_seed(width)
    states = []
    for _ in range(STATES):
        draws = torch.randint(0, 2, (4, width), generator=generator).double().mul_(2).sub_(1)
        a, r, b, c = draws
        values = torch.stack((a, (r + MIX * b) / math.sqrt(1 + MIX ** 2),
                              (r + MIX * c) / math.sqrt(1 + MIX ** 2)))
        signals = torch.ones(3, 1, dtype=torch.float64)
        gradient = signals.T @ values
        assert torch.equal(gradient.sign().squeeze(), r)
        states.append((values, signals, a))
    response = optimizer_response_fraction(states, Elementwise(), betas=(0.0, 0.0), eps=0.0)
    overlaps = []
    for values, signals, tested in states:
        gradient = signals.T @ values
        gamma = (tested * gradient).mean()
        overlaps.append(gamma.square() / (tested.square().mean() * gradient.square().mean()))
    overlaps = torch.stack(overlaps)
    covariance_prediction = overlaps.mean()
    # the gradient sums three unit rows, two of them r-correlated with mixing MIX; the tested row a is independent of it,
    # so the overlap is a's mean square over the gradient's
    gradient_ms = 1 + (4 + 2 * MIX ** 2) / (1 + MIX ** 2)
    # allowance: the ratio's second-order bias, a's overlap with the gradient having variance (gradient_ms - 1) / width
    finite_width = (gradient_ms - 1) / width / gradient_ms
    band = bands.mean(overlaps.numpy(), tests=2)
    assert abs(covariance_prediction - 1 / gradient_ms) < finite_width + band
    # the response is the mean over states of each state's response: its standard error from their spread
    each = torch.tensor([float(optimizer_response_fraction([state], Elementwise(), betas=(0.0, 0.0), eps=0.0))
                         for state in states], dtype=torch.float64)
    response_band = bands.mean(each.numpy(), tests=2)
    assert response_band < RESOLUTION / width, (response_band, width)
    assert abs(response - 1 / width) < response_band
    # the gate fires on a linear update, whose response is the covariance prediction
    coherent = optimizer_response_fraction(states, Identity(), betas=(0.0, 0.0), eps=0.0)
    assert abs(coherent - 1 / width) > response_band
    assert response / covariance_prediction < 8 / width


def test_linear_effective_positions_swaps_action_roles():

    values = torch.ones(8, 3)
    signals = torch.eye(8)
    assert linear_effective_positions([[(values, signals)]]).forward == pytest.approx(1.0)
    assert linear_effective_positions([[(signals, values)]]).forward == pytest.approx(8.0)


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("values, signals, expected", [
    (torch.eye(2), torch.tensor([[1.0], [0.0]]), (2.0, 4.0)),
    (torch.eye(2), torch.tensor([[1.0, 0.0], [1.0, 0.0]]), (4.0, 1.0)),
    (torch.tensor([[1.0, 0.0], [0.0, 0.0]]), torch.eye(2), (4.0, 4.0)),
])
def test_linear_effective_positions_averages_zero_coherence_entries(swap, values, signals, expected):

    if swap:
        values, signals = signals, values
    assert linear_effective_positions([[(values, signals)]]).forward == pytest.approx(expected[swap])


@pytest.mark.parametrize("swap", [False, True])
def test_linear_effective_positions_matches_full_covariance(swap):

    values = torch.tensor([[1.0, 2.0], [-2.0, 3.0], [4.0, 1.0]], dtype=torch.float64)
    signals = torch.tensor([[2.0, -1.0, 3.0], [1.0, 4.0, -2.0], [3.0, 2.0, 1.0]], dtype=torch.float64)
    if swap:
        values, signals = signals, values
    covariance = values @ values.T / values.shape[1]
    gamma = covariance @ signals
    denominator = covariance.diag()[:, None] * (signals * gamma).sum(0)[None, :]
    expected = (gamma.square() / denominator).mean().reciprocal()
    assert linear_effective_positions([[(values, signals)]]).forward == pytest.approx(float(expected), rel=1e-12)


def test_linear_effective_positions_keeps_cross_use_cancellation():
    values = torch.eye(2)
    signals = torch.eye(2)
    result = linear_effective_positions([[(values, signals), (values, -signals)]])
    assert math.isinf(float(result.forward))
    assert math.isinf(float(result.backward))
    assert tuple(float(pair[0]) for pair in result.uses) == pytest.approx((2.0, 2.0))
    assert float(result.gradient_energy) == pytest.approx(0.0)
    assert tuple(float(value) for value in result.use_energies) == pytest.approx((2.0, 2.0))
    assert float(result.cross_use) == pytest.approx(-4.0)


def test_linear_effective_positions_rejects_nonfinite_derived_energy():
    values = torch.tensor([[1e308]], dtype=torch.float64)
    signals = torch.ones_like(values)

    with pytest.raises(UnsupportedMeasurementError, match="state 0 use 0 diagonal gradient energy is non-finite"):
        linear_effective_positions([[(values, signals)]])


def test_lookup_and_tied_read_match_dense_one_hot_oracle_in_both_orientations():
    ids = torch.tensor([0, 1, 0])
    lookup_signals = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    read_values = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, -1.0]])
    read_signals = torch.tensor([[1.0, 0.0, 2.0, 0.0],
                                 [0.0, 1.0, 0.0, 3.0],
                                 [2.0, -1.0, 1.0, 0.0]])
    one_hot = torch.nn.functional.one_hot(ids, 4).double()

    def coherence(values, gradient):
        values = values.double()
        denominator = values.square().mean(-1)[:, None] * gradient.square().mean(-1)[None, :]
        overlap = values @ gradient.T / values.shape[-1]
        terms = (overlap.square() / denominator.masked_fill(denominator == 0, 1)).masked_fill(
            denominator == 0, 0)
        return terms.sum(), terms.numel()

    lookup_use = linear_lookup_use(ids, lookup_signals, 4)
    dense = linear_effective_positions([[(one_hot, lookup_signals)]])
    single_lookup = linear_effective_positions([[lookup_use]])
    assert float(single_lookup.forward) == pytest.approx(float(dense.forward), rel=1e-12)
    assert float(single_lookup.backward) == pytest.approx(float(dense.backward), rel=1e-12)
    assert float(single_lookup.uses[0][0]) == pytest.approx(float(dense.uses[0][0]), rel=1e-12)
    assert float(single_lookup.uses[0][1]) == pytest.approx(float(dense.uses[0][1]), rel=1e-12)

    report = linear_effective_positions([[lookup_use, (read_values, read_signals)]])
    joint = lookup_use.contribution + read_signals.double().T @ read_values.double()
    forward_terms = [coherence(one_hot, joint.T), coherence(read_values, joint)]
    backward_terms = [coherence(lookup_signals, joint), coherence(read_signals, joint.T)]
    expected_forward = sum(value for value, _ in forward_terms) / sum(count for _, count in forward_terms)
    expected_backward = sum(value for value, _ in backward_terms) / sum(count for _, count in backward_terms)
    assert float(report.forward) == pytest.approx(float(expected_forward.reciprocal()), rel=1e-12)
    assert float(report.backward) == pytest.approx(float(expected_backward.reciprocal()), rel=1e-12)

    lookup_gradient = lookup_use.contribution
    read_gradient = read_signals.double().T @ read_values.double()
    own_oracles = [
        (coherence(one_hot, lookup_gradient.T), coherence(lookup_signals, lookup_gradient)),
        (coherence(read_values, read_gradient), coherence(read_signals, read_gradient.T)),
    ]
    for measured, expected in zip(report.uses, own_oracles):
        assert float(measured[0]) == pytest.approx(float((expected[0][0] / expected[0][1]).reciprocal()), rel=1e-12)
        assert float(measured[1]) == pytest.approx(float((expected[1][0] / expected[1][1]).reciprocal()), rel=1e-12)


@pytest.mark.parametrize("values, signals, expected", [
    (torch.eye(2), torch.eye(2), 1.0),
    (torch.ones(3, 1), torch.ones(3, 1), 3.0),
    (torch.ones(2, 1), torch.tensor([[1.0], [-1.0]]), 0.0),
])
def test_linear_gradient_coherence_has_hand_computed_cases(values, signals, expected):
    result = linear_effective_positions([[(values, signals)]])
    assert float(result.gradient_coherence) == pytest.approx(expected)
    assert float(result.diagonal_gradient_energy) == pytest.approx(
        float((values.square().sum(-1) * signals.square().sum(-1)).sum())
    )


@pytest.mark.parametrize("swap", [False, True])
def test_linear_gradient_energy_matches_position_gram_identity(swap):
    generator = torch.Generator().manual_seed(125)
    values = torch.randn(5, 3, generator=generator, dtype=torch.float64)
    signals = torch.randn(5, 4, generator=generator, dtype=torch.float64)
    alpha = torch.randn(5, generator=generator, dtype=torch.float64)
    if swap:
        values, signals = signals, values

    result = linear_effective_positions([[(values, signals * alpha[:, None])]])
    value_gram = values @ values.T
    signal_gram = signals @ signals.T
    explicit = alpha @ (value_gram * signal_gram) @ alpha
    assert float(result.gradient_energy) == pytest.approx(float(explicit), rel=1e-12)
    expected_diagonal = (alpha.square() * value_gram.diag() * signal_gram.diag()).sum()
    assert float(result.diagonal_gradient_energy) == pytest.approx(float(expected_diagonal), rel=1e-12)
    gradient = (signals * alpha[:, None]).T @ values
    for query in range(len(values)):
        coefficients = alpha * value_gram[:, query]
        action_energy = (gradient @ values[query]).square().sum()
        assert float(action_energy) == pytest.approx(
            float(coefficients @ signal_gram @ coefficients), rel=1e-12
        )


def test_uniform_attention_has_all_keys_effective_per_head():
    probabilities = torch.full((2, 3, 5, 7), 1 / 7)
    assert torch.allclose(attention_effective_keys(probabilities), torch.full((3,), 7.0, dtype=torch.float64))


def test_attention_effective_keys_separates_heads():
    probabilities = torch.zeros(2, 2, 4, 5)
    probabilities[:, 0, :, 0] = 1.0                      # head 0 retrieves one key
    probabilities[:, 1, :, :4] = 0.25                    # head 1 spreads over four keys
    result = attention_effective_keys(probabilities)
    assert torch.allclose(result, torch.tensor([1.0, 4.0], dtype=torch.float64))
    with pytest.raises(ValueError, match="key dimension"):
        attention_effective_keys(probabilities, head_dim=-1)


def test_muon_rank_r_gradient():
    gradient = torch.diag(torch.tensor([3.0, 3.0, 3.0, 0.0, 0.0]))
    assert muon_effective_rank(gradient) == pytest.approx(3.0)


def test_muon_rank_is_the_energy_participation_ratio():
    # unequal singular values (2, 1): (sum s^2)^2 / sum s^4 = 25 / 17, not (sum s)^2 / sum s^2 = 9 / 5
    assert muon_effective_rank(torch.diag(torch.tensor([2.0, 1.0]))) == pytest.approx(25 / 17)
    with pytest.raises(ValueError, match="matrix"):
        muon_effective_rank(torch.ones(3))


def test_muon_rank_agrees_with_soap_participation_in_the_singular_basis():
    torch.manual_seed(1)
    gradient = torch.randn(6, 4, dtype=torch.float64)
    u, _, vh = torch.linalg.svd(gradient, full_matrices=False)
    left, _ = soap_rotated_spread(gradient, u, vh.T)
    assert float(muon_effective_rank(gradient)) == pytest.approx(left.participation)


def test_soap_rotated_decay_known_power_law():
    n, decay = 64, 0.7
    energy = torch.arange(1, n + 1, dtype=torch.float64).pow(-decay)
    gradient = torch.diag(energy.sqrt())
    basis = torch.eye(n, dtype=torch.float64)
    left, right = soap_rotated_spread(gradient, basis, basis)
    assert left.decay == pytest.approx(decay, abs=1e-12)
    assert right.decay == pytest.approx(decay, abs=1e-12)
    assert left.participation == pytest.approx(float(energy.sum().square() / energy.square().sum()))


def test_soap_rotated_decay_ignores_exact_zeros():
    n, decay = 8, 1.0
    energy = torch.arange(1, n + 1, dtype=torch.float64).pow(-decay)
    gradient = torch.diag(torch.cat([energy.sqrt(), torch.zeros(4, dtype=torch.float64)]))
    basis = torch.eye(n + 4, dtype=torch.float64)
    left, _ = soap_rotated_spread(gradient, basis, basis)
    assert left.decay == pytest.approx(decay, abs=1e-12)
    with pytest.raises(UnsupportedMeasurementError, match="two nonzero"):
        soap_rotated_spread(torch.diag(torch.tensor([1.0, 0.0])), torch.eye(2), torch.eye(2))


def test_position_beta_independent_and_aligned():
    independent = list(torch.eye(8, dtype=torch.float64))
    aligned = [torch.ones(4, dtype=torch.float64) for _ in range(8)]
    assert position_correlation_beta(independent) == pytest.approx(1.0)
    assert position_correlation_beta(aligned) == pytest.approx(0.0)


def test_position_beta_follows_the_equicorrelated_sum_model():
    # K = 4 unit vectors with pairwise correlation c = 1/3 have ||sum||^2 / mean = 4 + 12 c = 8
    # = K + K(K-1)/K_eff, so K_eff = 3 and beta = log 3 / log 4.
    k, c = 4, 1 / 3
    gram = torch.full((k, k), c, dtype=torch.float64) + (1 - c) * torch.eye(k, dtype=torch.float64)
    uses = list(torch.linalg.cholesky(gram))
    assert position_correlation_beta(uses) == pytest.approx(math.log(3) / math.log(4))
    # anticorrelated uses are the independent endpoint
    assert position_correlation_beta([torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 0.0])]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="two positions"):
        position_correlation_beta([torch.ones(3)])


def test_optimizer_response_passes_the_weight_to_a_weight_relative_transform():
    from tensor_engine import LAMB
    values, signals = torch.tensor([[1.0, 0.0], [1.0, 1.0]]), torch.eye(2)
    tested, weight = torch.tensor([[1.0, 0.0], [1.0, -1.0]]), torch.full((2, 2), 3.0)
    state = (values, signals, tested)
    with pytest.raises(ValueError, match="needs the weight"):
        optimizer_response_fraction([state], LAMB.transform, betas=(0.0, 0.0), eps=1e-8)
    result = optimizer_response_fraction([state], LAMB.transform, betas=(0.0, 0.0), eps=1e-8, weight=weight)
    update = LAMB.transform.execute((signals.T @ values).double(), {}, 1, (0.0, 0.0), 1e-8, weight=weight.double())
    tested = tested.double()
    expected = ((tested * update).mean(-1).square().sum() / (tested.square().mean(-1) * update.square().mean(-1)).sum())
    assert result == pytest.approx(expected.item())
