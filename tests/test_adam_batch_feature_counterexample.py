import math
from functools import cache

import pytest
import torch

from tensor_engine.torch_optim import EngineOptimizer


DTYPE = torch.float64
INPUTS = torch.tensor(
    ((1, 1), (-1, -1), (2, 2), (-2, -2), (1, -1), (-1, 1)), dtype=DTYPE
)
TARGETS = torch.tensor((1, -1, -0.5, 0.5, 1, -1), dtype=DTYPE)
WIDTHS = (512, 2_048, 8_192, 32_768)
REPLICATES = 12


def _activation(name, x):
    if name == "relu":
        return torch.relu(x)
    if name == "gelu":
        return x * torch.special.ndtr(x)
    if name == "silu":
        return torch.nn.functional.silu(x)
    raise ValueError(name)


def _executed_traj_a(name, initial_u, initial_v, steps=3):
    width = len(initial_v)
    u = initial_u.clone().requires_grad_(True)
    v = initial_v.clone().requires_grad_(True)
    optimizer = EngineOptimizer(
        [
            {"params": [u], "direction": "adam", "lr": 0.3, "eps": 0.2 / width},
            {"params": [v], "direction": "adam", "lr": 0.3, "eps": 0.2 / width},
        ],
        betas=(0.9, 0.99),
    )
    derivatives = []
    for _ in range(steps):
        h = INPUTS @ u.T / math.sqrt(2)
        outputs = (_activation(name, h) * v).mean(dim=1)
        derivatives.append(float(((outputs[0] - TARGETS[0]) / len(INPUTS)).detach()))
        optimizer.zero_grad()
        (0.5 * (outputs - TARGETS).square().mean()).backward()
        optimizer.step()

    with torch.no_grad():
        delta_h = (u - initial_u) @ INPUTS.T / math.sqrt(2)
        return {
            "tested_feature": float(delta_h[:, 0].square().mean()),
            "control_feature": float(delta_h[:, 4].square().mean()),
            "parameter_change": float((u - initial_u).square().mean()),
            "derivatives": derivatives,
        }


def _slope(runs, feature):
    means = []
    for width_runs in runs:
        samples = torch.tensor(
            [run[feature] for run in width_runs], dtype=torch.float64
        )
        means.append(samples.mean())

    x = torch.tensor(WIDTHS, dtype=torch.float64).log()
    y = torch.stack(means).log()
    return float(
        ((x - x.mean()) * (y - y.mean())).sum() / (x - x.mean()).square().sum()
    )


@cache
def _null_slope_errors(seed, draws=20_000):
    generator = torch.Generator().manual_seed(seed)
    samples = torch.randn(
        draws, len(WIDTHS), REPLICATES, generator=generator, dtype=DTYPE
    ).square()
    y = samples.mean(dim=2).log()
    x = torch.tensor(WIDTHS, dtype=DTYPE).log()
    centered_x = x - x.mean()
    return (
        ((y - y.mean(dim=1, keepdim=True)) * centered_x).sum(dim=1)
        / centered_x.square().sum()
    )


def _calibrated_interval(slope):
    errors = _null_slope_errors(20261013)
    lower_error, upper_error = torch.quantile(
        errors, torch.tensor((0.005, 0.995), dtype=DTYPE)
    )
    return slope - float(upper_error), slope - float(lower_error)


def test_slope_interval_is_calibrated_at_both_nulls():
    errors = _null_slope_errors(20261014)
    lower, upper = _calibrated_interval(0.0)
    noncoverage = float(((errors < -upper) | (errors > -lower)).double().mean())
    constant_false_alarm = float(
        ((errors + lower <= -1) & (errors + upper >= -1)).double().mean()
    )
    inverse_width_false_alarm = float((errors - 1 + lower > -0.5).double().mean())

    assert noncoverage < 0.012
    assert constant_false_alarm < 0.012
    assert inverse_width_false_alarm < 0.012


@pytest.mark.parametrize("activation", ("relu", "gelu", "silu"))
@pytest.mark.slow
def test_six_input_batch_feature_residual_shrinks_during_executed_adam(activation):
    runs = []
    for width_index, width in enumerate(WIDTHS):
        width_runs = []
        for replicate in range(REPLICATES):
            # Disjoint seeds make widths independent rather than nested prefixes.
            generator = torch.Generator().manual_seed(
                20261012 + 100_000 * width_index + replicate
            )
            initial_u = torch.randn(width, 2, generator=generator, dtype=DTYPE)
            initial_v = torch.randn(width, generator=generator, dtype=DTYPE)
            width_runs.append(_executed_traj_a(activation, initial_u, initial_v))
        runs.append(width_runs)

    # EngineOptimizer executes the Adam update represented by trajA; eps/n is
    # exactly the rescaling that makes its per-row state the rsA recursion.
    tested_interval = _calibrated_interval(_slope(runs, "tested_feature"))
    control_interval = _calibrated_interval(_slope(runs, "control_feature"))
    assert tested_interval[0] <= -1 <= tested_interval[1]
    assert control_interval[0] > -0.5
    for run in runs[-1]:
        assert run["parameter_change"] > 0.05
        assert run["control_feature"] > 0.1
        assert all(abs(value + 1 / 6) < 2e-3 for value in run["derivatives"])
