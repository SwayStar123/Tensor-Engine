import math

import pytest
import torch

from tensor_engine.torch_optim import EngineOptimizer


DTYPE = torch.float64
INPUTS = torch.tensor(
    ((1, 1), (-1, -1), (2, 2), (-2, -2), (1, -1), (-1, 1)), dtype=DTYPE
)
TARGETS = torch.tensor((1, -1, -0.5, 0.5, 1, -1), dtype=DTYPE)
WIDTHS = (1_024, 16_384)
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


def _slope_upper_bound(runs, feature):
    means = []
    relative_variances = []
    for width_runs in runs:
        samples = torch.tensor(
            [run[feature] for run in width_runs], dtype=torch.float64
        )
        mean = float(samples.mean())
        means.append(mean)
        relative_variances.append(float(samples.var()) / (len(width_runs) * mean**2))

    log_width_ratio = math.log(WIDTHS[1] / WIDTHS[0])
    slope = math.log(means[1] / means[0]) / log_width_ratio
    slope_standard_error = math.sqrt(sum(relative_variances)) / log_width_ratio
    # The one-sided 99% delta-method bound uses variance estimated from
    # independent replicates at each width.
    return slope + 2.326 * slope_standard_error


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
    # Squared Monte Carlo cancellation residuals have slope -1 in width, while
    # a non-cancelling feature has slope 0.  The fixed -1/2 cutoff separates
    # those theoretical rates; require the 99% upper confidence bound to pass.
    assert _slope_upper_bound(runs, "tested_feature") < -0.5
    assert _slope_upper_bound(runs, "control_feature") >= -0.5
    for run in runs[-1]:
        assert run["parameter_change"] > 0.05
        assert run["control_feature"] > 0.1
        assert all(abs(value + 1 / 6) < 2e-3 for value in run["derivatives"])
