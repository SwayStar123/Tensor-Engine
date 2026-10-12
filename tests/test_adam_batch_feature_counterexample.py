import math

import pytest
import torch

from tensor_engine.torch_optim import EngineOptimizer


DTYPE = torch.float64
INPUTS = torch.tensor(
    ((1, 1), (-1, -1), (2, 2), (-2, -2), (1, -1), (-1, 1)), dtype=DTYPE
)
TARGETS = torch.tensor((1, -1, -0.5, 0.5, 1, -1), dtype=DTYPE)
WIDTHS = (4_096, 16_384, 65_536)
SEEDS = (20261012, 20261013, 20261014)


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


@pytest.mark.parametrize("activation", ("relu", "gelu", "silu"))
def test_six_input_batch_feature_residual_shrinks_during_executed_adam(activation):
    runs = []
    for seed in SEEDS:
        generator = torch.Generator().manual_seed(seed)
        initial_u = torch.randn(WIDTHS[-1], 2, generator=generator, dtype=DTYPE)
        initial_v = torch.randn(WIDTHS[-1], generator=generator, dtype=DTYPE)
        runs.append([
            _executed_traj_a(activation, initial_u[:width], initial_v[:width])
            for width in WIDTHS
        ])

    # EngineOptimizer executes the Adam update represented by trajA; eps/n is
    # exactly the rescaling that makes its per-row state the rsA recursion.
    # Squared Monte Carlo cancellation residuals scale as 1/width, so their
    # independent-seed mean remains tight after multiplication by width.
    scaled_residuals = [
        width * sum(seed_runs[index]["tested_feature"] for seed_runs in runs) / len(SEEDS)
        for index, width in enumerate(WIDTHS)
    ]
    assert max(scaled_residuals) < 2 * min(scaled_residuals)
    for seed_runs in runs:
        assert seed_runs[-1]["parameter_change"] > 0.05
        assert seed_runs[-1]["control_feature"] > 0.1
        assert all(abs(value + 1 / 6) < 2e-3 for value in seed_runs[-1]["derivatives"])
