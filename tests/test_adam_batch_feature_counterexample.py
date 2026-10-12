"""The six-input obstruction to unconditional batch Adam feature positivity."""

import math

import pytest
import torch


DTYPE = torch.float64
INPUTS = torch.tensor(
    ((1, 1), (-1, -1), (2, 2), (-2, -2), (1, -1), (-1, 1)), dtype=DTYPE
)
TARGETS = torch.tensor((1, -1, -0.5, 0.5, 1, -1), dtype=DTYPE)


def _activation(name, x):
    if name == "relu":
        return torch.relu(x)
    if name == "gelu":
        return x * torch.special.ndtr(x)
    if name == "silu":
        return torch.nn.functional.silu(x)
    raise ValueError(name)


def _limit_rows(name, width=131_072, steps=3):
    """Monte Carlo row-law recursion, with moments in the rescaled `rsA` convention."""
    generator = torch.Generator().manual_seed(20261012)
    u = torch.randn(width, 2, generator=generator, dtype=DTYPE).requires_grad_(True)
    v = torch.randn(width, generator=generator, dtype=DTYPE).requires_grad_(True)
    initial_tested_h = u @ INPUTS[0] / math.sqrt(2)
    mu = torch.zeros_like(u)
    nu = torch.zeros_like(u)
    mv = torch.zeros_like(v)
    nv = torch.zeros_like(v)
    tested_derivatives = []

    for step in range(1, steps + 1):
        h = INPUTS @ u.T / math.sqrt(2)
        outputs = (_activation(name, h) * v).mean(dim=1)
        tested_derivatives.append(float(((outputs[0] - TARGETS[0]) / len(INPUTS)).detach()))
        loss = ((outputs - TARGETS) ** 2).mean() / 2
        grad_u, grad_v = torch.autograd.grad(loss, (u, v))

        # Autograd differentiates the row mean.  Multiplying by width gives the
        # O(1) gradients used by the limiting row recursion.
        grad_u = width * grad_u
        grad_v = width * grad_v
        with torch.no_grad():
            mu = 0.9 * mu + 0.1 * grad_u
            nu = 0.99 * nu + 0.01 * grad_u.square()
            mv = 0.9 * mv + 0.1 * grad_v
            nv = 0.99 * nv + 0.01 * grad_v.square()
            u = (u - 0.3 * (mu / (1 - 0.9**step)) / (torch.sqrt(nu / (1 - 0.99**step)) + 0.2)).requires_grad_(True)
            v = (v - 0.3 * (mv / (1 - 0.9**step)) / (torch.sqrt(nv / (1 - 0.99**step)) + 0.2)).requires_grad_(True)

    tested_change = u @ INPUTS[0] / math.sqrt(2) - initial_tested_h
    return float(tested_change.square().mean().detach()), tested_derivatives


@pytest.mark.parametrize("activation", ("relu", "gelu", "silu"))
def test_six_input_batch_can_leave_a_feature_fixed_with_nonzero_loss_derivative(activation):
    """The tested feature has zero population change although its derivative is -1/6."""
    mean_square_change, derivatives = _limit_rows(activation)

    # Sampling leaves an O(width^-1) squared residual around the exact row-law
    # cancellation.  The per-example mean-loss derivative remains nonzero.
    assert mean_square_change < 1e-5
    assert all(abs(value + 1 / 6) < 2e-3 for value in derivatives)
