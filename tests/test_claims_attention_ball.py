"""Claims and finite-dimensional numerical checks for attention-init backward small balls."""
from __future__ import annotations

import torch

from tensor_engine import torch_ops
from tensor_engine.primitives.softmax import softmax


def test_gaussian_rms_direction_and_projection_moments() -> None:
    torch.manual_seed(20261022)
    draws, d, gamma = 100_000, 4, 1.3
    z = torch.randn(draws, d, dtype=torch.float64)
    y = gamma * z / z.square().mean(-1, keepdim=True).sqrt()
    second = y.T @ y / draws
    assert torch.allclose(second, gamma**2 * torch.eye(d, dtype=torch.float64), atol=0.015, rtol=0)
    q = torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=torch.float64)
    projected = y - (y @ q / q.square().sum()).unsqueeze(1) * q
    assert abs(projected.square().sum(-1).mean().item() - (d - 1) * gamma**2) < 0.02


def test_scalar_gain_norm_vjp_is_tangent_projection() -> None:
    q = torch.tensor([[1.0, 2.0, -1.0]], dtype=torch.float64, requires_grad=True)
    gain = torch.full((3,), 1.5, dtype=torch.float64)
    y = torch.tensor([[0.5, -0.25, 2.0]], dtype=torch.float64)
    out = torch_ops.norm(q, (-1,), gain=gain, eps=0.0, kind="rms")
    (actual,) = torch.autograd.grad(out, q, y)
    rho = q.detach().square().mean().sqrt()
    projected = y - (y @ q.detach().T / (q.detach() @ q.detach().T)) * q.detach()
    expected = 1.5 / rho * projected
    assert torch.allclose(actual, expected, atol=1e-15, rtol=1e-15)


def test_nonuniform_gain_breaks_unweighted_projection_lower_bound() -> None:
    q = torch.tensor([[1.0, 1.0]], dtype=torch.float64, requires_grad=True)
    gain = torch.tensor([1.0, 2.0], dtype=torch.float64)
    y = torch.tensor([[1.0, 0.5]], dtype=torch.float64)
    out = torch_ops.norm(q, (-1,), gain=gain, eps=0.0, kind="rms")
    (dq,) = torch.autograd.grad(out, q, y)
    tangent = y - (y @ q.detach().T / (q.detach() @ q.detach().T)) * q.detach()
    assert torch.allclose(dq, torch.zeros_like(dq), atol=1e-15, rtol=0)
    assert abs(tangent.square().sum().item() - 0.125) < 1e-15


def test_value_backward_energy_is_pointwise_lower_bounded() -> None:
    torch.manual_seed(20261022)
    draws, k, d = 2048, 3, 4
    q = torch.randn(draws, 1, d, dtype=torch.float64)
    keys = torch.randn(draws, k, d, dtype=torch.float64)
    gain = torch.ones(d, dtype=torch.float64)
    u = torch.randn(draws, d, dtype=torch.float64)
    qhat = torch_ops.norm(q, (-1,), gain=gain, eps=0.0, kind="rms")
    khat = torch_ops.norm(keys, (-1,), gain=gain, eps=0.0, kind="rms")
    p = softmax(torch_ops.contract(qhat, khat, 1, factor=d**-0.5), mask="none")
    value_energy = p.square().sum((-1, -2)) * u.square().sum(-1)
    assert torch.all(value_energy >= u.square().sum(-1) / k - 1e-12)
