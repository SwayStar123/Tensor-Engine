"""Claims and finite-dimensional numerical checks for attention-init backward small balls."""
from __future__ import annotations

import math

import torch

from tensor_engine import torch_ops
from tensor_engine.primitives.softmax import softmax
from tests import bands


def test_gaussian_rms_direction_and_projection_moments() -> None:
    torch.manual_seed(20261022)
    draws, d, gamma = 100_000, 4, 1.3
    # y = gamma sqrt(d) u, u uniform on the sphere: E y_i y_j = gamma^2 delta_ij; u_i^2 ~ Beta(1/2, (d-1)/2) gives
    # E y_i^4 = 3 d gamma^4 / (d + 2) and E y_i^2 y_j^2 = d gamma^4 / (d + 2), so the entries' draws have these spreads
    diagonal_sd = gamma ** 2 * math.sqrt(2 * (d - 1) / (d + 2))
    off_diagonal_sd = gamma ** 2 * math.sqrt(d / (d + 2))
    tests = d * (d + 1) // 2 + 1                 # the second moment's distinct entries, and the projection's mean square
    z = torch.randn(draws, d, dtype=torch.float64)
    y = gamma * z / z.square().mean(-1, keepdim=True).sqrt()
    second = y.T @ y / draws
    sd = torch.full((d, d), off_diagonal_sd, dtype=torch.float64).fill_diagonal_(diagonal_sd)
    band = bands.z(tests) * sd / math.sqrt(draws)
    assert ((second - gamma ** 2 * torch.eye(d, dtype=torch.float64)).abs() <= band).all()
    q = torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=torch.float64)
    projected = y - (y @ q / q.square().sum()).unsqueeze(1) * q
    # |projected|^2 = d gamma^2 - (y . q / |q|)^2, the latter a draw of y_i^2's law
    assert abs(projected.square().sum(-1).mean().item() - (d - 1) * gamma ** 2) < bands.gaussian_mean(
        draws, diagonal_sd, tests)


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


def _executed_value_path(n=48, heads=6, head_dim=2, keys=7, seed=20261029):
    """One causal attention layer on the shipped ops (per-head scores from Gaussian q / k projections of RMS-normed inputs,
    `softmax`, `attend`, `torch_ops.linear` values), loss <u, attend output> at the last query row only."""
    from tensor_engine.primitives.attend import attend
    torch.manual_seed(seed)
    gain = torch.ones(n, dtype=torch.float64)
    a = torch_ops.norm(torch.randn(1, keys, n, dtype=torch.float64), (-1,), gain=gain, kind="rms")
    w_q, w_k = (torch.randn(heads, head_dim, n, dtype=torch.float64) / n**0.5 for _ in range(2))
    w_v = (torch.randn(heads, head_dim, n, dtype=torch.float64) / n**0.5).requires_grad_()
    q, k = (torch_ops.linear(a, w, 2, 1) for w in (w_q, w_k))
    p = softmax(torch_ops.contract(q, k, 1, factor=head_dim**-0.5))       # (1, Tq, Tk, heads)
    out = attend(p, torch_ops.linear(a, w_v, 2, 1))                        # (1, Tq, heads, head_dim)
    u = torch.randn(heads, head_dim, dtype=torch.float64)
    (grad,) = torch.autograd.grad((out[0, -1] * u).sum(), w_v)
    return a[0], p[0, -1].detach(), u, grad, w_v.detach()


def test_value_weight_gradient_is_rank_one_per_head_in_the_averaged_input() -> None:
    """`attention_value_weight_gradient` (i), (ii), (iii) on autograd of the shipped ops, H heads."""
    from tensor_engine.primitives.attend import attend
    a, p, u, grad, w_v = _executed_value_path()
    xbar = torch.einsum("kh,ki->hi", p, a)                                  # sum_j p_hj a_j per head
    assert torch.allclose(grad, u.unsqueeze(-1) * xbar.unsqueeze(1), atol=1e-14, rtol=0)
    step = torch.randn_like(w_v)
    change_at_xbar = (step * xbar.unsqueeze(1)).sum(-1)                     # linear k D x_bar, per head
    per_key = torch_ops.linear(a, step, 2, 1)                               # linear k D a_j, (keys, heads, head_dim)
    assert torch.allclose(change_at_xbar, attend(p.unsqueeze(0).unsqueeze(0), per_key.unsqueeze(0))[0, 0],
                          atol=1e-14, rtol=0)
    assert abs((grad * step).sum() - (u * change_at_xbar).sum()) < 1e-13


def test_value_bias_gradient_is_the_output_gradient() -> None:
    """`attention_value_weight_gradient` (iv): sum_j p_j u = u through autograd of attend."""
    from tensor_engine.primitives.attend import attend
    _, p, u, _, _ = _executed_value_path()
    v = torch.zeros(1, p.shape[0], *u.shape, dtype=torch.float64, requires_grad=True)
    (dv,) = torch.autograd.grad((attend(p.view(1, 1, *p.shape), v)[0, 0] * u).sum(), v)
    assert torch.allclose(dv.sum(1)[0], u, atol=1e-15, rtol=0)


def test_averaged_input_energy_bounds_hold_on_the_executed_probabilities() -> None:
    """`attention_average_energy`: m / K - c <= ||x_bar_h||^2 <= M for every head, with m, c, M measured on the inputs;
    with nearly orthogonal inputs (n >> K) the lower end is close to ms(a) n / K, and the tested change at fixed
    probabilities is at most the largest per-key change (Jensen half)."""
    a, p, _, _, w_v = _executed_value_path(n=4096, keys=5)
    keys, n = a.shape
    gram = a @ a.T
    m, big_m = gram.diagonal().min(), gram.diagonal().max()
    c = (-(gram - torch.diag(gram.diagonal()))).clamp(min=0).max()
    energy = torch.einsum("kh,ki->hi", p, a).square().sum(-1)
    assert torch.all(energy >= m / keys - c - 1e-9) and torch.all(energy <= big_m + 1e-9)
    assert c < 0.1 * m / keys and torch.all(energy >= 0.9 * n / keys)       # ms(a) = 1 after the RMS norm
    step = torch.randn_like(w_v)
    per_key = torch_ops.linear(a, step, 2, 1).square().sum(-1)              # (keys, heads)
    change = (step * torch.einsum("kh,ki->hi", p, a).unsqueeze(1)).sum(-1).square().sum(-1)
    assert torch.all(change <= per_key.max(0).values + 1e-9)
