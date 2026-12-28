"""Claims and finite-dimensional numerical checks for attention-init backward small balls."""
from __future__ import annotations

import torch

from tensor_engine import torch_ops
from tensor_engine.primitives.softmax import softmax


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
