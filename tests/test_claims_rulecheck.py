"""The executed RMS norm (tensor_engine/torch_ops.py) keeps the change bound the RuleCheck link proves
(NormLip.lean, `rmsnorm_change_le`), float64 CPU."""
import torch

from tensor_engine import torch_ops


torch.manual_seed(0)


def _ms(x: torch.Tensor) -> torch.Tensor:
    return x.pow(2).mean(-1)


def test_rmsnorm_change_le():
    """ms(N(u) - N(v)) <= 4 ms(u - v) / (ms(v) + eps), the relative change of the executed RMS norm; tight-ish for
    nearly antipodal inputs, so random directions and scales (also tiny vectors against eps) are mixed."""
    for n in (1, 2, 7, 64):
        for eps in (0.0, 1e-12, 1e-3, 1.0):
            u = torch.randn(2000, n, dtype=torch.float64) * torch.rand(2000, 1, dtype=torch.float64) * 3
            v = torch.randn(2000, n, dtype=torch.float64) * torch.rand(2000, 1, dtype=torch.float64) * 3
            v[:500] = -u[:500] + 1e-3 * torch.randn(500, n, dtype=torch.float64)
            lhs = _ms(torch_ops.norm(u, (-1,), eps=eps) - torch_ops.norm(v, (-1,), eps=eps))
            rhs = 4 * _ms(u - v) / (_ms(v) + eps)
            assert torch.all(lhs <= rhs * (1 + 1e-9) + 1e-12), (n, eps, (lhs - rhs).max())
