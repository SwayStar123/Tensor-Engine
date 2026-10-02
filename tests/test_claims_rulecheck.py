"""Numeric checks of the elementary facts the RuleCheck links prove (formal/TensorEngine/Proofs/RuleCheck), on the
executed ops (tensor_engine/torch_ops.py), float64 CPU: the RMS norm's change bound (NormLip.lean,
`rmsnorm_change_le`), the flat (orthonormal-rows) update's action (LinkActions.lean, `updateAction_flat`) and the
coherent-sum bound of the contraction's change (LinkContract.lean, `sq_sum_le_card_mul`)."""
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
            lhs = _ms(torch_ops.norm(u, 1, eps=eps) - torch_ops.norm(v, 1, eps=eps))
            rhs = 4 * _ms(u - v) / (_ms(v) + eps)
            assert torch.all(lhs <= rhs * (1 + 1e-9) + 1e-12), (n, eps, (lhs - rhs).max())



def test_rmsnorm_change_le_tight():
    """The constant 4 is sharp: for eps = 0 and u = -delta v (delta -> 0+), N(u) = -N(v), so the left side is 4 ms(N v)
    = 4 while 4 ms(u - v) / ms(v) = 4 (1 + delta)^2 -> 4; the ratio tends to 1 and a smaller constant fails."""
    n = 16
    v = torch.randn(n, dtype=torch.float64)
    for delta in (1e-1, 1e-3, 1e-6):
        u = -delta * v
        lhs = _ms(torch_ops.norm(u, 1, eps=0.0) - torch_ops.norm(v, 1, eps=0.0))
        rhs = 4 * _ms(u - v) / _ms(v)
        assert lhs <= rhs * (1 + 1e-12)
        assert abs(lhs.item() - 4.0) < 1e-9 and abs(rhs.item() - 4 * (1 + delta) ** 2) < 1e-9
    assert lhs > 3.99 * _ms(u - v) / _ms(v)          # 3.99 instead of 4 would fail


def test_flat_update_action():
    """ΔW = s Q with Q of orthonormal rows (m <= n): ms_m(ΔW x) <= s^2 (n/m) ms_n(x), and Q's mean squared entry is
    1/n (the entry scale s^2/n the model reads)."""
    for m, n in ((3, 3), (4, 9), (16, 64)):
        q, _ = torch.linalg.qr(torch.randn(n, m, dtype=torch.float64))   # n x m, orthonormal columns
        Q = q.T                                                         # m x n, orthonormal rows
        s = 0.37
        x = torch.randn(500, n, dtype=torch.float64)
        y = x @ (s * Q).T
        assert torch.all(_ms(y) <= s ** 2 * n / m * _ms(x) * (1 + 1e-12))
        assert abs(Q.pow(2).mean().item() - 1 / n) < 1e-12


def test_coherent_sum():
    """(Σ_c y_c)^2 <= d Σ_c y_c^2: the aligned gain d^2 of a contraction's change over d features."""
    for d in (1, 5, 50):
        y = torch.randn(1000, d, dtype=torch.float64)
        y[:100] = 1.0                                               # equality: all equal
        assert torch.all(y.sum(-1).pow(2) <= d * y.pow(2).sum(-1) * (1 + 1e-12))
