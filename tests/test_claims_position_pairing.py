"""A gradient summed over positions on the executed Adam step (the claims are Lean-proved, Proofs/PositionPairing.lean)."""
import torch

from tensor_engine.calculus import transform_named


DT = torch.float64


def _action(delta, x, eps):
    gradient = delta.T @ x
    update = transform_named("adam").execute(gradient, {}, 1, (0.9, 0.99), eps)
    action = x @ update.T
    return gradient, update, action


def test_deterministic_block_pairing_on_executed_elementwise_first_step():
    generator = torch.Generator().manual_seed(2718)
    for eps in (0.0, 0.07, 0.4):
        delta = torch.randn(7, 3, generator=generator, dtype=DT)
        x = torch.randn(7, 11, generator=generator, dtype=DT)
        gradient, _, action = _action(delta, x, eps)
        energy = delta.square().sum() * action.square().sum()
        dense_lower = (gradient.abs().sum() - gradient.numel() * eps).clamp_min(0).square()
        nnz_lower = (gradient.abs().sum() - gradient.count_nonzero() * eps).clamp_min(0).square()
        assert dense_lower <= energy * (1 + 1e-12)
        assert nnz_lower <= energy * (1 + 1e-12)
