"""Claims and numerical checks for a gradient summed over positions."""
import math
from pathlib import Path

import pytest
import torch

from tensor_engine.claims import (
    ADAM_GAIN_ON_LARGE_SUM,
    GAUSSIAN_FIXED_DELTA_PAIRING,
    GAUSSIAN_FIXED_DELTA_PAIRING_ZERO,
    GAUSSIAN_FIXED_DELTA_WITNESS,
    GAUSSIAN_ROW_ABS_SUM,
    POSITION_BLOCK_PAIRING,
    POSITION_BLOCK_PAIRING_NNZ,
    POSITIVE_PART_SQUARE_JENSEN,
)
from tensor_engine.torch_precond import chain_direction


DT = torch.float64


def _action(delta, x, eps):
    gradient = delta.T @ x
    update = chain_direction("adam", gradient, {}, 1, (0.9, 0.99), eps)
    action = x @ update.T
    return gradient, update, action


def test_position_pairing_claims_name_the_engine_reading_and_have_proofs():
    for claim in (POSITION_BLOCK_PAIRING, POSITION_BLOCK_PAIRING_NNZ):
        assert "gradient sums over K positions" in claim.used_by
        assert "not routed into coefficient certificates" in claim.used_by
    proof = (Path(__file__).parents[1] / "formal" / "TensorEngine" / "Proofs" / "PositionPairing.lean").read_text()
    assert "theorem position_block_pairing_identity_holds" in proof
    assert "theorem position_block_pairing_nnz_identity_holds" in proof
    assert "growing dimension such as heads" in ADAM_GAIN_ON_LARGE_SUM.used_by
    assert "theorem adam_gain_on_large_sum_identity_holds" in proof
    assert "Euclidean norm" in GAUSSIAN_ROW_ABS_SUM.statement
    assert "theorem gaussian_row_abs_sum_identity_holds" in proof
    assert "squared positive part" in POSITIVE_PART_SQUARE_JENSEN.statement
    assert "theorem positive_part_square_jensen_identity_holds" in proof
    assert "action is integrable" in GAUSSIAN_FIXED_DELTA_PAIRING.statement
    assert "theorem gaussian_fixed_delta_pairing_identity_holds" in proof
    assert "magnitude cancels exactly" in GAUSSIAN_FIXED_DELTA_PAIRING_ZERO.statement
    assert "theorem gaussian_fixed_delta_pairing_zero_identity_holds" in proof
    assert "non-vacuous" in GAUSSIAN_FIXED_DELTA_WITNESS.statement
    assert "theorem gaussian_fixed_delta_witness_identity_holds" in proof


def test_positive_part_square_jensen_on_finite_law():
    values = torch.tensor([-3.0, -0.5, 1.0, 7.0], dtype=DT)
    probabilities = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=DT)
    for cutoff in (-2.0, 0.75, 8.0):
        left = max(0.0, (probabilities * values).sum().item() - cutoff) ** 2
        right = (probabilities * (values - cutoff).clamp_min(0).square()).sum().item()
        assert left <= right


def test_fixed_gaussian_row_abs_sum_matches_closed_form():
    samples, positions, width, scale = 100_000, 5, 7, 0.8
    generator = torch.Generator().manual_seed(161803)
    coefficients = torch.randn(positions, generator=generator, dtype=DT)
    inputs = scale * torch.randn(samples, positions, width, generator=generator, dtype=DT)
    observed = torch.einsum("k,skr->sr", coefficients, inputs).abs().sum(dim=1).mean().item()
    expected = width * math.sqrt(2 / math.pi) * scale * coefficients.norm().item()
    assert observed == pytest.approx(expected, rel=0.01)


def test_large_sum_event_forces_adam_gain():
    for total, eps, theta, variance in ((3.0, 1.0, 0.5, 4.0), (-2.0, 0.5, 0.25, 4.0)):
        assert eps**2 <= theta * variance <= total**2
        gain_sq = (total / (abs(total) + eps)) ** 2
        assert gain_sq >= 0.25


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


def test_gaussian_position_bound_matches_direct_monte_carlo_at_zero_damping():
    """P2's epsilon-zero deterministic-delta instance, evaluated through executed Adam step one."""
    samples, positions, rows, width, scale = 2000, 5, 2, 17, 0.8
    generator = torch.Generator().manual_seed(314159)
    delta = torch.randn(positions, rows, generator=generator, dtype=DT)
    values = []
    for _ in range(samples):
        x = scale * torch.randn(positions, width, generator=generator, dtype=DT)
        _, _, action = _action(delta, x, 0.0)
        values.append(action.square().sum())
    estimate = torch.stack(values).mean().item()
    lower = width ** 2 * (2 / math.pi) * scale ** 2
    assert lower <= estimate
    assert estimate <= 3.0 * lower
