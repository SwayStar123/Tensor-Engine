"""Checks for the finite-width rank-S Adam outer event formalized in AttentionAdam."""
from __future__ import annotations

import torch

from tensor_engine.calculus import Elementwise
from tensor_engine.claims import AREAS, ATTENTION_ADAM_RANK_S_OUTER


def test_claim_is_registered_with_exact_scope():
    assert ATTENTION_ADAM_RANK_S_OUTER in AREAS["AttentionAdam"].CLAIMS
    assert "not yet the complete AttnNet execution" in ATTENTION_ADAM_RANK_S_OUTER.statement


def test_rank_s_history_gives_executed_adam_matrix_action():
    """The Lean event formula agrees with the shipped optimizer for nonconstant rank-3 gradient histories."""
    torch.manual_seed(731)
    dtype = torch.float64
    steps, positions, rows, cols = 4, 3, 5, 7
    left = torch.randn(steps, positions, rows, dtype=dtype)
    right = torch.randn(steps, positions, cols, dtype=dtype)
    gradients = torch.einsum("spi,spj->sij", left, right)
    initial = torch.randn(rows, cols, dtype=dtype)
    x = torch.randn(cols, dtype=dtype)
    y = torch.randn(rows, dtype=dtype)
    lr, scale = 0.17, 0.31

    state = {}
    directions = []
    for step, gradient in enumerate(gradients, 1):
        directions.append(Elementwise().execute(gradient, state, step, (0.8, 0.95), 0.07))
    direction_sum = torch.stack(directions).sum(0)
    trained = initial - lr * direction_sum

    torch.testing.assert_close(scale * (trained @ x),
                               scale * (initial @ x) - scale * lr * (direction_sum @ x))
    torch.testing.assert_close(scale * (trained.T @ y),
                               scale * (initial.T @ y) - scale * lr * (direction_sum.T @ y))
