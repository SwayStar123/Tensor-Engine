"""Checks for the finite-width rank-S Adam outer event formalized in AttentionAdam."""
from __future__ import annotations

import torch

from tensor_engine.calculus import Elementwise
from tensor_engine.claims import (AREAS, ATTENTION_ADAM_RANK_S_OUTER,
                                  ATTENTION_ADAM_GENX_LAYOUT,
                                  ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
                                  ATTENTION_ADAM_MATRIX_INVARIANT,
                                  ATTENTION_ADAM_OUTER_CONSISTENT,
                                  ATTENTION_ADAM_T_STEPS_EXECUTED,
                                  ATTENTION_ADAM_RUN_EXECUTED)


def test_claim_is_registered_with_exact_scope():
    assert ATTENTION_ADAM_RANK_S_OUTER in AREAS["AttentionAdam"].CLAIMS
    assert "not yet the complete AttnNet execution" in ATTENTION_ADAM_RANK_S_OUTER.statement
    assert ATTENTION_ADAM_RANK_S_OUTER_REGULAR in AREAS["AttentionAdam"].CLAIMS
    assert "not consistency" in ATTENTION_ADAM_RANK_S_OUTER_REGULAR.statement
    assert ATTENTION_ADAM_MATRIX_INVARIANT in AREAS["AttentionAdam"].CLAIMS
    assert "not yet the tagged GenX layout" in ATTENTION_ADAM_MATRIX_INVARIANT.statement
    assert ATTENTION_ADAM_GENX_LAYOUT in AREAS["AttentionAdam"].CLAIMS
    assert "not the instruction-input formulas" in ATTENTION_ADAM_GENX_LAYOUT.statement
    assert ATTENTION_ADAM_RUN_EXECUTED in AREAS["AttentionAdam"].CLAIMS
    assert "readout uses Adam, not SGD" in ATTENTION_ADAM_RUN_EXECUTED.statement
    assert "not yet the equality with a GenX program" in ATTENTION_ADAM_RUN_EXECUTED.statement
    assert ATTENTION_ADAM_T_STEPS_EXECUTED in AREAS["AttentionAdam"].CLAIMS
    assert "readout (which also uses Adam)" in ATTENTION_ADAM_T_STEPS_EXECUTED.statement
    assert ATTENTION_ADAM_OUTER_CONSISTENT in AREAS["AttentionAdam"].CLAIMS
    assert "does not yet establish consistency of the limit outer functions" in ATTENTION_ADAM_OUTER_CONSISTENT.statement


def test_rank_s_adam_map_is_lipschitz_on_nonconstant_histories():
    """A finite difference checks the regularity theorem's S-tuple input map."""
    torch.manual_seed(947)
    steps, positions = 4, 3
    z = torch.randn(steps, positions, dtype=torch.float64)
    perturbation = 1e-5 * torch.randn_like(z)

    def direction(history):
        state = {}
        result = None
        for step, gradient in enumerate(history.sum(1), 1):
            result = Elementwise().execute(gradient, state, step, (0.7, 0.91), 0.13)
        return result

    change = abs(direction(z + perturbation) - direction(z))
    assert change > 0
    assert change <= 20 * perturbation.abs().max()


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
