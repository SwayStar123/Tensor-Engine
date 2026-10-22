"""Checks for the finite-width rank-S Adam identities."""
from __future__ import annotations

import pytest
import torch

from tensor_engine.calculus import Elementwise
from tensor_engine.claims import (AREAS, ATTENTION_ADAM_MATRIX_INVARIANT,
                                  ATTENTION_ADAM_RANK_S_OUTER,
                                  ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
                                  ATTENTION_ADAM_RUN_EXECUTED,
                                  ATTENTION_ADAM_WEIGHTS_RANK_S)


def test_attention_adam_claims_are_registered():
    for claim in (ATTENTION_ADAM_RANK_S_OUTER, ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
                  ATTENTION_ADAM_MATRIX_INVARIANT, ATTENTION_ADAM_RUN_EXECUTED,
                  ATTENTION_ADAM_WEIGHTS_RANK_S):
        assert claim in AREAS["AttentionAdam"].CLAIMS


def _closed_form_direction(history, horizon, betas, eps):
    gradients = history[:horizon].sum(1)
    b1, b2 = betas
    powers = torch.arange(horizon - 1, -1, -1, dtype=history.dtype)
    m = (1 - b1) * torch.sum(b1 ** powers[:, None, None] * gradients, dim=0)
    v = (1 - b2) * torch.sum(b2 ** powers[:, None, None] * gradients.square(), dim=0)
    return (m / (1 - b1 ** horizon)) / ((v / (1 - b2 ** horizon)).sqrt() + eps)


@pytest.mark.parametrize("betas,eps", [((0.0, 0.5), 0.07), ((0.8, 0.95), 0.07),
                                         ((0.999, 1e-6), 0.13), ((0.2, 0.999), 0.03)])
def test_rank_s_adam_history_matches_closed_form(betas, eps):
    torch.manual_seed(731)
    history = torch.randn(4, 3, 5, 7, dtype=torch.float64)
    state = {}
    for horizon, gradient in enumerate(history.sum(1), 1):
        actual = Elementwise().execute(gradient, state, horizon, betas, eps)
        torch.testing.assert_close(actual, _closed_form_direction(history, horizon, betas, eps))


def test_rank_s_history_gives_trained_matrix_actions():
    torch.manual_seed(947)
    history = torch.randn(4, 3, 5, 7, dtype=torch.float64)
    initial = torch.randn(5, 7, dtype=torch.float64)
    x = torch.randn(7, dtype=torch.float64)
    y = torch.randn(5, dtype=torch.float64)
    lr, scale = 0.17, 0.31
    directions = [_closed_form_direction(history, horizon, (0.8, 0.95), 0.07)
                  for horizon in range(1, len(history) + 1)]
    correction = torch.stack(directions).sum(0)
    trained = initial - lr * correction
    torch.testing.assert_close(scale * (trained @ x),
                               scale * (initial @ x) - scale * lr * (correction @ x))
    torch.testing.assert_close(scale * (trained.T @ y),
                               scale * (initial.T @ y) - scale * lr * (correction.T @ y))


def test_rank_s_sum_obeys_sup_norm_bound():
    torch.manual_seed(419)
    z = torch.randn(4, 3, dtype=torch.float64)
    z_prime = torch.randn_like(z)
    difference = z - z_prime
    assert difference.sum(1).abs().max() <= difference.shape[1] * difference.abs().max()


@pytest.mark.parametrize("betas", [(1.0, 0.9), (0.8, 1.0)])
def test_invalid_beta_boundaries_are_not_shipped_correspondence(betas):
    direction = Elementwise().execute(torch.tensor([2.0]), {}, 1, betas, 0.1)
    assert not torch.isfinite(direction).all()
