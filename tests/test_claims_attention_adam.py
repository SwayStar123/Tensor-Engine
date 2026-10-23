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
